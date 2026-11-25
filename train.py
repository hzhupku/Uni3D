#!/usr/bin/env python3
"""Train Uni3D with the dynamic-video data mixture."""

import argparse
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

# StaticThings3D stores depth in EXR; enable its codec before dataset imports.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from accelerate.utils import set_seed
from omegaconf import OmegaConf

from datasets.base.utils import sample_resolutions
from uni3d.losses.nvs import NVSLoss
from uni3d.losses.reconstruction import Pi3Loss
from uni3d.training.data import (
    build_dataloader,
    collect_leaf_datasets,
    init_loader_epoch,
)
from uni3d.training.engine import TrainingModel, train_one_epoch
from uni3d.training.runtime import (
    auto_resume,
    build_accelerator,
    build_optimizer,
    configure_model,
    prune_checkpoints,
    save_checkpoint,
)


def load_config(path, overrides=()):
    cfg = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides)))
    # Ignore legacy validation / tracker settings when loading an original research config.
    for key in ("test_datasets", "nvs_test_datasets", "test_resolution"):
        cfg.data.pop(key, None)
    for key in list(cfg.log):
        if key not in {"print_freq", "ckpt_interval", "max_checkpoints", "resume"}:
            del cfg.log[key]
    cfg.log.setdefault("resume", None)
    cfg.log.setdefault("max_checkpoints", 4)
    cfg.log.setdefault("ckpt_interval", 200)
    cfg.log.setdefault("print_freq", 20)
    if cfg.get("output_dir") is None:
        cfg.output_dir = str(Path("outputs") / cfg.name)
    if cfg.model.get("train_conf", False) or cfg.model.get("use_global_points", False):
        raise ValueError(
            "This configuration subset uses train_conf=False and use_global_points=False."
        )
    if (
        cfg.train.get("use_gt_cameras", False)
        or cfg.train.get("video_cam_loss_weight", 0) != 0
    ):
        raise ValueError(
            "This training entry uses predicted cameras and no video camera supervision."
        )
    accumulation = int(cfg.train.gradient_accumulation_steps)
    micro_steps = int(cfg.train.get("micro_iters_per_epoch", cfg.train.iters_per_epoch))
    if accumulation < 1 or micro_steps < 1 or micro_steps % accumulation:
        raise ValueError(
            "The micro-batches per epoch must be positive and divisible by gradient accumulation."
        )
    n_min, n_max = cfg.data.image_num_range
    if n_min > n_max or n_max > cfg.data.max_img_per_gpu:
        raise ValueError("Invalid image_num_range / max_img_per_gpu.")
    for spec in cfg.data.train_datasets:
        if not spec.kwargs.generation_task or spec.kwargs.num_target_views >= n_min:
            raise ValueError(
                f"{spec.cls} needs at least one reference and one held-out target."
            )
    return cfg


def preflight(cfg):
    """Check local assets before allocating the model or starting data workers."""
    missing = []
    for key in ("da3_ckpt", "lvsm_ckpt", "ckpt"):
        value = cfg.model.get(key)
        if value and not Path(value).is_file():
            missing.append(f"model.{key}: {value}")
    if cfg.loss.get("nvs_perceptual_weight", 0.5) > 0:
        value = cfg.loss.get("perceptual_weights")
        if not value or not Path(value).is_file():
            missing.append(f"loss.perceptual_weights: {value}")
    for i, spec in enumerate(cfg.data.train_datasets):
        if not spec.kwargs.get("data_root"):
            missing.append(f"data.train_datasets.{i}.kwargs.data_root ({spec.cls})")
        for key in (
            "data_root",
            "annotation_root",
            "depth_root",
            "pairs_path",
            "pairs_dir",
            "splits_dir",
            "split_file",
        ):
            value = spec.kwargs.get(key)
            if value and not Path(value).exists():
                missing.append(f"{spec.cls}.{key}: {value}")
    if missing:
        raise FileNotFoundError(
            "Configure the following assets before training:\n  " + "\n  ".join(missing)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="OmegaConf key=value overrides")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    preflight(cfg)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    accelerator = build_accelerator(cfg)
    set_seed(cfg.train.random_seed, device_specific=True)
    model_kwargs = OmegaConf.to_container(cfg.model, resolve=True)
    model_kwargs.pop("head_grad_checkpoint", None)
    model_kwargs["generation_task"] = True
    model = TrainingModel(**model_kwargs)
    configure_model(model, cfg)
    losses = SimpleNamespace(
        pi3=Pi3Loss(train_conf=False).to(accelerator.device),
        nvs=NVSLoss(
            l2_weight=cfg.loss.get("nvs_l2_weight", 1.0),
            lpips_weight=cfg.loss.get("nvs_lpips_weight", 0.0),
            perceptual_weight=cfg.loss.get("nvs_perceptual_weight", 0.5),
            perceptual_weights=cfg.loss.get("perceptual_weights"),
        ).to(accelerator.device),
    )

    def resolutions(seed):
        return sample_resolutions(
            aspect_ratio_range=list(cfg.data.aspect_ratio_range),
            pixel_count_range=list(cfg.data.pixel_count_range),
            patch_size=cfg.data.patch_size,
            num_resolutions=cfg.data.num_resolution,
            seed=seed,
        )

    loader = build_dataloader(
        "train",
        cfg,
        cfg.data.train_datasets,
        resolutions=resolutions(777) if cfg.data.random_resolution else None,
    )
    # The loader already has a distributed dynamic sampler; do not shard it a second time.
    model = accelerator.prepare(model)
    optimizer, base_lrs = build_optimizer(accelerator.unwrap_model(model), cfg)
    optimizer = accelerator.prepare(optimizer)
    checkpoint_dir = Path(cfg.output_dir) / "ckpts"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        OmegaConf.save(cfg, Path(cfg.output_dir) / "config.yaml", resolve=True)
    accelerator.wait_for_everyone()

    stride = int(cfg.train.iters_per_epoch)
    total_steps = int(cfg.train.num_epoch) * stride
    micro_steps = int(cfg.train.get("micro_iters_per_epoch", stride))
    accumulation = int(cfg.train.gradient_accumulation_steps)
    resumed_step = auto_resume(accelerator, str(checkpoint_dir), cfg.log.resume)
    first_epoch, offset = divmod(resumed_step, stride)
    accelerator.print(
        f"{micro_steps} micro-batches / epoch; {micro_steps // accumulation} updates / epoch; "
        f"legacy checkpoint/LR step stride {stride}."
    )

    for epoch in range(first_epoch, cfg.train.num_epoch):
        done = offset if epoch == first_epoch else 0
        remaining = max(0, micro_steps - done * accumulation)
        if remaining == 0:
            continue
        if cfg.data.random_resolution:
            pool = resolutions(epoch + cfg.train.base_seed)
            for dataset in collect_leaf_datasets(loader.dataset):
                dataset._set_resolutions(pool)
        init_loader_epoch(loader, epoch * 1_000_000 + done, cfg.train.base_seed)
        stats, step = train_one_epoch(
            epoch,
            epoch * stride + done,
            remaining,
            total_steps,
            model,
            loader,
            optimizer,
            base_lrs,
            losses,
            accelerator,
            cfg,
            str(checkpoint_dir),
        )
        save_checkpoint(accelerator, str(checkpoint_dir), f"checkpoint_{step}")
        if accelerator.is_main_process:
            prune_checkpoints(str(checkpoint_dir), cfg.log.max_checkpoints)
            with open(Path(cfg.output_dir) / "train.jsonl", "a") as stream:
                stream.write(json.dumps({"epoch": epoch, "step": step, **stats}) + "\n")
        accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
