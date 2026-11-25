"""Data pipeline used by the high-resolution dynamic-video configuration."""

import importlib
from functools import partial
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from datasets.base.easy_dataset import CatDataset
from datasets.base.transforms import JitterJpegLossBlurring, ImgToTensor
from datasets.base.batched_sampler import DynamicBatchSampler, DynamicDistributedSampler
from datasets.base.utils import unified_collate_fn as _collate
from .common import get_rank

_DATASET_MODULES = {
    "CO3DV2Dataset": "datasets.co3dv2_dataset",
    "MVImgNetDataset": "datasets.mvimgnet_dataset",
    "DL3DVDataset": "datasets.dl3dv_dataset",
    "SpatialVIDVideoDataset": "datasets.spatialvid_video_dataset",
    "ScannetDataset": "datasets.scannet_dataset",
    "ScanNetPPDataset": "datasets.scannetpp_dataset",
    "BlendedMVSDataset": "datasets.blendedmvs_dataset",
    "MegaDepthDataset": "datasets.megadepth_dataset",
    "StaticThings3DDataset": "datasets.staticthings3d_dataset",
    "RealEstate10KDataset": "datasets.realestate10k_dataset",
    "HabitatDataset": "datasets.habitat_dataset",
    "EpicKitchensDataset": "datasets.epickitchens",
}
_INPUT_AUG_CLASSES = {}


def get_dataset_cls(name):
    return getattr(importlib.import_module(_DATASET_MODULES[name]), name)


def _keep_pil(img):
    return img


def input_only_aug(cls):
    """Subclass of `cls` whose transform is applied to input views only; targets get ToTensor.

    BaseDataset augments every view before splitting inputs / targets, which corrupts the
    NVS ground truth (independent colour jitter / blur per target view).
    """
    if cls not in _INPUT_AUG_CLASSES:

        class InputOnlyAug(cls):
            def __init__(self, *args, transform=ImgToTensor, **kwargs):
                super().__init__(*args, transform=_keep_pil, **kwargs)
                self.input_transform = transform

            def __getitem__(self, idx):
                out = super().__getitem__(idx)
                inputs, targets = (
                    (out["input_views"], out["target_views"])
                    if isinstance(out, dict)
                    else (out, [])
                )
                for v in inputs:
                    v["img"] = self.input_transform(v["img"])
                for v in targets:
                    v["img"] = ImgToTensor(v["img"])
                return out

        InputOnlyAug.__name__ = InputOnlyAug.__qualname__ = (
            f"{cls.__name__}InputOnlyAug"
        )
        _INPUT_AUG_CLASSES[cls] = InputOnlyAug
    return _INPUT_AUG_CLASSES[cls]


def build_dataset(mode, specs, resolution, dcfg):
    is_train = mode == "train"
    transform = JitterJpegLossBlurring if is_train else ImgToTensor
    total_length = int(dcfg.get("train_total_length", 10_000_000)) if is_train else None
    weight_sum = sum(s["weight"] for s in specs)

    parts = []
    for spec in specs:
        cls = get_dataset_cls(spec["cls"])
        if is_train and not dcfg.get("augment_targets", False):
            cls = input_only_aug(cls)
        kwargs = dict(spec.get("kwargs", {}))
        kwargs.pop("transform", None)  # train / test transforms are fixed above
        kwargs.update(mode=mode, transform=transform)
        ds = cls(resolution=resolution, **kwargs)
        ds.convert_attributes()
        if total_length is not None:
            ds = (
                max(int(spec["weight"] / weight_sum * total_length), 1) @ ds
            )  # ResizedDataset
        parts.append(ds)
    return parts[0] if len(parts) == 1 else CatDataset(parts)


def collect_leaf_datasets(dataset, out=None):
    if out is None:
        out = []
    if hasattr(dataset, "datasets"):  # CatDataset
        for ds in dataset.datasets:
            collect_leaf_datasets(ds, out)
    elif hasattr(dataset, "dataset"):  # ResizedDataset / MulDataset
        collect_leaf_datasets(dataset.dataset, out)
    else:
        out.append(dataset)
    return out


def _seed_worker(worker_id, fixed_seed=None):
    """Give each worker its own dataset / augmentation RNG streams.

    BaseDataset._rng and the augmentation RNGs are numpy Generators created before the
    workers fork, so without this every worker on every rank draws identical frame
    choices, input / target splits, crops and jitters. torch sets info.seed differently
    per worker, rank and epoch (training); `fixed_seed` makes validation draws repeatable.
    """
    info = torch.utils.data.get_worker_info()
    entropy = info.seed % 2**32 if fixed_seed is None else [*fixed_seed, worker_id]
    seq = np.random.SeedSequence(entropy)
    seen = set()
    for ds in collect_leaf_datasets(info.dataset):
        ds._rng = np.random.default_rng(seq.spawn(1)[0])
        for tf in (
            getattr(ds, "input_transform", None),
            getattr(ds, "transform", None),
        ):
            for t in getattr(tf, "transforms", ()):
                if hasattr(t, "rng") and id(t) not in seen:
                    seen.add(id(t))
                    t.rng = np.random.default_rng(seq.spawn(1)[0])


def build_dataloader(mode, cfg, specs, resolutions=None):
    world_size = (
        torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    )
    rank = get_rank()
    is_train = mode == "train"
    dcfg = cfg.data
    if is_train:
        assert all(s.get("kwargs", {}).get("generation_task", False) for s in specs), (
            "every train dataset needs kwargs.generation_task: true (input / target views)"
        )

    if is_train and dcfg.random_resolution:
        assert resolutions is not None, (
            "resolutions must be provided in random_resolution mode"
        )
        num_resolution, resolution = len(resolutions), resolutions
    else:
        num_resolution = 1
        resolution = OmegaConf.to_object(
            dcfg.resolution if is_train else dcfg.test_resolution
        )
    dataset = build_dataset(mode, OmegaConf.to_object(specs), resolution, dcfg)

    image_num_range = list(dcfg.image_num_range) if is_train else [8, 8]
    max_img_per_gpu = dcfg.max_img_per_gpu if is_train else 8
    if is_train:
        needed = (max_img_per_gpu // image_num_range[0]) * cfg.train.iters_per_epoch
        print(
            f"Needed samples per epoch (per rank, upper bound): {needed} | "
            f"dataset length per rank: {len(dataset) // world_size}"
        )
        assert needed < len(dataset) // world_size

    sampler = DynamicDistributedSampler(
        dataset,
        num_replicas=world_size,
        seed=cfg.train.base_seed,
        shuffle=is_train,
        rank=rank,
        drop_last=is_train,
    )
    batch_sampler = DynamicBatchSampler(
        sampler,
        num_resolution,
        image_num_range,
        seed=cfg.train.base_seed,
        max_img_per_gpu=max_img_per_gpu,
        rank=rank,
    )
    return DataLoader(
        dataset=dataset,
        batch_sampler=batch_sampler,
        num_workers=dcfg.num_workers,
        pin_memory=True,
        persistent_workers=False,  # re-fork each epoch so set_epoch() reaches the workers
        prefetch_factor=2 if dcfg.num_workers > 0 else None,
        collate_fn=unified_collate_fn,
        worker_init_fn=_seed_worker
        if is_train
        else partial(_seed_worker, fixed_seed=(cfg.train.base_seed, rank)),
    )


def init_loader_epoch(loader, epoch_seed, base_seed):
    """Reshuffle dataset mapping, batch composition and the distributed index order."""
    loader.dataset.set_epoch(epoch_seed, base_seed=base_seed)
    loader.batch_sampler.set_epoch(epoch_seed, base_seed=base_seed)
    loader.batch_sampler.sampler.set_epoch(epoch_seed)


def unified_collate_fn(batch):
    names = {sample["input_views"][0]["dataset"] for sample in batch}
    if len(names) != 1:
        raise ValueError(
            f"A training batch must contain one data source, got {sorted(names)}"
        )
    return _collate(batch)
