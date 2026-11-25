"""FSDP / DDP setup and atomic, full-state checkpoints compatible with the source run."""

import os
import random
import re
import shutil
import time
import numpy as np
import torch
from accelerate import (
    Accelerator,
    DistributedDataParallelKwargs,
    FullyShardedDataParallelPlugin,
)
from accelerate.utils import GradientAccumulationPlugin
from torch.distributed.fsdp import (
    BackwardPrefetch,
    CPUOffload,
    FullOptimStateDictConfig,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

_STATE = {"params": [], "wrap_cls": set(), "param_names": []}


def configure_model(model, cfg):
    decoders = {
        n: m
        for n, m in model.named_children()
        if n.endswith("_decoder")
        and isinstance(getattr(m, "blocks", None), torch.nn.ModuleList)
    }
    for m in decoders.values():
        if hasattr(m, "use_checkpoint"):
            m.use_checkpoint = cfg.model.get("head_grad_checkpoint", True)
    _STATE["params"] = [
        (n, p.ndim, p.requires_grad) for n, p in model.named_parameters()
    ]
    _STATE["wrap_cls"] = {
        type(model.encoder.pretrained.blocks[0]),
        type(model.lvsm_transformer[0]),
    } | {type(b) for m in decoders.values() for b in m.blocks}


def build_accelerator(cfg):
    if cfg.train.get("fsdp_cpu_offload", False):
        raise ValueError(
            "CPU offload is unsupported with this gradient-accumulation setup."
        )
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    use_fsdp = (
        distributed
        and torch.cuda.is_available()
        and cfg.train.get("distributed", "fsdp") == "fsdp"
    )
    plugin = None
    if use_fsdp:
        plugin = FullyShardedDataParallelPlugin(
            sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
            cpu_offload=CPUOffload(offload_params=False),
            auto_wrap_policy=_wrap_policy,
            mixed_precision_policy=MixedPrecision(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            ),
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            use_orig_params=True,
            sync_module_states=False,
            limit_all_gathers=True,
            state_dict_type=StateDictType.FULL_STATE_DICT,
        )
    return Accelerator(
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=cfg.train.gradient_accumulation_steps, sync_each_batch=True
        ),
        mixed_precision=cfg.train.model_dtype if torch.cuda.is_available() else "no",
        fsdp_plugin=plugin,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        step_scheduler_with_optimizer=False,
    )


def clip_grad_norm(accelerator, model, max_norm):
    if isinstance(model, FSDP):
        return model.clip_grad_norm_(max_norm)
    return accelerator.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], max_norm
    )


def _checkpoint_steps(ckpt_dir):
    if not os.path.isdir(ckpt_dir):
        return []
    return sorted(
        int(m.group(1))
        for d in os.listdir(ckpt_dir)
        if (m := re.fullmatch(r"checkpoint_(\d+)", d))
    )


def prune_checkpoints(ckpt_dir, keep):
    """Keep the newest `keep` checkpoints, including ones written before a restart."""
    for step in _checkpoint_steps(ckpt_dir)[:-keep]:
        shutil.rmtree(os.path.join(ckpt_dir, f"checkpoint_{step}"), ignore_errors=True)
        print(f"Removed old checkpoint: checkpoint_{step}", flush=True)


def _clean(name):
    return name.replace("_fsdp_wrapped_module.", "").replace(
        "_checkpoint_wrapped_module.", ""
    )


def _wrap_policy(module, recurse, nonwrapped_numel):
    return transformer_auto_wrap_policy(
        module, recurse, nonwrapped_numel, transformer_layer_cls=_STATE["wrap_cls"]
    )


def build_optimizer(model, cfg):
    """Source-compatible build_optimizer's groups (same order, lrs, weight decay), built from the parameter names / shapes
    recorded before wrapping: under FSDP use_orig_params the parameters are flat shards (their ndim is not the
    original one, which the decay split needs)."""
    ocfg = cfg.optimizer
    live = {_clean(n): p for n, p in model.named_parameters()}
    lrs = dict(
        encoder=ocfg.encoder_lr, lvsm=ocfg.get("lvsm_lr", ocfg.lr), other=ocfg.lr
    )

    def part(n):
        return (
            "encoder"
            if n.startswith("encoder.")
            else "lvsm"
            if n.startswith("lvsm_")
            else "other"
        )

    groups = []
    for name in ("encoder", "lvsm", "other"):
        no_decay, decay = [], []
        for n, ndim, trainable in _STATE["params"]:
            if part(n) == name and trainable:
                (no_decay if ndim <= 1 or n.endswith(".bias") else decay).append(n)
        n_el = sum(
            live[n].numel() for n in no_decay + decay
        )  # local shard sizes under FSDP
        print(
            f"Trainable {name:7s} params: {len(no_decay) + len(decay)} tensors  lr={lrs[name]:.1e}  "
            f"(this rank's shard: {n_el / 1e6:.1f}M)"
        )
        groups += [
            {
                "params": no_decay,
                "weight_decay": 0.0,
                "lr": lrs[name],
                "name": f"{name}_no_decay",
            },
            {
                "params": decay,
                "weight_decay": ocfg.weight_decay,
                "lr": lrs[name],
                "name": f"{name}_decay",
            },
        ]
    groups = [g for g in groups if g["params"]]
    missing = [n for g in groups for n in g["params"] if n not in live]
    if missing:
        raise RuntimeError(
            f"{len(missing)} parameters not found after FSDP wrapping, e.g. {missing[:4]}"
        )
    _STATE["param_names"] = [n for g in groups for n in g["params"]]
    for g in groups:
        g["params"] = [live[n] for n in g["params"]]
    base_lrs = [g["lr"] for g in groups]
    return torch.optim.AdamW(groups, betas=(0.9, 0.95)), base_lrs


def _fsdp_model(accelerator):
    return next((m for m in accelerator._models if isinstance(m, FSDP)), None)


def _optimizer(accelerator):
    opt = accelerator._optimizers[0]
    return getattr(opt, "optimizer", opt)


def _state_dict_type(model, rank0_only):
    return FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=rank0_only),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=rank0_only),
    )


def _optim_to_native(osd):
    """FSDP full optimizer state dict (parameter FQNs) -> torch.optim format (parameters numbered in group order)."""
    names = _STATE["param_names"]
    index = {n: i for i, n in enumerate(names)}
    groups, k = [], 0
    for g in osd["param_groups"]:
        ids = sorted(index[_clean(n)] for n in g["params"])
        if ids != list(range(k, k + len(ids))):
            raise RuntimeError(
                f"optimizer group {g.get('name')}: parameters do not match the expected order"
            )
        groups.append({**g, "params": ids})
        k += len(ids)
    if k != len(names):
        raise RuntimeError(f"optimizer state covers {k} of {len(names)} parameters")
    return {
        "state": {index[_clean(n)]: s for n, s in osd["state"].items()},
        "param_groups": groups,
    }


def _optim_from_native(native, optimizer):
    """torch.optim format -> FSDP full optimizer state dict (parameter FQNs)."""
    names = _STATE["param_names"]
    saved, current = native["param_groups"], optimizer.param_groups
    if [len(g["params"]) for g in saved] != [len(g["params"]) for g in current]:
        raise RuntimeError(
            f"optimizer.bin groups {[len(g['params']) for g in saved]} != this model's "
            f"{[len(g['params']) for g in current]}"
        )
    groups, k = [], 0
    for g in saved:
        if list(g["params"]) != list(range(k, k + len(g["params"]))):
            raise RuntimeError(
                "optimizer.bin parameters are not numbered in group order"
            )
        groups.append({**g, "params": names[k : k + len(g["params"])]})
        k += len(g["params"])
    return {
        "state": {names[i]: s for i, s in native["state"].items()},
        "param_groups": groups,
    }


def _save_rng(accelerator, out_dir):
    """random_states_<rank>.pkl as accelerate's save_state writes it."""
    states = {
        "step": accelerator.step,
        "random_state": random.getstate(),
        "numpy_random_seed": np.random.get_state(),
        "torch_manual_seed": torch.get_rng_state(),
        "torch_cuda_manual_seed": torch.cuda.get_rng_state_all(),
    }
    torch.save(
        states, os.path.join(out_dir, f"random_states_{accelerator.process_index}.pkl")
    )


def _load_rng(accelerator, in_dir):
    path = os.path.join(in_dir, f"random_states_{accelerator.process_index}.pkl")
    if not os.path.exists(path):
        print(f"[fsdp] no {os.path.basename(path)} -- RNG states not restored")
        return
    states = torch.load(path, map_location="cpu", weights_only=False)
    accelerator.step = states.get("step", accelerator.step)
    random.setstate(states["random_state"])
    np.random.set_state(states["numpy_random_seed"])
    torch.set_rng_state(states["torch_manual_seed"])
    # One state per GPU visible to the saving process; a run with fewer GPUs per process restores the first ones
    # (accelerate's set_rng_state_all raises IndexError then, e.g. 4-GPU checkpoint -> 2-GPU run).
    cuda_states = states.get("torch_cuda_manual_seed") or []
    for i, s in enumerate(cuda_states[: torch.cuda.device_count()]):
        torch.cuda.set_rng_state(s, i)
    if len(cuda_states) != torch.cuda.device_count():
        print(
            f"[fsdp] {os.path.basename(path)} has CUDA RNG states for {len(cuda_states)} GPUs, this process sees "
            f"{torch.cuda.device_count()} -- restored the first {min(len(cuda_states), torch.cuda.device_count())}"
        )


def save_checkpoint(accelerator, ckpt_dir, name):
    """Source-compatible save_checkpoint (write <name>.tmp, rename when every rank is done) in the regular format."""
    t0 = time.time()
    final, tmp = os.path.join(ckpt_dir, name), os.path.join(ckpt_dir, f"{name}.tmp")
    model, opt = _fsdp_model(accelerator), _optimizer(accelerator)
    if model is None:
        if accelerator.is_main_process:
            shutil.rmtree(tmp, ignore_errors=True)
        accelerator.wait_for_everyone()
        accelerator.save_state(tmp, safe_serialization=False)
        _save_rng(accelerator, tmp)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            shutil.rmtree(final, ignore_errors=True)
            os.rename(tmp, final)
        accelerator.wait_for_everyone()
        return final
    with _state_dict_type(model, rank0_only=True):  # collectives: every rank
        msd = model.state_dict()
        osd = FSDP.optim_state_dict(model, opt)
    if accelerator.is_main_process:
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        torch.save(msd, os.path.join(tmp, "pytorch_model.bin"))
        torch.save(_optim_to_native(osd), os.path.join(tmp, "optimizer.bin"))
    del msd, osd
    _save_rng(accelerator, tmp)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        shutil.rmtree(final, ignore_errors=True)
        os.rename(tmp, final)
    accelerator.wait_for_everyone()
    print(f"[fsdp] saved {final} in {time.time() - t0:.0f}s")
    return final


def auto_resume(accelerator, ckpt_dir, resume_path=None):
    """Source-compatible auto_resume for FSDP: loads a regular checkpoint (from this script or the DDP / ZeRO ones)."""
    if resume_path:
        path = resume_path
    else:
        steps = _checkpoint_steps(ckpt_dir)
        path = os.path.join(ckpt_dir, f"checkpoint_{steps[-1]}") if steps else None
    if path is None:
        print("No checkpoint found -- starting fresh.")
        return 0
    print(f"Resuming from {path}")
    t0 = time.time()
    model, opt = _fsdp_model(accelerator), _optimizer(accelerator)
    if model is None:
        accelerator.load_state(path)
        _load_rng(accelerator, path)
        m = re.search(r"checkpoint_(\d+)", path.rstrip("/"))
        return int(m.group(1)) if m else 0
    with _state_dict_type(model, rank0_only=False):
        sd = torch.load(
            os.path.join(path, "pytorch_model.bin"),
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(sd)  # strict
        del sd
        native = torch.load(
            os.path.join(path, "optimizer.bin"), map_location="cpu", weights_only=False
        )
        osd = FSDP.optim_state_dict_to_load(model, opt, _optim_from_native(native, opt))
        del native
    opt.load_state_dict(osd)
    del osd
    _load_rng(accelerator, path)
    accelerator.wait_for_everyone()
    print(f"[fsdp] loaded model + optimizer from {path} in {time.time() - t0:.0f}s")
    m = re.search(r"checkpoint_(\d+)", path.rstrip("/"))
    return int(m.group(1)) if m else 0
