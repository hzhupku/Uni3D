"""Training only: reconstruction + held-out-image synthesis, without evaluation."""

import math
import torch
from .common import MetricLogger, SmoothedValue, get_rank, move_to_device
from .runtime import clip_grad_norm, save_checkpoint, prune_checkpoints
from uni3d.models.uni3d import Uni3DDyn


class TrainingModel(Uni3DDyn):
    """Keep every FSDP geometry unit in the backward graph on video-only batches."""

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        if self.training and torch.is_tensor(out.get("rendered_target")):
            extra = [
                out[k]
                for k in ("local_points", "conf", "global_points")
                if torch.is_tensor(out.get(k))
            ]
            if extra:
                zero = (
                    sum(
                        torch.nan_to_num(
                            x.float().sum(), nan=0.0, posinf=0.0, neginf=0.0
                        )
                        for x in extra
                    )
                    * 0.0
                )
                out["rendered_target"] = out["rendered_target"] + zero
        return out


def lr_factor(step, total_steps, ocfg):
    warmup = int(ocfg.get("warmup_steps", 2000))
    if step < warmup:
        return (step + 1) / warmup
    if ocfg.get("schedule", "cosine") == "constant":
        return 1.0
    min_ratio = float(ocfg.get("min_lr_ratio", 1e-05))
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, base_lrs, factor):
    for g, base in zip(optimizer.param_groups, base_lrs):
        g["lr"] = base * factor


def _any_gen_only(views):
    for v in views:
        val = v.get("generation_only", False)
        if hasattr(val, "item"):
            val = bool(val.reshape(-1)[0].item())
        if val:
            return True
    return False


def train_one_epoch(
    epoch,
    start_step,
    n_iters,
    total_steps,
    model,
    loader,
    optimizer,
    base_lrs,
    losses,
    accelerator,
    cfg,
    ckpt_dir,
):
    (tcfg, lcfg) = (cfg.train, cfg.log)
    model.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", SmoothedValue(window_size=1, fmt="{value:.2e}"))
    group_names = [g["name"] for g in optimizer.param_groups]
    step = start_step
    (loss_acc, grad_norm, n_skipped) = ({}, float("nan"), 0)
    print(
        f"\n{'=' * 60}\n[Epoch {epoch}] steps {start_step} -> {start_step + n_iters}\n{'=' * 60}"
    )
    for it, batch in enumerate(
        metric_logger.log_every(loader, lcfg.print_freq, f"Epoch [{epoch}]")
    ):
        if it >= n_iters:
            break
        with accelerator.accumulate(model):
            batch = move_to_device(batch, accelerator.device)
            (input_views, target_views) = (batch["input_views"], batch["target_views"])
            input_imgs = torch.stack([v["img"] for v in input_views], dim=1)
            target_imgs = torch.stack([v["img"] for v in target_views], dim=1)
            gen_only = _any_gen_only(input_views)
            with accelerator.autocast():
                pred = model(
                    input_imgs,
                    target_imgs=target_imgs,
                    target_cameras=None,
                    input_cameras=None,
                )
            details = {}
            loss = torch.zeros((), device=accelerator.device)
            if not gen_only and torch.is_tensor(input_views[0].get("pts3d")):
                (loss, details) = losses.pi3(pred, input_views)
            (nvs_total, nvs_details) = losses.nvs(
                pred["rendered_target"].float(), target_imgs.float()
            )
            loss = loss + cfg.loss.get("nvs_weight", 1.0) * nvs_total
            details.update(nvs_details)
            loss_val = loss.item()
            if not math.isfinite(loss_val):
                print(
                    f"Rank {get_rank()}: non-finite loss at step {step}: "
                    + "  ".join(
                        (
                            f"{k}={(v.item() if torch.is_tensor(v) else v):.4f}"
                            for (k, v) in details.items()
                        )
                    ),
                    flush=True,
                )
            accelerator.backward(loss)
            for k, v in {"loss": loss, **details}.items():
                if "loss" in k or "psnr" in k:
                    v = v.detach().item() if torch.is_tensor(v) else float(v)
                    loss_acc[k] = (
                        loss_acc.get(k, 0.0) + v / tcfg.gradient_accumulation_steps
                    )
            if accelerator.sync_gradients:
                grad_norm = float(clip_grad_norm(accelerator, model, tcfg.clip_grad))
                if math.isfinite(grad_norm):
                    set_lr(
                        optimizer, base_lrs, lr_factor(step, total_steps, cfg.optimizer)
                    )
                    optimizer.step()
                else:
                    n_skipped += 1
                    print(
                        f"[step {step}] non-finite grad norm -- skipping the update",
                        flush=True,
                    )
                optimizer.zero_grad(set_to_none=True)
        if not accelerator.sync_gradients:
            continue
        step += 1
        (out, loss_acc) = (loss_acc, {})
        lrs = {
            f"lr/{n}": g["lr"]
            for (n, g) in zip(group_names, optimizer.param_groups)
            if n.endswith("_decay")
        }
        if step % lcfg.print_freq == 0 and accelerator.is_main_process:
            parts = "  ".join((f"{k}={v:.4f}" for (k, v) in out.items()))
            print(
                f"[E{epoch} step {step}]  {parts}  grad={grad_norm:.3f}  lr(enc/lvsm/other)={lrs.get('lr/encoder_decay', 0):.1e}/{lrs.get('lr/lvsm_decay', 0):.1e}/{lrs.get('lr/other_decay', 0):.1e}",
                flush=True,
            )
        metric_logger.update(
            **out,
            grad_norm=grad_norm,
            lr=max((g["lr"] for g in optimizer.param_groups)),
        )
        if lcfg.ckpt_interval > 0 and step % lcfg.ckpt_interval == 0:
            save_path = save_checkpoint(accelerator, ckpt_dir, f"checkpoint_{step}")
            print(f"[step {step}] Saved checkpoint: {save_path}", flush=True)
            if accelerator.is_main_process:
                prune_checkpoints(ckpt_dir, lcfg.max_checkpoints)
    stats = {k: m.global_avg for (k, m) in metric_logger.meters.items()}
    stats["skipped_steps"] = n_skipped
    return (stats, step)
