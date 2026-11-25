"""Uni3D with per-view dynamic state and learned camera/focal conditioning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint

from ..utils.geometry import homogenize_points
from .base import Uni3DBase, DA3_EMBED_DIMS


def plucker_rays(c2w, focal, H, W):
    """[B, N, 4, 4] c2w + [B, N] focal -> [B, N, H, W, 6] Plücker rays (direction, moment)."""
    device_type = c2w.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        c2w, focal = c2w.float(), focal.float()
        ys = (torch.arange(H, device=c2w.device) + 0.5) / H * 2 - 1
        xs = ((torch.arange(W, device=c2w.device) + 0.5) / W * 2 - 1) * (W / H)
        y, x = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]
        f = focal[..., None, None]  # [B, N, 1, 1]
        d_cam = torch.stack(
            [x / f, y / f, torch.ones_like(x / f)], dim=-1
        )  # [B, N, H, W, 3]
        d = F.normalize(
            torch.einsum("bnij,bnhwj->bnhwi", c2w[..., :3, :3], d_cam), dim=-1
        )
        o = c2w[..., :3, 3][:, :, None, None].expand_as(d)
        return torch.cat([d, torch.linalg.cross(o, d, dim=-1)], dim=-1)


class Uni3DDyn(Uni3DBase):
    def __init__(
        self,
        dynamic_state_dim=256,
        state_dropout=0.5,
        predict_focal=True,
        ckpt=None,
        **kwargs,
    ):
        super().__init__(
            ckpt=None, **kwargs
        )  # checkpoint is loaded below, once the new modules exist
        assert self.generation_task, "Uni3DDyn needs generation_task=True"
        vit = self.encoder.pretrained
        assert vit.alt_start != -1, (
            "the state token is injected at the camera-token block (alt_start)"
        )

        feat_dim = DA3_EMBED_DIMS[kwargs.get("da3_size", "large")]
        lvsm_dim = self.lvsm_input_layernorm.normalized_shape[0]
        self.dynamic_state_dim = dynamic_state_dim
        self.state_dropout = state_dropout
        self.predict_focal = predict_focal

        # Same init as DA3's camera token.
        self.dyn_state_token = nn.Parameter(torch.randn(1, 1, vit.embed_dim))
        self.dyn_state_head = nn.Sequential(
            nn.LayerNorm(feat_dim), nn.Linear(feat_dim, dynamic_state_dim)
        )
        self.lvsm_state_proj = nn.Linear(dynamic_state_dim, lvsm_dim, bias=False)
        self.focal_head = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 1))
        # Zero-init: the state starts out as "dropped" and the focal as f = 1.
        for head in (self.dyn_state_head, self.focal_head):
            nn.init.zeros_(head[1].weight)
            nn.init.zeros_(head[1].bias)

        if ckpt is not None:
            sd = torch.load(ckpt, weights_only=False, map_location="cpu")
            res = self.load_state_dict(sd, strict=False)
            print(f"[Uni3DDyn] Loaded {ckpt}: {res}")
            del sd

    # ------------------------------------------------------------------
    # DA3 encoder with an extra per-view state token
    # ------------------------------------------------------------------
    def _rope_positions(self, B, S, H, W, n_special, device):
        vit = self.encoder.pretrained
        pos = vit.position_getter(
            B * S, H // vit.patch_size, W // vit.patch_size, device=device
        )
        pos = rearrange(pos, "(b s) n c -> b s n c", b=B)
        special = torch.zeros(B, S, n_special, 2, device=device, dtype=pos.dtype)
        # Mirrors DinoVisionTransformer._prepare_rope: special tokens at 0, patches shifted by 1.
        return torch.cat([special, pos + 1], dim=2), torch.cat(
            [special, torch.ones_like(pos)], dim=2
        )

    def _encode(self, imgs, attn_mask, with_state=True):
        """Returns patch features [B,S,hw,D], camera tokens [B,S,D] and state tokens [B,S,D].
        with_state=False reproduces the stock DA3 forward (used to test this re-implementation)."""
        vit = self.encoder.pretrained
        B, S, _, H, W = imgs.shape
        x = vit.prepare_tokens_with_masks(imgs)  # [B, S, 1 + R + hw, C]
        n_special = 1 + vit.num_register_tokens
        positions = {}
        local_x, outputs = x, []
        for i, blk in enumerate(vit.blocks):
            if i == vit.alt_start:
                # [cls, regs, patches] -> [camera, state, regs, patches]
                special = [vit.camera_token.expand(B, S, -1).to(x.dtype)[:, :, None]]
                if with_state:
                    special.append(
                        self.dyn_state_token.expand(B, S, -1).to(x.dtype)[:, :, None]
                    )
                    n_special += 1
                x = torch.cat(special + [x[:, :, 1:]], dim=2)
            if vit.rope is None or i < vit.rope_start:
                g_pos = l_pos = None
            else:
                if n_special not in positions:
                    positions[n_special] = self._rope_positions(
                        B, S, H, W, n_special, x.device
                    )
                l_pos, g_pos = positions[n_special]

            is_global = i >= vit.alt_start and i % 2 == 1
            args = (x, blk, "global" if is_global else "local")
            kw = dict(pos=g_pos, attn_mask=attn_mask) if is_global else dict(pos=l_pos)
            if vit.grad_checkpoint and self.training:
                x = checkpoint(vit.process_attention, *args, use_reentrant=False, **kw)
            else:
                x = vit.process_attention(*args, **kw)
            if not is_global:
                local_x = x
            if i in self.encoder.out_layers:
                outputs.append(
                    (torch.cat([local_x, x], dim=-1) if vit.cat_token else x, n_special)
                )

        out, n_sp = outputs[-1]
        assert n_sp == 1 + int(with_state) + vit.num_register_tokens, (
            "last output layer must come after alt_start"
        )
        cam_tokens = out[:, :, 0]
        state_tokens = out[:, :, 1] if with_state else None
        E = vit.embed_dim
        if out.shape[-1] == 2 * E:
            feats = torch.cat([out[..., :E], vit.norm(out[..., E:])], dim=-1)
        else:
            feats = vit.norm(out)
        return feats[:, :, n_sp:], cam_tokens, state_tokens

    def _focal(self, cam_tokens):
        if not self.predict_focal:
            return cam_tokens.new_ones(cam_tokens.shape[:2], dtype=torch.float32)
        theta = self.focal_head(cam_tokens).float().squeeze(-1)
        return (
            torch.exp(5.0 * torch.tanh(theta / 5.0)) + 1e-6
        )  # soft-clamped to f in [7e-3, 148]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        imgs,
        target_imgs=None,
        target_cameras=None,
        input_cameras=None,
        target_focals=None,
        use_target_state=None,
    ):
        """
        Same interface as Uni3D.forward, plus:
            target_focals:    [B, N_target] focal override for the target rays (normalised by height).
            use_target_state: None -> dropout while training, zeros at eval (default);
                              True -> always feed the predicted target state; False -> always zeros.
        """
        n_input = imgs.shape[1]
        n_target = target_imgs.shape[1] if target_imgs is not None else 0
        if target_imgs is not None:
            imgs = torch.cat([imgs, target_imgs], dim=1)

        imgs = (imgs - self.image_mean) / self.image_std
        B, N, _, H, W = imgs.shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        # ── 1. Encode: input views only see input views; target views see everything ──
        vit = self.encoder.pretrained
        tokens_per_view = (
            2 + vit.num_register_tokens + patch_h * patch_w
        )  # camera + state + regs + patches
        attn_mask = self._build_cross_view_attn_mask(
            n_input, N, tokens_per_view, imgs.device
        )
        if attn_mask is not None:
            attn_mask = attn_mask.squeeze(1)
        hidden, cam_tokens, state_tokens = self._encode(imgs, attn_mask)
        hw = hidden.shape[2]

        pos = self.position_getter(B * N, patch_h, patch_w, hidden.device)
        input_hidden = hidden[:, :n_input].reshape(B * n_input, hw, -1)
        input_pos = pos.reshape(B, N, hw, -1)[:, :n_input].reshape(B * n_input, hw, -1)

        # ── 2. Per-view camera, focal and dynamic state ──
        all_poses = self.camera_head(cam_tokens).float().reshape(B, N, 4, 4)
        focal = self._focal(cam_tokens)  # [B, N]
        state = self.dyn_state_head(state_tokens).float()  # [B, N, dynamic_state_dim]
        camera_poses = (
            input_cameras if input_cameras is not None else all_poses[:, :n_input]
        )

        # ── 3. Reconstruct (input views only) ──
        point_hidden = self.point_decoder(input_hidden, xpos=input_pos)
        if self.train_conf:
            conf_hidden = self.conf_decoder(input_hidden, xpos=input_pos)
        if self.use_global_points:
            ctx = (
                input_hidden.reshape(B, n_input, hw, -1)[:, 0:1]
                .repeat(1, n_input, 1, 1)
                .reshape(B * n_input, hw, -1)
            )
            global_point_hidden = self.global_points_decoder(
                input_hidden, ctx, xpos=input_pos, ypos=input_pos
            )

        with torch.autocast(device_type=imgs.device.type, enabled=False):
            ret = self.point_head(
                [point_hidden.float()[:, self.patch_start_idx :]], (H, W)
            ).reshape(B, n_input, H, W, -1)
            xy, z = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)
            conf = (
                self.conf_head(
                    [conf_hidden.float()[:, self.patch_start_idx :]], (H, W)
                ).reshape(B, n_input, H, W, -1)
                if self.train_conf
                else None
            )
            global_points = (
                self.global_point_head(
                    [global_point_hidden.float()[:, self.patch_start_idx :]], (H, W)
                ).reshape(B, n_input, H, W, -1)
                if self.use_global_points
                else None
            )
            points = torch.einsum(
                "bnij, bnhwj -> bnhwi", camera_poses, homogenize_points(local_points)
            )[..., :3]

        out = dict(
            points=points,
            local_points=local_points,
            conf=conf,
            camera_poses=camera_poses,
            global_points=global_points,
            n_input=n_input,
            focal=focal[:, :n_input],
            dynamic_state=state,
        )
        if n_target == 0:
            return out

        # ── 4. LVSM generation ──
        target_cams = (
            target_cameras if target_cameras is not None else all_poses[:, n_input:]
        )
        target_f = target_focals if target_focals is not None else focal[:, n_input:]
        if input_cameras is not None:
            inp_rays = plucker_rays(camera_poses, focal[:, :n_input], H, W).permute(
                0, 1, 4, 2, 3
            )
            inp_tokens = self.lvsm_input_proj_with_cam(
                torch.cat(
                    [
                        input_hidden,
                        self.lvsm_plucker_patchify(inp_rays).to(input_hidden.dtype),
                    ],
                    dim=-1,
                )
            )
        else:
            inp_tokens = self.lvsm_input_proj(input_hidden)  # [B*N_in, hw, d]
        tgt_rays = plucker_rays(target_cams, target_f, H, W).permute(
            0, 1, 4, 2, 3
        )  # [B, N_tgt, 6, H, W]
        tgt_tokens = self.lvsm_target_pose_tokenizer(tgt_rays)  # [B*N_tgt, hw, d]

        tgt_state = state[:, n_input:].reshape(B * n_target, -1)
        if use_target_state is None:
            if self.training:
                keep = (
                    torch.rand(B * n_target, 1, device=tgt_state.device)
                    >= self.state_dropout
                )
                tgt_state = tgt_state * keep.to(tgt_state.dtype)
            else:
                tgt_state = torch.zeros_like(tgt_state)
        elif not use_target_state:
            tgt_state = torch.zeros_like(tgt_state)
        state_token = self.lvsm_state_proj(tgt_state).unsqueeze(1)  # [B*N_tgt, 1, d]

        inp_tokens_rep = (
            inp_tokens.reshape(B, n_input * hw, -1)
            .unsqueeze(1)
            .expand(-1, n_target, -1, -1)
            .reshape(B * n_target, n_input * hw, -1)
        )
        lvsm_input = torch.cat(
            [
                inp_tokens_rep,
                tgt_tokens.to(inp_tokens_rep.dtype),
                state_token.to(inp_tokens_rep.dtype),
            ],
            dim=1,
        )

        with torch.amp.autocast(
            device_type=imgs.device.type, dtype=torch.bfloat16, enabled=imgs.is_cuda
        ):
            lvsm_tokens = self.lvsm_input_layernorm(lvsm_input)
            for blk in self.lvsm_transformer:
                if self.lvsm_grad_checkpoint and self.training:
                    lvsm_tokens = checkpoint(blk, lvsm_tokens, use_reentrant=False)
                else:
                    lvsm_tokens = blk(lvsm_tokens)

        target_tokens = lvsm_tokens[
            :, n_input * hw : n_input * hw + hw
        ].float()  # drop the state token
        rgb_patches = self.lvsm_rgb_decoder(target_tokens)
        p = self.lvsm_patch_size
        rendered = (
            rgb_patches.reshape(B * n_target, H // p, W // p, p, p, 3)
            .permute(0, 5, 1, 3, 2, 4)
            .reshape(B, n_target, 3, H, W)
        )

        out["rendered_target"] = rendered
        out["target_cam_latents"] = target_cams
        out["target_focal"] = target_f
        return out
