"""Shared architecture and pretrained initialization; module names match research checkpoints."""

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange
from .lvsm import (
    QK_Norm_TransformerBlock as LVSMBlock,
    init_weights as lvsm_init_weights,
)
from .layers.pos_embed import RoPE2D, PositionGetter
from .layers.transformer_head import TransformerDecoder, LinearPts3d
from .layers.camera_head import CameraHead2
from .backbones.da3.dinov2 import DinoV2

DA3_EMBED_DIMS = {"small": 768, "base": 1536, "large": 2048, "giant": 3072}


def build_backbone(size):
    specs = {
        "small": ("vits", [5, 7, 9, 11], 4),
        "base": ("vitb", [5, 7, 9, 11], 4),
        "large": ("vitl", [11, 15, 19, 23], 8),
        "giant": ("vitg", [19, 27, 33, 39], 13),
    }
    name, out_layers, start = specs[size]
    return DinoV2(
        name=name,
        out_layers=out_layers,
        alt_start=start,
        qknorm_start=start,
        rope_start=start,
        cat_token=True,
    )


def freeze_all_params(modules):
    for module in modules:
        try:
            for n, param in module.named_parameters():
                param.requires_grad = False
        except AttributeError:
            module.requires_grad = False


class Uni3DBase(nn.Module):
    def __init__(
        self,
        pos_type="rope100",
        lvsm_d_model=1024,
        da3_size="large",
        da3_ckpt=None,
        generation_task=False,
        freeze_encoder=False,
        use_global_points=False,
        train_conf=False,
        ckpt=None,
        lvsm_ckpt=None,
        freeze_lvsm=False,
        lvsm_grad_checkpoint=False,
        encoder_grad_checkpoint=False,
        *,
        lvsm_depth=None,
    ):
        super().__init__()
        if train_conf or use_global_points:
            raise ValueError(
                "This release supports train_conf=False and use_global_points=False."
            )
        self.generation_task = generation_task
        self.lvsm_grad_checkpoint = lvsm_grad_checkpoint
        assert da3_size in DA3_EMBED_DIMS, (
            f"da3_size must be one of {list(DA3_EMBED_DIMS)}, got {da3_size!r}"
        )
        self.encoder = build_backbone(da3_size)
        self.patch_size = 14
        if encoder_grad_checkpoint:
            self.encoder.set_grad_checkpoint(True)
        self.pos_type = pos_type if pos_type is not None else "none"
        self.rope = None
        if self.pos_type.startswith("rope"):
            if RoPE2D is None:
                raise ImportError(
                    "Cannot find cuRoPE2D, please install it following the README instructions"
                )
            freq = float(self.pos_type[len("rope") :])
            self.rope = RoPE2D(freq=freq)
            self.position_getter = PositionGetter()
        else:
            raise NotImplementedError
        da3_embed_dim = DA3_EMBED_DIMS[da3_size]
        self.patch_start_idx = 0
        self.point_decoder = TransformerDecoder(
            in_dim=da3_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
        )
        self.point_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=3)
        self.camera_head = CameraHead2(input_dim=da3_embed_dim)
        self.use_global_points = use_global_points
        image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("image_mean", image_mean)
        self.register_buffer("image_std", image_std)
        if da3_ckpt is not None:
            if da3_ckpt.endswith(".safetensors"):
                from safetensors.torch import load_file as sf_load

                sd = sf_load(da3_ckpt)
            else:
                sd = torch.load(da3_ckpt, map_location="cpu", weights_only=False)
            backbone_sd = None
            for prefix in ["model.backbone.", "backbone."]:
                filtered = {
                    k[len(prefix) :]: v for (k, v) in sd.items() if k.startswith(prefix)
                }
                if filtered:
                    backbone_sd = filtered
                    break
            src = backbone_sd if backbone_sd else sd
            model_sd = self.encoder.state_dict()
            src = {
                k: v
                for (k, v) in src.items()
                if k in model_sd and v.shape == model_sd[k].shape
            }
            res = self.encoder.load_state_dict(src, strict=False)
            print(f"[DA3 encoder] Loaded from {da3_ckpt}: {res}")
        self.train_conf = train_conf
        if freeze_encoder:
            print("Freezing the encoder.")
            freeze_all_params([self.encoder])
        if self.generation_task:
            lvsm_patch_size = self.patch_size
            if lvsm_ckpt is not None:
                lvsm_d_model = 768
                lvsm_depth = lvsm_depth or 24
            else:
                lvsm_depth = lvsm_depth or 12
            print("Building LVSM")
            lvsm_head_dim = 64
            self.lvsm_input_layernorm = nn.LayerNorm(lvsm_d_model, bias=False)
            self.lvsm_transformer = nn.ModuleList(
                [
                    LVSMBlock(
                        dim=lvsm_d_model,
                        head_dim=lvsm_head_dim,
                        mlp_ratio=4,
                        use_qk_norm=True,
                    )
                    for _ in range(lvsm_depth)
                ]
            )
            self.lvsm_transformer.apply(lvsm_init_weights)
            self.lvsm_rgb_decoder = nn.Sequential(
                nn.LayerNorm(lvsm_d_model, bias=False),
                nn.Linear(lvsm_d_model, 3 * lvsm_patch_size**2, bias=False),
                nn.Sigmoid(),
            )
            self.lvsm_patch_size = lvsm_patch_size
            plucker_patch_dim = 6 * self.patch_size**2
            self.lvsm_plucker_patchify = Rearrange(
                "b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)",
                ph=self.patch_size,
                pw=self.patch_size,
            )
            self.lvsm_input_proj = nn.Linear(da3_embed_dim, lvsm_d_model, bias=False)
            self.lvsm_input_proj_with_cam = nn.Linear(
                da3_embed_dim + plucker_patch_dim, lvsm_d_model, bias=False
            )
            self.lvsm_target_pose_tokenizer = nn.Sequential(
                Rearrange(
                    "b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)",
                    ph=self.patch_size,
                    pw=self.patch_size,
                ),
                nn.Linear(6 * self.patch_size**2, lvsm_d_model, bias=False),
            )
            if lvsm_ckpt is not None:
                sd = torch.load(lvsm_ckpt, map_location="cpu", weights_only=True)
                if "model" in sd:
                    sd = sd["model"]
                transformer_sd = {
                    k[len("transformer_blocks.") :]: v
                    for (k, v) in sd.items()
                    if k.startswith("transformer_blocks.")
                }
                layernorm_sd = {
                    k[len("transformer_input_layernorm.") :]: v
                    for (k, v) in sd.items()
                    if k.startswith("transformer_input_layernorm.")
                }
                self.lvsm_transformer.load_state_dict(transformer_sd, strict=True)
                self.lvsm_input_layernorm.load_state_dict(layernorm_sd, strict=True)
                print(
                    f"[LVSM] Loaded transformer ({len(transformer_sd)} tensors) and input layernorm ({len(layernorm_sd)} tensors) from {lvsm_ckpt}"
                )
            if freeze_lvsm:
                freeze_all_params([self.lvsm_transformer])
                print("[LVSM] Transformer frozen.")
        if ckpt is not None:
            ckpt_data = torch.load(ckpt, weights_only=False, map_location="cpu")
            res = self.load_state_dict(ckpt_data, strict=False)
            print(f"[Pi3] Load checkpoints from {ckpt}: {res}")
            del ckpt_data
            torch.cuda.empty_cache()

    def _build_cross_view_attn_mask(self, n_input, n_total, tokens_per_view, device):
        if n_input >= n_total:
            return None
        view_mask = torch.zeros(n_total, n_total, dtype=torch.bool, device=device)
        view_mask[:n_input, :n_input] = True
        view_mask[n_input:, :] = True
        token_mask = view_mask.repeat_interleave(
            tokens_per_view, dim=0
        ).repeat_interleave(tokens_per_view, dim=1)
        return token_mask.unsqueeze(0).unsqueeze(0)
