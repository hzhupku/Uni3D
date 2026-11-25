"""Checkpoint loading and image preparation, independent of training datasets and losses."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .models.base import DA3_EMBED_DIMS
from .models.uni3d import Uni3DDyn


def load_model(checkpoint, device="cpu", predict_focal=True):
    path = Path(checkpoint)
    if path.is_dir():
        path = path / "pytorch_model.bin"
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = state.get("model", state.get("state_dict", state))
    state = {key.removeprefix("module."): value for key, value in state.items()}
    width, encoder_dim = state["lvsm_input_proj.weight"].shape
    size = {value: name for name, value in DA3_EMBED_DIMS.items()}[encoder_dim]
    depth = 1 + max(
        int(key.split(".")[1]) for key in state if key.startswith("lvsm_transformer.")
    )
    # Materialize only checkpoint tensors; do not allocate or load separate pretrained networks.
    with torch.device("meta"):
        model = Uni3DDyn(
            generation_task=True,
            da3_size=size,
            lvsm_d_model=width,
            lvsm_depth=depth,
            dynamic_state_dim=state["dyn_state_head.1.weight"].shape[0],
            predict_focal=predict_focal,
        )
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()


def load_images(path, height=504, width=504):
    if height <= 0 or width <= 0 or height % 14 or width % 14:
        raise ValueError("Image height and width must be positive multiples of 14.")
    path = Path(path)
    paths = (
        sorted(
            p
            for p in path.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if path.is_dir()
        else [path]
    )
    if not paths:
        raise ValueError(f"No images found in {path}")
    images = []
    for item in paths:
        with Image.open(item) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.fit(
                image, (width, height), method=Image.Resampling.LANCZOS
            )
            images.append(
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()
                / 255
            )
    return torch.stack(images).unsqueeze(0), paths
