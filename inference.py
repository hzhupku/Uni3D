#!/usr/bin/env python3
"""Reconstruct images and optionally synthesize target views. No ground truth or metrics required."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from uni3d.inference import load_images, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Uni3DDyn weight file or checkpoint directory",
    )
    parser.add_argument(
        "--images",
        required=True,
        help="Reference image or directory (sorted by filename)",
    )
    parser.add_argument(
        "--targets",
        help="Target images used to estimate target cameras and focal lengths",
    )
    parser.add_argument("--height", type=int, default=504)
    parser.add_argument("--width", type=int, default=504)
    parser.add_argument("--output", default="outputs/inference")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--with-target-state",
        action="store_true",
        help="Use predicted dynamic state; requires --targets",
    )
    args = parser.parse_args()
    if args.with_target_state and not args.targets:
        parser.error("--with-target-state requires --targets")
    device = torch.device(args.device)
    images, paths = load_images(args.images, args.height, args.width)
    kwargs = {"use_target_state": args.with_target_state}
    target_paths = []
    if args.targets:
        targets, target_paths = load_images(args.targets, args.height, args.width)
        kwargs["target_imgs"] = targets.to(device)
    model = load_model(args.checkpoint, device=device)
    with (
        torch.inference_mode(),
        torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ),
    ):
        prediction = model(images.to(device), **kwargs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    arrays = {
        key: prediction[key][0].float().cpu().numpy()
        for key in ("points", "local_points", "camera_poses", "focal")
    }
    np.savez_compressed(output / "predictions.npz", **arrays)
    rendered = prediction.get("rendered_target")
    if rendered is not None:
        for i, image in enumerate(rendered[0]):
            image = image.float().cpu().numpy().transpose(1, 2, 0)
            image = (image.clip(0, 1) * 255).round().astype(np.uint8)
            Image.fromarray(image).save(output / f"target_{i:03d}.png")
    (output / "inputs.json").write_text(
        json.dumps(
            {
                "reference_images": [str(p) for p in paths],
                "target_images": [str(p) for p in target_paths],
                "resolution": [args.width, args.height],
                "checkpoint": str(args.checkpoint),
            },
            indent=2,
        )
    )
    print(f"Saved predictions to {output}")


if __name__ == "__main__":
    main()
