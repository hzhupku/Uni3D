"""Shared sampling and image preparation for RGB-only frame sequences."""

from pathlib import Path

import numpy as np
from PIL import Image

from .base_dataset import BaseDataset


class RGBVideoDataset(BaseDataset):
    def __init__(self, data_root=None, strides=(2, 3, 4), min_frames=24, **kwargs):
        kwargs.setdefault("generation_only", True)
        if not kwargs["generation_only"]:
            raise ValueError("RGB-only video loaders require generation_only=True.")
        super().__init__(**kwargs)
        if data_root is None:
            raise ValueError("Set data_root to the extracted RGB frames.")
        self.data_root = Path(data_root).expanduser()
        if not self.data_root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.data_root}")
        self.strides = tuple(int(stride) for stride in strides)
        if not self.strides or min(self.strides) < 1:
            raise ValueError("strides must contain positive integers.")
        self.min_frames = int(min_frames)
        if self.min_frames < 1:
            raise ValueError("min_frames must be positive.")
        self.sequences = []
        self.num_imgs = {}

    def _finish_scan(self):
        if not self.sequences:
            raise ValueError(
                f"No usable {self.dataset_label} sequences with at least "
                f"{self.min_frames} frames in {self.data_root}."
            )
        print(
            f"[{self.dataset_label}] Found {len(self.sequences)} RGB sequences "
            f"in {self.data_root}",
            flush=True,
        )

    def __len__(self):
        return len(self.sequences)

    def _sample_indices(self, num_imgs, rng):
        start = int(rng.integers(num_imgs))
        stride = int(rng.choice(self.strides))
        indices = list(range(start, num_imgs, stride)[: self.frame_num])
        if len(indices) < self.frame_num:
            indices.extend(
                list(range(start - stride, -1, -stride)[: self.frame_num - len(indices)])
            )
        if len(indices) == 1:
            return rng.choice(
                num_imgs, self.frame_num, replace=num_imgs < self.frame_num
            )
        remaining = self.frame_num - len(indices)
        if remaining:
            candidates = np.setdiff1d(
                np.arange(min(indices), max(indices) + 1), indices
            )
            if not len(candidates):
                candidates = np.setdiff1d(np.arange(num_imgs), indices)
            if not len(candidates):
                candidates = np.arange(num_imgs)
            indices.extend(
                rng.choice(candidates, remaining, replace=len(candidates) < remaining)
            )
        return np.asarray(indices, dtype=np.int64)

    @staticmethod
    def _crop_resize_rgb_only(image, resolution):
        target_w, target_h = resolution
        scale = max(target_w / image.width, target_h / image.height) + 1e-8
        size = tuple(np.floor(np.array(image.size) * scale).astype(int))
        resample = (
            Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
        )
        image = image.resize(size, resample=resample)
        left, top = (image.width - target_w) // 2, (image.height - target_h) // 2
        return image.crop((left, top, left + target_w, top + target_h))

    def _frame_path(self, scene, index):
        raise NotImplementedError

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        indices = self._sample_indices(self.num_imgs[scene], rng)
        self.this_views_info = dict(scene=scene, idxs=indices)
        views = []
        for frame_index in indices:
            with Image.open(self._frame_path(scene, int(frame_index))) as image:
                image = self._crop_resize_rgb_only(image.convert("RGB"), resolution)
            width, height = image.size
            views.append(
                dict(
                    img=image,
                    # Placeholders for collation; generation_only disables geometry loss.
                    depthmap=np.zeros((height, width), dtype=np.float32),
                    camera_pose=np.eye(4, dtype=np.float32),
                    camera_intrinsics=np.eye(3, dtype=np.float32),
                    dataset=self.dataset_label,
                    label=scene,
                    instance=str(frame_index),
                )
            )
        return views
