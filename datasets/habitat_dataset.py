"""Prepared Habitat RGB-D views with camera and depth supervision."""

import json
import os
from pathlib import Path

# Habitat depth maps use OpenEXR, including when this loader is used directly.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
from PIL import Image

from .base.base_dataset import BaseDataset
from .base.utils import convert_to_opencv_np
from uni3d.utils.geometry import se3_inverse


class HabitatDataset(BaseDataset):
    def __init__(self, data_root=None, split_file=None, **kwargs):
        super().__init__(**kwargs)
        if data_root is None:
            raise ValueError("Set data_root to the prepared Habitat dataset.")
        self.data_root = Path(data_root).expanduser()
        self.dataset_label = "Habitat"
        if self.mode not in {"train", "test", "val"}:
            raise ValueError(f"Unsupported Habitat split: {self.mode}")
        split = "train" if self.mode == "train" else "val"
        self.split_file = (
            Path(split_file).expanduser()
            if split_file is not None
            else self.data_root / f"Habitat_all_scenes_{split}.txt"
        )
        if not self.split_file.is_file():
            raise FileNotFoundError(f"Habitat split file not found: {self.split_file}")
        sequences = [
            line.strip()
            for line in self.split_file.read_text().splitlines()
            if line.strip()
        ]
        self.sequences = []
        self.all_data = {}
        self.num_imgs = {}
        self.frame_groups = {}
        for sequence_path in sequences:
            scene = sequence_path.replace("/", "_")
            annotation = self.data_root / "annotations" / f"{scene}.json"
            with annotation.open() as stream:
                data = json.load(stream)
            names = sorted(
                data["image_names"], key=lambda name: tuple(map(int, name.split("_")))
            )
            if not names:
                continue
            frames, groups = [], {}
            for index, name in enumerate(names):
                frame_id, _ = name.split("_")
                groups.setdefault(frame_id, []).append(index)
                frames.append(
                    dict(
                        image_path=str(
                            self.data_root / sequence_path / f"{name}.jpeg"
                        ),
                        depth_path=str(
                            self.data_root / sequence_path / f"{name}_depth.exr"
                        ),
                        R=np.asarray(data[name]["R"], dtype=np.float32),
                        T=np.asarray(data[name]["T"], dtype=np.float32),
                        focal_length=data[name]["focal_length"],
                        principal_point=data[name]["principal_point"],
                    )
                )
            self.sequences.append(scene)
            self.all_data[scene] = frames
            self.num_imgs[scene] = len(frames)
            self.frame_groups[scene] = list(groups.values())
        if not self.sequences:
            raise ValueError(f"No usable Habitat sequences in {self.split_file}.")
        print(
            f"[{self.dataset_label}] Found {len(self.sequences)} sequences in {self.data_root}",
            flush=True,
        )

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        groups = self.frame_groups[scene]
        # Sample camera views belonging to the same frame group.
        group = groups[int(rng.integers(len(groups)))]
        indices = rng.choice(
            group, self.frame_num, replace=len(group) < self.frame_num
        )
        self.this_views_info = dict(scene=scene, idxs=indices)
        views = []
        for frame_index in indices:
            frame = self.all_data[scene][frame_index]
            with Image.open(frame["image_path"]) as image:
                image = image.convert("RGB")
            depth = cv2.imread(frame["depth_path"], cv2.IMREAD_ANYDEPTH)
            if depth is None:
                raise FileNotFoundError(
                    f"Could not read Habitat depth: {frame['depth_path']}"
                )
            depth = np.nan_to_num(
                depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            if depth.shape != (image.height, image.width):
                depth = np.asarray(
                    Image.fromarray(depth).resize(image.size, Image.Resampling.NEAREST)
                ).copy()
            size = min(image.size)
            focal, principal = frame["focal_length"], frame["principal_point"]
            intrinsics = np.array(
                [
                    [focal[0] * size / 2, 0, (image.width - size * principal[0]) / 2],
                    [0, focal[1] * size / 2, (image.height - size * principal[1]) / 2],
                    [0, 0, 1],
                ],
                dtype=np.float32,
            )
            rotation, translation = convert_to_opencv_np(frame["R"], frame["T"])
            pose = se3_inverse(
                np.concatenate([rotation, translation.reshape(3, 1)], axis=1)
            )
            image, depth, intrinsics = self._crop_resize_if_necessary(
                image, depth, intrinsics, resolution, rng=rng, info=frame["image_path"]
            )
            views.append(
                dict(
                    img=image,
                    depthmap=depth,
                    camera_pose=pose.astype(np.float32),
                    camera_intrinsics=intrinsics.astype(np.float32),
                    dataset=self.dataset_label,
                    label=scene,
                    instance=str(frame_index),
                )
            )
        return views
