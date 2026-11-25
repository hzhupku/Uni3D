"""
SpatialVID-HQ loader that decodes frames straight from the mp4 clips (no frame extraction).

Layout (see <root>/README.md):
  data/train/SpatialVID_HQ_metadata.csv   one row per clip
  videos/group_XXXX/<id>.mp4              1280x720, 25-60 fps, 2-15 s
  annotations/group_XXXX/<id>/            MegaSaM labels on ~5 Hz "annotated" frames
      indexes.txt     "<k> <frame_idx>" per annotated frame
      poses.npy       (n, 7) [tx, ty, tz, qx, qy, qz, qw], world-to-camera, OpenCV, metres
      intrinsics.npy  (n, 4) [fx, fy, cx, cy], normalised by width / height

Only annotated frames are sampled, so every view carries a pseudo-GT pose and intrinsics.
There is no depth locally, hence generation_only=True by default (NVS loss only).

Views are a temporally ordered window of annotated frames with stride s (s=1 ~ 0.2 s),
jittered like RayDer (arXiv 2605.31535, Sec. B.2.2); BaseDataset then shuffles them and
splits inputs / targets.
"""

import os
import os.path as osp
import cv2
import numpy as np
import pandas as pd
import PIL.Image
from datasets.base.base_dataset import BaseDataset


def quat_xyzw_to_rotmat(q):
    (x, y, z, w) = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


class SpatialVIDVideoDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        strides=(1, 2, 3),
        min_duration=0.0,
        exclude_static_camera=False,
        num_test_clips=200,
        crop_bottom=8,
        decode_threads=1,
        **kwargs,
    ):
        kwargs.setdefault("generation_only", True)
        super().__init__(**kwargs)
        assert data_root is not None, "Set data_root for SpatialVIDVideoDataset"
        self.dataset_label = "SpatialVID"
        self.data_root = data_root
        self.strides = tuple((int(s) for s in strides))
        self.crop_bottom = int(crop_bottom)
        self.decode_threads = int(decode_threads)
        meta = pd.read_csv(
            osp.join(data_root, "data", "train", "SpatialVID_HQ_metadata.csv"),
            usecols=[
                "id",
                "video path",
                "annotation path",
                "num frames",
                "fps",
                "distLevel",
            ],
        )
        video_root = osp.join(data_root, "videos")
        local_groups = {
            g
            for g in os.listdir(video_root)
            if g.startswith("group_") and osp.isdir(osp.join(video_root, g))
        }
        keep = meta["video path"].str.split("/").str[1].isin(local_groups)
        keep &= meta["num frames"] / meta["fps"] >= min_duration
        if exclude_static_camera:
            keep &= meta["distLevel"] > 0
        meta = meta[keep].sort_values("id").reset_index(drop=True)
        meta = (
            meta.iloc[-num_test_clips:]
            if self.mode == "test"
            else meta.iloc[: len(meta) - num_test_clips]
        )
        self.videos = np.array(meta["video path"].tolist(), dtype="S")
        self.annotations = np.array(meta["annotation path"].tolist(), dtype="S")
        self.ids = np.array(meta["id"].tolist(), dtype="S")
        print(
            f"[{self.dataset_label}] {len(self.videos)} clips ({self.mode}) from {len(local_groups)} local video groups in {data_root}",
            flush=True,
        )
        self._cv2_threads_set = False

    def __len__(self):
        return len(self.videos)

    def _load_annotations(self, ann_dir):
        with open(osp.join(ann_dir, "indexes.txt")) as f:
            frame_idx = np.array(
                [
                    int(line.split()[1])
                    for line in f
                    if line.strip() and (not line.startswith("#"))
                ]
            )
        poses = np.load(osp.join(ann_dir, "poses.npy"))
        intrinsics = np.load(osp.join(ann_dir, "intrinsics.npy"))
        assert len(frame_idx) == len(poses) == len(intrinsics), (
            f"annotation length mismatch in {ann_dir}"
        )
        return (frame_idx, poses, intrinsics)

    def _decode(self, path, frame_ids):
        """Sequentially decode a clip and keep only `frame_ids` (seeking is slower and inexact).

        FFmpeg threads default to 1 per clip: with many dataloader workers, FFmpeg's own
        default (one thread per core in every worker) oversubscribes the CPUs.
        """
        wanted = set((int(f) for f in frame_ids))
        last = max(wanted)
        cap = cv2.VideoCapture(
            path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, self.decode_threads]
        )
        if not cap.isOpened():
            raise IOError(f"cannot open {path}")
        (frames, f) = ({}, 0)
        while f <= last and cap.grab():
            if f in wanted:
                (ok, img) = cap.retrieve()
                if not ok:
                    break
                frames[f] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            f += 1
        cap.release()
        if len(frames) != len(wanted):
            raise IOError(f"decoded {len(frames)}/{len(wanted)} frames from {path}")
        return frames

    def _sample_window(self, n_annot, n_views, rng):
        strides = [s for s in self.strides if (n_views - 1) * s + 1 <= n_annot]
        if not strides:
            return None
        s = int(rng.choice(strides))
        k0 = int(rng.integers(0, n_annot - ((n_views - 1) * s + 1) + 1))
        ks = (
            k0
            + s * np.arange(n_views)
            + rng.integers(-((s - 1) // 2), s // 2 + 1, size=n_views)
        )
        return np.clip(ks, 0, n_annot - 1)

    def _get_views(self, index, resolution, rng):
        if not self._cv2_threads_set:
            cv2.setNumThreads(1)
            self._cv2_threads_set = True
        n_views = self.frame_num
        for _ in range(20):
            ann_dir = osp.join(self.data_root, self.annotations[index].decode())
            (frame_idx, poses, intrinsics) = self._load_annotations(ann_dir)
            ks = self._sample_window(len(frame_idx), n_views, rng)
            if ks is not None:
                break
            index = int(rng.integers(len(self)))
        else:
            raise ValueError(f"no clip with >= {n_views} annotated frames found")
        video_path = osp.join(self.data_root, self.videos[index].decode())
        self.this_views_info = dict(
            scene=self.ids[index].decode(), idxs=frame_idx[ks].tolist()
        )
        frames = self._decode(video_path, frame_idx[ks])
        (W_t, H_t) = resolution
        views = []
        for k in ks:
            img = frames[int(frame_idx[k])]
            (H0, W0) = img.shape[:2]
            (fx, fy, cx, cy) = intrinsics[k] * np.array([W0, H0, W0, H0])
            img = img[: H0 - self.crop_bottom]
            Hc = img.shape[0]
            scale = max(W_t / W0, H_t / Hc)
            (W1, H1) = (max(W_t, round(W0 * scale)), max(H_t, round(Hc * scale)))
            img = cv2.resize(
                img,
                (W1, H1),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
            (left, top) = ((W1 - W_t) // 2, (H1 - H_t) // 2)
            img = img[top : top + H_t, left : left + W_t]
            (sx, sy) = (W1 / W0, H1 / Hc)
            K = np.array(
                [[fx * sx, 0, cx * sx - left], [0, fy * sy, cy * sy - top], [0, 0, 1]],
                dtype=np.float32,
            )
            w2c = np.eye(4)
            w2c[:3, :3] = quat_xyzw_to_rotmat(poses[k, 3:7])
            w2c[:3, 3] = poses[k, :3]
            c2w = np.linalg.inv(w2c).astype(np.float32)
            views.append(
                dict(
                    img=PIL.Image.fromarray(np.ascontiguousarray(img)),
                    depthmap=np.ones((H_t, W_t), dtype=np.float32),
                    camera_pose=c2w,
                    camera_intrinsics=K,
                    dataset=self.dataset_label,
                    label=self.ids[index].decode(),
                    instance=str(int(frame_idx[k])),
                )
            )
        return views
