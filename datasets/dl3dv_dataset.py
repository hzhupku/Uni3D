"""DL3DV RGB frames: <root>/<group>/<scene>/images_4/frame_*.{png,jpg}."""

from .base.rgb_video_dataset import RGBVideoDataset


class DL3DVDataset(RGBVideoDataset):
    def __init__(
        self, data_root=None, strides=(4, 5, 6, 7, 8, 9, 10), min_frames=8, **kwargs
    ):
        super().__init__(
            data_root=data_root, strides=strides, min_frames=min_frames, **kwargs
        )
        self.dataset_label = "dl3dv"
        self.frames = {}
        benchmark_file = self.data_root / "benchmark_scenes.txt"
        benchmark = (
            set(benchmark_file.read_text().split()) if benchmark_file.is_file() else set()
        )
        groups = [f"{index}K" for index in range(1, 12)] + ["8k"]
        for group in groups:
            for directory in sorted((self.data_root / group).glob("*/images_4")):
                if not directory.is_dir() or directory.parent.name in benchmark:
                    continue
                frames = sorted(
                    path.name
                    for pattern in ("frame_*.png", "frame_*.jpg")
                    for path in directory.glob(pattern)
                    if path.is_file()
                )
                if len(frames) < self.min_frames:
                    continue
                scene = directory.parent.relative_to(self.data_root).as_posix()
                self.frames[scene] = frames
                self.sequences.append(scene)
                self.num_imgs[scene] = len(frames)
        self._finish_scan()

    def _frame_path(self, scene, index):
        return self.data_root / scene / "images_4" / self.frames[scene][index]
