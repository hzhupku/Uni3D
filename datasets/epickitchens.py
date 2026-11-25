"""EPIC-KITCHENS RGB frames: <root>/<participant>/<sequence>/frame_*.jpg."""

from .base.rgb_video_dataset import RGBVideoDataset


class EpicKitchensDataset(RGBVideoDataset):
    def __init__(self, data_root=None, strides=(15, 16, 17, 18, 19, 20), **kwargs):
        super().__init__(data_root=data_root, strides=strides, **kwargs)
        self.dataset_label = "epickitchens"
        self.frames = {}
        for directory in sorted(self.data_root.glob("*/*")):
            if not directory.is_dir():
                continue
            frames = sorted(path.name for path in directory.glob("frame_*.jpg"))
            if len(frames) < self.min_frames:
                continue
            scene = directory.relative_to(self.data_root).as_posix()
            self.frames[scene] = frames
            self.sequences.append(scene)
            self.num_imgs[scene] = len(frames)
        self._finish_scan()

    def _frame_path(self, scene, index):
        return self.data_root / scene / self.frames[scene][index]
