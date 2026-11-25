import PIL.Image
from datasets.base.transforms import lanczos, bicubic
from datasets.base.base_dataset import BaseDataset
import numpy as np
import os.path as osp
import random
import glob
from PIL import Image
import json
from tqdm import tqdm
from uni3d.utils.cropping import ImageList


class RealEstate10KDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        split="test",
        verbose=False,
        strides=[8, 10, 12, 14, 16, 18, 20],
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert data_root is not None
        self.verbose = verbose
        self.dataset_label = "realestate10k"
        mode = self.mode
        self.data_root = data_root
        self.all_data = {}
        self.num_imgs = {}
        self.sequences = []
        self.strides = strides
        self.split = split
        sequences = []
        dataset_path = osp.join(data_root, split)
        full_list_path = osp.join(dataset_path, "full_list.txt")
        if osp.exists(full_list_path):
            with open(full_list_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line and "metadata/" in line:
                        seq_name = line.split("metadata/")[-1].split(".")[0]
                        sequences.append(seq_name)
        else:
            for seq in glob.glob(osp.join(dataset_path, "*/")):
                seq_name = seq.split("/")[-2]
                sequences.append(seq_name)
        for sequence_name in tqdm(sequences):
            metadata_path = osp.join(dataset_path, "metadata", sequence_name + ".json")
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            sequence_data = [
                {"image_path": frame["image_path"]} for frame in metadata["frames"]
            ]
            self.all_data[sequence_name] = sequence_data
            self.sequences.append(sequence_name)
            self.num_imgs[sequence_name] = len(sequence_data)
        if mode == "test":
            self.sequences = self.sequences[:100]
        print(
            f"[{self.dataset_label}] Found %d unique sequences in %s"
            % (len(self.sequences), dataset_path),
            flush=True,
        )

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]
        num_to_load = self.frame_num
        replace = num_imgs < num_to_load
        data = self.all_data[scene]
        idxs = [np.random.randint(0, num_imgs)]
        stride = random.choice(self.strides)
        forward_cnt = 0
        backward_cnt = 0
        for i in range(num_to_load - 1):
            if idxs[-1] + stride < num_imgs:
                idxs.append(idxs[-1] + stride)
                forward_cnt += 1
        for i in range(num_to_load - 1 - forward_cnt):
            if i == 0:
                if idxs[0] - stride >= 0:
                    idxs.append(idxs[0] - stride)
                    backward_cnt += 1
            elif idxs[-1] - stride >= 0:
                idxs.append(idxs[-1] - stride)
                backward_cnt += 1
        if len(idxs) == 1:
            idxs = np.random.choice(num_imgs, num_to_load, replace=replace)
        else:
            left = num_to_load - forward_cnt - backward_cnt - 1
            if left > 0:
                min_id = min(idxs)
                max_id = max(idxs)
                possible_ids = list(range(min_id, max_id + 1))
                available_ids = [id for id in possible_ids if id not in idxs]
                if len(available_ids) < left:
                    replace = True
                else:
                    replace = False
                if replace:
                    sampled_ids = random.choices(available_ids, k=left)
                else:
                    sampled_ids = random.sample(available_ids, left)
                idxs.extend(sampled_ids)
        assert len(idxs) == num_to_load, (
            f"Total sampled IDs ({len(idxs)}) should equal num_to_load ({num_to_load})"
        )
        self.this_views_info = dict(scene=scene, idxs=idxs)
        views = []
        for idx in idxs:
            impath = data[idx]["image_path"]
            image = Image.open(impath).convert("RGB")
            rgb_image = self._crop_resize_rgb_only(image, resolution)
            (W, H) = rgb_image.size
            depthmap = np.ones((H, W), dtype=np.float32)
            camera_pose_c2w = np.ones((4, 4), dtype=np.float32)
            intrinsic_ = np.ones((3, 3), dtype=np.float32)
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose_c2w,
                    camera_intrinsics=intrinsic_,
                    dataset=self.dataset_label,
                    label=scene,
                    instance=str(idx),
                )
            )
        return views

    def _crop_resize_rgb_only(self, image, resolution):
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)
        target_resolution = np.array(resolution)
        image = self.rescale_image(image, target_resolution)
        (W, H) = image.size
        (target_w, target_h) = resolution
        left = int((W - target_w) / 2)
        top = int((H - target_h) / 2)
        crop_bbox = (left, top, left + target_w, top + target_h)
        image = self.crop_image_rgb_only(image, crop_bbox)
        return image

    def rescale_image(self, image, output_resolution, force=True):
        image = ImageList(image)
        input_resolution = np.array(image.size)
        output_resolution = np.array(output_resolution)
        assert output_resolution.shape == (2,)
        scale_final = max(output_resolution / image.size) + 1e-08
        if scale_final >= 1 and (not force):
            return image.to_pil()
        output_resolution = np.floor(input_resolution * scale_final).astype(int)
        image = image.resize(
            tuple(output_resolution), resample=lanczos if scale_final < 1 else bicubic
        )
        return image.to_pil()

    def crop_image_rgb_only(self, image, crop_bbox):
        image = ImageList(image)
        (l, t, r, b) = crop_bbox
        image = image.crop((l, t, r, b))
        return image.to_pil()
