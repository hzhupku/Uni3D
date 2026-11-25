import PIL.Image
from datasets.base.transforms import lanczos, bicubic
from datasets.base.base_dataset import BaseDataset
import os
import struct
import numpy as np
import os.path as osp
import random
import glob
from PIL import Image
from tqdm import tqdm
from uni3d.utils.geometry import se3_inverse
from uni3d.utils.cropping import ImageList

_COLMAP_MODEL_PARAMS = {
    0: 3,
    1: 4,
    2: 4,
    3: 5,
    4: 8,
    5: 8,
    6: 12,
    7: 5,
    8: 4,
    9: 5,
    10: 12,
}


def _read_cameras_binary(path):
    """Return {camera_id: {'model_id', 'width', 'height', 'params'}}."""
    cameras = {}
    with open(path, "rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            cam_id = struct.unpack("<I", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            width = struct.unpack("<Q", f.read(8))[0]
            height = struct.unpack("<Q", f.read(8))[0]
            n_params = _COLMAP_MODEL_PARAMS.get(model_id, 4)
            params = struct.unpack(f"<{n_params}d", f.read(8 * n_params))
            cameras[cam_id] = dict(
                model_id=model_id, width=width, height=height, params=params
            )
    return cameras


def _read_images_binary(path):
    """Return {image_id: {'qvec', 'tvec', 'camera_id', 'name'}}."""
    images = {}
    with open(path, "rb") as f:
        num = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num):
            img_id = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<I", f.read(4))[0]
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            num_pts = struct.unpack("<Q", f.read(8))[0]
            f.read(num_pts * 24)
            images[img_id] = dict(
                qvec=qvec, tvec=tvec, camera_id=cam_id, name=name.decode("utf-8")
            )
    return images


def _colmap_K(camera):
    """Build 3×3 intrinsic matrix from a COLMAP camera dict."""
    model_id = camera["model_id"]
    p = camera["params"]
    K = np.eye(3, dtype=np.float64)
    if model_id in (0, 2, 8):
        K[0, 0] = K[1, 1] = p[0]
        K[0, 2] = p[1]
        K[1, 2] = p[2]
    elif model_id in (1, 3, 4, 5, 6, 7, 9, 10):
        K[0, 0] = p[0]
        K[1, 1] = p[1]
        K[0, 2] = p[2]
        K[1, 2] = p[3]
    return K


def _qvec_tvec_to_c2w(qvec, tvec):
    """Convert COLMAP w2c (qvec=(w,x,y,z), tvec) to c2w 4×4 matrix."""
    (w, x, y, z) = qvec
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    t = np.array(tvec, dtype=np.float64)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return se3_inverse(w2c).astype(np.float32)


class MVImgNetDataset(BaseDataset):
    def __init__(self, data_root=None, verbose=False, strides=[2, 3, 4], **kwargs):
        super().__init__(**kwargs)
        assert data_root is not None
        self.verbose = verbose
        self.dataset_label = "mvimgnet"
        mode = self.mode
        self.data_root = data_root
        self.all_data = {}
        self.num_imgs = {}
        self.sequences = []
        self.strides = strides
        for category in tqdm(sorted(os.listdir(data_root))):
            category_path = osp.join(data_root, category)
            if not osp.isdir(category_path):
                continue
            for seq_name in sorted(os.listdir(category_path)):
                seq_path = osp.join(category_path, seq_name)
                images_path = osp.join(seq_path, "images")
                if not osp.isdir(images_path):
                    continue
                image_files = sorted(glob.glob(osp.join(images_path, "*.jpg")))
                if len(image_files) < 24:
                    continue
                sequence_key = osp.join(category, seq_name)
                sequence_data = [{"image_path": f} for f in image_files]
                self.all_data[sequence_key] = sequence_data
                self.sequences.append(sequence_key)
                self.num_imgs[sequence_key] = len(sequence_data)
        if mode == "test":
            self.sequences = self.sequences[:100]
        print(
            f"[{self.dataset_label}] Found %d unique sequences in %s"
            % (len(self.sequences), data_root),
            flush=True,
        )
        self._colmap_cache = {}

    def __len__(self):
        return len(self.sequences)

    def _load_colmap(self, seq_key):
        """Load and cache COLMAP poses for a sequence. Returns {} on failure."""
        if seq_key in self._colmap_cache:
            return self._colmap_cache[seq_key]
        sparse_dir = osp.join(self.data_root, seq_key, "sparse", "0")
        result = {}
        try:
            cameras = _read_cameras_binary(osp.join(sparse_dir, "cameras.bin"))
            images = _read_images_binary(osp.join(sparse_dir, "images.bin"))
            for img_data in images.values():
                cam = cameras[img_data["camera_id"]]
                K = _colmap_K(cam).astype(np.float32)
                c2w = _qvec_tvec_to_c2w(img_data["qvec"], img_data["tvec"])
                name = osp.basename(img_data["name"])
                result[name] = (K, c2w)
        except Exception:
            pass
        self._colmap_cache[seq_key] = result
        return result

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
        colmap = self._load_colmap(scene)
        views = []
        for idx in idxs:
            impath = data[idx]["image_path"]
            img_name = osp.basename(impath)
            image = Image.open(impath).convert("RGB")
            if img_name in colmap:
                (K_orig, c2w) = colmap[img_name]
                (orig_w, orig_h) = image.size
                rgb_image = self._crop_resize_rgb_only(image, resolution)
                (new_w, new_h) = rgb_image.size
                scale = max(new_w / orig_w, new_h / orig_h)
                offset_x = (orig_w * scale - new_w) / 2.0
                offset_y = (orig_h * scale - new_h) / 2.0
                K = K_orig.copy()
                K[0, 0] *= scale
                K[1, 1] *= scale
                K[0, 2] = K_orig[0, 2] * scale - offset_x
                K[1, 2] = K_orig[1, 2] * scale - offset_y
                camera_pose_c2w = c2w
                intrinsic_ = K
            else:
                rgb_image = self._crop_resize_rgb_only(image, resolution)
                (W, H) = rgb_image.size
                camera_pose_c2w = np.ones((4, 4), dtype=np.float32)
                intrinsic_ = np.ones((3, 3), dtype=np.float32)
            (W, H) = rgb_image.size
            depthmap = np.ones((H, W), dtype=np.float32)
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
