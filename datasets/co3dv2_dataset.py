from datasets.base.base_dataset import BaseDataset
import os
import gzip
import numpy as np
import os.path as osp
from PIL import Image, ImageFile
import json
from tqdm import tqdm
from uni3d.utils.geometry import se3_inverse

TRAINING_CATEGORIES = [
    "apple",
    "backpack",
    "banana",
    "baseballbat",
    "baseballglove",
    "bench",
    "bicycle",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "cup",
    "donut",
    "hairdryer",
    "handbag",
    "hydrant",
    "keyboard",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "parkingmeter",
    "pizza",
    "plant",
    "stopsign",
    "teddybear",
    "toaster",
    "toilet",
    "toybus",
    "toyplane",
    "toytrain",
    "toytruck",
    "tv",
    "umbrella",
    "vase",
    "wineglass",
]
TEST_CATEGORIES = [
    "ball",
    "book",
    "couch",
    "frisbee",
    "hotdog",
    "kite",
    "remote",
    "sandwich",
    "skateboard",
    "suitcase",
]
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np


def convert_to_opencv_np(R, T):
    """
    Convert rotation (R) and translation (T) from PyTorch3D convention
    to OpenCV convention using NumPy.

    Args:
        R: array of shape (3,3) or (B,S,3,3)
        T: array of shape (3,) or (B,S,3)

    Returns:
        R_cv, T_cv: arrays with same shape as input
    """
    R_cv = R.copy()
    T_cv = T.copy()
    if R_cv.ndim == 2:
        R_cv = R_cv.T
        R_cv[[0, 1], :] *= -1
        T_cv[[0, 1]] *= -1
        return (R_cv, T_cv)
    else:
        R_cv = np.transpose(R_cv, axes=(0, 1, 3, 2))
        R_cv[..., [0, 1], :] *= -1
        T_cv[..., [0, 1]] *= -1
        return (R_cv, T_cv)


class CO3DV2Dataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        split=None,
        *,
        annotation_root=None,
        depth_root=None,
        **kwargs,
    ):
        annotation_root = annotation_root or os.path.join(data_root, "annotations")
        depth_root = depth_root or data_root
        super().__init__(**kwargs)
        assert data_root is not None
        self.co3d_annotation_dir = annotation_root
        self.co3d_depth_dir = depth_root
        self.verbose = verbose
        self.dataset_label = "CO3Dv2"
        mode = self.mode
        self.data_root = data_root
        self.all_data = {}
        self.num_imgs = {}
        if mode == "train":
            self.category = TRAINING_CATEGORIES
            self.category = sorted(self.category)
        else:
            self.category = TEST_CATEGORIES + TRAINING_CATEGORIES
            self.category = sorted(self.category)
        self.low_quality_translations = [
            "411_55952_107659",
            "427_59915_115716",
            "435_61970_121848",
            "112_13265_22828",
            "110_13069_25642",
            "165_18080_34378",
            "368_39891_78502",
            "391_47029_93665",
            "20_695_1450",
            "135_15556_31096",
            "417_57572_110680",
        ]
        self.category_map = {}
        for c in tqdm(self.category):
            annotation_file = osp.join(self.co3d_annotation_dir, f"{c}_{mode}.jgz")
            with gzip.open(annotation_file, "r") as fin:
                annotation = json.loads(fin.read())
            for seq_name, seq_data in annotation.items():
                filtered_data = []
                self.category_map[seq_name] = c
                bad_seq = False
                for data in seq_data:
                    det = np.linalg.det(data["R"])
                    if (np.abs(data["T"]) > 100000.0).any() or det < 0.99 or det > 1.01:
                        bad_seq = True
                        self.low_quality_translations.append(seq_name)
                        break
                    filtered_data.append(
                        {
                            "filepath": data["filepath"],
                            "bbox": data["bbox"],
                            "R": data["R"],
                            "T": data["T"],
                            "focal_length": data["focal_length"],
                            "principal_point": data["principal_point"],
                        }
                    )
                if not bad_seq:
                    self.all_data[seq_name] = filtered_data
                    self.num_imgs[seq_name] = len(filtered_data)
        self.sequences = list(self.all_data.keys())
        if split is not None:
            mid = len(self.sequences) // 2
            quater = len(self.sequences) // 4
            eighth = len(self.sequences) // 8
            sixteenth = len(self.sequences) // 16
            if split == "first_half":
                self.sequences = self.sequences[:mid]
            elif split == "second_half":
                self.sequences = self.sequences[mid:]
            elif split == "first_quarter":
                self.sequences = self.sequences[:quater]
            elif split == "rest_quarter":
                self.sequences = self.sequences[quater:]
            elif split == "first_eighth":
                self.sequences = self.sequences[:eighth]
            elif split == "rest_eighth":
                self.sequences = self.sequences[eighth:]
            elif split == "first_sixteenth":
                self.sequences = self.sequences[:sixteenth]
            elif split == "rest_sixteenth":
                self.sequences = self.sequences[sixteenth:]
            else:
                raise ValueError(
                    f"split must be one of: None, 'first_half', 'second_half', 'first_quarter', 'rest_quarter', 'first_eighth', 'rest_eighth', 'first_sixteenth', 'rest_sixteenth'; got '{split}'"
                )
        print(
            f"[{self.dataset_label}] Found %d unique videos in %s (split={split})"
            % (len(self.sequences), data_root),
            flush=True,
        )

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]
        valid_idxs = [i for i in range(num_imgs)]
        data = self.all_data[scene]
        mask_bg = False
        should_replace = num_imgs < self.frame_num
        idxs = rng.choice(num_imgs, self.frame_num, replace=should_replace)
        self.this_views_info = dict(scene=(self.category_map[scene], scene), idxs=idxs)
        views = []
        for idx in idxs:
            filepath = data[idx]["filepath"]
            impath = os.path.join(self.data_root, filepath)
            depth_name = osp.basename(filepath.replace(".jpg", ".jpg.geometric.png"))
            disppath = osp.join(
                self.co3d_depth_dir,
                self.category_map[scene],
                scene,
                "depths",
                depth_name,
            )
            R = np.array(data[idx]["R"])
            T = np.array(data[idx]["T"])
            focal_length = data[idx]["focal_length"]
            principal_point = data[idx]["principal_point"]
            image = Image.open(impath).convert("RGB")
            rgb_image = np.array(image)
            depth_pil = Image.open(disppath)
            depthmap = (
                np.frombuffer(np.array(depth_pil, dtype=np.uint16), dtype=np.float16)
                .astype(np.float32)
                .reshape((depth_pil.size[1], depth_pil.size[0]))
            )
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
            (img_h, img_w) = rgb_image.shape[:2]
            (depth_h, depth_w) = depthmap.shape[:2]
            if (img_h, img_w) != (depth_h, depth_w):
                depthmap_pil = Image.fromarray(depthmap)
                depthmap_pil = depthmap_pil.resize(
                    (img_w, img_h), resample=Image.NEAREST
                )
                depthmap = np.array(depthmap_pil).astype(np.float32)
            l = min(image.width, image.height)
            pp_pixel = np.array(
                [
                    (image.width - l * principal_point[0]) / 2,
                    (image.height - l * principal_point[1]) / 2,
                ]
            )
            focal_length_pixel = [focal_length[0] * l / 2, focal_length[1] * l / 2]
            intrinsic = np.array(
                [
                    [focal_length_pixel[0], 0, pp_pixel[0]],
                    [0, focal_length_pixel[1], pp_pixel[1]],
                    [0, 0, 1],
                ]
            ).astype(np.float32)
            (R_opencv_w2c, T_opencv_w2c) = convert_to_opencv_np(R, T)
            camera_pose_w2c = np.concatenate(
                [R_opencv_w2c, T_opencv_w2c.reshape(3, 1)], axis=1
            )
            camera_pose_c2w = se3_inverse(camera_pose_w2c)
            (rgb_image, depthmap, intrinsic_) = self._crop_resize_if_necessary(
                rgb_image, depthmap, intrinsic.copy(), resolution, rng=rng, info=impath
            )
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=camera_pose_c2w.astype(np.float32),
                    camera_intrinsics=intrinsic_.astype(np.float32),
                    dataset=self.dataset_label,
                    label=self.category_map[scene] + "-" + scene,
                    instance=str(idx),
                )
            )
        return views
