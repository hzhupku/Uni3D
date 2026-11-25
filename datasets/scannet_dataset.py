from datasets.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
from PIL import Image
import json
from tqdm import tqdm
from uni3d.utils.geometry import se3_inverse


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


class ScannetDataset(BaseDataset):
    def __init__(self, data_root=None, verbose=False, max_distance=240, **kwargs):
        super().__init__(**kwargs)
        assert data_root is not None
        self.verbose = verbose
        self.dataset_label = "ScanNet"
        mode = self.mode
        self.data_root = data_root
        self.max_distance = max_distance
        self.all_data = {}
        self.num_imgs = {}
        if mode == "train":
            self.sequences = sorted(os.listdir(os.path.join(data_root, "train")))
            data_dir = os.path.join(data_root, "train")
        else:
            self.sequences = sorted(os.listdir(os.path.join(data_root, "test")))
            data_dir = os.path.join(data_root, "test")
        for sequence_name in tqdm(self.sequences):
            sequence_data = []
            sequence_dir = osp.join(data_dir, sequence_name)
            with open(osp.join(sequence_dir, "cameras.json")) as f:
                camera_data = json.load(f)
            for image_name in sorted(camera_data["extrinsics"].keys()):
                image_path = osp.join(sequence_dir, "images", image_name + ".jpg")
                depth_path = osp.join(sequence_dir, "depths", image_name + ".png")
                sequence_data.append(
                    {
                        "image_path": image_path,
                        "depth_path": depth_path,
                        "R": camera_data["extrinsics"][image_name]["R"],
                        "T": camera_data["extrinsics"][image_name]["T"],
                        "focal_length": camera_data["intrinsics"]["focal_length"],
                        "principal_point": camera_data["intrinsics"]["principal_point"],
                    }
                )
            self.all_data[sequence_name] = sequence_data
            self.num_imgs[sequence_name] = len(sequence_data)
        if self.verbose:
            print(
                f"[{self.dataset_label}] Sequences of {self.dataset_label} dataset:",
                self.sequences,
            )
        print(
            f"[{self.dataset_label}] Found %d unique videos in %s"
            % (len(self.all_data), data_root),
            flush=True,
        )

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]
        valid_idxs = [i for i in range(num_imgs)]
        data = self.all_data[scene]
        if self.frame_num > 16 and rng.random() < self.random_sample_thres:
            all_keys = valid_idxs
            should_replace = len(all_keys) < self.frame_num
            idxs = list(
                rng.choice(all_keys, size=self.frame_num, replace=should_replace)
            )
        else:
            idxs = [rng.integers(0, num_imgs)]
            max_distance = int(self.max_distance / 8 * self.frame_num)
            start_idx = max(0, idxs[-1] - max_distance)
            end_idx = min(num_imgs - 1, start_idx + 2 * max_distance)
            start_idx = max(0, end_idx - 2 * max_distance)
            valid_indices = np.arange(start_idx, end_idx + 1)
            if rng.random() < 0.5:
                should_replace = len(valid_indices) < self.frame_num - 1
                idxs.extend(
                    list(
                        rng.choice(
                            valid_indices, self.frame_num - 1, replace=should_replace
                        )
                    )
                )
                idxs = [valid_idxs[i] for i in idxs]
            else:
                ref_frame_val = idxs[0]
                num_additional_to_select = self.frame_num - 1
                additional_selected_values = []
                pool_for_others_values = [val for val in valid_indices]
                pool_for_others_values.sort()
                should_replace_for_others = (
                    len(pool_for_others_values) < num_additional_to_select
                )
                if not pool_for_others_values:
                    if should_replace_for_others:
                        additional_selected_values = [
                            ref_frame_val
                        ] * num_additional_to_select
                elif (
                    not should_replace_for_others
                    and len(pool_for_others_values) >= num_additional_to_select
                ):
                    strata = np.array_split(
                        pool_for_others_values, num_additional_to_select + 1
                    )
                    for stratum in strata:
                        if len(stratum) > 0 and ref_frame_val not in stratum:
                            additional_selected_values.append(rng.choice(stratum))
                    if len(additional_selected_values) < num_additional_to_select:
                        additional_selected_values = list(
                            rng.choice(
                                pool_for_others_values,
                                num_additional_to_select,
                                replace=len(pool_for_others_values)
                                < num_additional_to_select,
                            )
                        )
                else:
                    additional_selected_values = list(
                        rng.choice(
                            pool_for_others_values,
                            num_additional_to_select,
                            replace=should_replace_for_others
                            or len(pool_for_others_values) < num_additional_to_select,
                        )
                    )
                idxs = [ref_frame_val, *additional_selected_values]
                idxs = [valid_idxs[idx] for idx in idxs]
        self.this_views_info = dict(scene=scene, idxs=idxs)
        views = []
        for idx in idxs:
            impath = data[idx]["image_path"]
            disppath = data[idx]["depth_path"]
            R = np.array(data[idx]["R"])
            T = np.array(data[idx]["T"])
            focal_length = data[idx]["focal_length"]
            principal_point = data[idx]["principal_point"]
            image = Image.open(impath).convert("RGB")
            rgb_image = np.array(image)
            depthmap = np.array(Image.open(disppath)).astype(np.float32) / 1000.0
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
                    depthmap=depthmap,
                    camera_pose=camera_pose_c2w.astype(np.float32),
                    camera_intrinsics=intrinsic_.astype(np.float32),
                    dataset=self.dataset_label,
                    label=scene,
                    instance=str(idx),
                )
            )
        return views
