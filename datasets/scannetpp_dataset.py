import cv2
from datasets.base.base_dataset import BaseDataset
import warnings
import numpy as np
import os.path as osp
import random
from PIL import Image
import json
from tqdm import tqdm
from uni3d.utils.geometry import se3_inverse
from datasets.base.utils import convert_to_opencv_np
from scipy.sparse import coo_matrix
from datasets.scannetpp_splits import SCANNETPP_TRAIN_SEQUENCES, SCANNETPP_VAL_SEQUENCES


class ScanNetPPDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        dust3r_pairs=True,
        *,
        pairs_dir=None,
        **kwargs,
    ):
        if dust3r_pairs and pairs_dir is None:
            raise ValueError(
                "Set pairs_dir for ScanNetPPDataset, or disable dust3r_pairs explicitly."
            )
        if kwargs.get("mode") == "test":
            kwargs.setdefault("shuffle", False)
        super().__init__(**kwargs)
        assert data_root is not None
        self.verbose = verbose
        self.dataset_label = "ScanNetPP"
        mode = self.mode
        self.data_root = data_root
        self.all_data = {}
        self.num_imgs = {}
        self.sequences = []
        self.dust3r_pairs = dust3r_pairs
        self.all_pairs = {}
        self.all_adjacency_matrices = {}
        cnt_pairs = 0
        if mode == "train":
            sequences = SCANNETPP_TRAIN_SEQUENCES
        elif mode == "test":
            sequences = SCANNETPP_VAL_SEQUENCES
        for sequence_name in tqdm(sequences):
            sequence_data = []
            if self.dust3r_pairs:
                dust3r_indices_path = osp.join(
                    pairs_dir, sequence_name, "selected_pairs.npz"
                )
                if not osp.exists(dust3r_indices_path):
                    warnings.warn(f"Cannot find DUSt3R pairs for {sequence_name}")
                    continue
                else:
                    dust3r_indices = np.load(dust3r_indices_path)
                    (selection, pairs) = (
                        dust3r_indices["selection"],
                        dust3r_indices["pairs"][:, :2].astype(int),
                    )
                sequence_dir = osp.join(data_root, sequence_name, "dslr_undistort")
                if not osp.exists(sequence_dir):
                    warnings.warn(f"Cannot find {sequence_dir}")
                    continue
                with open(osp.join(sequence_dir, "cameras.json"), "r") as f:
                    camera_data_dslr = json.load(f)
                intrinsics_dslr = camera_data_dslr["intrinsics"]
                extrinsics_dslr = {}
                for image_data in camera_data_dslr["extrinsics"]:
                    extrinsics_dslr[image_data["image_name"]] = image_data
                sequence_dir = osp.join(data_root, sequence_name, "iphone")
                if not osp.exists(sequence_dir):
                    warnings.warn(f"Cannot find {sequence_dir}")
                    continue
                with open(osp.join(sequence_dir, "cameras.json"), "r") as f:
                    camera_data_iphone = json.load(f)
                intrinsics_iphone = camera_data_iphone["intrinsics"]
                extrinsics_iphone = {}
                for image_data in camera_data_iphone["extrinsics"]:
                    extrinsics_iphone[image_data["image_name"]] = image_data
                filtered_indices = []
                filtered_selection = []
                for i, image_name in enumerate(selection):
                    if "DSC" in image_name:
                        camera_type = "dslr_undistort"
                        intrinsics = intrinsics_dslr
                        extrinsics = extrinsics_dslr
                        image_name = image_name + ".JPG"
                    else:
                        camera_type = "iphone"
                        intrinsics = intrinsics_iphone
                        extrinsics = extrinsics_iphone
                        image_name = image_name + ".jpg"
                    sequence_dir = osp.join(data_root, sequence_name, camera_type)
                    assert osp.exists(sequence_dir)
                    try:
                        image_data = extrinsics[image_name]
                    except:
                        continue
                    filtered_indices.append(i)
                    filtered_selection.append(image_name)
                    camera_id = image_data["camera_id"]
                    image_path = osp.join(sequence_dir, "images", image_name)
                    depth_path = osp.join(
                        sequence_dir, "depths", image_name[:-4] + ".png"
                    )
                    R = np.array(image_data["R"], dtype=np.float32)
                    T = np.array(image_data["T"], dtype=np.float32)
                    sequence_data.append(
                        {
                            "R": R,
                            "T": T,
                            "focal_length": intrinsics[camera_id]["focal_length"],
                            "principal_point": intrinsics[camera_id]["principal_point"],
                            "image_path": image_path,
                            "depth_path": depth_path,
                        }
                    )
                index_mapping = {
                    old_index: new_index
                    for (new_index, old_index) in enumerate(filtered_indices)
                }
                updated_pairs = []
                for pair in pairs:
                    if pair[0] in index_mapping and pair[1] in index_mapping:
                        updated_pairs.append(
                            [index_mapping[pair[0]], index_mapping[pair[1]]]
                        )
                updated_pairs = np.array(updated_pairs)
                cnt_pairs += len(updated_pairs)
                self.all_pairs[sequence_name] = updated_pairs
                rows = updated_pairs[:, 0]
                cols = updated_pairs[:, 1]
                data = np.ones(len(updated_pairs), dtype=int)
                adjacency_sparse = coo_matrix(
                    (data, (rows, cols)), shape=(len(sequence_data), len(sequence_data))
                )
                adjacency_sparse = adjacency_sparse + adjacency_sparse.T
                adjacency_matrix = adjacency_sparse.toarray()
                self.all_adjacency_matrices[sequence_name] = adjacency_matrix
            else:
                camera_types = ["dslr_undistort"]
                for camera_type in camera_types:
                    sequence_dir = osp.join(data_root, sequence_name, camera_type)
                    if not osp.exists(sequence_dir):
                        warnings.warn(f"Cannot find {sequence_dir}")
                        continue
                    with open(osp.join(sequence_dir, "cameras.json"), "r") as f:
                        camera_data = json.load(f)
                    intrinsics = camera_data["intrinsics"]
                    for image_data in camera_data["extrinsics"]:
                        camera_id = image_data["camera_id"]
                        image_name = image_data["image_name"]
                        image_path = osp.join(sequence_dir, "images", image_name)
                        depth_path = osp.join(
                            sequence_dir, "depths", image_name[:-4] + ".png"
                        )
                        R = np.array(image_data["R"], dtype=np.float32)
                        T = np.array(image_data["T"], dtype=np.float32)
                        sequence_data.append(
                            {
                                "R": R,
                                "T": T,
                                "focal_length": intrinsics[camera_id]["focal_length"],
                                "principal_point": intrinsics[camera_id][
                                    "principal_point"
                                ],
                                "image_path": image_path,
                                "depth_path": depth_path,
                            }
                        )
            self.all_data[sequence_name] = sequence_data
            self.sequences.append(sequence_name)
            self.num_imgs[sequence_name] = len(sequence_data)
        if self.dust3r_pairs:
            print(
                f"[{self.dataset_label}] Found {cnt_pairs} dust3r pairs from {len(self.sequences)} sequences."
            )
        else:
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
        num_to_load = self.frame_num
        replace = num_imgs < num_to_load
        data = self.all_data[scene]
        if self.mode == "test":
            (views, idxs) = ([], [])
            for idx in np.random.default_rng([2024, index]).permutation(num_imgs):
                view = self._load_view(scene, data, idx, resolution, rng)
                if view["depthmap"].max() > 0:
                    views.append(view)
                    idxs.append(int(idx))
                if len(views) == num_to_load:
                    break
            self.this_views_info = dict(scene=scene, idxs=idxs)
            return views
        idxs = np.random.choice(num_imgs, num_to_load, replace=replace)
        if self.dust3r_pairs and num_to_load == 2:
            pairs = self.all_pairs[scene]
            selected_pair = pairs[np.random.randint(0, pairs.shape[0])][:2].astype(int)
            if random.random() < 0.5:
                selected_pair = selected_pair[::-1]
            idxs[:2] = selected_pair
        elif self.dust3r_pairs and num_to_load > 2:
            idxs = []
            adjacency_matrix = self.all_adjacency_matrices[scene]
            for i in range(num_to_load):
                if i == 0:
                    first_id = np.random.randint(0, len(adjacency_matrix))
                    idxs.append(first_id)
                else:
                    candidate_found = False
                    for _ in range(10):
                        source_id = random.choice(idxs)
                        candidates = np.where(adjacency_matrix[source_id] == 1)[0]
                        candidates = candidates[~np.isin(candidates, idxs)]
                        if len(candidates) > 0:
                            candidate_found = True
                            break
                    if not candidate_found:
                        candidates = np.arange(num_imgs)
                        candidates = candidates[~np.isin(candidates, idxs)]
                        if len(candidates) == 0:
                            candidates = np.arange(len(adjacency_matrix))
                    selected_id = np.random.choice(candidates)
                    idxs.append(selected_id)
        self.this_views_info = dict(scene=scene, idxs=idxs)
        return [self._load_view(scene, data, idx, resolution, rng) for idx in idxs]

    def _load_view(self, scene, data, idx, resolution, rng):
        impath = data[idx]["image_path"]
        disppath = data[idx]["depth_path"]
        R = np.array(data[idx]["R"])
        T = np.array(data[idx]["T"])
        focal_length = data[idx]["focal_length"]
        principal_point = data[idx]["principal_point"]
        image = Image.open(impath).convert("RGB")
        rgb_image = np.array(image)
        depthmap = cv2.imread(disppath, -1)
        depthmap = np.array(depthmap / 1000.0).astype(np.float32)
        depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
        (img_h, img_w) = rgb_image.shape[:2]
        (depth_h, depth_w) = depthmap.shape[:2]
        if (img_h, img_w) != (depth_h, depth_w):
            depthmap_pil = Image.fromarray(depthmap)
            depthmap_pil = depthmap_pil.resize((img_w, img_h), resample=Image.NEAREST)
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
        return dict(
            img=rgb_image,
            depthmap=depthmap,
            camera_pose=camera_pose_c2w.astype(np.float32),
            camera_intrinsics=intrinsic_.astype(np.float32),
            dataset=self.dataset_label,
            label=scene,
            instance=str(idx),
        )
