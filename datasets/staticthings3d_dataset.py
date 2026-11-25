import cv2
from datasets.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
import random
from PIL import Image
import json
from tqdm import tqdm
from uni3d.utils.geometry import se3_inverse
from datasets.co3dv2_dataset import convert_to_opencv_np
from scipy.sparse import coo_matrix


class StaticThings3DDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        dust3r_pairs=True,
        *,
        pairs_path=None,
        **kwargs,
    ):
        if dust3r_pairs and pairs_path is None:
            raise ValueError(
                "Set pairs_path for StaticThings3DDataset, or disable dust3r_pairs explicitly."
            )
        super().__init__(**kwargs)
        assert data_root is not None
        self.verbose = verbose
        self.dataset_label = "StaticThings3D"
        mode = self.mode
        self.data_root = data_root
        self.all_data = {}
        self.num_imgs = {}
        self.sequences = []
        self.dust3r_pairs = dust3r_pairs
        self.all_pairs = {}
        self.all_adjacency_matrices = {}
        cnt_pairs = 0
        self.sequences = [
            sequence_name[:-5]
            for sequence_name in os.listdir(osp.join(data_root, "annotations"))
        ]
        if self.dust3r_pairs:
            CAM = {b"l": "left", b"r": "right"}
            sequence_names_dust3r = []
            dust3r_indices = np.load(pairs_path)
            for scene, seq, cam1, im1, cam2, im2 in dust3r_indices:
                sequence_name = f"TRAIN_{scene.decode('ascii')}_{seq:04d}"
                img_name_1 = f"{im1:04d}_{CAM[cam1]}"
                img_name_2 = f"{im2:04d}_{CAM[cam2]}"
                if sequence_name not in sequence_names_dust3r:
                    sequence_names_dust3r.append(sequence_name)
                if sequence_name in self.all_pairs:
                    self.all_pairs[sequence_name].append([img_name_1, img_name_2])
                else:
                    self.all_pairs[sequence_name] = [[img_name_1, img_name_2]]
            self.sequences = sequence_names_dust3r
        for sequence_name in tqdm(self.sequences):
            sequence_data = []
            with open(
                osp.join(data_root, "annotations", f"{sequence_name}.json"), "r"
            ) as f:
                camera_data = json.load(f)
            image_names = camera_data["image_names"]
            index_mapping = {}
            for i, image_name in enumerate(image_names):
                index_mapping[image_name] = i
                image_path = osp.join(data_root, "images", sequence_name, image_name)
                depth_path = osp.join(
                    data_root, "depths", sequence_name, image_name + ".exr"
                )
                R = np.array(camera_data[image_name]["R"], dtype=np.float32)
                T = np.array(camera_data[image_name]["T"], dtype=np.float32)
                sequence_data.append(
                    {
                        "R": R,
                        "T": T,
                        "focal_length": camera_data[image_name]["focal_length"],
                        "principal_point": camera_data[image_name]["principal_point"],
                        "image_path": image_path,
                        "depth_path": depth_path,
                    }
                )
            if self.dust3r_pairs:
                updated_pairs = []
                for pair in self.all_pairs[sequence_name]:
                    if pair[0] in index_mapping and pair[1] in index_mapping:
                        updated_pairs.append(
                            [index_mapping[pair[0]], index_mapping[pair[1]]]
                        )
                updated_pairs = np.array(updated_pairs)
                self.all_pairs[sequence_name] = updated_pairs
                cnt_pairs += len(updated_pairs)
                rows = updated_pairs[:, 0]
                cols = updated_pairs[:, 1]
                data = np.ones(len(updated_pairs), dtype=int)
                adjacency_sparse = coo_matrix(
                    (data, (rows, cols)), shape=(len(sequence_data), len(sequence_data))
                )
                adjacency_sparse = adjacency_sparse + adjacency_sparse.T
                adjacency_matrix = adjacency_sparse.toarray()
                self.all_adjacency_matrices[sequence_name] = adjacency_matrix
            self.all_data[sequence_name] = sequence_data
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
        idxs = np.random.choice(num_imgs, num_to_load, replace=replace)
        data = self.all_data[scene]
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
        views = []
        post_fix = random.choice(["clean", "final"])
        for idx in idxs:
            impath = data[idx]["image_path"] + f"_{post_fix}.jpg"
            disppath = data[idx]["depth_path"]
            R = np.array(data[idx]["R"])
            T = np.array(data[idx]["T"])
            focal_length = data[idx]["focal_length"]
            principal_point = data[idx]["principal_point"]
            image = Image.open(impath).convert("RGB")
            rgb_image = np.array(image)
            depthmap = np.array(cv2.imread(disppath, cv2.IMREAD_ANYDEPTH)).astype(
                np.float32
            )
            depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=0.0, neginf=0.0)
            depthmap[depthmap >= 200] = -1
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
