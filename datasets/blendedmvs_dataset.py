import cv2
from datasets.base.base_dataset import BaseDataset
import os
import re
import numpy as np
import os.path as osp
import random
from pathlib import Path
from PIL import Image
import json
from tqdm import tqdm
from uni3d.utils.geometry import se3_inverse
from datasets.co3dv2_dataset import convert_to_opencv_np
from scipy.sparse import coo_matrix


class BlendedMVSDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        dust3r_pairs=True,
        *,
        pairs_path=None,
        splits_dir=None,
        **kwargs,
    ):
        splits_dir = splits_dir or os.path.join(data_root, "splits")
        with open(os.path.join(splits_dir, "BlendedMVG_training.txt")) as f:
            BLENDEDMVS_TRAIN_SEQUENCES = [line.strip() for line in f]
        with open(os.path.join(splits_dir, "validation_list.txt")) as f:
            BLENDEDMVS_VAL_SEQUENCES = [line.strip() for line in f]
        if dust3r_pairs and pairs_path is None:
            raise ValueError(
                "Set pairs_path for BlendedMVSDataset, or disable dust3r_pairs explicitly."
            )
        super().__init__(**kwargs)
        assert data_root is not None
        self.verbose = verbose
        self.dataset_label = "BlendedMVS"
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
            sequences = BLENDEDMVS_TRAIN_SEQUENCES
        elif mode == "test":
            sequences = BLENDEDMVS_VAL_SEQUENCES
        if self.dust3r_pairs:
            dust3r_indices = np.load(pairs_path)
            for i in range(dust3r_indices.shape[0]):
                sequence_name = f"{dust3r_indices[i][0]:08x}{dust3r_indices[i][1]:016x}"
                if sequence_name in self.all_pairs:
                    self.all_pairs[sequence_name].append(
                        [int(dust3r_indices[i][2]), int(dust3r_indices[i][3])]
                    )
                else:
                    self.all_pairs[sequence_name] = [
                        [int(dust3r_indices[i][2]), int(dust3r_indices[i][3])]
                    ]
            for sequence_name in self.all_pairs.keys():
                self.all_pairs[sequence_name] = np.array(self.all_pairs[sequence_name])
        for sequence in tqdm(sequences):
            sequence_data = []
            with open(osp.join(data_root, "annotations", f"{sequence}.json"), "r") as f:
                camera_data = json.load(f)
            image_names = camera_data["image_names"]
            index_mapping = {}
            self.sequences.append(sequence)
            for i, image_name in enumerate(image_names):
                index_mapping[int(image_name)] = i
                image_path = osp.join(
                    data_root, "images", sequence, image_name + ".jpg"
                )
                depth_path = osp.join(
                    data_root, "depths", sequence, image_name + ".pfm"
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
                        "depth_info": camera_data[image_name]["depth_info"],
                    }
                )
            if self.dust3r_pairs:
                updated_pairs = []
                for pair in self.all_pairs[sequence]:
                    if pair[0] in index_mapping and pair[1] in index_mapping:
                        updated_pairs.append(
                            [index_mapping[pair[0]], index_mapping[pair[1]]]
                        )
                updated_pairs = np.array(updated_pairs)
                self.all_pairs[sequence] = updated_pairs
                cnt_pairs += len(updated_pairs)
                rows = updated_pairs[:, 0]
                cols = updated_pairs[:, 1]
                data = np.ones(len(updated_pairs), dtype=int)
                adjacency_sparse = coo_matrix(
                    (data, (rows, cols)), shape=(len(sequence_data), len(sequence_data))
                )
                adjacency_sparse = adjacency_sparse + adjacency_sparse.T
                adjacency_matrix = adjacency_sparse.toarray()
                self.all_adjacency_matrices[sequence] = adjacency_matrix
            self.all_data[sequence] = sequence_data
            self.num_imgs[sequence] = len(sequence_data)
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

    def load_pfm(self, depth_path):
        color = None
        width = None
        height = None
        scale = None
        data_type = None
        with Path(depth_path).open("rb") as file:
            header = file.readline().decode("UTF-8").rstrip()
            if header == "PF":
                color = True
            elif header == "Pf":
                color = False
            else:
                print(header)
                raise Exception("Not a PFM file.")
            dim_match = re.match(
                "^(\\d+)\\s(\\d+)\\s$", file.readline().decode("UTF-8")
            )
            if dim_match:
                (width, height) = map(int, dim_match.groups())
            else:
                raise Exception("Malformed PFM header.")
            scale = float(file.readline().decode("UTF-8").rstrip())
            if scale < 0:
                data_type = "<f"
            else:
                data_type = ">f"
            data_string = file.read()
            data = np.fromstring(data_string, data_type)
            shape = (height, width, 3) if color else (height, width)
            data = np.reshape(data, shape)
            cv2.flip(data, 0)
        return data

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
        for idx in idxs:
            impath = data[idx]["image_path"]
            disppath = data[idx]["depth_path"]
            R = np.array(data[idx]["R"])
            T = np.array(data[idx]["T"])
            focal_length = data[idx]["focal_length"]
            principal_point = data[idx]["principal_point"]
            image = Image.open(impath).convert("RGB")
            rgb_image = np.array(image)
            depthmap = self.load_pfm(disppath)
            depthmap = np.array(depthmap).astype(np.float32)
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
