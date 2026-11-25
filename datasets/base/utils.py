import math
import numpy as np
from torch.utils.data.dataloader import default_collate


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

    # Case 1: single camera (3x3)
    if R_cv.ndim == 2:
        R_cv = R_cv.T
        R_cv[[0, 1], :] *= -1
        T_cv[[0, 1]] *= -1
        return R_cv, T_cv

    # Case 2: batched (B, S, 3, 3)
    else:
        R_cv = np.transpose(R_cv, axes=(0, 1, 3, 2))  # transpose last 2 dims
        R_cv[..., [0, 1], :] *= -1
        T_cv[..., [0, 1]] *= -1
        return R_cv, T_cv


def view_name(view, batch_index=None):
    def sel(x):
        return x[batch_index] if batch_index not in (None, slice(None)) else x

    db = sel(view["dataset"])
    label = sel(view["label"])
    instance = sel(view["instance"])
    return f"{db}/{label}/{instance}"


def _collate_view_list(batch):
    """Collate a list-of-samples where each sample is a list of view dicts."""
    if isinstance(batch[0], dict):
        batch = [batch]
    views_num = len(batch[0])
    all_keys = batch[0][0].keys()

    batched_data = [{key: [] for key in all_keys} for _ in range(views_num)]
    for sample in batch:
        for i in range(views_num):
            for key in all_keys:
                batched_data[i][key].append(sample[i].get(key, None))

    for i in range(views_num):
        for key, data in batched_data[i].items():
            try:
                batched_data[i][key] = default_collate(data)
            except Exception:
                batched_data[i][key] = data

    return batched_data


def unified_collate_fn(batch):
    # Generation task: each sample is {'input_views': [...], 'target_views': [...]}
    if isinstance(batch[0], dict) and "input_views" in batch[0]:
        return {
            "input_views": _collate_view_list([s["input_views"] for s in batch]),
            "target_views": _collate_view_list([s["target_views"] for s in batch]),
        }
    return _collate_view_list(batch)


def _find_all_resolutions(aspect_ratio_range, pixel_count_range, patch_size):
    """
    Find all possible resolutions that satisfy the given constraints.

    This function performs an exhaustive search instead of random sampling.

    Args:
        aspect_ratio_range (tuple): The range of aspect ratios (width / height).
        pixel_count_range (tuple): The range of total pixel counts (width * height).
        patch_size (int): The width and height must be divisible by this value.

    Returns:
        list of (int, int): A list of all valid (width, height) tuples.
    """
    min_ar, max_ar = aspect_ratio_range
    min_pixels, max_pixels = pixel_count_range

    if patch_size <= 0:
        raise ValueError("patch_size must be positive.")

    valid_resolutions = set()

    min_w_bound = int(math.sqrt(min_pixels * min_ar))
    max_w_bound = int(math.sqrt(max_pixels * max_ar))

    start_w = (min_w_bound // patch_size) * patch_size
    end_w = ((max_w_bound + patch_size - 1) // patch_size) * patch_size

    for width in range(start_w, end_w + 1, patch_size):
        if width == 0:
            continue

        h_from_ar_min = width / max_ar
        h_from_ar_max = width / min_ar

        h_from_pixels_min = min_pixels / width
        h_from_pixels_max = max_pixels / width

        min_h = max(h_from_ar_min, h_from_pixels_min)
        max_h = min(h_from_ar_max, h_from_pixels_max)

        start_h = math.ceil(min_h / patch_size) * patch_size
        end_h = math.floor(max_h / patch_size) * patch_size

        for height in range(start_h, end_h + 1, patch_size):
            if height == 0:
                continue
            pixels = width * height
            aspect_ratio = width / height
            if (min_pixels <= pixels <= max_pixels) and (
                min_ar <= aspect_ratio <= max_ar
            ):
                valid_resolutions.add((width, height))

    return list(valid_resolutions)


def sample_resolutions(
    aspect_ratio_range=(0.5, 2.0),
    pixel_count_range=(250000, 500000),
    patch_size=1,
    num_resolutions=5,
    seed=None,
    base_resolution=[],
):
    """
    Sample a list of random resolutions based on aspect ratio, pixel count constraints,
    and ensure the width and height are divisible by patch_size.

    Args:
        aspect_ratio_range (tuple): The range of aspect ratios (width / height), e.g., (0.5, 2.0).
        pixel_count_range (tuple): The range of total pixel counts (width * height), e.g., (250000, 500000).
        patch_size (int): Ensure the output width and height are divisible by this value.
        num_resolutions (int): The number of resolutions to sample.

    Returns:
        list of (int, int): A list of (width, height) tuples representing the sampled resolutions.
    """
    rng = np.random.default_rng(seed=seed)
    resolutions = set(base_resolution)  # Use a set to ensure uniqueness

    if num_resolutions == -1:
        all_res = _find_all_resolutions(
            aspect_ratio_range, pixel_count_range, patch_size
        )
        resolutions.update(all_res)
        return sorted(list(resolutions))

    while len(resolutions) < num_resolutions:
        # Randomly sample an aspect ratio within the given range
        aspect_ratio = rng.uniform(*aspect_ratio_range)

        # Randomly sample a total pixel count within the given range
        pixel_count = rng.uniform(*pixel_count_range)

        # Compute height and width based on the sampled aspect ratio and pixel count
        height = math.sqrt(pixel_count / aspect_ratio)
        width = aspect_ratio * height

        # Round height and width to the nearest integers that are divisible by patch_size
        height = int(round(height / patch_size) * patch_size)
        width = int(round(width / patch_size) * patch_size)

        # Add the resolution to the set (duplicates are automatically ignored)
        resolutions.add((width, height))

    return list(resolutions)
