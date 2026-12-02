<h2 align="center">
  Uni3D: Unified Multi-view Reconstruction and View Synthesis<br>
  for Scalable Visual Geometry Learning
</h2>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.02440">arXiv</a> &nbsp;|&nbsp;
  <a href="https://uni3d-proj.github.io/">Project Page</a>
</p>

Core training and inference code for Uni3D: Unified Multi-view Reconstruction and View Synthesis for Scalable Visual Gemoetry Learning.

This release supports the training configuration in [`configs/train/train.yaml`](configs/train/train.yaml). Dataset files and model weights must be provided separately.
- [Installation](#installation)
- [Inference](#inference)
- [Training assets](#training-assets)
- [Training](#training)
- [Implementation notes](#implementation-notes)
- [Code structure](#code-structure)

## Installation

The reference environment uses Python 3.11, PyTorch 2.4.1, and CUDA 11.8:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Inference

Download the [Uni3D checkpoint](https://huggingface.co/howard06/Uni3D/resolve/main/pytorch_model.bin?download=true), save it as `weights/pytorch_model.bin`, and run reconstruction and novel-view synthesis together:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/inference.sh \
  --checkpoint weights/pytorch_model.bin \
  --images /path/to/reference_images \
  --targets /path/to/target_images \
  --output outputs/inference
```

- **Reconstruction only:** omit `--targets` to disable NVS.

`--images` and `--targets` each accept an image or directory. Directory inputs are sorted by filename, without recursive traversal; supported extensions are `.jpg`, `.jpeg`, `.png`, and `.webp`. Use zero-padded filenames such as `000001.png` when frame order matters.

Images are resized and center-cropped to **504 × 504** by default. Use `--height` and `--width` to change the size; both must be positive multiples of 14. Geometry outputs correspond to this processed image grid.

### Output files

The command above writes:

```text
outputs/inference/
  predictions.npz       # float32 NumPy arrays; batch dimension removed
  inputs.json           # reference/target image order, resolution, checkpoint path
  target_000.png         # rendered images, only when target images are supplied
  target_001.png
  ...
```

Let `N` be the number of reference images. `predictions.npz` contains only the following four arrays; synthesized images are saved separately as PNG files.

| Key in `predictions.npz` | Shape | Meaning |
| --- | --- | --- |
| `points` | `[N, H, W, 3]` | Reference point maps in the shared predicted world frame |
| `local_points` | `[N, H, W, 3]` | Reference point maps in each camera's local frame; `[..., 2]` is depth |
| `camera_poses` | `[N, 4, 4]` | Reference camera-to-world transforms |
| `focal` | `[N]` | Reference normalized focal lengths |


## Training assets

### Pretrained weights

The supplied configuration initializes from DA3 and LVSM. It also uses MatConvNet VGG19 for the perceptual loss:

```text
weights/
  da3_giant.safetensors
  lvsm.pt
  imagenet-vgg-verydeep-19.mat
```

| Asset | Expected weights | Optional path override |
| --- | --- | --- |
| DA3 | DA3-Giant backbone weights | `UNI3D_DA3_CKPT` |
| LVSM | Decoder-only checkpoint, width 768 and depth 24 | `UNI3D_LVSM_CKPT` |
| VGG19 | [MatConvNet VGG19](https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat) | `UNI3D_VGG_WEIGHTS` |

Set `UNI3D_WEIGHTS_ROOT` to the directory above, or set individual variables for files stored elsewhere. Files are not downloaded automatically. The VGG loss uses the original average-pooling and feature normalization.

An existing Uni3D checkpoint is optional: append `model.ckpt=/path/to/pytorch_model.bin` for weights-only initialization. To resume training with optimizer and RNG states, use `log.resume` instead.

### Datasets

Set `UNI3D_DATA_ROOT` to a directory containing the following prepared datasets. The loaders expect the research pipeline's **preprocessed formats**, not arbitrary raw dataset downloads. Data download and preprocessing scripts are not included.

**Labeled data**

| Dataset | Default subdirectory | Expected contents |
| --- | --- | --- |
| ScanNet | `scannet/` | `train/<scene>/cameras.json`, `images/`, and `depths/` |
| ScanNet++ | `scannetpp/` | `<scene>/dslr_undistort/` and/or `<scene>/iphone/`, including `cameras.json`, RGB, and depth files |
| MegaDepth | `megadepth/` | `annotations/<scene>.json`, `images/`, and `depths/` with HDF5 depth |
| BlendedMVS | `blendedmvs/` | `annotations/`, `images/`, and `depths/` with PFM depth |
| StaticThings3D | `staticthings3d/` | `annotations/`, clean/final RGB variants under `images/`, and EXR depth under `depths/` |
| CO3Dv2 | `co3d/` | Category/sequence RGB and geometric depth files; separate annotations under `co3d_annotations/<category>_train.jgz` |
| Habitat | `habitat/` | `Habitat_all_scenes_train.txt`, `annotations/<sequence_with_slashes_replaced_by_underscores>.json`, and `<sequence>/<frame>_<camera>.jpeg` / `<frame>_<camera>_depth.exr` |

**Unlabeled data** — used with image-synthesis supervision only (`generation_only: true`).

| Dataset | Default subdirectory | Expected contents |
| --- | --- | --- |
| SpatialVID-HQ | `spatialvid/` | `data/train/SpatialVID_HQ_metadata.csv`, `videos/group_*/<id>.mp4`, and `annotations/group_*/<id>/{indexes.txt,poses.npy,intrinsics.npy}` |
| MVImgNet | `mvimgnet/` | Category/sequence image directories; optional COLMAP files under `sparse/0/` |
| DL3DV | `dl3dv/` | RGB frames under `<1K–11K>/<scene>/images_4/frame_*.png` or `frame_*.jpg`; legacy group `8k/` is also supported |
| RealEstate10K | `realestate10k/` | `train/full_list.txt`, `train/metadata/<scene>.json`, and RGB images referenced by the metadata |
| EPIC-KITCHENS | `epickitchens/` | Extracted RGB frames under `<participant>/<sequence>/frame_*.jpg` |

DL3DV uses RGB-only synthesis supervision (`generation_only: true`), with a sampling weight of 1000. Set `UNI3D_DL3DV_ROOT` to override its root. The loader retains sequences with at least 8 frames, samples with strides 4–10, and excludes scene IDs listed in `<root>/benchmark_scenes.txt` when that file is present.

<!-- The default configuration also expects:

```text
<UNI3D_DATA_ROOT>/
  dust3r_pairs/
    scannetpp_pairs/<scene>/selected_pairs.npz
    megadepth_pairs.npz
    blendedmvs_pairs.npy
    staticthings3d_pairs.npy
  blendedmvs_splits/
    BlendedMVG_training.txt
    validation_list.txt
``` -->

<!-- ScanNet++ and MegaDepth split definitions are included in the code. Set `pairs_path`, `pairs_dir`, and `splits_dir` in the YAML if your pair metadata or splits live elsewhere. Individual dataset roots can be overridden with the `UNI3D_*_ROOT` variables listed in the [configuration](configs/train/train.yaml); CO3Dv2 also supports `UNI3D_CO3D_ANNOTATIONS` and `UNI3D_CO3D_DEPTH`. Absolute image paths stored inside metadata must point to files on the current machine.

SpatialVID-HQ frames are decoded directly from MP4 files, so pre-extracting RGB frames is unnecessary. Its loader still needs the frame-index, pose, and intrinsics annotations listed above, although this configuration uses SpatialVID only for image-synthesis supervision.

Habitat uses depth and camera labels for geometry supervision, together with image-synthesis supervision. Its split file lists sequence paths relative to the Habitat root. Each annotation JSON contains `image_names` and per-image `R`, `T`, `focal_length`, and `principal_point` fields in the prepared dataset's PyTorch3D convention. The loader converts these cameras to OpenCV camera-to-world poses and samples views from one frame group. Set `UNI3D_HABITAT_ROOT` to change the root, or `UNI3D_HABITAT_SPLIT` to use a different split file. -->

<!-- EPIC-KITCHENS uses **RGB-only synthesis supervision** (`generation_only: true`). Its loader requires no depth, camera, or pose files and retains sequences with at least 24 frames. It samples frames with strides 15–20 before splitting reference and target views. Set `UNI3D_EPICKITCHENS_ROOT` to point to the extracted frames; this root should contain the intended training sequences. -->

## Training

### Launch

Set the data, weight, and output locations:

```bash
export UNI3D_DATA_ROOT=/path/to/prepared_data
export UNI3D_WEIGHTS_ROOT=/path/to/weights
export UNI3D_OUTPUT_DIR=outputs/my_run

# Inspect the command without loading data, weights, or a model.
bash scripts/train.sh --dry-run

# Train on four visible GPUs.
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC=4 bash scripts/train.sh
```


Total views include references and targets; the default launcher therefore uses 2–20 reference views. The image budget controls dynamic batching, so a batch does not always contain exactly 24 images. Training samples varying aspect ratios and resolutions: 100,000–255,000 pixels, aspect ratio 0.5–2.0, and dimensions divisible by 14. It does not use a fixed 504 × 504 crop for every training sample.

Set `NPROC` to the number of GPUs on one node. It does not change the YAML's training settings. For eight GPUs, append `train.gradient_accumulation_steps=2` to keep the same image budget per optimizer update as the default four-GPU run. Multi-GPU training uses FSDP with gradient/optimizer sharding, fp32 parameters and gradient reduction, bf16 autocast, and activation checkpointing.

### Override settings

Append OmegaConf `key=value` arguments to override the YAML:

```bash
NPROC=4 bash scripts/train.sh \
  data.num_workers=4 \
  output_dir=outputs/another_run
```

Select a different config or Python environment through environment variables:

```bash
CONFIG=/path/to/config.yaml PYTHON_BIN=/path/to/env/bin/python \
  NPROC=4 bash scripts/train.sh
```

Use `bash scripts/train.sh --help` to inspect launcher options.

### Adding your own dataset

Create `datasets/my_dataset.py` with a `MyDataset` class. For unlabeled RGB sequences, follow [DL3DVDataset](datasets/dl3dv_dataset.py): inherit from `RGBVideoDataset`, populate `self.sequences` and `self.num_imgs`, implement `_frame_path(scene, index)`, and call `_finish_scan()` after indexing. The base class handles frame sampling, image resizing, and the input/target split.

For labeled data, follow [HabitatDataset](datasets/habitat_dataset.py): inherit from `BaseDataset` and implement `__len__()` and `_get_views(index, resolution, rng)`. Return `self.frame_num` view dictionaries containing an RGB PIL `img`, float32 `depthmap`, pixel-space `camera_intrinsics` (3×3), OpenCV camera-to-world `camera_pose` (4×4), and `dataset`, `label`, and `instance` identifiers. Depth and camera translations must use the same units. Use the provided `rng` and crop/resize helper to match `resolution` (width, height). The sampler changes `self.frame_num` per batch, so do not hard-code the number of views.

Register the class in `_DATASET_MODULES` in [uni3d/training/data.py](uni3d/training/data.py):

```python
"MyDataset": "datasets.my_dataset",
```

Append an entry to `data.train_datasets` in [configs/train/train.yaml](configs/train/train.yaml):

```yaml
- cls: MyDataset
  weight: 1000
  kwargs:
    data_root: /path/to/my_dataset
    frame_num: 12
    generation_task: true
    generation_only: true
    num_target_views: 4
```

Use `generation_only: true` for RGB-only synthesis supervision, or `false` when valid depth and camera labels are available. `weight` controls the dataset's relative sampling frequency. Then launch training with `bash scripts/train.sh` as usual.

### Checkpoints and resume

Training writes the resolved configuration, epoch loss summaries, and checkpoints under `output_dir`:


Checkpoint directories are written atomically. By default, checkpoints are saved every 50 optimizer updates within an epoch and at the end of each epoch; only the latest three are retained. The latest checkpoint under the selected output directory is resumed automatically. Select a specific checkpoint with:

```bash
NPROC=4 bash scripts/train.sh \
  log.resume=/path/to/previous_run/ckpts/checkpoint_500
```
