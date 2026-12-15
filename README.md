# ObsGS-Loc

[![arXiv:2612.19778](https://img.shields.io/badge/arXiv-2612.19778-b31b1b.svg)](https://arxiv.org/abs/2612.19778)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-285a91.svg)](https://arxiv.org/pdf/2612.19778)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Observation-Supported Geometry for Visual Localization with 3D Gaussian Splatting](https://arxiv.org/abs/2612.19778)**

Zhaopeng Ma, Yaning Zhang, Wanlong Yu, Yufan Zhang, Pu Wang, Jungang Yang, Longguang Wang, and Yingqian Wang

![ObsGS-Loc overview](assets/overview.png)

ObsGS-Loc estimates the camera pose of a single RGB image. Rendering contributions from a 3D Gaussian scene group observations across training views. Geometric consensus selects the observations that support each persistent 3D landmark and its descriptor.

At query time, descriptor matching and PnP provide an initial pose. We match the query to four virtual reference views, jointly adjust the 2D measurements, and fit transient 3D points from reference rays. We then refine the camera pose by minimizing reprojection error with these correspondences held fixed.

## Results

The tables below summarize the benchmark results reported in the [paper](https://arxiv.org/pdf/2612.19778) (evaluated on an NVIDIA RTX 4090 GPU). Translation and rotation errors are scene-averaged medians, and recall is averaged equally across scenes.

| Method | 7Scenes (cm / °) ↓ | 12Scenes (cm / °) ↓ | Cambridge Landmarks (cm / °) ↓ |
| --- | ---: | ---: | ---: |
| ULF-Loc | 0.70 / 0.20 | 0.3 / 0.15 | 8.3 / 0.13 |
| SplatHLoc | 0.55 / 0.17 | 0.3 / 0.14 | 9 / 0.13 |
| **ObsGS-Loc** | **0.50 / 0.16** | **0.3 / 0.13** | **6.9 / 0.11** |

| ObsGS-Loc Recall (%) ↑ | 1 cm / 1° | 2 cm / 2° | 5 cm / 5° | 15 cm / 5° | 50 cm / 5° |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7Scenes | 84.2 | 96.7 | 99.7 | — | — |
| 12Scenes | 96.9 | 99.6 | 99.8 | — | — |
| Cambridge Landmarks | — | — | — | 79.2 | 96.2 |

![Query crops compared with views rendered at poses estimated by ULF-Loc, SplatHLoc, and ObsGS-Loc across all three datasets.](assets/qualitative.png)

*Figure 3 from the paper. Each panel pairs a query crop with a rendering at the estimated pose. The values below each panel give translation and rotation errors in centimeters and degrees.*

## Installation

Tested on Linux / WSL2 with an NVIDIA GPU (CUDA 12.6). Install PyTorch with CUDA support before compiling `gsplat` (with 4-channel `RGB+ED` support enabled):

```bash
git clone https://github.com/zhpma/ObsGS-Loc.git
cd ObsGS-Loc
conda env create -f environment.yml
conda activate obsloc
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export MAX_JOBS=4
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
NUM_CHANNELS=3,4 BUILD_EXPERIMENTAL=0 BUILD_3DGUT=0 BUILD_2DGS=0 \
    python -m pip install --no-cache-dir --no-build-isolation .
obsloc --help
```

SuperPoint, LightGlue, and ImageNet VGG16 download pretrained weights into Torch's cache on first run (`TORCH_HOME` overrides the cache location; `--vgg-weights` accepts a local VGG16 checkpoint). Optional unit tests can be run with:

```bash
python -m pip install pytest && python -m pytest -q
```

## Dataset Preparation

Follow the ULF-Loc instructions for [7Scenes](https://github.com/Cyril-gyd/ULF-Loc/blob/e9f88190e6de3b3e66085ee75bd24e1b98d8cda4/README.md#7-scenes-dataset), [12Scenes](https://github.com/Cyril-gyd/ULF-Loc/blob/e9f88190e6de3b3e66085ee75bd24e1b98d8cda4/README.md#12-scenes-dataset), or Cambridge Landmarks below. Set `DATA` to the directory containing the dataset folders. Keep data and run outputs outside this checkout.

```text
DATA/
  7scenes/
    heads/seq-01/...
    7scenes_reference_models/heads/sfm_gt/{cameras.bin,images.bin,points3D.bin,list_test.txt}
  12scenes/
    apt1/kitchen/...
    12scenes_reference_models/apt1/kitchen/sfm_gt/{cameras.bin,images.bin,points3D.bin,list_test.txt}
  cambridge/
    ShopFacade/
      dataset_train.txt
      dataset_test.txt
      sparse/0/{cameras.bin,images.bin,points3D.bin}
      processed/{masks.pkl,seq1/...,seq2/...}
```

### Cambridge Landmarks

If the prepared files above are available, skip this step. Otherwise, follow the [Cambridge setup](https://github.com/Cyril-gyd/ULF-Loc/blob/e9f88190e6de3b3e66085ee75bd24e1b98d8cda4/README.md#cambridge-landmarks-dataset) to download the images and set up Mask2Former, Detectron2, and the pretrained mask model in the ULF-Loc environment. To process one scene at a time, use these two commands from the **ULF-Loc repository root** in place of the final batch script.

```bash
SCENE_DIR=/path/to/datasets/cambridge/ShopFacade
python datasets/colmap_from_nvm.py --nvm_path "$SCENE_DIR/reconstruction.nvm" \
    --colmap_path "$SCENE_DIR/sparse/0" &&
python datasets/preprocess.py --source_path "$SCENE_DIR" --output_folder processed
```

The first command converts the reconstruction to COLMAP format. The second produces undistorted images and `processed/masks.pkl` for object, sky, and image-border filtering. Return to the ObsGS-Loc checkout and activate `obsloc` before localization.

## Usage

### Single scene

Run RGB Gaussian training, persistent landmark mapping, query localization, and evaluation (`--coarse-only` skips refinement; `--gaussians` also accepts standard 3DGS `.ply` models):

```bash
DATA=/path/to/datasets
RUN="$HOME/obsloc-runs/7scenes/heads"
SCENE=(--data "$DATA" --dataset 7scenes --scene heads)

obsloc train "${SCENE[@]}" --output "$RUN/rgb.pt"
obsloc map "${SCENE[@]}" --gaussians "$RUN/rgb.pt" --output "$RUN/landmarks.npz"
obsloc localize "${SCENE[@]}" --gaussians "$RUN/rgb.pt" --map "$RUN/landmarks.npz" --output "$RUN/poses.json"
obsloc evaluate "${SCENE[@]}" --predictions "$RUN/poses.json"
```

### Benchmark evaluation

Use [scripts/benchmark.py](scripts/benchmark.py) to run scenes serially. The default run trains each RGB model for 30,000 steps, builds the full landmark map, localizes all registered queries, and evaluates both initial and refined poses. Use a fresh output directory to preserve earlier runs.

```bash
DATA=/path/to/datasets
RUNS="$HOME/obsloc-benchmark"
mkdir -p "$RUNS"
for dataset in 7scenes 12scenes cambridge; do
    python scripts/benchmark.py --data "$DATA" --dataset "$dataset" --runs "$RUNS" \
        > "$RUNS/$dataset.json.tmp" || break
    mv "$RUNS/$dataset.json.tmp" "$RUNS/$dataset.json" || break
done
```

Select scenes with `--scenes` or resume at `map`, `localize`, or `evaluate` with `--start-at`. For example, to evaluate existing predictions in `$RUNS/7scenes/{chess,heads}/poses.json`, run

```bash
python scripts/benchmark.py --data "$DATA" --dataset 7scenes --runs "$RUNS" \
    --scenes chess heads --start-at evaluate
```

Each report includes per-scene metrics under `scenes` and the two scene averages under `scene_mean.initial_w2c` and `scene_mean.final_w2c`. Failed pose estimates count as misses for recall. Median errors use queries with estimated poses.

## Citation

```bibtex
@article{ma2026obsgsloc,
  title   = {Observation-Supported Geometry for Visual Localization with {3D} Gaussian Splatting},
  author  = {Ma, Zhaopeng and Zhang, Yaning and Yu, Wanlong and Zhang, Yufan and
             Wang, Pu and Yang, Jungang and Wang, Longguang and Wang, Yingqian},
  journal = {arXiv preprint arXiv:2612.19778},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.19778}
}
```

## License & Acknowledgements

The ObsGS-Loc source code is released under the [MIT License](LICENSE). Third-party libraries, pretrained models, and datasets retain their own licenses and terms of use.

This project builds upon [gsplat](https://github.com/nerfstudio-project/gsplat), [LightGlue](https://github.com/cvg/LightGlue), [SuperPoint](https://github.com/magicleap/SuperPointPretrainedNetwork), [PoseLib](https://github.com/PoseLib/PoseLib), [Pixel-Perfect SfM](https://github.com/cvg/pixel-perfect-sfm), and [ULF-Loc](https://github.com/Cyril-gyd/ULF-Loc) (dataset preparation).
