# DeepVOF

DeepVOF — visual odometry experiments (KITTI / Cityscapes).

This README describes how to prepare datasets, preprocess optical flow, train the available models, and run evaluation/inference utilities included in this repository.

**Quick overview**

- Project root: repository contains training code (`train.py`), preprocessing (`preprocess_flow.py`), and evaluation/visualisation scripts (e.g. `eval_single.py`, `export_poses.py`, `run_kitti.py`).

## Requirements

- Python >= 3.11
- See `pyproject.toml` for dependency versions. Recommended packages include `torch`, `torchvision`, `numpy`, `matplotlib`, `opencv-python`, `pandas`, `pyyaml`, `scipy`, `tqdm`.

Run repository scripts using `uv run` (the project is configured for `uv` in `pyproject.toml`).

Examples:

```bash
uv run train.py --config configs/config_baseline.yaml
uv run preprocess_flow.py --kitti-root ./data/dataset/kitti/dataset
```

Note: ensure you have a working Python environment and the `uv` CLI available. For GPU-enabled PyTorch builds, install a CUDA-compatible `torch`/`torchvision` wheel following <https://pytorch.org> before running training.

## Dataset preparation

1. KITTI Odometry

- Download the KITTI odometry color images and pose archives yourself (KITTI website).
- From the project root run:

```bash
./setup_dataset.sh <kitti_color_zip> <kitti_pose_zip>
```

This will extract files under `data/dataset/kitti` (the script removes unused sequences by default).

1. Cityscapes (optional)

- If you want to use Cityscapes sequences, use `rename_cityscapes.py` to rename images into zero-padded frame order, and use `cityscapes_gps_to_kitti_odom.py` to convert Cityscapes GPS JSONs into KITTI-format poses.

Examples:

```bash
uv run rename_cityscapes.py path/to/city_folder --dry-run
uv run cityscapes_gps_to_kitti_odom.py --input data/frankfurt/ --output data/dataset/cityscapes/poses/poses.txt
```

## Preprocessing optical flow

Precompute RAFT optical flow (the repository ships a `preprocess_flow.py` using torchvision's RAFT weights):

```bash
uv run preprocess_flow.py --kitti-root ./data/dataset/kitti/dataset --output-dir ./data/preprocessed_flow --height 192 --width 640 --batch-size 32
```

- The script writes compressed `.npz` (or `.pt`) flow files to a timestamped folder under `data/preprocessed_flow/raft_flow_<TIMESTAMP>/`.
- Set `--kitti-root` to your dataset root if different.

## Training

Training is driven by `train.py` and YAML config files in `configs/`.

Basic command:

```bash
uv run train.py --config configs/config_baseline.yaml
```

Available config files and the intended model variants:

- `configs/config_baseline.yaml` → `DeepVO_baseline` (RGB-only NewDeepVO)
- `configs/config_flow.yaml` → `DeepVOF_optical_flow` (flow-only)
- `configs/config_gray_flow.yaml` → `DeepVOF_gray_flow` (grayscale + flow)
- `configs/config_rgb_flow.yaml` → `DeepVOF_rgb_flow4` (RGB + flow)

Notes:

- The YAML controls dataset sequences, image size, batch size, learning rate, dropout, and whether to load precomputed flow (`data.flow_dir`).
- The training run will create `models/<model_name>/` and write `config.yaml`, `logs/` and checkpoints: `<model_name>_best.pth` and `<model_name>_latest.pth`.
- Resuming training is not implemented: ensure `models/<model_name>/` does not already exist when starting a fresh run.

## Evaluation and inference scripts

The repository includes multiple utilities to run inference, export poses, visualise trajectories, and analyse logs.

- `uv run eval_single.py --sequence <SEQ> --model-name <MODEL>`
  - Evaluate a single KITTI sequence and produce per-sequence metrics and plots. Use `--model-path` to pass an explicit checkpoint. Use `--no-scale` to disable Umeyama scale alignment.

- `uv run eval.py --model-name <MODEL>`
  - Run evaluation across many KITTI sequences and produce a combined trajectory figure saved to `./models/<MODEL>/evals` (or custom `--output-dir`).

- `uv run export_poses.py --model-name <MODEL>`
  - Run inference and export absolute poses in KITTI text format (`<seq>.txt`) to `./results/Cityscapes/<MODEL>` (or `--output-dir`). These files are suitable for evaluation with the external `kitti-odom-eval` utilities.

- `uv run run_kitti.py --sequence <SEQ> [--rgb_weights ...] [--flow_weights ...] [--flowdir ...]`
  - Emulate / visualise predictions for one sequence. Produces a static figure (default `kitti_emulation.png`) and per-frame PNGs in `kitti_emulation_frames/` which can be stitched with `frames_to_vid.py`.

- `uv run frames_to_vid.py --frames_dir <DIR> --output <FILE>`
  - Stitch per-frame PNGs into a video (uses OpenCV writer).

- `uv run analyze_log.py --model-name <MODEL>`
  - Plot training curves (`train_loss`, `val_loss`, `val_ate`, learning rate) and save `training_curves.png` under `models/<MODEL>/logs`.

- `uv run plot_trajectories.py`
  - Utility to compare saved pose files (edit the `GROUND_TRUTH` / `MODELS` tables at the top of the script or adapt to your paths).

- `uv run plot_flow.py`
  - Quick script to visualise precomputed optical flow files.

## Export & KITTI evaluation

To export predictions and evaluate with the KITTI odometry evaluation tools:

1. Export predicted poses (KITTI text format):

```bash
uv run export_poses.py --model-name DeepVO_baseline
```

1. Use the `kitti-odom-eval` folder included in the repo (or upstream evaluation code) to run quantitative evaluation. Example using the bundled `eval_odom.py` script in `kitti-odom-eval`:

```bash
uv run kitti-odom-eval/eval_odom.py --result ./results/DeepVO_baseline --align 7dof
```

Cloning the official KITTI odometry evaluation repo

If you don't already have the evaluation code locally, clone the upstream repository:

```bash
git clone https://github.com/Huangying-Zhan/kitti-odom-eval.git kitti-odom-eval
```

After cloning you can run the evaluator via `uv run` as shown above (the script path is `kitti-odom-eval/eval_odom.py`).

## Tips

- For faster preprocessing/training use a machine with a CUDA-capable GPU and install a CUDA-enabled `torch` build.
- If you run into memory issues, reduce `batch_size` or `seq_len` in the config YAMLs.
- Precomputing RAFT optical flow to disk can save time during repeated experiments but requires disk space.

## Where outputs are stored

- Models and checkpoints: `models/<model_name>/`
- Training logs: `models/<model_name>/logs/log.csv`
- Preprocessed optical flow: `data/preprocessed_flow/raft_flow_<TIMESTAMP>/`
- Evaluation pose exports: `results/<model_name>/` or `results/Cityscapes/<model_name>/`
