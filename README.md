# DeepVOF

Comp4471 project

## Usage

1. Download the KITTI Odometry dataset yourself. You need the color image archive and the pose archive.
2. Run the dataset setup script from the project root:

```bash
./setup_dataset.sh <kitti_color_zip> <kitti_pose_zip>
```

This extracts the dataset into data/dataset/kitti and removes the unused sequences.

1. Preprocess optical flow for later usage with RAFT:

```bash
uv run preprocess_flow.py
```

The script reads KITTI from data/dataset/kitti/dataset by default and saves compressed flow files under data/preprocessed_flow/raft_flow_YYYYMMDD_HHMMSS.

You can override the default paths and image size if needed:

```bash
uv run preprocess_flow.py --kitti-root ./data/dataset/kitti/dataset --output-dir ./data/preprocessed_flow --height 192 --width 640 --batch-size 32
```
