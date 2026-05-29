import math
import os
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import KITTIDataset
from src.models import DeepVO, DeepVOF, NewDeepVO
from src.utils import (
    accumulate_trajectory,
    align_trajectory,
)

SEQUENCE_IDS = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
# SEQUENCE_IDS = ["00"]
FLOW_DIR = "./data/preprocessed_flow/raft_flow_20260505_154500"


def load_dataset(seq_id: str) -> tuple[DataLoader, DataLoader]:
    dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=[seq_id],
        color=True,
        seq_len=1,
        flow_dir=FLOW_DIR,
        flow_only=False,
        img_size=(192, 640),
        stride=1,
        augment=False,
    )

    seq_dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=8,
    )
    return seq_dataloader


def load_model(path: str, device: torch.device, in_channels: int) -> torch.nn.Module:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    model = NewDeepVO(in_channels=in_channels, input_res=(192, 640))
    # model = DeepVOF(in_channels=in_channels, input_res=(192, 640))
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def plot_trajectories(
    trajectories: list[dict[str, np.ndarray | str]],
    out_dir: Path,
) -> None:
    """2-D bird's-eye-view (X-Z plane) plot for all evaluated sequences."""
    num_sequences = len(trajectories)
    num_cols = 3
    num_rows = math.ceil(num_sequences / num_cols)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(6 * num_cols, 5 * num_rows))
    axes = np.atleast_1d(axes).ravel()
    cmap = plt.get_cmap("tab20")

    for index, item in enumerate(trajectories):
        seq_id = str(item["seq_id"])
        gt_xyz = item["gt_xyz"]
        aligned = item["aligned"]
        color = cmap(index % cmap.N)
        ax = axes[index]

        ax.plot(
            gt_xyz[:, 0],
            gt_xyz[:, 2],
            linestyle="--",
            color=color,
            alpha=0.35,
            lw=1.5,
            label=f"GT {seq_id}",
        )
        ax.plot(
            aligned[:, 0],
            aligned[:, 2],
            linestyle="-",
            color=color,
            lw=2.0,
            label=f"Pred {seq_id}",
        )

        ax.set_title(f"Sequence {seq_id}", fontsize=12)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8)

    for axis in axes[num_sequences:]:
        axis.axis("off")

    fig.suptitle("KITTI Bird's-Eye-View Trajectories Across All Sequences", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "trajectory_all_sequences.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"  [saved] {out_path}")
    plt.show()
    plt.close(fig)


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
):
    preds, gts = [], []
    hidden = None

    for frames, poses_gt in tqdm(loader, desc="  inference", leave=False):
        frames, poses_gt = frames.to(device), poses_gt.to(device)

        if hidden is None:
            hidden = model.init_hidden(frames.size(0), device)
        else:
            hidden = tuple(
                h.detach()[:, : frames.size(0), :].contiguous() for h in hidden
            )

        pred, hidden = model(frames, hidden)

        preds.append(pred.cpu().numpy())
        gts.append(poses_gt.cpu().numpy())

    return np.concatenate(preds), np.concatenate(gts)


def main():
    parse = ArgumentParser(description="Evaluate DeepVOF models on KITTI sequences")
    parse.add_argument(
        "--model-name",
        type=str,
        default="DeepVOF_baseline",
        help="Name of the model to evaluate (should match a .pth file in ./models)",
    )
    parse.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save evaluation outputs (default: ./models/<model-name>/evals)",
    )
    args = parse.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("./models") / args.model_name / "evals"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(
        path=f"./models/{args.model_name}/{args.model_name}_latest.pth",
        device=device,
        in_channels=8,
    )

    trajectories: list[dict[str, np.ndarray | str]] = []

    for seq_id in SEQUENCE_IDS:
        seq_dataloader = load_dataset(seq_id)
        print(f"\nEvaluating Sequence {seq_id}...")

        print("Running inference on model...")
        preds, gts = run_inference(model, seq_dataloader, device=device)
        preds = preds.reshape(-1, 6)
        gts = gts.reshape(-1, 6)

        # ate = compute_ate(preds, gts)
        # rpe = compute_rpe(preds, gts)

        gt_xyz = accumulate_trajectory(gts)
        xyz = accumulate_trajectory(preds)
        aligned = align_trajectory(xyz, gt_xyz)

        trajectories.append(
            {
                "seq_id": seq_id,
                "gt_xyz": gt_xyz,
                "aligned": aligned,
            }
        )

        # print_ate_report(ate)
        # print_rpe_report(rpe)

    plot_trajectories(trajectories=trajectories, out_dir=output_dir)


if __name__ == "__main__":
    main()
