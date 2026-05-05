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


def load_dataset(seq_id: str) -> tuple[DataLoader, DataLoader]:
    rgb_dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=[seq_id],
        color=True,
        seq_len=1,
        flow_dir=None,
        img_size=(192, 640),
        stride=1,
        augment=False,
    )
    flow_dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=[seq_id],
        seq_len=1,
        flow_dir="./data/preprocessed_flow/raft_flow_20260505_154500",
        flow_only=True,
        img_size=(192, 640),
        stride=1,
        augment=False,
    )

    rgb_dataloader = DataLoader(
        rgb_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=8,
    )
    flow_dataloader = DataLoader(
        flow_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=8,
    )
    return rgb_dataloader, flow_dataloader


def load_model(path: str, device: torch.device, in_channels: int) -> torch.nn.Module:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    model = DeepVOF(in_channels=in_channels, input_res=(192, 640))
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
        # rgb_aligned = item["rgb_aligned"]
        flow_aligned = item["flow_aligned"]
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
            flow_aligned[:, 0],
            flow_aligned[:, 2],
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

    # rgb_model = load_model(
    #     path=f"./models/{args.model_name}/{args.model_name}_best.pth",
    #     device=device,
    #     in_channels=6,
    # )

    flow_model = load_model(
        path="./models/DeepVOF_optical_flow/DeepVOF_optical_flow_best.pth",
        device=device,
        in_channels=2,
    )

    trajectories: list[dict[str, np.ndarray | str]] = []

    for seq_id in SEQUENCE_IDS:
        rgb_dataloader, flow_dataloader = load_dataset(seq_id)
        print(f"\nEvaluating Sequence {seq_id}...")

        # print("Running inference on RGB baseline model...")
        # rgb_preds, gts = run_inference(rgb_model, rgb_dataloader, device=device)
        # rgb_preds = rgb_preds.reshape(-1, 6)
        # gts = gts.reshape(-1, 6)

        print("Running inference on Flow model...")
        flow_preds, gts = run_inference(flow_model, flow_dataloader, device=device)
        flow_preds = flow_preds.reshape(-1, 6)
        gts = gts.reshape(-1, 6)

        # print(rgb_preds.shape, flow_preds.shape, gts.shape)
        # return

        # rgb_ate = compute_ate(rgb_preds, gts)
        # rgb_rape = compute_rpe(rgb_preds, gts)
        # flow_ate = compute_ate(flow_preds, gts)
        # flow_rpe = compute_rpe(flow_preds, gts)

        gt_xyz = accumulate_trajectory(gts)
        # rgb_xyz = accumulate_trajectory(rgb_preds)
        # rgb_aligned = align_trajectory(rgb_xyz, gt_xyz)
        flow_xyz = accumulate_trajectory(flow_preds)
        flow_aligned = align_trajectory(flow_xyz, gt_xyz)

        trajectories.append(
            {
                "seq_id": seq_id,
                "gt_xyz": gt_xyz,
                # "rgb_aligned": rgb_aligned,
                "flow_aligned": flow_aligned,
            }
        )

        # print_ate_report(ate)
        # print_rpe_report(rpe)

    plot_trajectories(trajectories=trajectories, out_dir=output_dir)


if __name__ == "__main__":
    main()
