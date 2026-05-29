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
    compute_ate,
    compute_rpe,
    print_ate_report,
    print_rpe_report,
)

VALID_SEQUENCES = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]


def load_dataset(seq_id: str) -> DataLoader:
    """Return a DataLoader for the RGB stream of a single KITTI sequence."""
    dataset = KITTIDataset(
        root_dir="./data/dataset/kitti/dataset",
        sequences=[seq_id],
        # color=True,
        seq_len=1,
        flow_dir="./data/preprocessed_flow/raft_flow_20260505_154500",
        flow_only=True,
        img_size=(192, 640),
        stride=1,
        augment=False,
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=8,
    )


def load_model(path: str, device: torch.device) -> torch.nn.Module:
    """Load a NewDeepVO checkpoint from *path* and return in eval mode."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    model = DeepVOF(in_channels=2, input_res=(192, 640))
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the model through every frame in *loader*.

    Returns
    -------
    preds : (N, 6) predicted relative poses  [tx, ty, tz, roll, pitch, yaw]
    gts   : (N, 6) ground-truth relative poses
    """
    preds, gts = [], []
    hidden = None

    for frames, poses_gt in tqdm(loader, desc="  inference", leave=True):
        frames = frames.to(device)
        poses_gt = poses_gt.to(device)

        if hidden is None:
            hidden = model.init_hidden(frames.size(0), device)
        else:
            hidden = tuple(
                h.detach()[:, : frames.size(0), :].contiguous() for h in hidden
            )

        pred, hidden = model(frames, hidden)
        preds.append(pred.cpu().numpy())
        gts.append(poses_gt.cpu().numpy())

    return np.concatenate(preds).reshape(-1, 6), np.concatenate(gts).reshape(-1, 6)


def plot_xyz_trajectories(
    gt_xyz: np.ndarray,
    pred_aligned: np.ndarray,
    seq_id: str,
    out_dir: Path,
) -> None:
    """Plot X, Y, Z position components over time for GT and prediction.

    Three sub-plots are produced:
      • X vs frame index
      • Y vs frame index
      • Z vs frame index
    Plus one extra bird's-eye-view (X-Z plane) subplot.
    """
    n_frames = len(gt_xyz)
    frame_idx = np.arange(n_frames)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Trajectory — Sequence {seq_id}  ({n_frames} frames)",
        fontsize=14,
        fontweight="bold",
    )

    labels = ["X (m)", "Y (m)", "Z (m)"]
    axis_map = [(0, 0), (0, 1), (1, 0)]  # subplot positions for X, Y, Z

    for dim, (row, col) in enumerate(axis_map):
        ax = axes[row][col]
        ax.plot(
            frame_idx,
            gt_xyz[:, dim],
            linestyle="--",
            color="steelblue",
            lw=1.5,
            label="Ground Truth",
        )
        ax.plot(
            frame_idx,
            pred_aligned[:, dim],
            linestyle="-",
            color="tomato",
            lw=1.5,
            label="Predicted (aligned)",
        )
        ax.set_xlabel("Frame index")
        ax.set_ylabel(labels[dim])
        ax.set_title(f"{labels[dim]} over time")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=9)

    # Bird's-eye view (X-Z plane)
    ax_bev = axes[1][1]
    ax_bev.plot(
        gt_xyz[:, 0],
        gt_xyz[:, 2],
        linestyle="--",
        color="steelblue",
        lw=1.5,
        label="Ground Truth",
    )
    ax_bev.plot(
        pred_aligned[:, 0],
        pred_aligned[:, 2],
        linestyle="-",
        color="tomato",
        lw=1.5,
        label="Predicted (aligned)",
    )
    ax_bev.set_xlabel("X (m)")
    ax_bev.set_ylabel("Z (m)")
    ax_bev.set_title("Bird's-Eye View (X–Z plane)")
    ax_bev.set_aspect("equal")
    ax_bev.grid(True, alpha=0.35)
    ax_bev.legend(fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"trajectory_seq{seq_id}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n  [saved] {out_path}")
    plt.show()
    plt.close(fig)


def main() -> None:
    parser = ArgumentParser(
        description="Evaluate a DeepVO model on a single KITTI sequence."
    )

    # --- sequence selection ---
    parser.add_argument(
        "--sequence",
        type=str,
        required=True,
        choices=VALID_SEQUENCES,
        metavar="SEQ",
        help=f"KITTI sequence ID to evaluate. Choices: {VALID_SEQUENCES}",
    )

    # --- model selection (two mutually exclusive ways) ---
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--model-name",
        type=str,
        help=(
            "Name of the model directory inside ./models/. "
            "The script expects a checkpoint at "
            "./models/<model-name>/<model-name>_best.pth"
        ),
    )
    model_group.add_argument(
        "--model-path",
        type=str,
        help="Explicit path to a .pth checkpoint file.",
    )

    # --- output ---
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Directory for saving the trajectory plot. "
            "Defaults to ./models/<model-name>/evals  (or ./evals if --model-path is used)."
        ),
    )

    # --- misc ---
    parser.add_argument(
        "--no-scale",
        action="store_true",
        help="Disable Umeyama scale correction during alignment/ATE (use for stereo/metric models).",
    )

    args = parser.parse_args()

    # Resolve checkpoint path
    if args.model_path:
        ckpt_path = args.model_path
        default_out = Path("./evals") / f"seq{args.sequence}"
    else:
        ckpt_path = f"./models/{args.model_name}/{args.model_name}_best.pth"
        default_out = Path("./models") / args.model_name / "evals"

    output_dir = Path(args.output_dir) if args.output_dir else default_out

    with_scale = not args.no_scale

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice       : {device}")
    print(f"Sequence     : {args.sequence}")
    print(f"Checkpoint   : {ckpt_path}")
    print(f"Output dir   : {output_dir}")
    print(f"Scale align  : {with_scale}\n")

    # Load model & data
    model = load_model(ckpt_path, device)
    loader = load_dataset(args.sequence)

    # Run inference
    print(f"Running inference on sequence {args.sequence}...")
    preds, gts = run_inference(model, loader, device)

    # Accumulate trajectories
    gt_xyz = accumulate_trajectory(gts)  # (N+1, 3)
    pred_xyz = accumulate_trajectory(preds)  # (N+1, 3)
    pred_aligned = align_trajectory(pred_xyz, gt_xyz, with_scale=with_scale)

    # Metrics
    print("\n" + "=" * 55)
    print(f"  Metrics — Sequence {args.sequence}")
    print("=" * 55)

    ate = compute_ate(preds, gts, with_scale=with_scale)
    rpe = compute_rpe(preds, gts)

    print_ate_report(ate, prefix=f"seq {args.sequence}")
    print_rpe_report(rpe, prefix=f"seq {args.sequence}")

    # Plot X, Y, Z trajectories
    plot_xyz_trajectories(
        gt_xyz=gt_xyz,
        pred_aligned=pred_aligned,
        seq_id=args.sequence,
        out_dir=output_dir,
    )


if __name__ == "__main__":
    main()
