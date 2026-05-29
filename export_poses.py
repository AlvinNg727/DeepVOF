import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CityscapesDataset, KITTIDataset
from src.models import DeepVOF, NewDeepVO
from src.utils import accumulate_trajectory_se3

# ALL_SEQUENCES = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]
ALL_SEQUENCES = ["0", "1"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_dataset(seq_id: str) -> DataLoader:
    # dataset = KITTIDataset(
    #     root_dir="./data/dataset/kitti/dataset",
    #     sequences=[seq_id],
    #     # color=False,
    #     seq_len=1,
    #     flow_dir="./data/preprocessed_flow/raft_flow_20260505_154500",
    #     flow_only=True,
    #     img_size=(192, 640),
    #     stride=1,
    #     augment=False,
    # )
    # dataset = KITTIDataset(
    #     root_dir="./data/dataset/kitti/dataset",
    #     sequences=[seq_id],
    #     color=False,
    #     seq_len=1,
    #     flow_dir="./data/preprocessed_flow/raft_flow_20260505_154500",
    #     flow_only=False,
    #     img_size=(192, 640),
    #     stride=1,
    #     augment=False,
    # )
    dataset = CityscapesDataset(
        root_dir="./data/dataset/cityscapes/city",
        sequences=[seq_id],
        color=True,
        seq_len=1,
        flow_dir="./data/preprocessed_flow/raft_flow_20260511_072136/frankfurt",
        flow_only=False,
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
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = NewDeepVO(in_channels=8, input_res=(192, 640))
    # model = DeepVOF(in_channels=2, input_res=(192, 640))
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
) -> np.ndarray:
    """Return (N, 6) predicted relative poses for the sequence."""
    preds = []
    hidden = None

    for frames, _ in tqdm(loader, desc="  inference", leave=True):
        frames = frames.to(device)

        if hidden is None:
            hidden = model.init_hidden(frames.size(0), device)
        else:
            hidden = tuple(
                h.detach()[:, : frames.size(0), :].contiguous() for h in hidden
            )

        pred, hidden = model(frames, hidden)
        preds.append(pred.cpu().numpy())

    return np.concatenate(preds).reshape(-1, 6)


def save_kitti_poses(poses_se3: np.ndarray, out_path: Path) -> None:
    """Write absolute SE(3) poses to *out_path* in KITTI format.

    Each row contains the 12 elements of the upper 3×4 part of the 4×4
    transformation matrix, space-separated:
        T00 T01 T02 T03 T10 T11 T12 T13 T20 T21 T22 T23

    Args:
        poses_se3 : (N, 4, 4) absolute pose matrices.
        out_path  : destination .txt file.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for T in poses_se3:
            # Flatten top-3 rows → 12 values
            row = T[:3, :].flatten()
            f.write(" ".join(f"{v:.6e}" for v in row) + "\n")
    print(f"  [saved] {out_path}  ({len(poses_se3)} poses)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = ArgumentParser(
        description="Export predicted KITTI poses for use with kitti-odom-eval."
    )

    # --- sequence selection ---
    parser.add_argument(
        "--sequences",
        nargs="+",
        choices=ALL_SEQUENCES,
        default=ALL_SEQUENCES,
        metavar="SEQ",
        help=(
            "Sequence IDs to evaluate (e.g. --sequences 00 05 09). "
            f"Defaults to all sequences: {ALL_SEQUENCES}."
        ),
    )

    # --- model selection ---
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        "--model-name",
        type=str,
        help=(
            "Model directory name inside ./models/. "
            "Checkpoint resolved as ./models/<name>/<name>_best.pth"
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
            "Directory to write <seq_id>.txt files into. "
            "Defaults to ./results/<model-name>  (or ./results/exported if --model-path used)."
        ),
    )

    args = parser.parse_args()

    if args.model_path:
        ckpt_path = args.model_path
        model_tag = "exported"
    else:
        ckpt_path = f"./models/{args.model_name}/{args.model_name}_best.pth"
        model_tag = args.model_name

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("./results/Cityscapes") / model_tag
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice     : {device}")
    print(f"Sequences  : {args.sequences}")
    print(f"Checkpoint : {ckpt_path}")
    print(f"Output dir : {output_dir}\n")

    model = load_model(ckpt_path, device)

    for seq_id in args.sequences:
        print(f"\n--- Sequence {seq_id} ---")
        loader = load_dataset(seq_id)
        rel_preds = run_inference(model, loader, device)  # (N, 6)

        # Accumulate relative poses → absolute SE(3) matrices (N+1, 4, 4)
        abs_poses = accumulate_trajectory_se3(rel_preds)

        # Save in KITTI format
        out_path = output_dir / f"{seq_id}.txt"
        save_kitti_poses(abs_poses, out_path)

    print(f"\nDone. Evaluate with:")
    print(f"  python eval_odom.py --result {output_dir} --align 7dof")
    if len(args.sequences) == 1:
        print(
            f"  python eval_odom.py --result {output_dir} --align 7dof --seqs {int(args.sequences[0])}"
        )


if __name__ == "__main__":
    main()
