import os
from argparse import ArgumentParser
from datetime import datetime

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.io import ImageReadMode, decode_image
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from tqdm import tqdm

TRAINING_SEQUENCES = ["00", "02", "04", "06", "08", "09", "10"]
VALIDATION_SEQUENCES = ["03", "05", "07"]


def load_model(device: torch.device) -> tuple[torch.nn.Module, callable]:
    weights = Raft_Large_Weights.DEFAULT
    model = raft_large(weights=weights, progress=True).to(device)
    model = model.eval()
    preprocess = weights.transforms()
    return model, preprocess


def load_frame(path: str, img_size: tuple[int, int]) -> torch.Tensor:
    img = decode_image(path, mode=ImageReadMode.RGB)
    img = TF.resize(
        img, size=img_size, interpolation=TF.InterpolationMode.BILINEAR, antialias=True
    )
    return img


@torch.no_grad()
def compute_flow(
    model: torch.nn.Module,
    img1: torch.Tensor,
    img2: torch.Tensor,
    preprocess: callable,
    device: torch.device,
) -> torch.Tensor:
    img1, img2 = preprocess(img1, img2)
    img1 = img1.unsqueeze(0).to(device)
    img2 = img2.unsqueeze(0).to(device)
    flow = model(img1, img2)  # (1, 2, H, W)
    return flow[-1].squeeze(0).cpu()  # (2, H, W)


def preprocess_sequence(
    seq_dir: str,
    output_dir: str,
    model: torch.nn.Module,
    preprocess: callable,
    device: torch.device,
    img_size: tuple[int, int],
) -> None:
    img_dir = os.path.join(seq_dir, "image_02", "data")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=False)

    for idx in tqdm(
        range(len(os.listdir(img_dir)) - 1),
        desc=f"Processing sequence {os.path.basename(seq_dir)}",
    ):
        frame_1 = load_frame(os.path.join(img_dir, f"{idx:06d}.png"), img_size)
        frame_2 = load_frame(os.path.join(img_dir, f"{idx + 1:06d}.png"), img_size)

        flow = compute_flow(model, frame_1, frame_2, preprocess, device)

        out_path = os.path.join(output_dir, f"{idx:06d}_{idx + 1:06d}.npy")

        np.save(out_path, flow.numpy())

    print(
        f"{len(os.listdir(img_dir)) - 1} frame pairs processed. Saved to {output_dir}."
    )


def preprocess_all(
    kitti_root: str,
    output_dir: str,
    img_size: tuple[int, int],
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = load_model(device)

    output_name = f"raft_flow_{datetime.now():%Y%m%d_%H%M%S}"

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.join(output_dir, output_name)
    os.makedirs(output_dir, exist_ok=False)

    for seq in TRAINING_SEQUENCES + VALIDATION_SEQUENCES:
        seq_dir = os.path.join(kitti_root, "sequences", seq)
        out_dir = os.path.join(output_dir, seq)

        preprocess_sequence(seq_dir, out_dir, model, preprocess, device, img_size)

    print(f"All sequences processed. Precomputed flow saved to {output_dir}.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--kitti-root",
        type=str,
        default="./data/dataset/kitti/dataset",
        help="Path to KITTI dataset root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/precomputed_flow",
        help="Directory to save precomputed flow .npy files.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=192,
        help="Height to resize images to for RAFT input.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Width to resize images to for RAFT input.",
    )
    args = parser.parse_args()

    preprocess_all(
        kitti_root=args.kitti_root,
        output_dir=args.output_dir,
        img_size=(args.height, args.width),
    )
