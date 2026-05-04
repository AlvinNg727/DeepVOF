import os
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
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
    batch_size: int,
) -> None:
    img_dir = os.path.join(seq_dir, "image_2")
    frame_count = len(os.listdir(img_dir))

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=False)

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as pool:
        for start_idx in tqdm(
            range(0, frame_count - 1, batch_size),
            desc=f"Processing sequence {os.path.basename(seq_dir)}",
        ):
            end_idx = min(start_idx + batch_size, frame_count - 1)
            batch_frames_1 = []
            batch_frames_2 = []

            for idx in range(start_idx, end_idx):
                batch_frames_1.append(
                    load_frame(os.path.join(img_dir, f"{idx:06d}.png"), img_size)
                )
                batch_frames_2.append(
                    load_frame(os.path.join(img_dir, f"{idx + 1:06d}.png"), img_size)
                )

            img1 = torch.stack(batch_frames_1).to(device, non_blocking=True)
            img2 = torch.stack(batch_frames_2).to(device, non_blocking=True)
            img1, img2 = preprocess(img1, img2)

            use_amp = device.type == "cuda"
            with torch.autocast(device_type=device.type, enabled=use_amp):
                flows = model(img1, img2)[-1]  # (B, 2, H, W)

            flows = flows.float().cpu().numpy()

            if device.type == "cuda":
                torch.cuda.empty_cache()

            for offset, idx in enumerate(range(start_idx, end_idx)):
                out_path = os.path.join(output_dir, f"{idx:06d}_{idx + 1:06d}.npz")
                arr = flows[offset]
                pool.submit(np.savez_compressed, out_path, flow=arr)

    print(
        f"{len(os.listdir(img_dir)) - 1} frame pairs processed. Saved to {output_dir}."
    )


def preprocess_all(
    kitti_root: str,
    output_dir: str,
    img_size: tuple[int, int],
    batch_size: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model, preprocess = load_model(device)

    output_name = f"raft_flow_{datetime.now():%Y%m%d_%H%M%S}"

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.join(output_dir, output_name)
    os.makedirs(output_dir, exist_ok=False)

    for seq in TRAINING_SEQUENCES + VALIDATION_SEQUENCES:
        seq_dir = os.path.join(kitti_root, "sequences", seq)
        out_dir = os.path.join(output_dir, seq)

        preprocess_sequence(
            seq_dir,
            out_dir,
            model,
            preprocess,
            device,
            img_size,
            batch_size,
        )

    print(f"All sequences processed. Preprocessed flow saved to {output_dir}.")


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
        default="./data/preprocessed_flow",
        help="Directory to save compressed preprocessed flow .npz files.",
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
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of frame pairs to process per RAFT forward pass.",
    )
    args = parser.parse_args()

    preprocess_all(
        kitti_root=args.kitti_root,
        output_dir=args.output_dir,
        img_size=(args.height, args.width),
        batch_size=args.batch_size,
    )
