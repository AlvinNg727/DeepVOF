import os

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image

from . import utils


class KITTIDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sequences: list[str],
        seq_len: int = 5,
        flow_dir: str | None = None,  # pass precomputed flow
        img_size: tuple[int, int] = (192, 640),  # (H, W)
        augment: bool = False,
    ) -> None:
        self.root_dir = root_dir
        self.sequences = sequences
        self.seq_len = seq_len
        self.flow_dir = flow_dir
        self.img_size = img_size
        self.augment = augment

        self.samples = []  # list of sequnces and start idx (seq_id, start_idx)
        self.img_dirs = {}  # the img directory for each sequence
        self.abs_poses = {}  # the absolute poses for each sequence

        for seq_id in sequences:
            img_dir = os.path.join(root_dir, "sequences", seq_id, "image_2")
            pose_file = os.path.join(root_dir, "poses", f"{seq_id}.txt")

            self.img_dirs[seq_id] = img_dir
            poses = utils.load_poses(pose_file)  # (N, 4, 4)
            self.abs_poses[seq_id] = poses

            # sliding window
            for start_idx in range(len(poses) - seq_len):
                self.samples.append((seq_id, start_idx))

    def __load_gray_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a single grayscale image as a tensor."""
        path = os.path.join(self.img_dirs[seq_id], f"{idx:06d}.png")
        img = decode_image(path, mode=ImageReadMode.RGB)
        img = TF.rgb_to_grayscale(img)
        img = TF.resize(
            img,
            size=self.img_size,
            interpolation=TF.InterpolationMode.BILINEAR,
            antialias=True,
        )

        return img.float() / 255.0  # (1, H, W), [0, 1]

    def __load_flow_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a precomputed RAFT flow tensor from .npz or .npy file."""
        npz_path = os.path.join(self.flow_dir, seq_id, f"{idx:06d}_{idx + 1:06d}.npz")
        npy_path = os.path.join(self.flow_dir, seq_id, f"{idx:06d}_{idx + 1:06d}.npy")

        if os.path.exists(npz_path):
            flow = np.load(npz_path)["flow"]
        else:
            flow = np.load(npy_path)

        flow = torch.from_numpy(flow).float()

        # Resize flow to match img_size while keeping displacement in pixel units.
        _, fh, fw = flow.shape
        if (fh, fw) != self.img_size:
            flow = TF.resize(
                flow,
                size=self.img_size,
                interpolation=TF.InterpolationMode.BILINEAR,
                antialias=True,
            )
            flow[0] *= self.img_size[1] / fw  # scale x flow
            flow[1] *= self.img_size[0] / fh  # scale y flow

        # Normalize flow for scale invariance across different image resolutions.
        h, w = flow.shape[-2:]
        flow[0] /= w
        flow[1] /= h

        return flow

    def __apply_augmentation(
        self,
        frames: list[torch.Tensor],
        poses: list[np.ndarray],
        flows: list[torch.Tensor] | None,
    ) -> tuple[list[torch.Tensor], list[np.ndarray], list[torch.Tensor] | None]:
        """Apply data augmentation across all frames."""
        # Horizontal flip with 50% chance
        if torch.rand(1).item() < 0.5:
            frames = [TF.hflip(f) for f in frames]

            # flip poses
            for p in poses:
                p[0] *= -1  # flip tx
                p[5] *= -1  # flip yaw

            # flip flows
            if flows is not None:
                flipped = []
                for flow in flows:
                    flow = TF.hflip(flow)
                    flow[0] *= -1  # flip x flow
                    flipped.append(flow)
                flows = flipped

        return frames, poses, flows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        seq_id, start_idx = self.samples[idx]
        abs_poses = self.abs_poses[seq_id][start_idx : start_idx + self.seq_len + 1]

        # load frames
        frames = [
            self.__load_gray_img(seq_id, start_idx + i) for i in range(self.seq_len + 1)
        ]

        # load relative poses
        rel_poses = [
            utils.relative_poses(abs_poses[i], abs_poses[i + 1])
            for i in range(self.seq_len)
        ]

        # load flows if available
        flows = None
        if self.flow_dir is not None:
            flows = [
                self.__load_flow_img(seq_id, start_idx + i) for i in range(self.seq_len)
            ]

        # apply augmentation
        if self.augment:
            frames, rel_poses, flows = self.__apply_augmentation(
                frames, rel_poses, flows
            )

        # stack frames
        frame_pairs = []
        for i in range(self.seq_len):
            pair = torch.cat([frames[i], frames[i + 1]], dim=0)  # (2, H, W)
            if flows is not None:
                pair = torch.cat([pair, flows[i]], dim=0)  # (4, H, W)
            frame_pairs.append(pair)

        return {
            "frames": torch.stack(frame_pairs),
            "poses": torch.from_numpy(np.stack(rel_poses)).float(),
        }  # (seq_len, 2or4, H, W), (seq_len, 6)
