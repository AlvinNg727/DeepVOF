import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from . import utils


class KITTIDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sequences: list[str],
        color: bool = False,  # if True, load color images instead of grayscale
        seq_len: int = 5,
        flow_dir: str | None = None,  # pass precomputed flow
        flow_only: bool = False,  # if True, only return flow and poses, no images
        img_size: tuple[int, int] = (192, 640),  # (H, W),
        stride: int | None = None,  # stride for sliding window
        mean: torch.Tensor | None = None,  # per-channel mean for normalization
        augment: bool = False,
    ) -> None:
        self.root_dir = root_dir
        self.sequences = sequences
        self.color = color
        self.seq_len = seq_len
        self.flow_dir = flow_dir
        self.flow_only = flow_only
        self.img_size = img_size
        self.stride = stride if stride is not None else max(1, seq_len // 2)
        self.mean = mean
        self.augment = augment

        self.samples = []  # list of sequnces and start idx (seq_id, start_idx)
        self.img_dirs = {}  # the img directory for each sequence
        self.abs_poses = {}  # the absolute poses for each sequence
        self.flow_file_ext = None  # Cache the flow file extension (.pt, .npz, or .npy)

        for seq_id in sequences:
            img_dir = os.path.join(root_dir, "sequences", seq_id, "image_2")
            pose_file = os.path.join(root_dir, "poses", f"{seq_id}.txt")

            self.img_dirs[seq_id] = img_dir
            poses = utils.load_poses(pose_file)  # (N, 4, 4)
            self.abs_poses[seq_id] = poses

            # Detect flow file extension once to avoid repeated os.path.exists() calls
            if self.flow_dir is not None and self.flow_file_ext is None:
                for ext in (".pt", ".npz", ".npy"):
                    test_flow_path = os.path.join(
                        self.flow_dir, seq_id, f"000000_000001{ext}"
                    )
                    if os.path.exists(test_flow_path):
                        self.flow_file_ext = ext
                        break
                if self.flow_file_ext is None:
                    self.flow_file_ext = ".pt"

            # sliding window
            for start_idx in range(0, len(poses) - seq_len, self.stride):
                self.samples.append((seq_id, start_idx))

    def __load_gray_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a single grayscale image as a tensor."""
        path = os.path.join(self.img_dirs[seq_id], f"{idx:06d}.png")
        img = decode_image(path, mode=ImageReadMode.RGB)
        img = v2.functional.rgb_to_grayscale(img)
        img = v2.Resize(
            size=self.img_size,
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        )(img)
        img = img.float() / 255.0  # (1, H, W), [0, 1]

        if self.mean is not None:
            img = img - self.mean[:, None, None]  # per-channel mean normalization

        return img

    def __load_color_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a single color image as a tensor."""
        path = os.path.join(self.img_dirs[seq_id], f"{idx:06d}.png")
        img = decode_image(path, mode=ImageReadMode.RGB)
        img = v2.Resize(
            size=self.img_size,
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        )(img)
        img = img.float() / 255.0  # (3, H, W), [0, 1]

        if self.mean is not None:
            img = img - self.mean[:, None, None]  # per-channel mean normalization

        return img

    def __load_flow_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a precomputed RAFT flow tensor from .pt, .npz, or .npy file."""
        file_ext = self.flow_file_ext or ".npz"
        flow_path = os.path.join(
            self.flow_dir, seq_id, f"{idx:06d}_{idx + 1:06d}{file_ext}"
        )

        if file_ext == ".pt":
            flow = torch.load(flow_path, map_location="cpu")
        elif file_ext == ".npz":
            flow = np.load(flow_path, mmap_mode="r")["flow"]
        else:
            flow = np.load(flow_path, mmap_mode="r")

        flow = torch.from_numpy(np.array(flow)).float()

        # Resize flow to match img_size while keeping displacement in pixel units.
        _, fh, fw = flow.shape
        if (fh, fw) != self.img_size:
            flow = v2.Resize(
                size=self.img_size,
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )(flow)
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
            frames = [v2.functional.horizontal_flip(f) for f in frames]

            # flip poses
            for p in poses:
                p[0] *= -1  # flip tx
                p[5] *= -1  # flip yaw

            # flip flows
            if flows is not None:
                flipped = []
                for flow in flows:
                    flow = v2.functional.horizontal_flip(flow)
                    flow[0] *= -1  # flip x flow
                    flipped.append(flow)
                flows = flipped

        # Crop with 50% chance
        if torch.rand(1).item() < 0.5:
            # TODO: Implement random cropping that is consistent across frames, poses, and flows
            ...

        # Color jitter with 50% chance (only on frames, not flows or poses)
        if not self.flow_only and self.color:
            if torch.rand(1).item() < 0.5:
                frames = [
                    v2.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                    )(f)
                    for f in frames
                ]

        # Noise addition with 25% chance (only on frames, not flows or poses)
        if torch.rand(1).item() < 0.25:
            frames = [v2.GaussianNoise()(f) for f in frames]  # Add small Gaussian noise

        return frames, poses, flows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        seq_id, start_idx = self.samples[idx]
        abs_poses = self.abs_poses[seq_id][start_idx : start_idx + self.seq_len + 1]

        # load frames
        if not self.flow_only:
            frames = [
                self.__load_gray_img(seq_id, start_idx + i)
                if not self.color
                else self.__load_color_img(seq_id, start_idx + i)
                for i in range(self.seq_len + 1)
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
            if self.flow_only:
                pair = torch.empty(0)  # dummy tensor since we won't use frames
            else:
                pair = torch.cat([frames[i], frames[i + 1]], dim=0)  # (2, H, W)

            if flows is not None:
                pair = torch.cat([pair, flows[i]], dim=0)  # (4, H, W)
            frame_pairs.append(pair)

        return torch.stack(frame_pairs), torch.from_numpy(
            np.stack(rel_poses)
        ).float()  # (seq_len, 2or4, H, W), (seq_len, 6)


class CityscapesDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        sequences: list[str],
        color: bool = False,  # if True, load color images instead of grayscale
        seq_len: int = 5,
        flow_dir: str | None = None,  # pass precomputed flow
        flow_only: bool = False,  # if True, only return flow and poses, no images
        img_size: tuple[int, int] = (192, 640),  # (H, W),
        stride: int | None = None,  # stride for sliding window
        mean: torch.Tensor | None = None,  # per-channel mean for normalization
        augment: bool = False,
    ) -> None:
        self.root_dir = root_dir
        self.sequences = sequences
        self.color = color
        self.seq_len = seq_len
        self.flow_dir = flow_dir
        self.flow_only = flow_only
        self.img_size = img_size
        self.stride = stride if stride is not None else max(1, seq_len // 2)
        self.mean = mean
        self.augment = augment

        self.samples = []  # list of sequnces and start idx (seq_id, start_idx)
        self.img_dirs = {}  # the img directory for each sequence
        self.abs_poses = {}  # the absolute poses for each sequence
        self.flow_file_ext = None  # Cache the flow file extension (.pt, .npz, or .npy)

        for seq_id in sequences:
            img_dir = os.path.join(root_dir, "frankfurt", seq_id, "sequence")
            pose_file = os.path.join(root_dir, "frankfurt", seq_id, "poses.txt")

            self.img_dirs[seq_id] = img_dir
            poses = utils.load_poses(pose_file)  # (N, 4, 4)
            self.abs_poses[seq_id] = poses

            # Detect flow file extension once to avoid repeated os.path.exists() calls
            if self.flow_dir is not None and self.flow_file_ext is None:
                for ext in (".pt", ".npz", ".npy"):
                    test_flow_path = os.path.join(
                        self.flow_dir, seq_id, f"000000_000001{ext}"
                    )
                    if os.path.exists(test_flow_path):
                        self.flow_file_ext = ext
                        break
                if self.flow_file_ext is None:
                    self.flow_file_ext = ".pt"

            # sliding window
            for start_idx in range(0, len(poses) - seq_len, self.stride):
                self.samples.append((seq_id, start_idx))

    def __load_gray_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a single grayscale image as a tensor."""
        path = os.path.join(self.img_dirs[seq_id], f"{idx:06d}.png")
        img = decode_image(path, mode=ImageReadMode.RGB)
        img = v2.functional.rgb_to_grayscale(img)
        img = v2.Resize(
            size=self.img_size,
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        )(img)
        img = img.float() / 255.0  # (1, H, W), [0, 1]

        if self.mean is not None:
            img = img - self.mean[:, None, None]  # per-channel mean normalization

        return img

    def __load_color_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a single color image as a tensor."""
        path = os.path.join(self.img_dirs[seq_id], f"{idx:06d}.png")
        img = decode_image(path, mode=ImageReadMode.RGB)
        img = v2.Resize(
            size=self.img_size,
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        )(img)
        img = img.float() / 255.0  # (3, H, W), [0, 1]

        if self.mean is not None:
            img = img - self.mean[:, None, None]  # per-channel mean normalization

        return img

    def __load_flow_img(self, seq_id: str, idx: int) -> torch.Tensor:
        """Load a precomputed RAFT flow tensor from .pt, .npz, or .npy file."""
        file_ext = self.flow_file_ext or ".npz"
        flow_path = os.path.join(
            self.flow_dir, seq_id, f"{idx:06d}_{idx + 1:06d}{file_ext}"
        )

        if file_ext == ".pt":
            flow = torch.load(flow_path, map_location="cpu")
        elif file_ext == ".npz":
            flow = np.load(flow_path, mmap_mode="r")["flow"]
        else:
            flow = np.load(flow_path, mmap_mode="r")

        flow = torch.from_numpy(np.array(flow)).float()

        # Resize flow to match img_size while keeping displacement in pixel units.
        _, fh, fw = flow.shape
        if (fh, fw) != self.img_size:
            flow = v2.Resize(
                size=self.img_size,
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            )(flow)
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
            frames = [v2.functional.horizontal_flip(f) for f in frames]

            # flip poses
            for p in poses:
                p[0] *= -1  # flip tx
                p[5] *= -1  # flip yaw

            # flip flows
            if flows is not None:
                flipped = []
                for flow in flows:
                    flow = v2.functional.horizontal_flip(flow)
                    flow[0] *= -1  # flip x flow
                    flipped.append(flow)
                flows = flipped

        # Crop with 50% chance
        if torch.rand(1).item() < 0.5:
            # TODO: Implement random cropping that is consistent across frames, poses, and flows
            ...

        # Color jitter with 50% chance (only on frames, not flows or poses)
        if not self.flow_only and self.color:
            if torch.rand(1).item() < 0.5:
                frames = [
                    v2.ColorJitter(
                        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
                    )(f)
                    for f in frames
                ]

        # Noise addition with 25% chance (only on frames, not flows or poses)
        if torch.rand(1).item() < 0.25:
            frames = [v2.GaussianNoise()(f) for f in frames]  # Add small Gaussian noise

        return frames, poses, flows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        seq_id, start_idx = self.samples[idx]
        abs_poses = self.abs_poses[seq_id][start_idx : start_idx + self.seq_len + 1]

        # load frames
        if not self.flow_only:
            frames = [
                self.__load_gray_img(seq_id, start_idx + i)
                if not self.color
                else self.__load_color_img(seq_id, start_idx + i)
                for i in range(self.seq_len + 1)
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
            if self.flow_only:
                pair = torch.empty(0)  # dummy tensor since we won't use frames
            else:
                pair = torch.cat([frames[i], frames[i + 1]], dim=0)  # (2, H, W)

            if flows is not None:
                pair = torch.cat([pair, flows[i]], dim=0)  # (4, H, W)
            frame_pairs.append(pair)

        return torch.stack(frame_pairs), torch.from_numpy(
            np.stack(rel_poses)
        ).float()  # (seq_len, 2or4, H, W), (seq_len, 6)
