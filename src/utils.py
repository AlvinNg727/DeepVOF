import csv
import os

import numpy as np


class Logger:
    FIELDS = ["epoch", "train_loss", "val_loss", "val_ate", "lr", "loss_scale"]

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, "log.csv")

        self.__file = open(self.path, "a", newline="")
        self.__writer = csv.DictWriter(self.__file, fieldnames=self.FIELDS)

        self.__writer.writeheader()
        self.__file.flush()

    def __del__(self):
        self.__file.close()

    def log(self, **kwargs) -> None:
        self.__writer.writerow({k: kwargs.get(k, "") for k in self.FIELDS})
        self.__file.flush()


def load_poses(pose_file: str) -> np.ndarray:
    """
    Load KITTI poses from .txt file and convert to (N, 4, 4) SE(3) matrices.
    """
    data = np.loadtxt(pose_file)
    N = data.shape[0]
    pose = np.tile(np.eye(4, dtype=np.float64), (N, 1, 1))  # (N, 4, 4)
    pose[:, :3, :] = data.reshape(N, 3, 4)
    return pose


def relative_poses(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
    """
    Computes the relative poses from T1 to T2.
    Returns [tx, ty, tz, roll, pitch, yaw] in the camera frame (x-right, y-down, z-forward).
    """
    T_rel = np.linalg.inv(T1) @ T2
    t = T_rel[:3, 3]
    r = rot_to_euler(T_rel[:3, :3])
    return np.concatenate([t, r]).astype(np.float32)


def rot_to_euler(R: np.ndarray) -> np.ndarray:
    """
    Rotation matrix → Euler angles [roll, pitch, yaw] (ZYX convention).
    Camera frame: x-right, y-down, z-forward (KITTI standard).
    """
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)
