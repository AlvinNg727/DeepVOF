import csv
import os
from typing import NamedTuple

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2
from tqdm import tqdm


class ATEResult(NamedTuple):
    """ATE result bundle."""

    trans_ate: float  # RMSE of per-frame translation errors (metres)
    rot_ate: float  # RMSE of per-frame rotation errors (degrees)


class RPEResult(NamedTuple):
    """RPE result bundle."""

    lengths: list[float]  # Evaluated sub-sequence lengths (m)
    trans_errors: list[float]  # Mean translation drift (%) per length
    rot_errors: list[float]  # Mean rotation drift (deg/m) per length
    trans_drift_mean: float  # Average translation drift across lengths (%)
    rot_drift_mean: float  # Average rotation drift across lengths (deg/m)


class Logger:
    FIELDS = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_ate",
        "lr",
        "loss_scale",
        "t_weight",
        "r_weight",
    ]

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


def pose_to_se3(pose: np.ndarray) -> np.ndarray:
    """
    Convert [tx, ty, tz, roll, pitch, yaw] to a 4x4 SE(3) transformation matrix.
    """
    pose = np.asarray(pose, dtype=np.float64)
    t = pose[:3]
    # `rot_to_euler` uses the ZYX (yaw-pitch-roll) convention and returns
    # angles as [roll, pitch, yaw]. Reconstruct the rotation using the
    # same convention: Rotation.from_euler('zyx', [yaw, pitch, roll]).
    angles = np.asarray(pose[3:], dtype=np.float64)
    r = Rotation.from_euler("zyx", angles[::-1], degrees=False).as_matrix()

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r
    T[:3, 3] = t
    return T


def accumulate_trajectory(rel_poses: np.ndarray) -> np.ndarray:
    """
    Accumulate N relative poses into N+1 absolute XYZ positions.
    """
    rel_poses = np.asarray(rel_poses, dtype=np.float64)
    n = len(rel_poses)

    positions = np.empty((n + 1, 3), dtype=np.float64)
    P = np.eye(4, dtype=np.float64)
    positions[0] = P[:3, 3]

    for i, pose in enumerate(rel_poses):
        P = P @ pose_to_se3(pose)
        positions[i + 1] = P[:3, 3]

    return positions


def accumulate_trajectory_se3(rel_poses: np.ndarray) -> np.ndarray:
    """
    Accumulate N relative poses into N+1 absolute SE(3) matrices.
    """
    rel_poses = np.asarray(rel_poses, dtype=np.float64)
    n = len(rel_poses)

    poses_abs = np.empty((n + 1, 4, 4), dtype=np.float64)
    P = np.eye(4, dtype=np.float64)
    poses_abs[0] = P

    for i, pose in enumerate(rel_poses):
        P = P @ pose_to_se3(pose)
        poses_abs[i + 1] = P

    return poses_abs


def umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    with_scale: bool = True,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Closed-form Umeyama similarity transformation.

    Finds (R, s, t) that minimise:
        sum_i  ||dst_i − (s · R · src_i + t)||²

    Reference: Umeyama, S. (1991). Least-squares estimation of transformation
    parameters between two point patterns. *IEEE TPAMI*, 13(4), 376–380.

    Args:
        src:        (N, D) source trajectory (typically predicted).
        dst:        (N, D) destination trajectory (typically ground truth).
        with_scale: If True, solve for scale; otherwise fix s = 1.

    Returns:
        R: (D, D) rotation matrix.
        s: scalar scale factor (1.0 when *with_scale* is False).
        t: (D,) translation vector.

    The aligned source trajectory is:  s · (src @ R.T) + t
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    assert src.shape == dst.shape, "src and dst must have identical shapes"

    N, D = src.shape

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)

    src_c = src - mu_src
    dst_c = dst - mu_dst

    # Variance of source (needed for scale)
    var_src = np.mean(np.sum(src_c**2, axis=1))

    # Cross-covariance
    Sigma = (dst_c.T @ src_c) / N

    if not np.isfinite(Sigma).all() or np.allclose(Sigma, 0):
        # Degenerate case: return identity alignment
        R = np.eye(D, dtype=np.float64)
        s = 1.0
        t = mu_dst - mu_src
        return R, s, t

    try:
        U, S_vals, Vt = np.linalg.svd(Sigma)
    except np.linalg.LinAlgError:
        R = np.eye(D, dtype=np.float64)
        s = 1.0
        t = mu_dst - mu_src
        return R, s, t

    # Correction vector to ensure det(R) = +1 (proper rotation, not reflection)
    d = np.ones(D, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        d[D - 1] = -1.0

    R = U @ np.diag(d) @ Vt

    if with_scale and var_src > 0.0:
        s = float(np.dot(S_vals, d) / var_src)
    else:
        s = 1.0

    t = mu_dst - s * (R @ mu_src)

    return R, s, t


def align_trajectory(
    pred_traj: np.ndarray,
    gt_traj: np.ndarray,
    with_scale: bool = True,
) -> np.ndarray:
    """Align a predicted trajectory to ground truth via Umeyama.

    Args:
        pred_traj:  (N, 3) predicted positions.
        gt_traj:    (N, 3) ground-truth positions.
        with_scale: Whether to correct monocular scale ambiguity.

    Returns:
        aligned: (N, 3) aligned predicted trajectory.
    """
    R, s, t = umeyama_alignment(pred_traj, gt_traj, with_scale=with_scale)
    return s * (pred_traj @ R.T) + t


def geodesic_angle_deg(R: np.ndarray) -> float:
    """Geodesic rotation angle of a rotation matrix R (degrees).

    Uses the identity:  angle = arccos((trace(R) - 1) / 2)
    """
    cos_val = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def relative_se3(T_start: np.ndarray, T_end: np.ndarray) -> np.ndarray:
    """Relative SE(3):  T_start^{-1} @ T_end."""
    return np.linalg.inv(T_start) @ T_end


def compute_ate(
    pred_poses: np.ndarray,
    gt_poses: np.ndarray,
    with_scale: bool = True,
) -> ATEResult:
    """Compute Absolute Trajectory Error (ATE) after Umeyama alignment.

    Procedure
    ---------
    1. Accumulate relative poses -> absolute SE(3) trajectories.
    2. Align predicted XYZ positions to GT with Umeyama (handles monocular
       scale ambiguity when *with_scale=True*).
    3. Translation ATE = RMSE of per-frame Euclidean distances.
    4. Rotation ATE = RMSE of per-frame geodesic angles between absolute
       rotation matrices (no alignment applied to rotations).

    Args:
        pred_poses: (N, 6) predicted relative poses [tx,ty,tz,rx,ry,rz].
        gt_poses:   (N, 6) ground-truth relative poses.
        with_scale: Apply Umeyama scale correction (recommended for mono-VO).

    Returns:
        ATEResult(trans_ate [m], rot_ate [deg])
    """
    pred_se3 = accumulate_trajectory_se3(pred_poses)  # (N+1, 4, 4)
    gt_se3 = accumulate_trajectory_se3(gt_poses)  # (N+1, 4, 4)

    pred_xyz = pred_se3[:, :3, 3]  # (N+1, 3)
    gt_xyz = gt_se3[:, :3, 3]  # (N+1, 3)

    # --- Translation ATE ---------------------------------------------------
    pred_aligned = align_trajectory(pred_xyz, gt_xyz, with_scale=with_scale)
    trans_errors = np.linalg.norm(pred_aligned - gt_xyz, axis=1)  # (N+1,)
    trans_ate = float(np.sqrt(np.mean(trans_errors**2)))

    # --- Rotation ATE -------------------------------------------------------
    # Geodesic error at each frame: angle between R_pred and R_gt
    rot_errors_deg = np.array(
        [
            geodesic_angle_deg(gt_se3[i, :3, :3].T @ pred_se3[i, :3, :3])
            for i in range(len(pred_se3))
        ],
        dtype=np.float64,
    )
    rot_ate = float(np.sqrt(np.mean(rot_errors_deg**2)))

    return ATEResult(trans_ate=trans_ate, rot_ate=rot_ate)


def compute_rpe(
    pred_poses: np.ndarray,
    gt_poses: np.ndarray,
    lengths: list[float] | None = None,
    step_size: int = 1,
) -> RPEResult:
    """Compute Relative Pose Error (RPE) over fixed sub-sequence lengths.

    Follows the official KITTI odometry evaluation protocol (Geiger et al.,
    2012).  For each starting frame *i* and each target length *L*:

    1. Find the end frame *j* such that the GT path length from *i* to *j*
       is closest to *L* metres.
    2. Compute the relative SE(3) for both predicted and GT trajectories:
           Q = T_i^{-1} @ T_j
    3. Compute the error matrix:  E = Q_gt^{-1} @ Q_pred
    4. Translation drift (%) = ||E[:3, 3]|| / actual_length * 100
    5. Rotation drift (deg/m) = geodesic_angle(E[:3, :3]) / actual_length

    Args:
        pred_poses: (N, 6) predicted relative poses.
        gt_poses:   (N, 6) ground-truth relative poses.
        lengths:    Sub-sequence lengths in metres.
                    Default: [100, 200, 300, 400, 500, 600, 700, 800] (KITTI).
        step_size:  Stride over starting frames (1 = every frame, 10 = every
                    10th frame, etc.).  Larger values trade accuracy for speed.

    Returns:
        RPEResult with per-length and mean drift statistics.
    """
    if lengths is None:
        lengths = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0]

    pred_se3 = accumulate_trajectory_se3(pred_poses)  # (N+1, 4, 4)
    gt_se3 = accumulate_trajectory_se3(gt_poses)  # (N+1, 4, 4)
    N = len(pred_se3)  # number of absolute poses

    # Pre-compute cumulative path length along the GT trajectory
    gt_xyz = gt_se3[:, :3, 3]  # (N, 3)
    cum_dist = np.zeros(N, dtype=np.float64)
    for i in range(1, N):
        cum_dist[i] = cum_dist[i - 1] + np.linalg.norm(gt_xyz[i] - gt_xyz[i - 1])

    # Buckets for accumulating per-frame errors at each target length
    trans_bucket: dict[float, list[float]] = {L: [] for L in lengths}
    rot_bucket: dict[float, list[float]] = {L: [] for L in lengths}

    for start in range(0, N, step_size):
        for L in lengths:
            target = cum_dist[start] + L
            if target > cum_dist[-1]:
                continue  # trajectory too short for this sub-sequence length

            # Find the nearest frame index along the GT path
            end = int(np.searchsorted(cum_dist, target, side="left"))
            end = min(end, N - 1)

            actual_len = cum_dist[end] - cum_dist[start]
            if actual_len <= 0.0:
                continue

            # Relative SE(3) over the sub-sequence
            Q_pred = relative_se3(pred_se3[start], pred_se3[end])
            Q_gt = relative_se3(gt_se3[start], gt_se3[end])

            # Error: E = Q_gt^{-1} @ Q_pred
            E = relative_se3(Q_gt, Q_pred)

            t_err = float(np.linalg.norm(E[:3, 3]))
            r_err = geodesic_angle_deg(E[:3, :3])

            trans_bucket[L].append((t_err / actual_len) * 100.0)
            rot_bucket[L].append(r_err / actual_len)

    # Aggregate per length
    trans_per_length: list[float] = []
    rot_per_length: list[float] = []

    for L in lengths:
        t_vals = trans_bucket[L]
        r_vals = rot_bucket[L]
        trans_per_length.append(float(np.mean(t_vals)) if t_vals else float("nan"))
        rot_per_length.append(float(np.mean(r_vals)) if r_vals else float("nan"))

    valid_t = [v for v in trans_per_length if not np.isnan(v)]
    valid_r = [v for v in rot_per_length if not np.isnan(v)]

    return RPEResult(
        lengths=lengths,
        trans_errors=trans_per_length,
        rot_errors=rot_per_length,
        trans_drift_mean=float(np.mean(valid_t)) if valid_t else float("nan"),
        rot_drift_mean=float(np.mean(valid_r)) if valid_r else float("nan"),
    )


def print_ate_report(result: ATEResult, prefix: str = "") -> None:
    """Print a compact ATE summary."""
    tag = f"[{prefix}] " if prefix else ""
    tqdm.write(f"{tag}ATE  Translation : {result.trans_ate:.4f} m")
    tqdm.write(f"{tag}ATE  Rotation    : {result.rot_ate:.4f} deg")


def print_rpe_report(result: RPEResult, prefix: str = "") -> None:
    """Print a KITTI-style RPE table."""
    tag = f"[{prefix}] " if prefix else ""
    col_w = (12, 18, 20)
    hdr = (
        f"{'Length (m)':>{col_w[0]}} | "
        f"{'Trans. Drift (%)':>{col_w[1]}} | "
        f"{'Rot. Drift (deg/m)':>{col_w[2]}}"
    )
    sep = "-" * len(hdr)

    tqdm.write(f"\n{tag}RPE Report:")
    tqdm.write(sep)
    tqdm.write(hdr)
    tqdm.write(sep)

    for L, t, r in zip(result.lengths, result.trans_errors, result.rot_errors):
        t_str = f"{t:.4f}" if not np.isnan(t) else "N/A"
        r_str = f"{r:.6f}" if not np.isnan(r) else "N/A"
        tqdm.write(f"{L:>{col_w[0]}.0f} | {t_str:>{col_w[1]}} | {r_str:>{col_w[2]}}")

    tqdm.write(sep)
    mean_t = (
        f"{result.trans_drift_mean:.4f}"
        if not np.isnan(result.trans_drift_mean)
        else "N/A"
    )
    mean_r = (
        f"{result.rot_drift_mean:.6f}" if not np.isnan(result.rot_drift_mean) else "N/A"
    )
    tqdm.write(f"{'Mean':>{col_w[0]}} | {mean_t:>{col_w[1]}} | {mean_r:>{col_w[2]}}")
    tqdm.write("\n")


def compute_mean(
    root_dir: str, sequences: list[str], img_size: tuple[int, int] = (192, 640)
) -> torch.Tensor:
    channel_sum = torch.zeros(3)
    count = 0
    pbar = tqdm(sequences, desc="Computing mean image", unit="sequence", leave=False)
    for seq_id in pbar:
        img_dir = os.path.join(root_dir, "sequences", seq_id, "image_2")
        img_bar = tqdm(
            sorted(os.listdir(img_dir)),
            desc=f"Processing sequence {seq_id}",
            unit="image",
            leave=False,
        )
        for fname in img_bar:
            if not fname.endswith(".png"):
                continue
            img = decode_image(os.path.join(img_dir, fname), mode=ImageReadMode.RGB)
            img = v2.Resize(
                img_size, interpolation=v2.InterpolationMode.BILINEAR, antialias=True
            )(img)
            img = img.float() / 255.0  # (3, H, W)
            channel_sum += img.mean(dim=[1, 2])
            count += 1
    return channel_sum / count  # (3,)
