import argparse
import os

import matplotlib

# matplotlib.use("Agg")  # non-interactive; switch to "TkAgg" / "Qt5Agg" for a window
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

from src.models import DeepVOF_1, DeepVOF_2
from src.utils import accumulate_trajectory, load_poses, relative_poses


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Emulate DeepVOF on a KITTI sequence.")
    p.add_argument(
        "--rootdir",
        default="./data/dataset/kitti/dataset",
        help="KITTI odometry root directory.",
    )
    p.add_argument("--sequence", required=True, help="Sequence ID, e.g. '00'.")
    p.add_argument(
        "--rgb_weights",
        default="./models/DeepVO_baseline2/DeepVO_baseline2_best.pth",
        help="Path to DeepVOF (RGB) checkpoint (.pth).",
    )
    p.add_argument(
        "--flow_weights",
        default="./models/DeepVOF_optical_flow/DeepVOF_optical_flow_best.pth",
        help="Path to DeepVOF (Flow) checkpoint (.pth).",
    )
    p.add_argument(
        "--flowdir",
        default="./data/preprocessed_flow/raft_flow_20260505_154500",
        help="Root directory for precomputed optical flow.",
    )
    p.add_argument(
        "--imgsize",
        nargs=2,
        type=int,
        default=[192, 640],
        metavar=("H", "W"),
        help="Resize target (H W). Default: 192 640.",
    )
    p.add_argument(
        "--seqlen",
        type=int,
        default=2,
        help="Number of consecutive frames fed per LSTM step (default 5).",
    )
    p.add_argument(
        "--no_cuda", action="store_true", help="Force CPU even if GPU is available."
    )
    p.add_argument(
        "--save",
        default="kitti_emulation.png",
        help="Output figure path (default: kitti_emulation.png).",
    )
    return p.parse_args()


def load_image_color(path: str, imgsize: tuple[int, int]) -> torch.Tensor:
    """Load a color RGB image, resize, and normalise to [0, 1].  → (3, H, W)."""
    img = decode_image(path, mode=ImageReadMode.RGB)
    img = v2.Resize(
        size=imgsize, interpolation=v2.InterpolationMode.BILINEAR, antialias=True
    )(img)
    return img.float() / 255.0  # (3, H, W)


def load_flow(
    flowdir: str, seqid: str, idx: int, imgsize: tuple[int, int]
) -> torch.Tensor:
    """Load precomputed RAFT optical flow (.pt / .npz / .npy).  → (2, H, W)."""
    for ext in (".pt", ".npz", ".npy"):
        path = os.path.join(flowdir, seqid, f"{idx:06d}_{idx + 1:06d}{ext}")
        if os.path.exists(path):
            if ext == ".pt":
                flow = torch.load(path, map_location="cpu")
            elif ext == ".npz":
                flow = torch.from_numpy(
                    np.array(np.load(path, mmap_mode="r")["flow"]).astype(np.float32)
                )
            else:
                flow = torch.from_numpy(
                    np.array(np.load(path, mmap_mode="r")).astype(np.float32)
                )
            # Resize if needed and rescale displacement values
            fh, fw = flow.shape[-2], flow.shape[-1]
            if (fh, fw) != tuple(imgsize):
                flow = v2.Resize(
                    size=imgsize,
                    interpolation=v2.InterpolationMode.BILINEAR,
                    antialias=True,
                )(flow)
                flow[0] *= imgsize[1] / fw
                flow[1] *= imgsize[0] / fh
            # Normalise by image dimensions for scale invariance
            h, w = flow.shape[-2], flow.shape[-1]
            flow[0] /= w
            flow[1] /= h
            return flow
    raise FileNotFoundError(
        f"No flow file found for frame {idx} in {os.path.join(flowdir, seqid)}"
    )


def run_model(
    model: torch.nn.Module,
    inputs: list[torch.Tensor],  # list of per-step tensors (C, H, W)
    device: torch.device,
    seqlen: int,
) -> list[np.ndarray]:
    """
    Feed frames through the model in sliding windows of `seqlen` steps,
    each window advancing by 1 frame (stride=1).

    Returns a list of predicted relative poses (tx, ty, tz, rx, ry, rz)
    — one per frame transition, length = len(inputs) - 1.
    """
    model.eval()
    all_poses: list[np.ndarray] = []
    hidden = None

    with torch.no_grad():
        for start in range(0, len(inputs) - seqlen + 1, seqlen - 1):
            window = inputs[start : start + seqlen]
            # Stack: (1, seqlen, C, H, W)
            x = torch.stack(window, dim=0).unsqueeze(0).to(device)
            poses, hidden = model(x, hidden)
            # Detach hidden state to avoid accumulating the graph across windows
            if hidden is None:
                hidden = model.init_hidden(x.size(0), device)
            else:
                hidden = tuple(h.detach() for h in hidden)
            # poses: (1, seqlen, 6) → keep all but last if overlapping windows
            p = poses[0].cpu().numpy()  # (seqlen, 6)
            keep = p[:-1] if start + seqlen < len(inputs) else p
            for pose in keep:
                all_poses.append(pose)

    return all_poses


def trajectory_xz(poses_rel: list[np.ndarray]) -> np.ndarray:
    """Accumulate relative poses and return (N+1, 2) XZ positions."""
    traj = accumulate_trajectory(np.array(poses_rel, dtype=np.float64))  # (N+1, 3)
    return traj[:, [0, 2]]  # X and Z


def visualise(
    rgb_frames: list[np.ndarray],  # list of HxWx3 uint8 images
    flow_frames: list[np.ndarray],  # list of HxWx2 flow arrays (or None)
    gt_poses_rel: list[np.ndarray],  # GT relative poses
    rgb_pred_rel: list[np.ndarray],  # RGB predictions
    flow_pred_rel: list[np.ndarray],  # RGB+Flow predictions
    frame_idx: int,
    save_path: str,
):
    """
    Build a figure with:
      Row 1 — current RGB frame  |  flow visualisation (if available)
      Row 2 — trajectory (X-Z plane): GT, DeepVOF_1, DeepVOF_2
    """
    fig = plt.figure(figsize=(16, 9), facecolor="#181818")

    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.05,
        right=0.97,
        top=0.93,
        bottom=0.07,
        hspace=0.35,
        wspace=0.25,
    )

    # ── style ────────────────────────────────────────────────────────────────
    plt.rcParams.update(
        {
            "text.color": "#e0e0e0",
            "axes.labelcolor": "#e0e0e0",
            "xtick.color": "#888888",
            "ytick.color": "#888888",
            "figure.facecolor": "white",
        }
    )
    clr_gt = "#4fc3f7"
    clr_rgb = "#ef9a9a"
    clr_flow = "#a5d6a7"

    n_frames = len(rgb_frames)
    frame_idx = min(frame_idx, n_frames - 1)

    # ── top-left: current RGB frame ──────────────────────────────────────────
    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_rgb.imshow(rgb_frames[frame_idx])
    ax_rgb.set_title(
        f"RGB Frame  {frame_idx}/{n_frames - 1}", color="#e0e0e0", fontsize=11
    )
    ax_rgb.axis("off")

    # ── top-right: optical flow (HSV color wheel) ───────────────────────────
    ax_flow = fig.add_subplot(gs[0, 1])
    if flow_frames and flow_frames[frame_idx] is not None:
        flow = flow_frames[frame_idx]  # (H, W, 2)
        u, v = flow[..., 0], flow[..., 1]
        magnitude = np.sqrt(u**2 + v**2)
        angle = np.arctan2(v, u)  # -π … π
        # Map to HSV
        hsv = np.zeros((*u.shape, 3), dtype=np.float32)
        hsv[..., 0] = (angle + np.pi) / (2 * np.pi)  # hue
        hsv[..., 1] = np.clip(magnitude / (magnitude.max() + 1e-6), 0, 1)
        hsv[..., 2] = 1.0
        import matplotlib.colors as mcolors

        rgb_flow = mcolors.hsv_to_rgb(hsv)
        ax_flow.imshow(rgb_flow)
        ax_flow.set_title(
            f"Optical Flow  {frame_idx}/{n_frames - 1}", color="#e0e0e0", fontsize=11
        )
    else:
        ax_flow.text(
            0.5,
            0.5,
            "No flow available",
            ha="center",
            va="center",
            transform=ax_flow.transAxes,
            color="#888888",
            fontsize=12,
        )
        ax_flow.set_facecolor("#1e1e1e")
        ax_flow.set_title("Optical Flow", color="#e0e0e0", fontsize=11)
    ax_flow.axis("off")

    # ── bottom: trajectory (spans both columns) ──────────────────────────────
    ax_traj = fig.add_subplot(gs[1, :])
    ax_traj.set_facecolor("#1a1a2e")

    def _plot_traj(poses_rel, color, label, lw=1.8, zorder=2):
        if not poses_rel:
            return
        xz = trajectory_xz(poses_rel[: frame_idx + 1])
        ax_traj.plot(
            xz[:, 0], xz[:, 1], color=color, linewidth=lw, zorder=zorder, label=label
        )
        ax_traj.scatter(xz[-1, 0], xz[-1, 1], color=color, s=40, zorder=zorder + 1)

    _plot_traj(gt_poses_rel, clr_gt, "Ground Truth", lw=2.2, zorder=4)
    _plot_traj(rgb_pred_rel, clr_rgb, "DeepVOF (RGB)", lw=1.8, zorder=3)
    _plot_traj(flow_pred_rel, clr_flow, "DeepVOF (Flow)", lw=1.8, zorder=3)

    # mark start
    ax_traj.scatter([0], [0], color="white", s=80, zorder=6, marker="*", label="Start")

    ax_traj.set_xlabel("X (m)", fontsize=10)
    ax_traj.set_ylabel("Z (m)", fontsize=10)
    ax_traj.set_title(
        f"Trajectory — Frame {frame_idx}/{n_frames - 1}  |  X-Z plane (camera forward = +Z)",
        color="#e0e0e0",
        fontsize=11,
    )
    ax_traj.set_aspect("equal", adjustable="datalim")
    ax_traj.grid(True, color="#333355", linewidth=0.5, alpha=0.6)
    ax_traj.spines[["top", "right"]].set_visible(False)
    for sp in ax_traj.spines.values():
        sp.set_edgecolor("#444444")

    legend = ax_traj.legend(
        loc="upper left",
        framealpha=0.4,
        facecolor="#111122",
        edgecolor="#444466",
        labelcolor="#e0e0e0",
        fontsize=9,
    )

    fig.suptitle(
        f"KITTI Sequence Emulation  —  Sequence: {args.sequence}",
        color="#ffffff",
        fontsize=14,
        fontweight="bold",
    )

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[vis] Saved → {save_path}")


def main():
    global args
    args = parse_args()

    device = torch.device(
        "cpu" if args.no_cuda or not torch.cuda.is_available() else "cuda"
    )
    print(f"[info] Using device: {device}")

    imgsize: tuple[int, int] = tuple(args.imgsize)
    seqid = args.sequence
    seqlen = args.seqlen

    # ── ground-truth poses ────────────────────────────────────────────────────
    pose_file = os.path.join(args.rootdir, "poses", f"{seqid}.txt")
    gt_abs = load_poses(pose_file)  # (N, 4, 4)
    gt_rel = [relative_poses(gt_abs[i], gt_abs[i + 1]) for i in range(len(gt_abs) - 1)]
    n_frames = len(gt_abs)
    print(f"[info] Sequence {seqid}: {n_frames} frames, {len(gt_rel)} transitions.")

    # ── load RGB frames ───────────────────────────────────────────────────────
    img_dir = os.path.join(args.rootdir, "sequences", seqid, "image_2")
    rgb_tensors: list[torch.Tensor] = []
    rgb_np: list[np.ndarray] = []
    print("[info] Loading RGB frames …")
    for i in range(n_frames):
        path = os.path.join(img_dir, f"{i:06d}.png")
        t = load_image_color(path, imgsize)  # (3, H, W)
        rgb_tensors.append(t)
        rgb_np.append((t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8))

    # Build stacked-frame inputs for DeepVOF (color)
    # Each step: cat(frame_i, frame_i+1) → (6, H, W)
    rgb_inputs: list[torch.Tensor] = [
        torch.cat([rgb_tensors[i], rgb_tensors[i + 1]], dim=0)
        for i in range(n_frames - 1)
    ]

    # ── load / skip flow ──────────────────────────────────────────────────────
    flow_inputs: list[torch.Tensor] = []
    flow_np: list[np.ndarray | None] = [None] * n_frames

    if args.flowdir is not None:
        print("[info] Loading optical flow …")
        for i in range(n_frames - 1):
            try:
                f = load_flow(args.flowdir, seqid, i, imgsize)  # (2, H, W)
                flow_inputs.append(f)
                flow_np[i] = f.permute(1, 2, 0).numpy()  # (H, W, 2)
            except FileNotFoundError as e:
                print(f"[warn] {e}  — padding with zeros.")
                z = torch.zeros(2, *imgsize)
                flow_inputs.append(z)
                flow_np[i] = z.permute(1, 2, 0).numpy()
    else:
        print("[warn] --flowdir not provided; DeepVOF will use zero-flow inputs.")
        flow_inputs = [torch.zeros(2, *imgsize) for _ in range(n_frames - 1)]
        flow_np = [np.zeros((*imgsize, 2)) for _ in range(n_frames)]

    # ── build models ──────────────────────────────────────────────────────────
    print("[info] Building DeepVOF (RGB, in_channels=6) …")
    rgb_model = DeepVOF_1(in_channels=6, input_res=imgsize).to(device)
    if args.rgb_weights:
        ckpt = torch.load(args.rgb_weights, map_location=device, weights_only=True)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        rgb_model.load_state_dict(state, strict=False)
        print(f"[info]   Loaded weights: {args.rgb_weights}")
    else:
        print("[warn]   No checkpoint provided — using randomly initialised weights.")

    print("[info] Building DeepVOF (flow, in_channels=2) …")
    flow_model = DeepVOF_2(in_channels=2, input_res=imgsize).to(device)
    if args.flow_weights:
        ckpt = torch.load(args.flow_weights, map_location=device, weights_only=True)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        flow_model.load_state_dict(state, strict=False)
        print(f"[info]   Loaded weights: {args.flow_weights}")
    else:
        print("[warn]   No checkpoint provided — using randomly initialised weights.")

    # ── run inference ─────────────────────────────────────────────────────────
    print("[info] Running DeepVOF (RGB) …")
    rgb_pred_rel = run_model(rgb_model, rgb_inputs, device, seqlen)

    print("[info] Running DeepVOF (Flow) …")
    # DeepVOF expects (seqlen, 2, H, W) windows
    # Each element in flow_inputs is already (2, H, W); we just window them
    flow_pred_rel = run_model(flow_model, flow_inputs, device, seqlen)

    print(
        f"[info] Predictions — DeepVOF (RGB): {len(rgb_pred_rel)} poses, "
        f"DeepVOF (Flow): {len(flow_pred_rel)} poses, GT: {len(gt_rel)} poses."
    )

    # Trim all to the same length for fair comparison
    min_len = min(len(gt_rel), len(rgb_pred_rel), len(flow_pred_rel))
    gt_rel = gt_rel[:min_len]
    rgb_pred_rel = rgb_pred_rel[:min_len]
    flow_pred_rel = flow_pred_rel[:min_len]

    # ── visualise every frame and save ───────────────────────────────────────
    # For a static summary figure: show the final frame with the full trajectory.
    # To create a per-frame animation, iterate over frame_idx values and save
    # individual PNGs (e.g. feed into ffmpeg for a video).
    print("[info] Generating visualisation …")
    visualise(
        rgb_frames=rgb_np,
        flow_frames=flow_np,
        gt_poses_rel=gt_rel,
        rgb_pred_rel=rgb_pred_rel,
        flow_pred_rel=flow_pred_rel,
        frame_idx=min_len,  # show full trajectory
        save_path=args.save,
    )

    # ── (optional) frame-by-frame animation frames ────────────────────────────
    anim_dir = os.path.splitext(args.save)[0] + "_frames"
    os.makedirs(anim_dir, exist_ok=True)
    print(f"[info] Generating per-frame visualisations → {anim_dir}/")
    for fi in range(0, min_len + 1, max(1, min_len // 200)):  # at most ~200 frames
        visualise(
            rgb_frames=rgb_np,
            flow_frames=flow_np,
            gt_poses_rel=gt_rel,
            rgb_pred_rel=rgb_pred_rel,
            flow_pred_rel=flow_pred_rel,
            frame_idx=fi,
            save_path=os.path.join(anim_dir, f"frame_{fi:06d}.png"),
        )
    print("[done]")


if __name__ == "__main__":
    main()
