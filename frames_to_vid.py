import argparse
import glob
import os
import sys

import cv2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stitch emulate_kitti frame PNGs into a video."
    )
    p.add_argument(
        "--frames_dir",
        default="kitti_emulation_frames",
        help="Directory containing frame_XXXXXX.png files (default: kitti_emulation_frames).",
    )
    p.add_argument(
        "--output",
        default="kitti_emulation.mp4",
        help="Output video path (default: kitti_emulation.mp4).",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=10.0,
        help="Frames per second in the output video (default: 10).",
    )
    p.add_argument(
        "--crf",
        type=int,
        default=18,
        help="H.264 CRF quality — lower = better (0-51, default 18).",
    )
    p.add_argument(
        "--pattern",
        default="frame_*.png",
        help="Glob pattern for frame files (default: frame_*.png).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ── collect & sort frames ────────────────────────────────────────────────
    pattern = os.path.join(args.frames_dir, args.pattern)
    frame_paths = sorted(glob.glob(pattern))

    if not frame_paths:
        print(
            f"[error] No frames matched '{pattern}'. Check --frames_dir and --pattern."
        )
        sys.exit(1)

    print(f"[info] Found {len(frame_paths)} frame(s) in '{args.frames_dir}'.")

    # ── read first frame to get dimensions ──────────────────────────────────
    first = cv2.imread(frame_paths[0])
    if first is None:
        print(f"[error] Could not read '{frame_paths[0]}'.")
        sys.exit(1)

    height, width = first.shape[:2]
    print(
        f"[info] Frame size: {width}×{height}  |  FPS: {args.fps}  |  CRF: {args.crf}"
    )

    # ── choose fourcc — prefer H.264, fall back to mp4v ─────────────────────
    ext = os.path.splitext(args.output)[1].lower()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # universally available

    # Attempt H.264 (avc1) — available when OpenCV is built with ffmpeg
    _test = cv2.VideoWriter.__new__(cv2.VideoWriter)
    h264_available = cv2.VideoWriter_fourcc(*"avc1") != -1
    if h264_available and ext in (".mp4", ".m4v"):
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        print("[info] Using H.264 (avc1) codec.")
    else:
        print("[info] Using MP4V codec (H.264 not available via this OpenCV build).")

    # ── open writer ──────────────────────────────────────────────────────────
    out_path = args.output
    writer = cv2.VideoWriter(out_path, fourcc, args.fps, (width, height))

    if not writer.isOpened():
        print(
            f"[error] VideoWriter failed to open '{out_path}'. "
            "Try a different codec or output extension."
        )
        sys.exit(1)

    # ── write frames ─────────────────────────────────────────────────────────
    print("[info] Writing frames …")
    for i, path in enumerate(frame_paths):
        frame = cv2.imread(path)
        if frame is None:
            print(f"[warn] Could not read '{path}' — skipping.")
            continue

        # Resize if a stray frame has different dimensions (shouldn't happen)
        if (frame.shape[1], frame.shape[0]) != (width, height):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        writer.write(frame)

        if (i + 1) % 50 == 0 or (i + 1) == len(frame_paths):
            print(f"  [{i + 1:>5}/{len(frame_paths)}]", end="", flush=True)

    writer.release()
    print()  # newline after the progress

    size_mb = os.path.getsize(out_path) / 1_048_576
    print(f"[done] Video saved → {out_path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
