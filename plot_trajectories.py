from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

# NOTE: edit these settings to specify which files to plot and how they look.
# Ground truth (baseline) settings
GROUND_TRUTH = {
    "name": "Ground Truth",  # Legend label
    "sequence": "09",  # Sequence identifier (for display)
    "path": "./data/dataset/kitti/dataset/poses/09.txt",  # Path to ground truth .txt file
}

# Models to compare — add or remove entries as needed
MODELS = [
    {
        "name": "RGB-only",  # Display name shown in legend
        "sequence": "09",  # Sequence this prediction was made on
        "path": "./results/DeepVO_baseline2/09.txt",  # Path to pose file
    },
    {
        "name": "Flow-only",
        "sequence": "09",
        "path": "./results/DeepVOF_optical_flow/09.txt",
    },
    {
        "name": "Gray + Flow",
        "sequence": "09",
        "path": "./results/DeepVOF_gray_flow/09.txt",
    },
    {
        "name": "RGB + Flow",
        "sequence": "09",
        "path": "./results/DeepVOF_rgb_flow4/09.txt",
    },
    # Add more models here:
    # {
    #     "name":     "My New Model",
    #     "sequence": "00",
    #     "path":     "./predictions/my_model/00.txt",
    # },
]

PLOT_TITLE = "Trajectory Comparison — Sequence {seq}"  # {seq} is auto-filled
OUTPUT_DIR = "./results"  # Directory to save figures (created if absent)
OUTPUT_FILENAME = "trajectory_{seq}.png"  # {seq} is auto-filled
FIGURE_DPI = 150  # Output resolution
FIGURE_SIZE = (12, 8)  # (width, height) in inches

# Axes: choose which two axes to use for the 2-D top-down plot.
# Standard KITTI: X = right, Y = down, Z = forward → use X-Z for top-down view.
AXIS_HORIZONTAL = 0  # column index in translation: 0=X, 1=Y, 2=Z
AXIS_VERTICAL = 2  # column index in translation: 0=X, 1=Y, 2=Z
AXIS_LABELS = ("X (m)", "Z (m)")

# Ground truth visual style
GT_COLOR = "black"
GT_LINESTYLE = "--"
GT_LINEWIDTH = 2.0
GT_ALPHA = 0.85
GT_ZORDER = 10  # draw GT on top

# Model color scheme: "auto" picks from a qualitative colormap,
# or set to a list of hex/named colors to pin specific colours per model.
MODEL_COLOR_SCHEME = "auto"  # e.g. ["#e63946", "#2a9d8f", "#f4a261"]

MODEL_LINEWIDTH = 1.8
MODEL_ALPHA = 0.85

# Start marker
SHOW_START_MARKER = True  # Mark trajectory start with a dot
START_MARKER_SIZE = 80

# Grid / aesthetics
SHOW_GRID = True
GRID_ALPHA = 0.3
EQUAL_ASPECT = True  # Force equal x/y aspect ratio (recommended)
TIGHT_LAYOUT = True


def load_kitti_poses(filepath: str) -> np.ndarray:
    """Load a KITTI-format pose file and return (N, 4, 4) homogeneous matrices."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Pose file not found: {filepath}")

    poses = []
    with open(filepath, "r") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            vals = list(map(float, line.split()))
            if len(vals) != 12:
                raise ValueError(
                    f"{filepath}:{lineno} — expected 12 values, got {len(vals)}"
                )
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :] = np.array(vals).reshape(3, 4)
            poses.append(mat)

    if not poses:
        raise ValueError(f"No valid poses found in {filepath}")

    return np.stack(poses)  # (N, 4, 4)


def extract_trajectory(poses: np.ndarray, h_axis: int, v_axis: int) -> tuple:
    """Extract 2-D trajectory coordinates from (N, 4, 4) pose array."""
    translations = poses[:, :3, 3]  # (N, 3)
    x = translations[:, h_axis]
    y = translations[:, v_axis]
    return x, y


def pick_model_colors(n: int, scheme):
    """Return a list of n colours for models."""
    if isinstance(scheme, list):
        # Cycle through the user-supplied list
        return [scheme[i % len(scheme)] for i in range(n)]
    # Auto: use a qualitative colormap
    cmap = cm.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


def plot_trajectories(gt_cfg: dict, models_cfg: list, settings: dict):
    """Main plotting function."""
    seq = gt_cfg["sequence"]
    title = settings["title"].format(seq=seq)
    out_dir = Path(settings["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / settings["output_filename"].format(seq=seq)

    # --- Load ground truth ---
    print(f"Loading ground truth: {gt_cfg['path']}")
    gt_poses = load_kitti_poses(gt_cfg["path"])
    gt_x, gt_y = extract_trajectory(gt_poses, settings["h_axis"], settings["v_axis"])

    # --- Load models ---
    model_data = []
    for m in models_cfg:
        print(f"Loading model '{m['name']}': {m['path']}")
        try:
            poses = load_kitti_poses(m["path"])
            mx, my = extract_trajectory(poses, settings["h_axis"], settings["v_axis"])
            model_data.append({"name": m["name"], "x": mx, "y": my, "ok": True})
        except (FileNotFoundError, ValueError) as e:
            print(f"  WARNING: Skipping '{m['name']}' — {e}")
            model_data.append({"name": m["name"], "ok": False})

    colors = pick_model_colors(len(model_data), settings["color_scheme"])

    # --- Figure ---
    fig, ax = plt.subplots(figsize=settings["figure_size"])

    # Plot models first (so GT renders on top)
    for _, (m, col) in enumerate(zip(model_data, colors)):
        if not m["ok"]:
            continue
        ax.plot(
            m["x"],
            m["y"],
            color=col,
            linewidth=settings["model_lw"],
            alpha=settings["model_alpha"],
            label=m["name"],
            zorder=5,
        )
        if settings["show_start"]:
            ax.scatter(
                m["x"][0],
                m["y"][0],
                color=col,
                s=settings["start_size"],
                zorder=6,
                edgecolors="white",
                linewidths=0.8,
            )

    # Ground truth
    ax.plot(
        gt_x,
        gt_y,
        color=settings["gt_color"],
        linestyle=settings["gt_ls"],
        linewidth=settings["gt_lw"],
        alpha=settings["gt_alpha"],
        label=f"{gt_cfg['name']} (GT)",
        zorder=settings["gt_zorder"],
    )
    if settings["show_start"]:
        ax.scatter(
            gt_x[0],
            gt_y[0],
            color=settings["gt_color"],
            s=settings["start_size"],
            zorder=settings["gt_zorder"] + 1,
            edgecolors="white",
            linewidths=0.8,
        )

    # Decorations
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(settings["axis_labels"][0])
    ax.set_ylabel(settings["axis_labels"][1])
    ax.legend(loc="best", framealpha=0.9)

    if settings["show_grid"]:
        ax.grid(True, alpha=settings["grid_alpha"])
    if settings["equal_aspect"]:
        ax.set_aspect("equal", adjustable="datalim")

    if settings["tight_layout"]:
        plt.tight_layout()

    fig.savefig(out_path, dpi=settings["dpi"])
    print(f"Saved figure → {out_path}")
    plt.show()
    return fig, ax


if __name__ == "__main__":
    settings = {
        "title": PLOT_TITLE,
        "output_dir": OUTPUT_DIR,
        "output_filename": OUTPUT_FILENAME,
        "dpi": FIGURE_DPI,
        "figure_size": FIGURE_SIZE,
        "h_axis": AXIS_HORIZONTAL,
        "v_axis": AXIS_VERTICAL,
        "axis_labels": AXIS_LABELS,
        "gt_color": GT_COLOR,
        "gt_ls": GT_LINESTYLE,
        "gt_lw": GT_LINEWIDTH,
        "gt_alpha": GT_ALPHA,
        "gt_zorder": GT_ZORDER,
        "color_scheme": MODEL_COLOR_SCHEME,
        "model_lw": MODEL_LINEWIDTH,
        "model_alpha": MODEL_ALPHA,
        "show_start": SHOW_START_MARKER,
        "start_size": START_MARKER_SIZE,
        "show_grid": SHOW_GRID,
        "grid_alpha": GRID_ALPHA,
        "equal_aspect": EQUAL_ASPECT,
        "tight_layout": TIGHT_LAYOUT,
    }

    plot_trajectories(GROUND_TRUTH, MODELS, settings)
