import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
from pyproj import Transformer

# Reuse a single Transformer instance (thread-safe, avoids repeated init cost)
ECEF_TRANSFORMER = None


def get_transformer():
    global ECEF_TRANSFORMER
    if ECEF_TRANSFORMER is None:
        ECEF_TRANSFORMER = Transformer.from_crs(
            "EPSG:4326", "EPSG:4978", always_xy=True
        )
    return ECEF_TRANSFORMER


def latlon_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """
    WGS-84 geodetic (lat, lon, alt) -> ECEF Cartesian (X, Y, Z) in metres.
    Altitude defaults to 0 m because Cityscapes vehicle files omit gpsAltitude.
    """
    x, y, z = get_transformer().transform(lon_deg, lat_deg, alt_m)
    return np.array([x, y, z], dtype=np.float64)


def heading_to_rotation(
    lat_deg: float, lon_deg: float, heading_deg: float
) -> np.ndarray:
    """
    Build a 3x3 rotation matrix R_ecef_from_body.

    The vehicle heading is degrees clockwise from North (as stored in
    gpsHeading).  We construct body-frame axes in the local ENU frame:
        X = forward,  Y = left,  Z = up
    then rotate them into ECEF using the ENU basis at (lat, lon).

    Returns:
        R  (3x3 ndarray, dtype float64)
    """
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    yaw = math.radians(heading_deg)  # CW from North

    # ENU unit vectors in ECEF
    e_east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    e_north = np.array(
        [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    )
    e_up = np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    )

    # Body axes expressed in ENU
    # X (forward):  cos(yaw)*North + sin(yaw)*East
    fwd_enu = np.array([math.sin(yaw), math.cos(yaw), 0.0])
    # Y (left):    -sin(yaw)*North + cos(yaw)*East   (90 deg CCW of forward)
    left_enu = np.array([-math.cos(yaw), math.sin(yaw), 0.0])
    # Z (up):       straight up in ENU
    up_enu = np.array([0.0, 0.0, 1.0])

    def enu_to_ecef(v):
        return e_east * v[0] + e_north * v[1] + e_up * v[2]

    # Columns are the body-frame axes expressed in ECEF
    R = np.column_stack(
        [
            # enu_to_ecef(fwd_enu),
            # enu_to_ecef(left_enu),
            # enu_to_ecef(up_enu),
            -enu_to_ecef(left_enu),
            -enu_to_ecef(up_enu),
            enu_to_ecef(fwd_enu),
        ]
    )
    return R


def build_pose_ecef(lat: float, lon: float, alt: float, heading: float) -> np.ndarray:
    """Assemble a 4x4 SE(3) pose in ECEF from GPS fields."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = heading_to_rotation(lat, lon, heading)
    T[:3, 3] = latlon_to_ecef(lat, lon, alt)
    return T


def relative_pose(T_world_i: np.ndarray, T_world_0: np.ndarray) -> np.ndarray:
    """
    Pose of frame i in the coordinate frame of frame 0:
        T_0_i = T_world_0^{-1} @ T_world_i
    Frame 0 will produce the identity matrix.
    """
    return np.linalg.inv(T_world_0) @ T_world_i


def se3_to_kitti_line(T: np.ndarray) -> str:
    """
    Serialize the first 3 rows of a 4x4 SE(3) matrix as a KITTI pose line.
    Output: 12 floats, space-separated, scientific notation.
    """
    values = T[:3, :].flatten()
    return " ".join(f"{v:.6e}" for v in values)


def load_vehicle_json(path: str) -> dict:
    """
    Load one Cityscapes vehicle JSON file.

    Required fields: gpsLatitude, gpsLongitude, gpsHeading
    Optional field:  gpsAltitude  (defaults to 0.0 m if absent)

    Also handles the older schema where all fields live inside a nested
    "vehicle" key.
    """
    with open(path) as f:
        data = json.load(f)

    # Unwrap nested "vehicle" key if present (older format)
    if "gpsLatitude" not in data and "vehicle" in data:
        data = data["vehicle"]

    required = ["gpsLatitude", "gpsLongitude", "gpsHeading"]
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"{path}: missing required GPS fields: {missing}")

    return data


def collect_json_files(pattern_or_dir: str) -> list:
    """
    Accept a glob pattern, a single file path, or a directory.
    Returns a sorted list of matching paths.
    """
    if os.path.isfile(pattern_or_dir):
        return [pattern_or_dir]
    if os.path.isdir(pattern_or_dir):
        files = sorted(glob.glob(os.path.join(pattern_or_dir, "*.json")))
    else:
        files = sorted(glob.glob(pattern_or_dir))
    if not files:
        raise FileNotFoundError(f"No JSON files found for: {pattern_or_dir}")
    return files


def convert(input_pattern: str, output_path: str, verbose: bool = False) -> None:
    files = collect_json_files(input_pattern)
    print(f"Found {len(files)} vehicle JSON file(s).")

    poses_ecef = []
    for fpath in files:
        d = load_vehicle_json(fpath)
        lat = float(d["gpsLatitude"])
        lon = float(d["gpsLongitude"])
        alt = float(d.get("gpsAltitude", 0.0))  # absent in Frankfurt files
        heading = float(d["gpsHeading"])

        T = build_pose_ecef(lat, lon, alt, heading)
        poses_ecef.append(T)

        if verbose:
            print(
                f"  {os.path.basename(fpath)}: "
                f"lat={lat:.7f}  lon={lon:.7f}  "
                f"alt={alt:.1f} m  heading={heading:.1f} deg"
            )

    # Poses relative to frame 0
    T_ref = poses_ecef[0]
    lines = [se3_to_kitti_line(relative_pose(T, T_ref)) for T in poses_ecef]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} pose(s) -> {output_path}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert Cityscapes vehicle GPS JSON files to KITTI odometry poses.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--input",
        "-i",
        required=True,
        help=(
            "Single JSON file, glob pattern, or directory. "
            "Examples:  frankfurt_000000_000275_vehicle.json  |  "
            "'data/frankfurt/*_vehicle.json'  |  data/frankfurt/"
        ),
    )
    p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output KITTI poses.txt file path.",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print per-frame GPS values to stdout.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(args.input, args.output, verbose=args.verbose)
