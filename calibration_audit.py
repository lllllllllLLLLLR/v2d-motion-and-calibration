"""Audit the released Track 3 intrinsics in memory. No dataset cache."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

REVISION = "5f68335f3acc802033d1e80728c1633197521de8"
URL = ("https://huggingface.co/datasets/nvidia/video_to_data_challenge/resolve/"
       f"{REVISION}/track_3/public/meta/camera_calibration.json")


def inspect_camera(camera):
    width, height = camera["resolution"]
    k = np.asarray(camera["intrinsic_matrix"], dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Invalid intrinsic matrix")
    if min(width, height, k[0, 0], k[1, 1]) <= 0 or not (
            0 <= k[0, 2] < width and 0 <= k[1, 2] < height):
        raise ValueError("Invalid focal length, resolution or principal point")
    if not np.allclose([k[0, 0], k[1, 1], k[0, 2], k[1, 2]],
                       [camera[key] for key in ("fx", "fy", "cx", "cy")]):
        raise ValueError("Scalar intrinsics disagree with K")
    if camera["distortion_model"] != "Perspective":
        raise ValueError("Expected OpenCV perspective coefficients")
    d = np.asarray(camera["distortion_coefficients"], dtype=float)
    if d.size not in (4, 5, 8, 12, 14) or not np.isfinite(d).all():
        raise ValueError("Invalid distortion coefficients")
    grid = np.mgrid[-.32:.321:.08, -.24:.241:.08].reshape(2, -1).T.copy()
    xyz = np.column_stack((grid, np.ones(len(grid))))
    pixels = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0]
    rays = cv2.undistortPoints(pixels, k, d).reshape(-1, 2)
    error = np.linalg.norm((rays - grid) * [k[0, 0], k[1, 1]], axis=1)
    if not np.isfinite(error).all():
        raise ValueError("Non-finite round trip")
    return float(error.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="Use a local calibration JSON instead")
    args = parser.parse_args()
    with (args.file.open("rb") if args.file else urlopen(URL, timeout=20)) as stream:
        cameras = json.load(stream)["cameras"]
    for group in ("ego", "exo"):
        for suffix in "abc":
            name = f"{group}_cam_{suffix}"
            error = inspect_camera(cameras[name])
            print(f"{name}: {error:.6f} px")
            if error > 0.1:
                raise SystemExit(f"{name}: round trip exceeds 0.1 px")


if __name__ == "__main__":
    main()
