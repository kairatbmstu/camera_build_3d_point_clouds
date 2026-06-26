"""One-shot: grab a single frame from the camera and build a 3D point cloud."""
import sys
import time
import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from webcam_pcd import load_depth_model, estimate_depth, depth_to_point_cloud, save_ply


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def brighten(frame, target_mean=110.0):
    """Auto-brighten an underexposed BGR frame.

    Applies CLAHE on the luminance channel for local contrast, then a global
    gain to push the mean brightness toward `target_mean`. Skips work if the
    frame is already bright enough.
    """
    mean = float(frame.mean())
    if mean >= target_mean:
        return frame

    # Local contrast via CLAHE on the L channel (LAB space).
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    # Global gain toward the target mean (capped to avoid blowing out noise).
    cur = float(frame.mean())
    if cur > 1.0:
        gain = min(target_mean / cur, 6.0)
        frame = cv2.convertScaleAbs(frame, alpha=gain, beta=0)
    return frame


def main():
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out_dir = Path("captures")
    out_dir.mkdir(exist_ok=True)

    device = pick_device()
    print(f"Using device: {device}")

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"ERROR: could not open camera {cam_index}")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Warm up the camera: macOS auto-exposure/gain can take several seconds to
    # ramp up, so keep reading frames until the image is bright enough or we
    # hit a time limit. Grabbing too early yields a near-black frame.
    print("Warming up camera (waiting for auto-exposure)...")
    frame = None
    deadline = time.time() + 8.0
    last_mean = 0.0
    while time.time() < deadline:
        ok, f = cap.read()
        if not ok or f is None:
            time.sleep(0.05)
            continue
        frame = f
        last_mean = float(f.mean())
        # Good enough exposure -> stop early.
        if last_mean >= 25.0:
            break
        time.sleep(0.1)
    cap.release()

    if frame is None:
        print("ERROR: failed to grab a frame from the camera")
        return 1

    print(f"Captured frame brightness (0-255): {last_mean:.1f}")
    if last_mean < 12.0:
        print("WARNING: frame is very dark — camera may be covered or the room "
              "is unlit. Proceeding anyway, but the point cloud will be poor.")

    frame = brighten(frame)
    print(f"After brightening (0-255): {frame.mean():.1f}")

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    photo_path = out_dir / f"photo_{ts}.png"
    cv2.imwrite(str(photo_path), frame)
    print(f"Captured photo: {photo_path}  ({frame.shape[1]}x{frame.shape[0]})")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    print("Loading depth model (MiDaS DPT_Large, ~first run downloads ~300MB)...")
    model, transform = load_depth_model(device)

    print("Estimating depth...")
    depth = estimate_depth(frame_rgb, model, transform, device)

    print("Building point cloud...")
    pts, cols = depth_to_point_cloud(depth, frame_rgb, depth_scale=5.0)

    ply_path = out_dir / f"photo_{ts}.ply"
    save_ply(pts, cols, str(ply_path))
    print(f"Saved {len(pts)} points -> {ply_path}")

    # Save a colorized depth preview so the result is viewable as an image too.
    depth_vis = (depth * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
    depth_path = out_dir / f"depth_{ts}.png"
    cv2.imwrite(str(depth_path), depth_vis)
    print(f"Saved depth preview -> {depth_path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
