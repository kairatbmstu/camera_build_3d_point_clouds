import torch
import cv2
import numpy as np
import argparse
from pathlib import Path

def load_depth_model(device="cpu"):
    model_type = "DPT_Large"  # best quality
    model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
    model.eval()
    model.to(device)
    transform = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = transform.dpt_transform
    return model, transform

def estimate_depth(image_path, model, transform, device="cpu"):
    img = cv2.imread(str(image_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min())
    return depth, img_rgb

def depth_to_point_cloud(depth, image, fx=525.0, fy=525.0, cx=None, cy=None):
    h, w = depth.shape
    cx = cx or w / 2
    cy = cy or h / 2

    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)

    z = depth * 5.0  # scale depth (tune this for your scene)

    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    colors = image.reshape(-1, 3) / 255.0

    mask = z.flatten() > 0.01
    points = points[mask]
    colors = colors[mask]

    return points, colors

def save_ply(points, colors, path):
    n = len(points)
    with open(path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property float red\n")
        f.write("property float green\n")
        f.write("property float blue\n")
        f.write("end_header\n")
        for p, c in zip(points, colors):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")

def main():
    parser = argparse.ArgumentParser(description="Single-camera 3D point cloud")
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument("--output", "-o", type=str, default="pointcloud.ply", help="Output PLY path")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu or mps (mac) or cuda")
    args = parser.parse_args()

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        device = "cpu"

    print("Loading depth model (MiDaS DPT_Large)...")
    model, transform = load_depth_model(device)

    print(f"Estimating depth from {args.image}...")
    depth, img = estimate_depth(args.image, model, transform, device)

    print("Generating point cloud...")
    pts, colors = depth_to_point_cloud(depth, img)

    print(f"Saving {len(pts)} points to {args.output}...")
    save_ply(pts, colors, args.output)
    print("Done!")

if __name__ == "__main__":
    main()
