import torch
import cv2
import numpy as np
import argparse
from pathlib import Path
import datetime
from vispy import app, scene
from vispy.scene import visuals
from vispy.color import ColorArray

def load_depth_model(device="cpu"):
    print("Loading MiDaS depth model...")
    model_type = "DPT_Large"
    model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
    model.eval()
    model.to(device)
    transform = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    transform = transform.dpt_transform
    return model, transform

def estimate_depth(img_rgb, model, transform, device="cpu"):
    h0, w0 = img_rgb.shape[:2]
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(h0, w0),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth = prediction.cpu().numpy()
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth

def depth_to_point_cloud(depth, image, fx=525.0, fy=525.0, cx=None, cy=None, depth_scale=5.0):
    h, w = depth.shape
    cx = cx or w / 2
    cy = cy or h / 2

    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)

    z = depth * depth_scale

    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy

    points = np.stack([x, -y, z], axis=-1).reshape(-1, 3)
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

def overlay_instructions(frame, captured_count, is_recording):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

    lines = [
        f"Captured: {captured_count}  |  Recording: {'ON' if is_recording else 'OFF'}",
        "[c] capture  [r] record toggle  [m] merge & save  [v] toggle 3D view  [q] quit",
    ]
    for i, line in enumerate(lines):
        y = 20 + i * 22
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame

def main():
    parser = argparse.ArgumentParser(description="Webcam 3D point cloud capture")
    parser.add_argument("--device", type=str, default="mps", help="Device: cpu, mps, or cuda")
    parser.add_argument("--camera", type=int, default=1, help="Camera index")
    parser.add_argument("--out", "-o", type=str, default="captures", help="Output directory")
    parser.add_argument("--depth-scale", type=float, default=5.0, help="Depth scale factor")
    parser.add_argument("--capture-interval", type=int, default=5, help="Capture every N frames in record mode")
    parser.add_argument("--point-size", type=float, default=2.0, help="Point size in 3D viewer")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU")
        device = "cpu"

    model, transform = load_depth_model(device)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    captured_count = 0
    is_recording = False
    frame_count = 0
    all_points = []
    all_colors = []

    show_3d = False
    viewer_canvas = None
    view = None
    scatter = None

    print("\nControls:")
    print("  [c] Capture current frame as PLY")
    print("  [r] Toggle continuous recording")
    print("  [m] Merge all captured point clouds and save")
    print("  [v] Toggle 3D viewer window")
    print("  [q] Quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        display = overlay_instructions(frame, captured_count, is_recording)
        cv2.imshow("Webcam 3D Point Cloud", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        should_capture = False

        if key == ord("c"):
            should_capture = True

        if key == ord("r"):
            is_recording = not is_recording
            print(f"Recording {'started' if is_recording else 'stopped'}")

        if key == ord("m"):
            if all_points:
                merged_pts = np.concatenate(all_points, axis=0)
                merged_cols = np.concatenate(all_colors, axis=0)
                path = out_dir / "merged_pointcloud.ply"
                save_ply(merged_pts, merged_cols, str(path))
                print(f"Merged point cloud saved: {path} ({len(merged_pts)} points)")
            else:
                print("No captures to merge.")
            continue

        if key == ord("v"):
            show_3d = not show_3d
            if show_3d:
                if viewer_canvas is None:
                    viewer_canvas = scene.SceneCanvas(
                        keys="interactive", show=True,
                        title="3D Point Cloud Viewer", size=(900, 700),
                        bgcolor=(0.95, 0.95, 0.95),
                    )
                    view = viewer_canvas.central_widget.add_view()
                    view.camera = "turntable"
                    view.camera.fov = 45
                    scatter = visuals.Markers()
                    view.add(scatter)
                    # axis helper
                    scene.visuals.XYZAxis(parent=view.scene)
                viewer_canvas.show()
                print("3D viewer opened. [v] to hide, close window to keep open.")
            else:
                if viewer_canvas is not None:
                    viewer_canvas.hide()
                    print("3D viewer hidden.")

        if is_recording:
            frame_count += 1
            if frame_count % args.capture_interval == 0:
                should_capture = True

        if should_capture:
            print(f"Capturing frame {captured_count + 1}...")
            depth = estimate_depth(frame_rgb, model, transform, device)
            pts, cols = depth_to_point_cloud(depth, frame_rgb, depth_scale=args.depth_scale)
            all_points.append(pts)
            all_colors.append(cols)

            captured_count += 1
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = out_dir / f"capture_{captured_count:04d}_{timestamp}.ply"
            save_ply(pts, cols, str(path))
            print(f"  Saved {len(pts)} points -> {path}")

            if show_3d and scatter is not None:
                if len(all_points) > 1:
                    merged_pts = np.concatenate(all_points, axis=0)
                    merged_cols = np.concatenate(all_colors, axis=0)
                else:
                    merged_pts = pts
                    merged_cols = cols
                scatter.set_data(
                    merged_pts,
                    face_color=merged_cols,
                    edge_color=merged_cols,
                    size=args.point_size,
                )
                view.camera.set_range()
                app.process_events()

        if show_3d and viewer_canvas is not None:
            app.process_events()

    cap.release()
    cv2.destroyAllWindows()

    if all_points:
        merged_pts = np.concatenate(all_points, axis=0)
        merged_cols = np.concatenate(all_colors, axis=0)
        path = out_dir / "merged_pointcloud.ply"
        save_ply(merged_pts, merged_cols, str(path))
        print(f"\nSession merged point cloud saved: {path} ({len(merged_pts)} points)")

    if viewer_canvas is not None:
        viewer_canvas.close()

    print(f"\nSession complete. Captured {captured_count} frames.")

if __name__ == "__main__":
    main()
