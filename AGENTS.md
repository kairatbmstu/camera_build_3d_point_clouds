# Agent instructions

## Project: Single-camera 3D point cloud generator

### Run commands
```bash
pip install -r requirements.txt
source .venv/bin/activate
python single_camera_pcd.py path/to/image.jpg -o output.ply
```

Run with macOS GPU:
```bash
python single_camera_pcd.py path/to/image.jpg --device mps
```

### Webcam live capture
```bash
python webcam_pcd.py --device mps
```

Controls:
- `[c]` — capture current frame as PLY
- `[r]` — toggle continuous recording
- `[m]` — merge all captured point clouds into one PLY
- `[q]` — quit

### Lint / typecheck
No lint/typecheck configured for this project.

### Notes
- First run downloads MiDaS model (~300MB) on first use.
- MiDaS DPT_Large model used by default.
- Depth scale factor is hardcoded at 5.0 in `depth_to_point_cloud` — tune for your scene.
