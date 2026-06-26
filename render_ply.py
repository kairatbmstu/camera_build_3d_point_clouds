"""Render a colored PLY point cloud: a static multi-view PNG + an interactive HTML."""
import sys
from pathlib import Path

import numpy as np


def load_ply(path):
    with open(path) as f:
        n = 0
        while True:
            line = f.readline()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        data = np.loadtxt(f, max_rows=n)
    pts = data[:, :3]
    cols = data[:, 3:6]
    return pts, cols


def static_png(pts, cols, out_path, n_sample=60000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(pts) > n_sample:
        idx = np.random.choice(len(pts), n_sample, replace=False)
        p, c = pts[idx], cols[idx]
    else:
        p, c = pts, cols

    # Brighten the (dark) source colors with a gamma curve so they read on screen.
    cb = np.clip(c, 0, 1) ** 0.45

    views = [(20, -60), (10, -90), (30, -130)]
    fig = plt.figure(figsize=(18, 6))
    for i, (elev, azim) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=cb, s=1.2, marker=".", linewidths=0)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_facecolor("black")
        ax.set_title(f"view {i}  (elev={elev}, azim={azim})", fontsize=9, color="white")
    fig.patch.set_facecolor("black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, facecolor="black")
    plt.close(fig)
    print(f"Saved static render -> {out_path}  ({len(p)} pts shown)")


def interactive_html(pts, cols, out_path, n_sample=200000):
    import plotly.graph_objects as go

    if len(pts) > n_sample:
        idx = np.random.choice(len(pts), n_sample, replace=False)
        p, c = pts[idx], cols[idx]
    else:
        p, c = pts, cols

    rgb = (np.clip(c, 0, 1) * 255).astype(int)
    colorstr = [f"rgb({r},{g},{b})" for r, g, b in rgb]

    fig = go.Figure(data=[go.Scatter3d(
        x=p[:, 0], y=p[:, 1], z=p[:, 2],
        mode="markers",
        marker=dict(size=1.2, color=colorstr, opacity=1.0),
    )])
    fig.update_layout(
        scene=dict(aspectmode="data", bgcolor="black",
                   xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)),
        paper_bgcolor="black", margin=dict(l=0, r=0, t=0, b=0),
    )
    fig.write_html(out_path)
    print(f"Saved interactive viewer -> {out_path}  ({len(p)} pts)")


def main():
    ply = Path(sys.argv[1] if len(sys.argv) > 1 else "captures/photo_20260624_175145.ply")
    stem = ply.with_suffix("")
    print(f"Loading {ply} ...")
    pts, cols = load_ply(ply)
    print(f"Loaded {len(pts)} points.")
    static_png(pts, cols, f"{stem}_render.png")
    interactive_html(pts, cols, f"{stem}_viewer.html")


if __name__ == "__main__":
    main()
