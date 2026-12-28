# 2026-11-13 15:17:54 回合网格改用XPBD候选工厂，上表面渲染/深度/投影逻辑保持不变；此前于13:17:15统一2cm厚度上表面。
"""生成完整回合，并保留每个网格顶点的真值投影和可见性。"""
import argparse
import json
from pathlib import Path
import time

import imageio.v3 as iio
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import EpisodeConfig, project
from .physics import create_cloth, simulate_episode
from .renderer import Renderer, add_depth_noise, points_visibility
from .surface import top_surface_positions


def generate_episode(cfg, frame_dir=None, simulation=None):
    started = time.perf_counter()
    positions, hands, rotations, coupled, times = simulate_episode(cfg) if simulation is None else simulation
    assert len(positions) == cfg.n_frames, (len(positions), cfg.n_frames)
    cloth = create_cloth(cfg)
    surface_positions = (top_surface_positions(positions, cloth.triangles(), cfg.thickness)
                         if cfg.object_type == "cloth" else positions.astype(np.float64).copy())
    renderer = Renderer(cfg, cloth)
    rng = np.random.default_rng(918273 + cfg.seed)
    image_rng = np.random.default_rng(192837 + cfg.seed)
    shape = (cfg.n_frames, 480, 640)
    rgb = np.empty(shape + (3,), np.uint8)
    depth = np.empty(shape, np.float32)
    clean_depth = np.empty(shape, np.float16)
    mask = np.empty(shape, bool)
    vertex_pixels = np.empty((cfg.n_frames, len(cloth.uv), 3), np.float32)
    vertex_visible = np.empty((cfg.n_frames, len(cloth.uv)), bool)
    reference_tri = reference_bary = None
    frame_path = Path(frame_dir) if frame_dir else None
    if frame_path:
        frame_path.mkdir(parents=True, exist_ok=True)
    for frame in range(cfg.n_frames):
        renderer._current_t = float(times[frame])
        image, z, semantic, tri_map, bary = renderer.render(surface_positions[frame], hands[frame], rotations[frame])
        image = cv2.GaussianBlur(image, (0, 0), cfg.blur_sigma, borderType=cv2.BORDER_REFLECT)
        image = np.clip(image + image_rng.normal(0.0, cfg.sensor_noise, image.shape), 0, 255).astype(np.uint8)
        noisy = add_depth_noise(z, semantic == 1, rng, cfg.depth_sigma, cfg.dropout, cfg.edge_dropout)
        rgb[frame], depth[frame], clean_depth[frame] = image, noisy, z.astype(np.float16)
        mask[frame] = semantic == 1
        vertex_pixels[frame] = project(surface_positions[frame])
        vertex_visible[frame] = points_visibility(surface_positions[frame], z, semantic)
        if frame == cfg.tau0_frame:
            reference_tri, reference_bary = tri_map.copy(), bary.copy()
        if frame_path:
            iio.imwrite(frame_path / f"{frame:04d}.jpg", image, quality=92)
    return dict(positions=positions.astype(np.float32), surface_positions=surface_positions.astype(np.float32),
                hands=hands.astype(np.float32),
                rotations=rotations.astype(np.float32), coupled=coupled.astype(np.float32),
                times=times.astype(np.float32), rgb=rgb, depth=depth, clean_depth=clean_depth,
                mask=mask, vertex_pixels=vertex_pixels, vertex_visible=vertex_visible,
                triangles=cloth.triangles().astype(np.int32), uv=cloth.uv.astype(np.float32),
                reference_tri=reference_tri, reference_bary=reference_bary,
                generation_seconds=np.array(time.perf_counter() - started))


def save_m1_checkpoints(data, cfg, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen = [cfg.tau0_frame, int(2.5 * cfg.fps), int(4.5 * cfg.fps)]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 10.0), constrained_layout=True)
    for row, frame in enumerate(chosen):
        axes[row, 0].imshow(data["rgb"][frame])
        axes[row, 0].set_title(f"RGB · t={data['times'][frame]:.2f}s")
        im = axes[row, 1].imshow(data["clean_depth"][frame], cmap="viridis", vmin=0.4, vmax=1.2)
        axes[row, 1].set_title("Metric depth [m]")
        axes[row, 2].imshow(data["mask"][frame], cmap="gray")
        axes[row, 2].set_title("Ground-truth cloth mask")
        for ax in axes[row]:
            ax.axis("off")
    fig.colorbar(im, ax=axes[:, 1], shrink=0.5)
    fig.savefig(out / "m1_rgb_depth_mask.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    for ax, frame in zip(axes, chosen):
        ax.imshow(data["rgb"][frame])
        p = data["vertex_pixels"][frame][::5]
        visible = data["vertex_visible"][frame][::5]
        ax.scatter(p[visible, 0], p[visible, 1], s=8, facecolors="none", edgecolors="#2a78d6", label="visible")
        ax.scatter(p[~visible, 0], p[~visible, 1], s=10, marker="x", c="#eb6834", label="occluded")
        ax.set_title(f"Projection · {data['times'][frame]:.2f}s")
        ax.set_xlim(0, 640)
        ax.set_ylim(480, 0)
        ax.axis("off")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.savefig(out / "m1_projection_overlay.png", dpi=160)
    plt.close(fig)
    summary = {
        "frames": int(cfg.n_frames), "tau0_frame": int(cfg.tau0_frame),
        "depth_units": "metres", "image_size": [640, 480],
        "finite_depth_fraction": float(np.mean(data["clean_depth"] > 0)),
        "object_depth_range_m": [float(data["clean_depth"][data["mask"]].min()),
                                 float(data["clean_depth"][data["mask"]].max())],
        "visible_vertex_fraction": float(data["vertex_visible"].mean()),
        "position_finite": bool(np.isfinite(data["positions"]).all()),
        "generation_seconds": float(data["generation_seconds"]),
    }
    (out / "m1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/checkpoints")
    parser.add_argument("--frames", default="")
    args = parser.parse_args()
    cfg = EpisodeConfig(seed=0, keep_frames=bool(args.frames))
    data = generate_episode(cfg, args.frames or None)
    summary = save_m1_checkpoints(data, cfg, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
