# 2026-11-11 22:22:07 第二轮改为非周期多尺度噪声与随机印花，弱纹理仅降低对比度；此前于2026-11-10 18:13:00创建周期织物纹理。
"""固定随机种子的非周期织物/印花纹理，避免规则经纬图案产生摩尔纹。"""
import cv2
import numpy as np


def make_texture(kind="rich", size=512, seed=1234):
    rng = np.random.default_rng(seed)

    def noise(grid):
        coarse = rng.normal(0, 1, (grid, grid)).astype(np.float32)
        return cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC).astype(np.float64)

    broad, middle, fine = noise(9), noise(37), noise(137)
    grain = rng.normal(0, 1, (size, size))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    motifs = np.zeros((size, size), np.float64)
    # 随机位置、大小和色调的柔软印花斑块，不包含空间周期。
    for _ in range(22):
        cx, cy = rng.uniform(0, size, 2)
        rx, ry = rng.uniform(0.025 * size, 0.11 * size, 2)
        angle = rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy
        u = np.cos(angle) * dx + np.sin(angle) * dy
        v = -np.sin(angle) * dx + np.cos(angle) * dy
        radius = (u / rx) ** 2 + (v / ry) ** 2
        motifs += rng.choice([-1.0, 1.0]) * np.clip(1.0 - radius, 0.0, 1.0) ** 0.7
    if kind == "rich":
        contrast, color_gain = 1.0, 1.0
    elif kind == "medium":
        contrast, color_gain = 0.38, 0.45
    elif kind == "weak":
        contrast, color_gain = 0.055, 0.08
    else:
        raise ValueError(f"未知纹理档位: {kind}")
    base = np.array([166.0, 102.0, 61.0])
    lum = contrast * (30 * broad + 24 * middle + 14 * fine + 6 * grain + 24 * motifs)
    chroma = color_gain * np.stack([16 * broad, 12 * middle, 15 * fine], axis=-1)
    return np.clip(base + lum[..., None] + chroma, 0, 255).astype(np.uint8)
