# 2026-11-10 18:47:00 创建描述器逐位一致性、相机往返和物理可复现测试。
"""保证原函数数学定义未被包装或加速改变。"""
import hashlib
from pathlib import Path

import numpy as np

from descriptor import deformation_descriptor
from perception.descriptor_runner import timed_deformation_descriptor
from sim.config import project, lift

EXPECTED_SHA256 = "2a8092af6d13734b4b66640cb3000b10376c8353957ac31ad37606a11f9d5383"


def reference_descriptor(x_ref, x, w, p_l, p_r):
    """测试中独立照抄论文定义，与交付函数逐位比较。"""
    keep = w > 0
    x_ref, x, w = x_ref[keep], x[keep], w[keep]
    sw = w.sum()
    c_ref = (w[:, None] * x_ref).sum(0) / sw
    c = (w[:, None] * x).sum(0) / sw
    h = (w[:, None] * (x_ref - c_ref)).T @ (x - c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = c - r @ c_ref
    x_al = x_ref @ r.T + t
    res = x - x_al
    e_tot = np.sqrt((w * (res ** 2).sum(1)).sum() / w.sum())
    e1 = (p_l - p_r) / np.linalg.norm(p_l - p_r)
    g_up = np.array([0.0, 0.0, 1.0])
    e3 = g_up - (g_up @ e1) * e1
    e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    q = np.stack([e1, e2, e3], axis=1)
    o = 0.5 * (p_l + p_r)
    rt = res @ q
    uv = (x_al - o) @ q[:, :2]
    uv -= (w[:, None] * uv).sum(0) / w.sum()
    u, v = uv[:, 0], uv[:, 1]
    a_in = np.stack([u, v], axis=1)
    sw_sqrt = np.sqrt(w)
    g1 = np.linalg.lstsq(a_in * sw_sqrt[:, None], rt[:, 0] * sw_sqrt, rcond=None)[0]
    g2 = np.linalg.lstsq(a_in * sw_sqrt[:, None], rt[:, 1] * sw_sqrt, rcond=None)[0]
    alpha = g1[0]
    beta = 0.5 * (g1[1] + g2[0])
    a_out = np.stack([np.ones_like(u), u, v, 0.5 * u ** 2, u * v], axis=1)
    co = np.linalg.lstsq(a_out * sw_sqrt[:, None], rt[:, 2] * sw_sqrt, rcond=None)[0]
    g_sym = np.array([[alpha, beta], [beta, g2[1]]])
    sv = np.linalg.svd(np.eye(2) + g_sym, compute_uv=False)
    return dict(alpha=alpha, beta=beta, theta=co[4], kappa=co[3], e_tot=e_tot,
                g22=g2[1], ovalization=1.0 - sv[1] / sv[0])


def test_descriptor_file_unchanged():
    descriptor_path = Path(__file__).resolve().parents[1] / "descriptor.py"
    digest = hashlib.sha256(descriptor_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256


def test_timed_wrapper_bitwise_parity():
    rng = np.random.default_rng(123)
    for _ in range(8):
        x_ref = rng.normal(size=(180, 3)) * np.array([0.15, 0.20, 0.02])
        x = x_ref @ np.eye(3) + rng.normal(scale=0.004, size=x_ref.shape)
        w = rng.uniform(0.0, 1.0, 180)
        p_l, p_r = np.array([0.45, 0.2, 0.95]), np.array([0.45, -0.2, 0.95])
        actual = deformation_descriptor(x_ref, x, w, p_l, p_r)
        expected = reference_descriptor(x_ref, x, w, p_l, p_r)
        wrapped, elapsed = timed_deformation_descriptor(x_ref, x, w, p_l, p_r)
        assert elapsed >= 0
        for key in expected:
            assert actual[key] == expected[key], key
            assert wrapped[key] == actual[key], key


def test_camera_projection_depth_lift_roundtrip():
    rng = np.random.default_rng(9)
    points = rng.uniform([0.2, -0.4, 0.8], [0.8, 0.4, 1.1], size=(100, 3))
    pixels_depth = project(points)
    reconstructed = lift(pixels_depth[:, :2], pixels_depth[:, 2])
    np.testing.assert_allclose(reconstructed, points, rtol=0, atol=1e-12)
