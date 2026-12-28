# 2026-11-13 15:17:54 新增XPBD二面角梯度、材料边双向应变界限及完整网格约束回归。
import numpy as np

from sim.config import EpisodeConfig
from sim.physics import create_cloth
from sim.xpbd import dihedral_and_gradients, xpbd_substep


def test_dihedral_gradient_matches_finite_difference():
    rng = np.random.default_rng(42)
    points = rng.normal(size=(4, 3))
    angle, *gradients = dihedral_and_gradients(*points)
    assert np.isfinite(angle)
    for vertex in range(4):
        for axis in range(3):
            step = 1e-6
            plus, minus = points.copy(), points.copy()
            plus[vertex, axis] += step
            minus[vertex, axis] -= step
            numeric = (dihedral_and_gradients(*plus)[0] -
                       dihedral_and_gradients(*minus)[0]) / (2 * step)
            assert np.isclose(numeric, gradients[vertex][axis], atol=1e-6)


def test_xpbd_has_all_structural_shear_edges_and_two_triangles_per_bend():
    cfg = EpisodeConfig()
    cloth = create_cloth(cfg)
    assert len(cloth.ia) == ((cfg.nx - 1) * cfg.ny + cfg.nx * (cfg.ny - 1) +
                             2 * (cfg.nx - 1) * (cfg.ny - 1))
    assert len(cloth.bend0) == 3530
    assert cloth.pin_mask.sum() == 180


def test_xpbd_distance_bounds_cap_extension_and_severe_compression():
    for distance, expected in ((0.011, 0.01005), (0.009, 0.0095)):
        x = np.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
        velocity = np.zeros_like(x)
        previous = np.empty_like(x)
        ia = np.array([0], dtype=np.int32)
        ib = np.array([1], dtype=np.int32)
        rest = np.array([0.01])
        empty_i = np.empty(0, dtype=np.int32)
        xpbd_substep(x, velocity, previous, np.empty(1), np.empty(0),
                     ia, ib, rest, empty_i, empty_i, empty_i, empty_i,
                     np.zeros(2, dtype=bool), np.zeros((2, 3)), False,
                     0.005, 0.95, 0.01, 1, 0.0, 1 / 1200, -np.inf)
        assert np.isclose(np.linalg.norm(x[1] - x[0]), expected, atol=1e-8)
