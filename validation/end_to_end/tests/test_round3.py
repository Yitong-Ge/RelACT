# 2026-11-13 13:35:24 新增薄布仅限制拉伸、允许压缩屈曲的PBD回归；此前于13:18:47增加局部抓取测试。
import numpy as np

from sim.config import EpisodeConfig
from sim.physics import MassSpringCloth, hand_trajectory, _project_strains_jit


def test_all_structural_and_shear_grid_edges_are_present():
    cfg = EpisodeConfig()
    cloth = MassSpringCloth(cfg)
    actual = {kind: set() for kind in (0, 1)}
    for a, b, kind in zip(cloth.ia, cloth.ib, cloth.kind):
        if kind in actual:
            actual[kind].add((int(a), int(b)))
    expected = {0: set(), 1: set()}
    for i in range(cfg.nx):
        for j in range(cfg.ny):
            a = i * cfg.ny + j
            for di, dj, kind in ((1, 0, 0), (0, 1, 0), (1, 1, 1), (1, -1, 1)):
                if i + di < cfg.nx and 0 <= j + dj < cfg.ny:
                    expected[kind].add((a, (i + di) * cfg.ny + j + dj))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert len(actual[0]) == (cfg.nx - 1) * cfg.ny + cfg.nx * (cfg.ny - 1)
    assert len(actual[1]) == 2 * (cfg.nx - 1) * (cfg.ny - 1)


def test_every_spring_endpoint_matches_its_material_grid_offset():
    cfg = EpisodeConfig()
    cloth = MassSpringCloth(cfg)
    offsets = {(int(a), int(b)): int(kind) for a, b, kind in zip(cloth.ia, cloth.ib, cloth.kind)}
    for (a, b), kind in offsets.items():
        ia, ja = divmod(a, cfg.ny)
        ib, jb = divmod(b, cfg.ny)
        di, dj = ib - ia, jb - ja
        assert di > 0 or dj > 0
        assert 0 <= ib < cfg.nx and 0 <= jb < cfg.ny
        if kind == 0:
            assert (di, dj) in ((1, 0), (0, 1))
        elif kind == 1:
            assert (di, dj) in ((1, 1), (1, -1))
        else:
            assert (di == 0 or dj == 0)
            assert max(di, dj) in (2, 4, 8, 16, 32)
    assert np.isfinite(cloth.rest).all()


def test_local_grasp_patches_leave_four_corners_free():
    cfg = EpisodeConfig()
    cloth = MassSpringCloth(cfg)
    assert cfg.grasp_grid_intervals_u == 5
    assert cfg.grasp_grid_intervals_v == 14
    assert cloth.pin_mask.sum() == 2 * 6 * 15
    rows = cloth.pin_mask.reshape(cfg.nx, cfg.ny)
    assert not rows[0, 0] and not rows[0, -1]
    assert not rows[-1, 0] and not rows[-1, -1]
    for side in (0, 1):
        selected = cloth.uv[cloth.pin_mask & (np.where(cloth.uv[:, 0] > 0, 0, 1) == side)]
        assert selected.shape == (90, 2)
        assert np.isclose(np.ptp(selected[:, 0]), 5 * cfg.length / (cfg.nx - 1))
        assert np.isclose(np.ptp(selected[:, 1]), 14 * cfg.width / (cfg.ny - 1))


def test_grasp_alignment_and_transport_spacing():
    cfg = EpisodeConfig()
    cloth = MassSpringCloth(cfg)
    centers, rotations = hand_trajectory(cfg, 0.6)
    assert np.isclose(np.linalg.norm(centers[0] - centers[1]), cfg.initial_grasp_spacing)
    assert np.allclose(cloth._targets(centers, rotations), cloth.initial[cloth.pin_mask], atol=1e-12)
    centers, _ = hand_trajectory(cfg, 1.6)
    assert np.isclose(np.linalg.norm(centers[0] - centers[1]), 0.19)


def test_strain_limiter_caps_extension_but_allows_compression_buckling():
    cfg = EpisodeConfig()
    cloth = MassSpringCloth(cfg)
    ia = cloth.limit_ia[:1]
    ib = cloth.limit_ib[:1]
    rest = cloth.limit_rest[:1]
    no_pins = np.zeros(cloth.n, bool)
    x = cloth.initial.copy()
    a, b = ia[0], ib[0]
    x[b] = x[a] + (x[b] - x[a]) * 0.9
    compressed = x.copy()
    _project_strains_jit(x, ia, ib, rest, no_pins, False, cfg.strain_limit, iterations=10)
    assert np.array_equal(x, compressed)
    x = cloth.initial.copy()
    x[b] = x[a] + (x[b] - x[a]) * 1.1
    _project_strains_jit(x, ia, ib, rest, no_pins, False, cfg.strain_limit, iterations=10)
    distance = np.linalg.norm(x[b] - x[a])
    assert np.isclose(distance, rest[0] * (1 + cfg.strain_limit))
