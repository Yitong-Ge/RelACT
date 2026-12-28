# 2026-11-14 13:40:09 新增孤立顶点与相反面法向抵消的退化渲染回归；此前13:20:54新增上表面集成测试。
import numpy as np

from sim.surface import top_surface_positions
from sim.config import EpisodeConfig, project
from sim.episode import generate_episode


def test_flat_mid_surface_offsets_to_top_by_half_thickness():
    positions = np.array([[0., 0., 0.9], [0., 1., 0.9], [1., 0., 0.9], [1., 1., 0.9]])
    triangles = np.array([[0, 2, 1], [2, 3, 1]])
    top = top_surface_positions(positions, triangles, 0.02)
    assert np.allclose(top[:, :2], positions[:, :2])
    assert np.allclose(top[:, 2], 0.91)


def test_top_surface_supports_frame_sequences_without_changing_mid_surface():
    positions = np.array([[0., 0., 0.9], [0., 1., 0.9], [1., 0., 0.9], [1., 1., 0.9]])
    triangles = np.array([[0, 2, 1], [2, 3, 1]])
    sequence = np.stack([positions, positions + [0.2, -0.1, 0.3]])
    original = sequence.copy()
    top = top_surface_positions(sequence, triangles, 0.02)
    assert top.shape == sequence.shape
    assert np.array_equal(sequence, original)
    assert np.allclose(top[0, :, 2], 0.91)
    assert np.allclose(top[1, :, 2], 1.21)


def test_episode_render_depth_and_truth_projection_share_top_surface():
    cfg = EpisodeConfig(duration=1 / 30, ssaa=1, occlusion="none")
    data = generate_episode(cfg)
    assert np.allclose(data["positions"][0, :, 2], cfg.midplane_height)
    assert np.allclose(data["surface_positions"][0, :, 2], cfg.midplane_height + cfg.thickness / 2)
    assert np.allclose(data["vertex_pixels"], project(data["surface_positions"]), atol=1e-5)
    center = len(data["uv"]) // 2
    px, py, pz = data["vertex_pixels"][0, center]
    rendered_depth = data["clean_depth"][0, int(np.floor(py)), int(np.floor(px))]
    assert abs(float(rendered_depth) - float(pz)) < 1e-3


def test_degenerate_isolated_vertex_uses_up_normal_without_affecting_regular_vertices():
    positions = np.array([[0., 0., 0.9], [0., 1., 0.9], [1., 0., 0.9], [1., 1., 0.9],
                          [0.4, 0.4, 0.9]])
    triangles = np.array([[0, 2, 1], [2, 3, 1]])
    top = top_surface_positions(positions, triangles, 0.02)
    np.testing.assert_allclose(top[:4, 2], 0.91)
    np.testing.assert_allclose(top[4], [0.4, 0.4, 0.91])
    assert np.isfinite(top).all()


def test_opposite_face_normals_at_shared_vertex_have_finite_fallback():
    positions = np.array([
        [0., 0., 0.9], [1., 0., 0.9], [0., 1., 0.9],
        [-1., 0., 0.9], [0., -1., 0.9],
    ])
    triangles = np.array([[0, 1, 2], [0, 4, 3]])
    top = top_surface_positions(positions, triangles, 0.02)
    assert np.isfinite(top).all()
    np.testing.assert_allclose(top[0], [0., 0., 0.91])
    np.testing.assert_allclose(np.linalg.norm(top - positions, axis=1), 0.01)
