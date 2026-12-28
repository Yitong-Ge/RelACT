# 2026-11-13 19:28:09 新增整组零有效回合的空指标回归测试；此前于13:18:47为第三轮分割失败测试显式提供上表面几何。
import numpy as np
from types import SimpleNamespace

from eval.metrics import episode_auc, episode_metrics, group_component_metrics
from eval.run_batch import _aggregate_weight_records, make_conditions
from perception.pipeline import (depth_consistency_weights, irls_descriptor_series,
                                 segmentation_failure_result, smooth_descriptor_series,
                                 temporal_consistency_weights)
from sim.config import EpisodeConfig
from sim.physics import MassSpringCloth, hand_trajectory, simulate_episode
from sim.renderer import Renderer


def test_depth_consistency_rejects_local_spike():
    depth = np.full((2, 9, 9), 0.6, np.float32)
    depth[1, 4, 4] = 0.65
    tracks = np.full((2, 1, 2), 4.0)
    weights = np.ones((2, 1))
    output = depth_consistency_weights(depth, tracks, weights, sigma=0.002)
    assert output[0, 0] == 1.0
    assert output[1, 0] == 0.0


def test_irls_downweights_synthetic_outlier():
    rng = np.random.default_rng(42)
    u, v = np.meshgrid(np.linspace(-0.15, 0.15, 8), np.linspace(-0.1, 0.1, 7))
    ref = np.column_stack([u.ravel(), v.ravel(), np.zeros(u.size)])
    current = ref.copy()
    current[:, 0] += 0.02 * ref[:, 0]
    current[:, 2] += 0.3 * ref[:, 0] ** 2
    current += rng.normal(0, 2e-4, current.shape)
    current[0, 2] += 0.08
    weights = np.ones((1, len(ref)))
    hands = np.array([[[0.19, 0, 0.9], [-0.19, 0, 0.9]]])
    _, final_weights, _ = irls_descriptor_series(ref, current[None], weights, hands)
    assert 0 <= final_weights[0, 0] < 0.05
    assert np.median(final_weights[0, 1:]) > 0.5


def test_group_bootstrap_uses_episode_records():
    results = []
    for offset in (0.0, 0.01, 0.02):
        truth = np.zeros((8, 5))
        estimate = np.full((8, 5), offset)
        results.append(dict(eta_full=estimate, eta_oracle=truth, eta_oracle_visible=truth))
    output = group_component_metrics(results, n_boot=100, seed=7)
    assert output["alpha"]["rmse"] == np.sqrt(np.mean(np.array([0.0, 1.0, 2.0]) ** 2))
    assert len(output["alpha"]["rmse_ci95"]) == 2
    assert output["alpha"]["bootstrap_episodes"] == 3


def test_empty_metric_group_returns_nan_instead_of_concatenating():
    output = group_component_metrics([], n_boot=100, seed=7)
    assert output["alpha"]["n"] == 0
    assert np.isnan(output["alpha"]["rmse"])
    assert np.isnan(output["alpha"]["rmse_ci95"]).all()
    assert output["alpha"]["bootstrap_episodes"] == 0
    assert output["alpha"]["bootstrap_replicates"] == 100


def test_levels_share_all_randomized_condition_settings():
    conditions = make_conditions(reps=10)
    for failure in ("distance", "lateral", "jitter"):
        for rep in range(10):
            selected = [c["cfg"] for c in conditions
                        if c.get("failure") == failure and c["rep"] == rep]
            assert len(selected) == 4
            for key in ("seed", "texture", "occlusion", "n_points", "smoothing_window",
                        "temporal_consistency", "temporal_speed_threshold"):
                assert len({getattr(cfg, key) for cfg in selected}) == 1


def test_centered_smoothing_preserves_length_and_endpoints():
    eta = np.zeros((7, 5))
    eta[3, 0] = 5.0
    eta[0, 1] = 2.0
    output = smooth_descriptor_series(eta, 5)
    assert output.shape == eta.shape
    assert output[3, 0] == 1.0
    assert output[1, 0] == 5.0 / 4
    assert output[0, 1] == 2.0 / 3
    assert np.array_equal(output, smooth_descriptor_series(output, 1))


def test_temporal_consistency_downweights_velocity_jump():
    tracks = np.zeros((8, 2, 2))
    tracks[:, 1, 0] = np.arange(8)
    tracks[5, 0, 0] = 80.0
    weights = np.ones((8, 2))
    output = temporal_consistency_weights(tracks, weights, min_threshold=2.0)
    assert output[5, 1] == 0.0
    assert np.all(output[1:, 0] == 1.0)


def test_episode_auc_direction_and_bootstrap():
    result = episode_auc([2.0, 3.0, 4.0], [0.0, 1.0, 1.5], n_boot=100, seed=3)
    assert result["auc"] == 1.0
    assert result["auc_ci95"] == [1.0, 1.0]


def test_material_point_reconstruction_from_triangle_barycentrics():
    positions = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                          [[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]])
    triangles = np.array([[0, 1, 2]])
    bary = np.array([[0.2, 0.3, 0.5]])
    points = np.einsum("ni,tnij->tnj", bary, positions[:, triangles])
    assert np.allclose(points[:, 0], [[0.3, 0.5, 0.0], [0.3, 0.5, 1.0]])


def test_reversed_cloth_winding_is_pixelwise_equal_and_arms_stay_outside_center():
    cfg = EpisodeConfig(occlusion="medium", ssaa=1)
    cloth = MassSpringCloth(cfg)
    renderer = Renderer(cfg, cloth)
    hands, rotations = hand_trajectory(cfg, 3.0)
    renderer._current_t = 3.0
    original = renderer.cloth_triangles.copy()
    forward = renderer.render(cloth.initial, hands, rotations)
    renderer.cloth_triangles = original[:, ::-1].copy()
    reverse = renderer.render(cloth.initial, hands, rotations)
    assert np.array_equal(forward[0], reverse[0])
    assert np.array_equal(forward[1], reverse[1])
    assert np.array_equal(forward[2], reverse[2])
    assert np.count_nonzero(forward[2][220:261, 300:341] == 4) == 0


def test_recorded_hands_match_interpolated_grasp_targets_at_every_output_substep():
    cfg = EpisodeConfig(duration=0.8)
    positions, hands, rotations, coupled, times = simulate_episode(cfg)
    cloth = MassSpringCloth(cfg)
    for frame in range(cfg.tau0_frame + 1, len(times)):
        target = cloth._targets(hands[frame], rotations[frame])
        error = np.linalg.norm(positions[frame, cloth.pin_mask] - target, axis=1)
        assert np.max(error) < 1e-10


def test_segmentation_sampling_failure_is_saved_without_ground_truth_fallback():
    cfg = EpisodeConfig(duration=0.8)
    cloth = MassSpringCloth(cfg)
    times = np.arange(cfg.n_frames) / cfg.fps
    positions = np.broadcast_to(cloth.initial, (cfg.n_frames, cloth.n, 3)).copy()
    hands = np.stack([hand_trajectory(cfg, t)[0] for t in times])
    data = dict(positions=positions, surface_positions=positions, uv=cloth.uv, hands=hands,
                coupled=np.ones(cfg.n_frames), times=times, generation_seconds=np.array(0.1))
    result = segmentation_failure_result(
        data, cfg, np.zeros((480, 640), bool), 0.2, 0.1,
        SimpleNamespace(segment_seconds=0.01), "SAM有效区域仅可采样2点")
    assert str(result["pipeline_status"]) == "segmentation_failure"
    assert int(result["n_sample_points"]) == 0
    assert len(result["sample_tri"]) == 0
    assert np.isfinite(result["eta_oracle"]).all()
    assert np.isnan(result["eta_full"]).all()
    assert not result["true_visible"].any()
    metrics = episode_metrics(result)
    assert metrics["pipeline_status"] == "segmentation_failure"
    assert metrics["tracking"]["valid_visible_points"] == 0
    assert np.isnan(metrics["tracking"]["visibility_accuracy"])
def test_weight_statistics_are_pooled_without_empty_record_dilution():
    records = [dict(n=1, zeroed_fraction=1.0, downweighted_fraction=1.0, mean_weight_ratio=0.0),
               dict(n=99, zeroed_fraction=0.0, downweighted_fraction=0.0, mean_weight_ratio=1.0),
               dict(n=0, zeroed_fraction=0.0, downweighted_fraction=0.0, mean_weight_ratio=1.0)]
    output = _aggregate_weight_records(records)
    assert output["n"] == 100
    assert output["zeroed_fraction"] == 0.01
    assert output["downweighted_fraction"] == 0.01
    assert abs(output["mean_weight_ratio"] - 0.99) < 1e-12


