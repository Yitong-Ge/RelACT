# 2026-12-06 14:52:50 CST 静态修正失败计数与秩诊断分离；此前 14:41:47 新建解析毛巾仿真、有效性和逐 trial 评价草案；未运行。
"""新受控验证外层实验；仅 descriptor.py 来自已核验核心实现。"""
from __future__ import annotations

import traceback
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from conditions import COMPONENTS, Condition
from config import Settings
from descriptor import deformation_descriptor, grasp_frame


@dataclass(frozen=True)
class Truth:
    alpha: float = 0.0
    beta: float = 0.0
    theta: float = 0.0
    kappa: float = 0.0


class TrialError(RuntimeError):
    def __init__(self, status: str, reason: str, **details: Any):
        super().__init__(reason)
        self.status = status
        self.reason = reason
        self.details = details


def _range(cfg: dict[str, Any], component: str) -> float:
    return float(cfg[f"deformation.{component}_half_range"])


def make_truth(condition: Condition, cfg: dict[str, Any], rng: np.random.Generator) -> Truth:
    if condition.truth_mode == "random":
        return Truth(*(rng.uniform(-_range(cfg, k), _range(cfg, k)) for k in COMPONENTS))
    if condition.truth_mode == "zero":
        return Truth()
    values = {k: 0.0 for k in COMPONENTS}
    values[condition.excited_component] = condition.excitation_sign * _range(
        cfg, condition.excited_component)
    return Truth(**values)


def _rot(axis: list[float], angle: float) -> np.ndarray:
    axis_array = np.asarray(axis, dtype=np.float64)
    axis_array /= np.linalg.norm(axis_array)
    x, y, z = axis_array
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return _rot([0.0, 0.0, 1.0], yaw) @ _rot([0.0, 1.0, 0.0], pitch) @ _rot([1.0, 0.0, 0.0], roll)


def _camera_rotation(cfg: dict[str, Any]) -> np.ndarray:
    position = np.asarray(cfg["camera.position_m"], dtype=np.float64)
    target = np.asarray(cfg["camera.look_at_m"], dtype=np.float64)
    z = target - position
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(x, z)  # 与 C 的 OpenCV 右/下/前约定一致。
    return np.stack([x, y, z], axis=1)


def _sample_material_points(cfg: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    length = float(cfg["object.length_m"])
    width = float(cfg["object.width_m"])
    half_span = float(cfg["object.hand_u_half_span_fraction"]) * length
    hands = np.array([[half_span, 0.0], [-half_span, 0.0]])
    gu, gv = np.meshgrid(
        np.linspace(-length / 2.0, length / 2.0, int(cfg["object.grid_nu"])),
        np.linspace(-width / 2.0, width / 2.0, int(cfg["object.grid_nv"])),
    )
    points = np.stack([gu.ravel(), gv.ravel()], axis=1)
    distance = np.min(np.linalg.norm(points[:, None, :] - hands[None], axis=2), axis=1)
    candidates = points[distance > float(cfg["object.hand_radius_m"])]
    n_requested = int(cfg["sampling.n_points"])
    if len(candidates) < n_requested:
        raise TrialError(
            "insufficient_candidates",
            f"避手后候选点 {len(candidates)} 少于 M={n_requested}",
            n_candidates=int(len(candidates)), n_sampled=0)
    indices = rng.choice(len(candidates), size=n_requested, replace=False)
    return candidates[indices], hands, int(len(candidates))


def _shape(
    uv: np.ndarray,
    truth: Truth,
    kappa0: float,
    eps_v: float,
    omega: float,
    deformed: bool,
) -> np.ndarray:
    u, v = uv[:, 0], uv[:, 1]
    if deformed:
        gradient = np.array([[truth.alpha, truth.beta], [truth.beta, eps_v]])
        displacement = uv @ gradient.T + omega * np.stack([-v, u], axis=1)
        z = 0.5 * (kappa0 + truth.kappa) * u ** 2 + truth.theta * u * v
    else:
        displacement = np.zeros_like(uv)
        z = 0.5 * kappa0 * u ** 2
    xy = uv + displacement
    return np.stack([xy[:, 0], xy[:, 1], z], axis=1)


def _observe(
    points_world: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    visible: np.ndarray,
    use_depth: bool,
    corrupt_occluded: bool,
) -> tuple[np.ndarray, np.ndarray]:
    r_wc = _camera_rotation(cfg)
    camera_position = np.asarray(cfg["camera.position_m"], dtype=np.float64)
    camera_points = (points_world - camera_position) @ r_wc
    z = camera_points[:, 2].copy()
    fx, fy = float(cfg["camera.fx_px"]), float(cfg["camera.fy_px"])
    cx, cy = float(cfg["camera.cx_px"]), float(cfg["camera.cy_px"])
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = np.stack([fx * camera_points[:, 0] / z + cx,
                           fy * camera_points[:, 1] / z + cy], axis=1)
    min_depth = float(cfg["camera.min_positive_depth_m"])
    valid = np.isfinite(pixels).all(axis=1) & np.isfinite(z) & (z > min_depth)

    # 即使 sigma/p 为 0 也保留随机调用结构；每个 trial 使用独立派生 seed。
    pixels += rng.normal(0.0, float(cfg["noise.pixel_sigma_px"]), pixels.shape)
    depth_scale = float(cfg["noise.depth_sigma_at_reference_m"])
    depth_reference = float(cfg["noise.depth_reference_distance_m"])
    z += rng.normal(0.0, 1.0, len(z)) * depth_scale * (z / depth_reference) ** 2
    valid &= rng.uniform(size=len(z)) >= float(cfg["noise.dropout_fraction"])

    occluded = ~visible
    if corrupt_occluded and occluded.any():
        pixels[occluded] += rng.normal(
            0.0, float(cfg["noise.no_visibility_pixel_sigma_px"]), (int(occluded.sum()), 2))
        z[occluded] -= rng.uniform(
            float(cfg["noise.no_visibility_depth_shift_min_m"]),
            float(cfg["noise.no_visibility_depth_shift_max_m"]),
            int(occluded.sum()),
        )

    valid &= np.isfinite(pixels).all(axis=1) & np.isfinite(z) & (z > min_depth)
    valid &= ((pixels[:, 0] >= 0.0) & (pixels[:, 0] < int(cfg["camera.image_width_px"])) &
              (pixels[:, 1] >= 0.0) & (pixels[:, 1] < int(cfg["camera.image_height_px"])))
    if not use_depth:
        median_source = valid & visible
        if not median_source.any():
            raise TrialError("no_depth_median_unavailable", "constant-depth 消融没有可用深度中位数")
        z = np.full(len(z), np.median(z[median_source]))
    camera_estimate = np.stack([(pixels[:, 0] - cx) / fx * z,
                                (pixels[:, 1] - cy) / fy * z, z], axis=1)
    points_estimate = camera_estimate @ r_wc.T + camera_position
    return points_estimate, valid


def _simulate(
    condition: Condition,
    cfg: dict[str, Any],
    truth: Truth,
    rng: np.random.Generator,
) -> dict[str, Any]:
    uv, hands, n_candidates = _sample_material_points(cfg, rng)
    transverse_noise = rng.normal(0.0, float(cfg["nuisance.transverse_noise_std"]))
    omega_draw = rng.uniform(
        -float(cfg["nuisance.inplane_rotation_half_range_rad"]),
        float(cfg["nuisance.inplane_rotation_half_range_rad"]),
    )
    if condition.nuisance == "on":
        eps_v = float(cfg["nuisance.poisson_alpha_coefficient"]) * truth.alpha + transverse_noise
        omega = omega_draw
    else:
        eps_v, omega = 0.0, 0.0
    kappa0 = rng.uniform(
        float(cfg["reference_sag.kappa0_min_per_m"]),
        float(cfg["reference_sag.kappa0_max_per_m"]),
    )

    # 材料 U -> 世界 +y，V -> 世界 -x，法向 -> 世界 +z。
    base = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    tilt = np.deg2rad(float(cfg["motion.reference_tilt_half_range_deg"]))
    ref_yaw = np.deg2rad(float(cfg["motion.reference_yaw_half_range_deg"]))
    r0 = _rpy(rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(-ref_yaw, ref_yaw)) @ base
    center = np.asarray(cfg["camera.look_at_m"], dtype=np.float64) + rng.uniform(-1.0, 1.0, 3) * np.array([
        float(cfg["motion.reference_center_xy_half_range_m"]),
        float(cfg["motion.reference_center_xy_half_range_m"]),
        float(cfg["motion.reference_center_z_half_range_m"]),
    ])
    delta_rp = np.deg2rad(float(cfg["motion.current_roll_pitch_half_range_deg"]))
    delta_yaw = np.deg2rad(float(cfg["motion.current_yaw_half_range_deg"]))
    delta_rotation = _rpy(
        rng.uniform(-delta_rp, delta_rp),
        rng.uniform(-delta_rp, delta_rp),
        rng.uniform(-delta_yaw, delta_yaw),
    )
    delta_translation = rng.uniform(-1.0, 1.0, 3) * np.array([
        float(cfg["motion.current_translation_xy_half_range_m"]),
        float(cfg["motion.current_translation_xy_half_range_m"]),
        float(cfg["motion.current_translation_z_half_range_m"]),
    ])

    def to_world(points: np.ndarray, current: bool) -> np.ndarray:
        world = points @ r0.T + center
        if current:
            world = (world - center) @ delta_rotation.T + center + delta_translation
        return world

    x_ref_true = to_world(_shape(uv, truth, kappa0, eps_v, omega, False), False)
    x_true = to_world(_shape(uv, truth, kappa0, eps_v, omega, True), True)
    hands_true = to_world(_shape(hands, truth, kappa0, eps_v, omega, True), True)
    p_l_true, p_r_true = hands_true
    hand_noise = rng.normal(0.0, float(cfg["noise.fk_position_sigma_m"]), hands_true.shape)
    p_l, p_r = hands_true + hand_noise

    visible = np.ones(len(uv), dtype=bool)
    occlusion = float(cfg["noise.occlusion_fraction"])
    if occlusion > 0.0:
        area = float(cfg["object.length_m"]) * float(cfg["object.width_m"])
        radius = np.sqrt(occlusion * area / np.pi)
        center_index = int(rng.integers(len(uv)))
        visible = np.linalg.norm(uv - uv[center_index], axis=1) > radius

    x_ref, valid_ref = _observe(
        x_ref_true, cfg, rng, np.ones(len(uv), dtype=bool), condition.use_depth, False)
    x, valid_cur = _observe(x_true, cfg, rng, visible, condition.use_depth, not condition.use_visibility_weights)
    valid_geometry = valid_ref & valid_cur
    keep = valid_geometry & visible if condition.use_visibility_weights else valid_geometry
    weights = keep.astype(np.float64)
    counts = {
        "n_candidates": n_candidates,
        "n_sampled": int(len(uv)),
        "n_occluded": int((~visible).sum()),
        "n_visible": int(visible.sum()),
        "n_valid_reference": int(valid_ref.sum()),
        "n_valid_current": int(valid_cur.sum()),
        "n_valid_before_visibility": int(valid_geometry.sum()),
        "n_valid": int(keep.sum()),
    }
    return dict(
        x_ref=x_ref, x=x, w=weights, p_l=p_l, p_r=p_r,
        x_ref_true=x_ref_true, x_true=x_true,
        p_l_true=p_l_true, p_r_true=p_r_true,
        kappa0=kappa0, eps_v=eps_v, omega=omega, counts=counts,
    )


def _rank_checks(data: dict[str, Any], cfg: dict[str, Any]) -> dict[str, int]:
    keep = data["w"] > 0.0
    n_valid = int(keep.sum())
    if n_valid < int(cfg["validity.min_valid_points"]):
        raise TrialError("insufficient_valid_points", f"有效点 {n_valid} 低于下限", **data["counts"])
    x_ref = data["x_ref"][keep]
    w = data["w"][keep]
    if not np.isfinite(x_ref).all() or not np.isfinite(data["x"][keep]).all():
        raise TrialError("nonfinite_observation", "有效观测含 NaN/Inf", **data["counts"])
    p_l, p_r = data["p_l"], data["p_r"]
    if not np.isfinite(p_l).all() or not np.isfinite(p_r).all():
        raise TrialError("nonfinite_hands", "手部位置含 NaN/Inf", **data["counts"])
    if np.linalg.norm(p_l - p_r) <= 1e-12:
        raise TrialError("degenerate_grasp_axis", "双手抓取轴长度为零", **data["counts"])
    up = np.array([0.0, 0.0, 1.0])
    e1 = (p_l - p_r) / np.linalg.norm(p_l - p_r)
    if np.linalg.norm(up - (up @ e1) * e1) <= 1e-12:
        raise TrialError("degenerate_up_projection", "重力方向无法投影到抓取平面", **data["counts"])

    q = grasp_frame(p_l, p_r)
    origin = 0.5 * (p_l + p_r)
    uv = (x_ref - origin) @ q[:, :2]
    uv -= (w[:, None] * uv).sum(axis=0) / w.sum()
    u, v = uv[:, 0], uv[:, 1]
    a_in = np.stack([u, v], axis=1)
    a_out = np.stack([np.ones_like(u), u, v, 0.5 * u ** 2, u * v], axis=1)
    sqrt_w = np.sqrt(w)
    rank_in = int(np.linalg.matrix_rank(a_in * sqrt_w[:, None]))
    rank_out = int(np.linalg.matrix_rank(a_out * sqrt_w[:, None]))
    reference_centered = x_ref - (w[:, None] * x_ref).sum(axis=0) / w.sum()
    rank_3d = int(np.linalg.matrix_rank(reference_centered * sqrt_w[:, None]))
    ranks = {"rank_inplane": rank_in, "rank_outplane": rank_out, "rank_reference_3d": rank_3d}
    if (rank_in < int(cfg["validity.min_inplane_rank"]) or
            rank_out < int(cfg["validity.min_outplane_rank"]) or
            rank_3d < int(cfg["validity.min_reference_3d_rank"])):
        raise TrialError("rank_deficient", "加权拟合矩阵或参考点云秩不足", **data["counts"], **ranks)
    return ranks


def run_one_trial(
    condition: Condition,
    base: Settings,
    trial_index: int,
    seed_hex: str,
) -> dict[str, Any]:
    cfg = condition.resolved_values(base)
    rng = np.random.default_rng(int(seed_hex, 16))
    record: dict[str, Any] = {
        "trial_index": trial_index,
        "seed_hex": seed_hex,
        "status": "not_started",
        "failure_reason": "",
        "truth": None,
        "estimate": None,
        "etot_true": None,
        "counts": {},
        "ranks": {},
        "traceback": "",
    }
    try:
        truth = make_truth(condition, cfg, rng)
        record["truth"] = asdict(truth)
        data = _simulate(condition, cfg, truth, rng)
        record["counts"] = data["counts"]
        record["nuisance_actual"] = {
            "kappa0": data["kappa0"], "eps_v": data["eps_v"], "omega": data["omega"]}
        record["ranks"] = _rank_checks(data, cfg)
        estimate = deformation_descriptor(
            data["x_ref"], data["x"], data["w"], data["p_l"], data["p_r"], rigid=condition.rigid)
        reference = deformation_descriptor(
            data["x_ref_true"], data["x_true"], data["w"],
            data["p_l_true"], data["p_r_true"], rigid="kabsch")
        selected = {key: float(estimate[key]) for key in (*COMPONENTS, "e_tot")}
        if not np.isfinite(list(selected.values())).all() or not np.isfinite(reference["e_tot"]):
            raise TrialError("nonfinite_fit", "描述子或参考 E_tot 含 NaN/Inf", **data["counts"], **record["ranks"])
        record["estimate"] = selected
        record["etot_true"] = float(reference["e_tot"])
        record["status"] = "ok"
    except TrialError as error:
        record["status"] = error.status
        record["failure_reason"] = error.reason
        count_updates = {key: value for key, value in error.details.items() if key.startswith("n_")}
        record["counts"] = {**record["counts"], **count_updates}
        record["ranks"] = {key: error.details[key] for key in
                           ("rank_inplane", "rank_outplane", "rank_reference_3d") if key in error.details}
    except Exception as error:  # 失败显式落盘；绝不重试或静默剔除。
        record["status"] = "unexpected_error"
        record["failure_reason"] = f"{type(error).__name__}: {error}"
        record["traceback"] = traceback.format_exc()
    return record
