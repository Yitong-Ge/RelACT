# 2026-11-13 13:17:15 第三轮感知与Oracle统一使用上表面材质点，并显式保存全部鲁棒/仅掩码内缩两支的平滑和未平滑结果；此前于2026-11-12 13:37:19显式记录SAM失败。
"""论文离线流程：τ0分割→避手网格采样→CoTracker3→深度抬升→描述器。"""
from pathlib import Path
import json
import time

import numpy as np
import cv2

from descriptor import deformation_descriptor, weighted_kabsch
from sim.config import lift, project
from sim.renderer import points_visibility
from .models import PerceptionModels

COMPS = ("alpha", "beta", "theta", "kappa", "e_tot")


class InsufficientSamplesError(RuntimeError):
    """SAM区域无法提供任务要求的材质采样点数。"""


def select_samples(data, cfg, sam_mask):
    """在SAM掩码内做规则网格采样，再按真值三角形建立仅用于评估的对应。"""
    ref = cfg.tau0_frame
    yy, xx = np.mgrid[3:480:6, 3:640:6]  # 480行、640列，步长6像素
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    valid = sam_mask[pixels[:, 1], pixels[:, 0]]
    valid &= data["reference_tri"][pixels[:, 1], pixels[:, 0]] >= 0
    valid &= data["depth"][ref, pixels[:, 1], pixels[:, 0]] > 0
    pixels = pixels[valid]
    tri = data["reference_tri"][pixels[:, 1], pixels[:, 0]]
    bary = data["reference_bary"][pixels[:, 1], pixels[:, 0]].astype(np.float64)
    positions = np.einsum("ni,nij->nj", bary, data["surface_positions"][ref, data["triangles"][tri]])
    hand_distance = np.min(np.linalg.norm(positions[:, None] - data["hands"][ref][None], axis=2), axis=1)
    keep = hand_distance > cfg.hand_radius
    pixels, tri, bary = pixels[keep], tri[keep], bary[keep]
    if len(pixels) < cfg.n_points:
        raise InsufficientSamplesError(f"SAM有效区域仅可采样{len(pixels)}点，少于M={cfg.n_points}")
    rng = np.random.default_rng(7717 + cfg.seed)
    selected = np.sort(rng.choice(len(pixels), cfg.n_points, replace=False))
    tri, bary = tri[selected], bary[selected]
    ref_positions = np.einsum("ni,nij->nj", bary, data["surface_positions"][ref, data["triangles"][tri]])
    # 使用材质点的精确亚像素投影作为CoTracker查询，保证τ0参考定义一致。
    ref_pixels = project(ref_positions)[:, :2]
    return ref_pixels, tri, bary


def material_tracks(data, tri, bary):
    positions = np.einsum("ni,tnij->tnj", bary,
                          data["surface_positions"][:, data["triangles"][tri]])
    projected = project(positions)
    visible = np.empty(projected.shape[:2], bool)
    for frame in range(len(positions)):
        visible[frame] = points_visibility(
            positions[frame], data["clean_depth"][frame].astype(np.float32),
            data["mask"][frame].astype(np.int32))
    return positions, projected[:, :, :2], visible


def depth_at(depth, pixels):
    xy = np.floor(pixels).astype(np.int32)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < 640) & (xy[:, 1] >= 0) & (xy[:, 1] < 480)
    xy_clip = np.clip(xy, [0, 0], [639, 479])
    z = depth[xy_clip[:, 1], xy_clip[:, 0]].astype(np.float64)
    valid = inside & (z > 0) & np.isfinite(z)
    return z, valid


def lift_track_sequence(depth_video, tracks, visible, ref):
    n_frames, n_points = tracks.shape[:2]
    points = np.zeros((n_frames, n_points, 3), np.float64)
    valid = np.zeros((n_frames, n_points), bool)
    for frame in range(n_frames):
        z, ok = depth_at(depth_video[frame], tracks[frame])
        points[frame] = lift(tracks[frame], z)
        valid[frame] = ok
    ref_ok = valid[ref].copy()
    weights = valid & visible & ref_ok[None]
    return points, weights.astype(float)


def descriptor_series(x_ref, points, weights, hands):
    result = np.full((len(points), len(COMPS)), np.nan, np.float64)
    fit_seconds = 0.0
    for frame in range(len(points)):
        if np.count_nonzero(weights[frame]) < 8:
            continue
        started = time.perf_counter()
        d = deformation_descriptor(x_ref, points[frame], weights[frame],
                                   hands[frame, 0], hands[frame, 1])
        fit_seconds += time.perf_counter() - started
        result[frame] = [d[k] for k in COMPS]
    return result, fit_seconds


def temporal_consistency_weights(tracks, weights, min_threshold=3.0, c=4.685):
    """离线时序检查：相对各点自身速度中位数，用Tukey函数降低突变点权重。"""
    speed = np.linalg.norm(np.diff(tracks, axis=1, prepend=tracks[:, :1]), axis=2)
    output = weights.copy()
    for point in range(tracks.shape[1]):
        values = speed[1:, point]
        center = np.median(values)
        mad = 1.4826 * np.median(np.abs(values - center))
        threshold = max(c * mad, min_threshold)
        u = np.maximum(speed[:, point] - center, 0.0) / threshold
        tukey = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        output[:, point] *= tukey
    return output


def smooth_descriptor_series(eta, window=5):
    """居中滑动平均；仅平均有限值，不插值或删除任何帧。"""
    eta = np.asarray(eta, float)
    if window == 1:
        return eta.copy()
    if window < 1 or window % 2 == 0:
        raise ValueError("smoothing_window必须是正奇数")
    half = window // 2
    output = np.full_like(eta, np.nan)
    for frame in range(len(eta)):
        values = eta[max(0, frame - half):min(len(eta), frame + half + 1)]
        valid = np.isfinite(values)
        count = valid.sum(axis=0)
        total = np.where(valid, values, 0.0).sum(axis=0)
        output[frame] = np.divide(total, count, out=np.full(eta.shape[1], np.nan), where=count > 0)
    return output


def weight_reduction_stats(base, reduced, outliers=None):
    """统计激活点中被置零或降权的比例，并可单独查询离群点。"""
    active = base > 0
    if outliers is not None:
        active &= outliers
    reduced_active = reduced < base - 1e-6
    return dict(n=int(np.count_nonzero(active)),
                zeroed_fraction=float(np.mean((reduced <= 0)[active])) if active.any() else 0.0,
                downweighted_fraction=float(np.mean((active & reduced_active)[active])) if active.any() else 0.0,
                mean_weight_ratio=float(reduced[active].sum() / base[active].sum()) if active.any() else 1.0)


def depth_consistency_weights(depth_video, tracks, weights, sigma=0.002):
    """5×5有效深度中值检查：阈值max(3σ(z),1cm)，失败帧权重置零。"""
    output = weights.copy()
    for frame in range(len(depth_video)):
        depth = depth_video[frame].astype(np.float32)
        median = cv2.medianBlur(depth, 5)
        z, ok = depth_at(depth, tracks[frame])
        med, med_ok = depth_at(median, tracks[frame])
        threshold = np.maximum(3.0 * sigma * (z / 0.6) ** 2, 0.01)
        consistent = ok & med_ok & (np.abs(z - med) <= threshold)
        output[frame] *= consistent
    return output


def irls_descriptor_series(x_ref, points, weights, hands, iterations=3, c=4.685):
    """在原描述器外部执行Tukey双权重IRLS；不修改其数学定义。"""
    result = np.full((len(points), len(COMPS)), np.nan, np.float64)
    final_weights = np.zeros_like(weights)
    fit_seconds = 0.0
    for frame in range(len(points)):
        current = weights[frame].copy()
        if np.count_nonzero(current) < 8:
            continue
        for iteration in range(iterations + 1):
            started = time.perf_counter()
            d = deformation_descriptor(x_ref, points[frame], current,
                                       hands[frame, 0], hands[frame, 1])
            fit_seconds += time.perf_counter() - started
            if iteration == iterations:
                break
            keep = current > 0
            r, trans = weighted_kabsch(x_ref[keep], points[frame, keep], current[keep])
            residual = np.zeros(len(current))
            residual[keep] = np.linalg.norm(
                points[frame, keep] - (x_ref[keep] @ r.T + trans), axis=1)
            center = np.median(residual[keep])
            mad = 1.4826 * np.median(np.abs(residual[keep] - center))
            if mad < 1e-9:
                break
            u = residual / (c * mad)
            tukey = np.where(np.abs(u) < 1.0, (1.0 - u ** 2) ** 2, 0.0)
            updated = weights[frame] * tukey
            if np.count_nonzero(updated) < 8:
                break
            current = updated
        result[frame] = [d[k] for k in COMPS]
        final_weights[frame] = current
    return result, final_weights, fit_seconds


def residual_series(x_ref, points, weights, hands):
    residuals = np.zeros_like(points)
    for frame in range(len(points)):
        w = weights[frame]
        if np.count_nonzero(w) < 3:
            continue
        r, t = weighted_kabsch(x_ref[w > 0], points[frame, w > 0], w[w > 0])
        aligned = x_ref @ r.T + t
        residuals[frame] = (points[frame] - aligned) * w[:, None]
    return residuals


def segmentation_failure_result(data, cfg, sam_mask, sam_score, sam_iou, models, reason,
                                track_seconds=0.0):
    """保存真实分割失败；不以真值掩码或解析跟踪替代失败的感知结果。"""
    n_frames, n_points = cfg.n_frames, cfg.n_points
    eta = np.full((n_frames, len(COMPS)), np.nan, np.float64)
    points = np.full((n_frames, n_points, 3), np.nan, np.float32)
    tracks = np.full((n_frames, n_points, 2), np.nan, np.float32)
    visible = np.zeros((n_frames, n_points), bool)
    weights = np.zeros((n_frames, n_points), np.float32)
    robust_stats = {}
    for name in ("mask", "depth", "irls", "temporal"):
        robust_stats[name] = weight_reduction_stats(weights, weights)
        robust_stats[name]["track_outlier"] = weight_reduction_stats(weights, weights, visible)
    robust_stats["all"] = weight_reduction_stats(weights, weights)
    robust_stats["all"]["point_outlier"] = weight_reduction_stats(weights, weights, visible)
    oracle, fit_oracle = descriptor_series(
        data["surface_positions"][cfg.tau0_frame].astype(np.float64), data["surface_positions"].astype(np.float64),
        np.ones((n_frames, len(data["uv"])), float), data["hands"].astype(np.float64))
    result = {name: eta.copy() for name in (
        "eta_oracle_points", "eta_oracle_visible", "eta_sensor", "eta_full", "eta_full_unsmoothed",
        "eta_full_raw", "eta_full_mask", "eta_full_depth", "eta_full_irls",
        "eta_full_temporal", "eta_full_all", "eta_full_mask_unsmoothed", "eta_full_mask_smoothed")}
    result.update(
        eta_oracle=oracle, true_points=points.astype(np.float64), sensor_points=points,
        full_points=points, true_tracks=tracks, pred_tracks=tracks,
        true_visible=visible, pred_visible=visible, oracle_visible_weights=weights,
        sensor_weights=weights, full_weights=weights,
        ref_pixels=np.empty((0, 2), np.float32), sample_tri=np.empty(0, np.int32),
        sample_bary=np.empty((0, 3), np.float64), raw_sample_tri=np.empty(0, np.int32),
        raw_sample_bary=np.empty((0, 3), np.float64), raw_true_points=points.astype(np.float64),
        tau0_frame=np.array(cfg.tau0_frame), raw_initial_weights=weights,
        raw_depth_weights=weights, raw_irls_weights=weights, raw_temporal_weights=weights,
        main_initial_weights=weights, all_depth_weights=weights, all_temporal_weights=weights,
        all_final_weights=weights, robust_weight_stats_json=np.array(json.dumps(robust_stats)),
        full_residuals=points, hands=data["hands"], coupled=data["coupled"], times=data["times"],
        sam_mask=sam_mask, sam_score=np.array(sam_score), sam_iou=np.array(sam_iou),
        segment_seconds=np.array(models.segment_seconds), track_seconds=np.array(track_seconds),
        fit_oracle_seconds=np.array(fit_oracle), fit_sensor_seconds=np.array(0.0),
        fit_full_seconds=np.array(0.0), fit_variant_seconds=np.zeros(6),
        generation_seconds=data["generation_seconds"], pipeline_status=np.array("segmentation_failure"),
        failure_reason=np.array(reason), n_sample_points=np.array(0, np.int32))
    return result


def run_pipeline(data, cfg, models=None):
    models = models or PerceptionModels()
    ref = cfg.tau0_frame
    center = project(data["surface_positions"][ref].mean(axis=0))[:2]
    sam_mask, sam_score = models.segment(data["rgb"][ref], center)
    intersection = np.count_nonzero(sam_mask & data["mask"][ref])
    union = np.count_nonzero(sam_mask | data["mask"][ref])
    sam_iou = intersection / max(union, 1)

    track_times = []

    def estimate(mask):
        ref_pixels, tri, bary = select_samples(data, cfg, mask)
        true_points, true_tracks, true_visible = material_tracks(data, tri, bary)
        pred_tracks, pred_visibility = models.track(data["rgb"], ref_pixels, ref)
        track_times.append(models.track_seconds)
        pred_visible = pred_visibility > 0.5
        sensor_points, sensor_weights = lift_track_sequence(data["depth"], true_tracks, true_visible, ref)
        full_points, full_weights = lift_track_sequence(data["depth"], pred_tracks, pred_visible, ref)
        sensor_ref = lift(ref_pixels, depth_at(data["depth"][ref], ref_pixels)[0])
        return dict(ref_pixels=ref_pixels, tri=tri, bary=bary, true_points=true_points,
                    true_tracks=true_tracks, true_visible=true_visible, pred_tracks=pred_tracks,
                    pred_visible=pred_visible, sensor_points=sensor_points, sensor_weights=sensor_weights,
                    full_points=full_points, full_weights=full_weights, sensor_ref=sensor_ref,
                    track_seconds=models.track_seconds)

    try:
        raw = estimate(sam_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cfg.mask_erode + 1, 2 * cfg.mask_erode + 1))
        eroded_mask = cv2.erode(sam_mask.astype(np.uint8), kernel).astype(bool) if cfg.mask_erode else sam_mask
        main = estimate(eroded_mask) if cfg.mask_erode else raw
    except InsufficientSamplesError as error:
        return segmentation_failure_result(data, cfg, sam_mask, sam_score, sam_iou, models,
                                           str(error), sum(track_times))
    oracle, fit_oracle = descriptor_series(
        data["surface_positions"][ref].astype(np.float64), data["surface_positions"].astype(np.float64),
        np.ones((cfg.n_frames, len(data["uv"])), float), data["hands"].astype(np.float64))

    # 同点Oracle(a)全程可见；Oracle(b)复用Full预测可见性和参考帧有效性。
    point_oracle_a, fit_point_a = descriptor_series(
        main["true_points"][ref], main["true_points"],
        np.ones((cfg.n_frames, cfg.n_points)), data["hands"])
    shared_visibility = main["pred_visible"] & (main["full_weights"][ref] > 0)[None]
    point_oracle_b, fit_point_b = descriptor_series(
        main["true_points"][ref], main["true_points"], shared_visibility.astype(float), data["hands"])
    sensor_points, sensor_weights = lift_track_sequence(
        data["depth"], main["true_tracks"], shared_visibility, ref)
    sensor, fit_sensor = descriptor_series(main["sensor_ref"], sensor_points,
                                           sensor_weights, data["hands"])

    raw_eta, fit_raw = descriptor_series(raw["sensor_ref"], raw["full_points"],
                                         raw["full_weights"], data["hands"])
    if main is raw:
        mask_eta, fit_mask = raw_eta, 0.0
    else:
        mask_eta, fit_mask = descriptor_series(main["sensor_ref"], main["full_points"],
                                               main["full_weights"], data["hands"])
    raw_depth_weights = depth_consistency_weights(data["depth"], raw["pred_tracks"],
                                                  raw["full_weights"], cfg.depth_sigma)
    depth_eta, fit_depth = descriptor_series(raw["sensor_ref"], raw["full_points"],
                                             raw_depth_weights, data["hands"])
    irls_eta, raw_irls_weights, fit_irls = irls_descriptor_series(
        raw["sensor_ref"], raw["full_points"], raw["full_weights"], data["hands"])
    raw_temporal_weights = temporal_consistency_weights(
        raw["pred_tracks"], raw["full_weights"], cfg.temporal_speed_threshold)
    temporal_eta, fit_temporal = descriptor_series(raw["sensor_ref"], raw["full_points"],
                                                   raw_temporal_weights, data["hands"])

    main_weights = (depth_consistency_weights(data["depth"], main["pred_tracks"], main["full_weights"],
                                              cfg.depth_sigma) if cfg.depth_consistency else main["full_weights"])
    if cfg.temporal_consistency:
        main_weights = temporal_consistency_weights(main["pred_tracks"], main_weights,
                                                    cfg.temporal_speed_threshold)
    if cfg.irls:
        full_unsmoothed, final_weights, fit_full = irls_descriptor_series(
            main["sensor_ref"], main["full_points"], main_weights, data["hands"])
    else:
        full_unsmoothed, fit_full = descriptor_series(main["sensor_ref"], main["full_points"],
                                                      main_weights, data["hands"])
        final_weights = main_weights

    # all消融固定启用全部鲁棒处理，与最终Full是否关闭某开关无关。
    all_depth_weights = depth_consistency_weights(data["depth"], main["pred_tracks"],
                                                  main["full_weights"], cfg.depth_sigma)
    all_temporal_weights = temporal_consistency_weights(main["pred_tracks"], all_depth_weights,
                                                        cfg.temporal_speed_threshold)
    if cfg.depth_consistency and cfg.temporal_consistency and cfg.irls:
        all_eta, all_weights, all_fit = full_unsmoothed, final_weights, fit_full
    else:
        all_eta, all_weights, all_fit = irls_descriptor_series(
            main["sensor_ref"], main["full_points"], all_temporal_weights, data["hands"])
    full = smooth_descriptor_series(full_unsmoothed, cfg.smoothing_window)
    mask_smoothed = smooth_descriptor_series(mask_eta, cfg.smoothing_window)
    variant_seconds = np.array([fit_raw, fit_mask, fit_depth, fit_irls, fit_temporal, all_fit])

    # 掩码项统计未内缩采样点中会被内缩区域排除的点；其余项使用逐帧实际权重。
    raw_xy = np.floor(raw["ref_pixels"]).astype(int)
    raw_mask_keep = eroded_mask[raw_xy[:, 1], raw_xy[:, 0]]
    raw_mask_weights = raw["full_weights"] * raw_mask_keep[None]
    raw_outliers = np.linalg.norm(raw["pred_tracks"] - raw["true_tracks"], axis=2) > 10.0
    main_outliers = np.linalg.norm(main["full_points"] - main["true_points"], axis=2) > 0.05
    robust_stats = {}
    for name, base, reduced, outliers in [
            ("mask", raw["full_weights"], raw_mask_weights, raw_outliers),
            ("depth", raw["full_weights"], raw_depth_weights, raw_outliers),
            ("irls", raw["full_weights"], raw_irls_weights, raw_outliers),
            ("temporal", raw["full_weights"], raw_temporal_weights, raw_outliers)]:
        robust_stats[name] = weight_reduction_stats(base, reduced)
        robust_stats[name]["track_outlier"] = weight_reduction_stats(base, reduced, outliers)
    robust_stats["all"] = weight_reduction_stats(main["full_weights"], all_weights)
    robust_stats["all"]["point_outlier"] = weight_reduction_stats(
        main["full_weights"], all_weights, main_outliers)

    return dict(eta_oracle=oracle, eta_oracle_points=point_oracle_a,
                eta_oracle_visible=point_oracle_b, eta_sensor=sensor, eta_full=full,
                eta_full_unsmoothed=full_unsmoothed,
                eta_full_raw=raw_eta, eta_full_mask=mask_eta, eta_full_depth=depth_eta,
                eta_full_irls=irls_eta, eta_full_temporal=temporal_eta, eta_full_all=all_eta,
                eta_full_mask_unsmoothed=mask_eta, eta_full_mask_smoothed=mask_smoothed,
                true_points=main["true_points"].astype(np.float64),
                sensor_points=sensor_points.astype(np.float32),
                full_points=main["full_points"].astype(np.float32),
                true_tracks=main["true_tracks"].astype(np.float32),
                pred_tracks=main["pred_tracks"].astype(np.float32),
                true_visible=main["true_visible"], pred_visible=main["pred_visible"],
                oracle_visible_weights=shared_visibility.astype(np.float32),
                sensor_weights=sensor_weights.astype(np.float32),
                full_weights=final_weights.astype(np.float32), ref_pixels=main["ref_pixels"].astype(np.float32),
                sample_tri=main["tri"].astype(np.int32), sample_bary=main["bary"].astype(np.float64),
                raw_sample_tri=raw["tri"].astype(np.int32), raw_sample_bary=raw["bary"].astype(np.float64),
                raw_true_points=raw["true_points"].astype(np.float64), tau0_frame=np.array(ref),
                raw_initial_weights=raw["full_weights"].astype(np.float32),
                raw_depth_weights=raw_depth_weights.astype(np.float32),
                raw_irls_weights=raw_irls_weights.astype(np.float32),
                raw_temporal_weights=raw_temporal_weights.astype(np.float32),
                main_initial_weights=main["full_weights"].astype(np.float32),
                all_depth_weights=all_depth_weights.astype(np.float32),
                all_temporal_weights=all_temporal_weights.astype(np.float32),
                all_final_weights=all_weights.astype(np.float32),
                robust_weight_stats_json=np.array(json.dumps(robust_stats)),
                full_residuals=residual_series(main["sensor_ref"], main["full_points"],
                                               final_weights, data["hands"]).astype(np.float32),
                hands=data["hands"], coupled=data["coupled"], times=data["times"],
                sam_mask=sam_mask, sam_score=np.array(sam_score), sam_iou=np.array(sam_iou),
                segment_seconds=np.array(models.segment_seconds),
                track_seconds=np.array(raw["track_seconds"] + (main["track_seconds"] if main is not raw else 0.0)),
                fit_oracle_seconds=np.array(fit_oracle + fit_point_a + fit_point_b),
                fit_sensor_seconds=np.array(fit_sensor), fit_full_seconds=np.array(fit_full),
                fit_variant_seconds=variant_seconds, generation_seconds=data["generation_seconds"],
                pipeline_status=np.array("ok"), failure_reason=np.array(""),
                n_sample_points=np.array(cfg.n_points, np.int32))


def save_episode(result, cfg, episode_id, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = dict(result)
    arrays["config_json"] = np.array(json.dumps(cfg.to_dict(), ensure_ascii=False))
    arrays["episode_id"] = np.array(episode_id)
    np.savez_compressed(out / f"{episode_id}.npz", **arrays)
    return out / f"{episode_id}.npz"
