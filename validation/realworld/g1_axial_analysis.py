# 2026-12-14 22:46:48 恢复历史A实际运行脚本analyze_real_fk.py（SHA256 dfdf463b…）的受力带规则：仅从垂坠侧非负垂距点选最近33点；修正此前误从164206备份继承未筛选实现造成的32点分组差异，旧输出保留不覆盖。
# 2026-12-14 17:40:07 参数化用户指定排除段及原因，加入既有κ–FK相对伸缩量配对，记录锚点/排除配置；描述子、拟合、滞后和异常值规则不变。
# 2026-12-14 16:31:13 合并全608帧真机描述子与FK，固定参考点受力带分组，计算零滞后及±0.5秒相关并导出关键帧。
# 2026-12-14 16:40:38 将不可见跟踪点绘制常量修正为cv2.MARKER_CROSS，不改变数值计算。
"""离线分析入口；不画图、不剔除离群点、不补深度、不使用物理真值。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import cv2
import numpy as np

from perception.real_episode import (
    DESCRIPTOR_COMPONENTS, RealEpisode, compute_descriptor_series, sha256_file,
    validate_annotations, write_json,
)

PAIRS = (
    ("alpha_vs_relative_extension", "alpha", "fk_relative_extension"),
    ("kappa_vs_relative_extension", "kappa", "fk_relative_extension"),
    ("theta_vs_twist_delta_over_d", "theta", "fk_twist_delta_over_d_rad_per_m"),
    ("beta_vs_perpendicular_offset_over_d", "beta", "fk_offset_perp_over_d"),
)


def blank_nonfinite(value):
    value = float(value)
    return value if math.isfinite(value) else ""


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"拒绝写空CSV: {path}")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def lag_analysis(times: np.ndarray, descriptor: np.ndarray, fk: np.ndarray,
                 fit_valid: np.ndarray, included: np.ndarray, pair_name: str,
                 set_name: str) -> tuple[dict, list[dict]]:
    """正lag表示FK样本晚于描述子；仅配对实际时间差不超过0.5 s的原始帧。"""
    count = len(times)
    candidates = []
    for shift in range(-10, 11):
        descriptor_indices = np.arange(max(0, -shift), min(count, count - shift))
        fk_indices = descriptor_indices + shift
        delta_t = times[fk_indices] - times[descriptor_indices]
        keep = (included[descriptor_indices] & included[fk_indices] & fit_valid[descriptor_indices] &
                np.isfinite(descriptor[descriptor_indices]) & np.isfinite(fk[fk_indices]) &
                (np.abs(delta_t) <= 0.5 + 1e-12))
        di, fi = descriptor_indices[keep], fk_indices[keep]
        r = pearson(descriptor[di], fk[fi])
        candidates.append({
            "descriptor_set": set_name, "pair": pair_name, "frame_shift": int(shift),
            "lag_fk_minus_descriptor_s": float(np.median(times[fi] - times[di])) if len(di) else "",
            "lag_min_s": float(np.min(times[fi] - times[di])) if len(di) else "",
            "lag_max_s": float(np.max(times[fi] - times[di])) if len(di) else "",
            "pair_count": int(len(di)), "pearson_r": blank_nonfinite(r),
            "_r": r, "_lag": float(np.median(times[fi] - times[di])) if len(di) else float("nan"),
        })
    finite_candidates = [row for row in candidates if np.isfinite(row["_r"])]
    if not finite_candidates:
        raise RuntimeError(f"{set_name}/{pair_name}没有可计算的滞后相关")
    best = max(finite_candidates, key=lambda row: (row["_r"], -abs(row["_lag"]), -row["_lag"]))
    zero = next(row for row in candidates if row["frame_shift"] == 0)
    summary = {
        "zero_lag_pearson_r": zero["_r"], "zero_lag_pair_count": zero["pair_count"],
        "best_pearson_r": best["_r"], "best_lag_fk_minus_descriptor_s": best["_lag"],
        "best_lag_frame_shift": best["frame_shift"], "best_lag_pair_count": best["pair_count"],
        "best_lag_actual_range_s": [best["lag_min_s"], best["lag_max_s"]],
        "candidate_lag_count": len(finite_candidates),
    }
    for row in candidates:
        row.pop("_r")
        row.pop("_lag")
    return summary, candidates


def tukey_rows(times: np.ndarray, record_idx: np.ndarray, descriptor: np.ndarray, fk: np.ndarray,
               fit_valid: np.ndarray, included: np.ndarray, set_name: str, pair_name: str) -> list[dict]:
    keep = included & fit_valid & np.isfinite(descriptor) & np.isfinite(fk)
    rows = []
    for variable, values in (("descriptor", descriptor), ("fk", fk)):
        selected = values[keep]
        q1, q3 = np.percentile(selected, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        for index in np.flatnonzero(keep & ((values < lower) | (values > upper))):
            rows.append({
                "anomaly_type": "tukey_1_5_iqr_listed_not_removed", "descriptor_set": set_name,
                "pair": pair_name, "variable": variable, "frame_index": int(index),
                "record_idx": int(record_idx[index]), "source_time_s": float(times[index]),
                "value": float(values[index]), "lower_fence": float(lower), "upper_fence": float(upper),
                "invalid_reason": "",
            })
    return rows


def make_groups(reference_pixels: np.ndarray, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, dict]:
    line = right - left
    if np.linalg.norm(line) < 1e-9:
        raise RuntimeError("idx158左右锚点像素重合，无法定义受力带")
    normal = np.asarray([-line[1], line[0]]) / np.linalg.norm(line)
    signed = (reference_pixels - left) @ normal
    droop_sign = 1.0 if np.median(signed) >= 0 else -1.0
    droop_distance = signed * droop_sign
    order = np.flatnonzero(droop_distance >= 0)
    order = order[np.argsort(droop_distance[order], kind="stable")]
    force_count = int(round(len(reference_pixels) / 3))
    if len(order) < force_count:
        raise RuntimeError(f"垂坠侧仅有{len(order)}点，不足受力带所需{force_count}点")
    force = np.zeros(len(reference_pixels), bool)
    force[order[:force_count]] = True
    report = {
        "definition": "idx158参考帧固定点ID；垂坠侧按到左右锚点连线有符号垂距升序，最近连线round(N/3)点为受力带，其余为垂坠部分",
        "reference_left_xy": left, "reference_right_xy": right,
        "droop_side_normal_xy": normal * droop_sign, "force_band_point_count": force_count,
        "droop_point_count": int((~force).sum()), "opposite_side_point_count": int((droop_distance < 0).sum()),
        "force_band_opposite_side_point_count": int((droop_distance[force] < 0).sum()),
        "force_band_max_signed_droop_distance_px": float(droop_distance[force].max()),
        "droop_min_signed_droop_distance_px": float(droop_distance[~force].min()),
        "group_fixed_across_frames": True,
    }
    return force, report


def apply_exclusion(result: dict, excluded: np.ndarray, reason: str) -> None:
    result["values"][excluded] = np.nan
    result["valid"][excluded] = False
    result["invalid_reason"][excluded] = f"用户指定排除：{reason}；不参与拟合或相关统计"


def export_keyframes(output: Path, episode: RealEpisode, arrays: dict, annotations: dict,
                     all_result: dict, force_group: np.ndarray, fk_twist_delta: np.ndarray,
                     included: np.ndarray, reference: int) -> dict:
    directory = output / "keyframes"
    directory.mkdir()
    eligible = np.flatnonzero(included)
    maximum = int(eligible[np.argmax(np.abs(fk_twist_delta[eligible]))])
    requested = [158, 185, 211, maximum]
    manifest = []
    for index in requested:
        frame = episode.frames[index]
        frame_dir = directory / f"idx_{frame.record_idx:04d}"
        frame_dir.mkdir()
        rgb, _ = episode.read_rgb_depth(frame)
        if not cv2.imwrite(str(frame_dir / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"无法写入关键帧RGB: {index}")
        mask_available = index == reference
        if mask_available:
            cv2.imwrite(str(frame_dir / "sam_mask.png"), arrays["sam_mask"].astype(np.uint8) * 255)
        points_rows = []
        overlay = rgb.copy()
        for point_id, (xy, visible) in enumerate(zip(arrays["tracks_px"][index], arrays["visibility"][index])):
            group = "force_band" if force_group[point_id] else "droop"
            points_rows.append({
                "point_id": point_id, "x_px": blank_nonfinite(xy[0]), "y_px": blank_nonfinite(xy[1]),
                "model_visibility": bool(visible), "group": group,
                "depth_valid": bool(arrays["depth_valid"][index, point_id]),
                "valid_for_descriptor": bool(arrays["validity"][index, point_id]),
                "validity_reason_bitmask": int(arrays["validity_reason_bitmask"][index, point_id]),
            })
            if np.isfinite(xy).all():
                pixel = np.rint(xy).astype(int)
                color = (235, 104, 52) if force_group[point_id] else (42, 120, 214)
                if visible:
                    cv2.circle(overlay, tuple(pixel), 3, color, -1, cv2.LINE_AA)
                else:
                    cv2.drawMarker(overlay, tuple(pixel), color, cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        save_csv(frame_dir / "tracking_points.csv", points_rows)
        anchors = {
            "frame_index": index, "record_idx": frame.record_idx, "source_time_s": frame.source_time_s,
            "position_provenance": "布侧材料点视觉标注/插值，不是机器人FK",
            "left_xy": all_result["grasp_pixels_visual_estimate"][index, 0],
            "right_xy": all_result["grasp_pixels_visual_estimate"][index, 1],
            "left_depth_valid": bool(all_result["grasp_depth_valid"][index, 0]),
            "right_depth_valid": bool(all_result["grasp_depth_valid"][index, 1]),
        }
        write_json(frame_dir / "anchors.json", anchors)
        for side, color in ((0, (42, 200, 120)), (1, (210, 80, 160))):
            pixel = np.rint(all_result["grasp_pixels_visual_estimate"][index, side]).astype(int)
            cv2.circle(overlay, tuple(pixel), 8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(overlay, tuple(pixel), 6, color, -1, cv2.LINE_AA)
        cv2.imwrite(str(frame_dir / "overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        manifest.append({
            **anchors, "selection_reason": "相对idx158扭转幅度绝对值最大（排除帧之外）" if index == maximum else "用户指定关键帧",
            "sam_mask_available": mask_available,
            "sam_mask_file": "sam_mask.png" if mask_available else None,
            "sam_mask_unavailable_reason": None if mask_available else "SAM 2仅在idx158参考帧运行；没有把参考掩码冒充为本帧掩码",
            "tracking_points_file": "tracking_points.csv", "rgb_file": "rgb.png", "overlay_file": "overlay.png",
        })
    write_json(directory / "manifest.json", manifest)
    return {"maximum_twist_frame_index": maximum, "maximum_twist_record_idx": int(episode.frames[maximum].record_idx),
            "maximum_twist_delta_deg": float(np.degrees(fk_twist_delta[maximum])), "frames": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="全608帧描述子与FK合并、相关和关键帧导出；不绘图")
    parser.add_argument("--upstream-perception", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--fk-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclusion-start", type=int, required=True)
    parser.add_argument("--exclusion-end", type=int, required=True)
    parser.add_argument("--exclusion-reason", required=True)
    args = parser.parse_args()
    if not 0 <= args.exclusion_start <= args.exclusion_end <= 607:
        raise RuntimeError("排除段必须位于idx0–607且start<=end")
    exclusion_reason = args.exclusion_reason
    upstream = args.upstream_perception.resolve()
    fk_dir = args.fk_dir.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((upstream / "config.json").read_text(encoding="utf-8"))
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    annotations_sha256 = sha256_file(args.annotations.resolve())
    episode = RealEpisode(Path(config["episode"]), float(config["max_rgb_depth_gap_ms"]),
                          Path(config["session_metadata"]))
    episode.limit_frames(int(config["start_new_frame"]), int(config["end_new_frame"]))
    annotations = validate_annotations(annotations, episode)
    reference = int(annotations["reference_frame_index"])
    if reference != 158 or len(episode.frames) != 608:
        raise RuntimeError("本分析要求全608帧且参考帧为idx158")
    with np.load(upstream / "perception_arrays.npz") as data:
        arrays = {key: data[key].copy() for key in data.files}
    with np.load(fk_dir / "fk_hand_poses.npz") as data:
        fk = {key: data[key].copy() for key in data.files}
    times = arrays["source_time_s"]
    record_idx = arrays["record_idx"]
    if not np.array_equal(record_idx, np.arange(608)) or not np.allclose(times, fk["source_time_s"], atol=1e-12, rtol=0):
        raise RuntimeError("感知与FK的608帧索引或真实源时间不一致")
    if int(arrays["reference_frame_index"]) != reference or int(fk["reference_frame_index"]) != reference:
        raise RuntimeError("感知和FK参考帧不是共同的idx158")
    excluded = (record_idx >= args.exclusion_start) & (record_idx <= args.exclusion_end)
    included = ~excluded
    exclusion = {
        "start_record_idx": args.exclusion_start,
        "end_record_idx": args.exclusion_end,
        "inclusive": True,
        "reason": exclusion_reason,
        "excluded_frame_count": int(excluded.sum()),
        "merges_previous_idx516_531_exclusion": bool(
            args.exclusion_start <= 516 and args.exclusion_end >= 531),
    }
    active_anchor_last_record_idx = max(
        int(frame["record_idx"]) for frame in annotations["grasp_keyframes"])
    raw_depths = [episode.read_rgb_depth(frame)[1] for frame in episode.frames]
    base_validity = arrays["validity"] & included[:, None]
    all_result = compute_descriptor_series(
        episode, annotations, {"points_camera_m": arrays["points_camera_m"], "validity": base_validity},
        raw_depths, reference, annotations["gravity_up_camera"], config)
    force_group, group_report = make_groups(
        arrays["reference_pixels_xy"], all_result["grasp_pixels_visual_estimate"][reference, 0],
        all_result["grasp_pixels_visual_estimate"][reference, 1])
    band_result = compute_descriptor_series(
        episode, annotations,
        {"points_camera_m": arrays["points_camera_m"], "validity": base_validity & force_group[None, :]},
        raw_depths, reference, annotations["gravity_up_camera"], config)
    apply_exclusion(all_result, excluded, exclusion_reason)
    apply_exclusion(band_result, excluded, exclusion_reason)
    d = fk["palm_distance_m"]
    d0 = float(d[reference])
    twist_delta = fk["relative_twist_rad"] - fk["relative_twist_rad"][reference]
    fk_values = {
        "fk_relative_extension": (d - d0) / d0,
        "fk_twist_delta_over_d_rad_per_m": twist_delta / d,
        "fk_offset_perp_over_d": fk["offset_perpendicular_m"] / d,
    }
    grasp_points = all_result["grasp_points_camera_m_visual_estimate"]
    anchor_distance = np.linalg.norm(grasp_points[:, 0] - grasp_points[:, 1], axis=1)
    component = {name: DESCRIPTOR_COMPONENTS.index(name) for name in DESCRIPTOR_COMPONENTS}
    rows = []
    for index in range(len(times)):
        row = {
            "t": float(times[index]), "idx": int(record_idx[index]), "analysis_included": bool(included[index]),
            "exclusion_reason": exclusion_reason if excluded[index] else "",
            "fit_success_both": bool(all_result["valid"][index] and band_result["valid"][index]),
            "all_fit_success": bool(all_result["valid"][index]),
            "all_invalid_reason": all_result["invalid_reason"][index],
            "band_fit_success": bool(band_result["valid"][index]),
            "band_invalid_reason": band_result["invalid_reason"][index],
        }
        for prefix, result in (("all", all_result), ("band", band_result)):
            for name in ("alpha", "beta", "theta", "kappa", "e_tot"):
                csv_name = "E_tot" if name == "e_tot" else name
                row[f"{prefix}_{csv_name}"] = blank_nonfinite(result["values"][index, component[name]])
        row.update({
            "all_valid_point_count": int(base_validity[index].sum()),
            "band_valid_point_count": int((base_validity[index] & force_group).sum()),
            "fk_d_m": float(d[index]), "fk_d0_m": d0,
            "fk_relative_extension": float(fk_values["fk_relative_extension"][index]),
            "fk_relative_twist_delta_rad": float(twist_delta[index]),
            "fk_relative_twist_delta_deg": float(np.degrees(twist_delta[index])),
            "fk_twist_delta_over_d_rad_per_m": float(fk_values["fk_twist_delta_over_d_rad_per_m"][index]),
            "fk_offset_perp_m": float(fk["offset_perpendicular_m"][index]),
            "fk_offset_perp_over_d": float(fk_values["fk_offset_perp_over_d"][index]),
            "anchor_distance_m": blank_nonfinite(anchor_distance[index]),
            "anchor_minus_fk_d_m": blank_nonfinite(anchor_distance[index] - d[index]),
            "left_anchor_x_px": blank_nonfinite(all_result["grasp_pixels_visual_estimate"][index, 0, 0]),
            "left_anchor_y_px": blank_nonfinite(all_result["grasp_pixels_visual_estimate"][index, 0, 1]),
            "right_anchor_x_px": blank_nonfinite(all_result["grasp_pixels_visual_estimate"][index, 1, 0]),
            "right_anchor_y_px": blank_nonfinite(all_result["grasp_pixels_visual_estimate"][index, 1, 1]),
        })
        rows.append(row)
    save_csv(output / "descriptor_vs_fk.csv", rows)
    point_rows = [{
        "point_id": int(index), "group": "force_band" if force_group[index] else "droop",
        "reference_x_px": float(arrays["reference_pixels_xy"][index, 0]),
        "reference_y_px": float(arrays["reference_pixels_xy"][index, 1]),
        "reference_depth_valid": bool(arrays["reference_point_valid"][index]),
    } for index in range(len(force_group))]
    save_csv(output / "point_groups.csv", point_rows)
    correlations = {}
    lag_rows = []
    anomaly_rows = []
    for set_name, result in (("all", all_result), ("band", band_result)):
        set_report = {}
        for pair_name, descriptor_name, fk_name in PAIRS:
            descriptor_values = result["values"][:, component[descriptor_name]]
            stats, candidates = lag_analysis(times, descriptor_values, fk_values[fk_name], result["valid"],
                                             included, pair_name, set_name)
            set_report[pair_name] = stats
            lag_rows.extend(candidates)
            anomaly_rows.extend(tukey_rows(times, record_idx, descriptor_values, fk_values[fk_name],
                                           result["valid"], included, set_name, pair_name))
        keep = included & result["valid"] & np.isfinite(anchor_distance) & np.isfinite(d)
        difference = anchor_distance[keep] - d[keep]
        set_report["anchor_distance_vs_fk_d"] = {
            "pearson_r": pearson(anchor_distance[keep], d[keep]), "pair_count": int(keep.sum()),
            "mean_anchor_minus_fk_d_m": float(np.mean(difference)),
            "mean_absolute_anchor_minus_fk_d_m": float(np.mean(np.abs(difference))),
            "median_anchor_minus_fk_d_m": float(np.median(difference)),
            "difference_range_m": [float(np.min(difference)), float(np.max(difference))],
        }
        anomaly_rows.extend(tukey_rows(times, record_idx, anchor_distance, d, result["valid"], included,
                                       set_name, "anchor_distance_vs_fk_d"))
        correlations[set_name] = set_report
        for index in np.flatnonzero(included & ~result["valid"]):
            anomaly_rows.append({
                "anomaly_type": "descriptor_fit_failed", "descriptor_set": set_name, "pair": "",
                "variable": "fit", "frame_index": int(index), "record_idx": int(record_idx[index]),
                "source_time_s": float(times[index]), "value": "", "lower_fence": "", "upper_fence": "",
                "invalid_reason": result["invalid_reason"][index],
            })
    save_csv(output / "lag_scan.csv", lag_rows)
    if not anomaly_rows:
        anomaly_rows = [{"anomaly_type": "none", "descriptor_set": "", "pair": "", "variable": "",
                         "frame_index": "", "record_idx": "", "source_time_s": "", "value": "",
                         "lower_fence": "", "upper_fence": "", "invalid_reason": ""}]
    save_csv(output / "anomalies.csv", anomaly_rows)
    keyframes = export_keyframes(output, episode, arrays, annotations, all_result, force_group,
                                 twist_delta, included, reference)
    np.savez_compressed(
        output / "descriptor_vs_fk.npz", source_time_s=times, record_idx=record_idx,
        analysis_included=included, analysis_excluded=excluded,
        all_values=all_result["values"], band_values=band_result["values"],
        component_names=np.asarray(DESCRIPTOR_COMPONENTS),
        all_valid=all_result["valid"], band_valid=band_result["valid"],
        all_invalid_reason=np.asarray(all_result["invalid_reason"], dtype=str),
        band_invalid_reason=np.asarray(band_result["invalid_reason"], dtype=str),
        force_band_group=force_group, reference_pixels_xy=arrays["reference_pixels_xy"],
        tracks_px=arrays["tracks_px"], visibility=arrays["visibility"],
        fk_d_m=d, fk_relative_twist_delta_rad=twist_delta,
        fk_offset_perpendicular_m=fk["offset_perpendicular_m"], anchor_distance_m=anchor_distance,
        grasp_pixels=all_result["grasp_pixels_visual_estimate"], grasp_points_camera_m=grasp_points,
        grasp_depth_valid=all_result["grasp_depth_valid"], smoothing=np.asarray("none"),
        outlier_removal=np.asarray("none"), no_depth_inpainting=np.asarray(True))
    summary = {
        "status": "descriptor_fk_analysis_complete_no_final_plots", "frame_count": len(times),
        "reference_frame_index": reference, "d0_m": d0, "excluded_frame_count": int(excluded.sum()),
        "excluded_record_idx": record_idx[excluded].tolist(), "analysis_exclusion": exclusion,
        "active_anchor_last_record_idx": active_anchor_last_record_idx,
        "beyond_active_anchor_range_rule": "真实源时间上仅在首末活动锚点范围内线性插值；超出范围不外插，不产生有效抓取点",
        "all_fit_valid_count": int(all_result["valid"].sum()), "band_fit_valid_count": int(band_result["valid"].sum()),
        "all_fit_invalid_included_count": int((included & ~all_result["valid"]).sum()),
        "band_fit_invalid_included_count": int((included & ~band_result["valid"]).sum()),
        "group_definition": group_report, "correlations": correlations,
        "lag_convention": "正lag=FK样本时刻晚于描述子；按原始帧shift配对，仅保留实际时间差在±0.5s内的样本；无时间插值",
        "best_lag_rule": "在可计算候选中最大化Pearson r（不是|r|）；同r优先绝对lag较小者",
        "outlier_rule": "仅按每对变量零滞后有效样本的1.5×IQR围栏列出异常；所有相关仍保留全部拟合成功帧，不剔除",
        "anomaly_row_count_including_fit_failures": len(anomaly_rows), "keyframes": keyframes,
        "physical_ground_truth_available": False,
    }
    write_json(output / "correlation_summary.json", summary)
    write_json(output / "annotations_used.json", annotations)
    write_json(output / "analysis_config.json", {
        "upstream_perception": upstream, "fk_dir": fk_dir, "annotations": args.annotations.resolve(),
        "annotations_sha256": annotations_sha256,
        "analysis_exclusion": exclusion,
        "active_anchor_last_record_idx": active_anchor_last_record_idx,
        "beyond_active_anchor_range_rule": "真实源时间上仅在首末活动锚点范围内线性插值；超出范围不外插",
        "created_utc": datetime.now(timezone.utc).isoformat(), "script": Path(__file__).resolve(),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "descriptor_sha256": sha256_file(Path(__file__).resolve().parent / "descriptor.py"),
        "perception_arrays_sha256": sha256_file(upstream / "perception_arrays.npz"),
        "fk_arrays_sha256": sha256_file(fk_dir / "fk_hand_poses.npz"),
    })
    readme = f"""<!-- {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S')} 按用户复核锚点和指定排除段生成；数值口径不变。 -->
# dual1214 全608帧描述子与FK合并分析

- 参考构型：idx158；感知：SAM 2 + CoTracker3 + 真实RGB-D反投影。
- 使用锚点：`{args.annotations.resolve()}`；SHA256：`{annotations_sha256}`。
- 排除 idx{args.exclusion_start}–{args.exclusion_end}（含端点），共{int(excluded.sum())}帧；原因：{exclusion_reason}。保留CSV行和排除原因，不参与拟合或相关。
- 是否合并原idx516–531排除段：{str(exclusion['merges_previous_idx516_531_exclusion']).lower()}。
- 活动锚点最后为idx{active_anchor_last_record_idx}；抓取像素仅在首末活动锚点的真实源时间范围内插值，超出范围不外插，因此之后不产生有效抓取点或描述子。
- 全部点与受力带分别计算描述子；受力带为参考帧近锚线{int(force_group.sum())}点，其余{int((~force_group).sum())}点为垂坠部分。
- `descriptor_vs_fk.csv`：每帧一套全部点和受力带描述子、FK派生量、锚点距离、有效点数量与失败原因。
- `correlation_summary.json`：零滞后Pearson、±0.5 s内最大Pearson及实际滞后、锚点/FK距离差。
- `lag_scan.csv`：全部候选滞后；`anomalies.csv`：拟合失败及1.5×IQR异常，仅列出，未剔除。
- `keyframes/`：idx158、185、211及最大扭转帧；只有idx158具有SAM参考掩码，其余明确注明没有当帧SAM掩码。
- 锚点是布侧材料点视觉估计，不是FK；锚点来源逐帧/逐点记录于锚点文件及`annotations_used.json`。
- 没有平滑、深度补值、离群点剔除、物理Reference、RMSE或准确率；没有生成最终图；只汇报结果和依据，不判定验证成功或失败。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2,
                     default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value.item()))


if __name__ == "__main__":
    main()
