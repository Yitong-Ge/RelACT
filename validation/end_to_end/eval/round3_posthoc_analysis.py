# 2026-11-13 21:39:38 绝对值AUC沿用原分析bootstrap种子以复现既有CI；此前于21:33:43修正alpha反事实参考，21:31:05统一时间边界，21:28:56修正权重与诊断，21:25:40新增只读分析。
"""只读取既有NPZ/JSON，不重跑物理、SAM、CoTracker或正式批量。"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from descriptor import grasp_frame
from eval.metrics import (COMPS, DISPLAY_SCALE, UNITS, detection_statistics, episode_auc,
                          group_component_metrics, high_frequency_energy)
from perception.pipeline import descriptor_series
from sim.config import EpisodeConfig
from sim.physics import create_cloth
from sim.surface import top_surface_positions

FINAL_KEY = "eta_full_mask_unsmoothed"
ROUND2_KEY = "eta_full"
STATISTICS = {"distance": "abs_mean:alpha", "lateral": "abs_mean:theta", "jitter": "hf_energy:alpha"}
NORMAL_IDS = [f"core_normal_l0_r{rep}" for rep in range(10)]


def load_episodes(root):
    """按回合关闭NPZ，返回独立数组，避免长期持有压缩文件句柄。"""
    cache = {}

    def load(episode_id):
        if episode_id not in cache:
            with np.load(root / "episodes" / f"{episode_id}.npz", allow_pickle=False) as data:
                cache[episode_id] = {name: data[name] for name in data.files}
        return cache[episode_id]

    return load


def distribution(values):
    values = np.asarray(values, float)
    return dict(n=int(values.size), mean=float(values.mean()), sd=float(values.std()),
                min=float(values.min()), p25=float(np.percentile(values, 25)),
                median=float(np.median(values)), p75=float(np.percentile(values, 75)),
                max=float(values.max()))


def time_window(times, start, end):
    """NPZ使用float32时刻；容差确保2.5/3.8/4.3 s端点与既有统计一致。"""
    return (times >= start - 1e-6) & (times <= end + 1e-6)


def normalized_accuracy(round_roots):
    output = {}
    for label, root, estimate_key in round_roots:
        summary = json.loads((root / "results.json").read_text(encoding="utf-8"))
        shared_std = summary["normalization"]["oracle_std_raw"]
        episode_ids = [name for name in summary["episodes"] if not name.startswith("tray_")]
        estimates, references, used = [], [], []
        for episode_id in episode_ids:
            with np.load(root / "episodes" / f"{episode_id}.npz", allow_pickle=False) as data:
                if estimate_key not in data or "eta_oracle_visible" not in data:
                    continue
                estimate = data[estimate_key]
                reference = data["eta_oracle_visible"]
                if estimate.size == 0 or not np.isfinite(estimate).any():
                    continue
                estimates.append(estimate)
                references.append(reference)
                used.append(episode_id)
        metrics = group_component_metrics(
            [{estimate_key: e, "eta_oracle_visible": r} for e, r in zip(estimates, references)],
            estimate_key, "eta_oracle_visible", shared_std)
        output[label] = dict(
            estimate_key=estimate_key, reference_key="eta_oracle_visible",
            normalization_scope=summary["normalization"]["scope"],
            normalization_std={name: DISPLAY_SCALE[name] * shared_std[name] for name in COMPS},
            normalization_std_raw=shared_std, n_episodes=len(used),
            n_frames=int(sum(len(e) for e in estimates)), episode_ids=used, metrics=metrics)

    comparison = {}
    for name in COMPS:
        second = output["round2"]["metrics"][name]
        third = output["round3"]["metrics"][name]
        rmse_ratio = third["rmse"] / second["rmse"]
        std_ratio = (output["round3"]["normalization_std"][name]
                     / output["round2"]["normalization_std"][name])
        nrmse_ratio = third["nrmse"] / second["nrmse"]
        log_total = float(np.log(rmse_ratio))
        log_scale = float(np.log(std_ratio))
        comparison[name] = dict(
            unit=UNITS[name], rmse_round2=second["rmse"], rmse_round3=third["rmse"],
            rmse_ratio=rmse_ratio, oracle_std_ratio=std_ratio, nrmse_ratio=nrmse_ratio,
            amplitude_only_counterfactual_rmse_round3=second["rmse"] * std_ratio,
            log_increase_fraction_from_amplitude=log_scale / log_total,
            identity_residual=float(rmse_ratio - std_ratio * nrmse_ratio),
            pearson_r_round2=second["pearson_r"], pearson_r_round3=third["pearson_r"])
    output["round3_vs_round2"] = comparison
    output["decomposition_definition"] = (
        "RMSE3/RMSE2=(OracleStd3/OracleStd2)*(nRMSE3/nRMSE2)；"
        "amplitude_only_counterfactual是保持第二轮nRMSE不变、仅放大Oracle标准差时的第三轮RMSE；"
        "log_increase_fraction_from_amplitude=ln(标准差比)/ln(RMSE比)，可超出[0,1]，不应当作方差占比。")
    return output


def theta_geometry(round_roots):
    output = {"definitions": {
        "mask_horizontal_span": "tau0帧SAM掩码非零列的max(x)-min(x)+1，单位px；代表整条毛巾的参考图像跨度。",
        "tracked_horizontal_span": "搬运2.5–4.3 s内，初始有效且真实可见点的逐帧max(x)-min(x)，单位px。",
        "v_coordinate": "tau0帧真实点经grasp_frame得到uv，再按main_initial_weights加权去均值后的第二坐标；与descriptor.py一致。",
        "scope": "两轮各10条core_normal_l0回合；v范围包含全部初始有效点，像素跟踪跨度还逐帧排除遮挡点。"}}
    for label, root, _ in round_roots:
        load = load_episodes(root)
        records = []
        all_v = []
        for episode_id in NORMAL_IDS:
            data = load(episode_id)
            mask = data["sam_mask"].astype(bool)
            columns = np.flatnonzero(mask.any(axis=0))
            mask_span = float(columns[-1] - columns[0] + 1)
            ref = int(data["tau0_frame"])
            weights = data["main_initial_weights"][ref].astype(float)
            effective = weights > 0
            q = grasp_frame(data["hands"][ref, 0], data["hands"][ref, 1])
            origin = data["hands"][ref].mean(axis=0)
            uv = (data["true_points"][ref] - origin) @ q[:, :2]
            uv -= (weights[:, None] * uv).sum(axis=0) / weights.sum()
            v = uv[effective, 1]
            all_v.append(v)
            times = data["times"]
            selected = time_window(times, 2.5, 4.3)
            spans = []
            for frame in np.flatnonzero(selected):
                visible = effective & data["true_visible"][frame].astype(bool)
                x = data["true_tracks"][frame, visible, 0]
                x = x[np.isfinite(x)]
                if len(x) >= 2:
                    spans.append(float(x.max() - x.min()))
            records.append(dict(
                episode_id=episode_id, n_effective=int(effective.sum()), mask_horizontal_span_px=mask_span,
                mask_x_min_px=int(columns[0]), mask_x_max_px=int(columns[-1]),
                v_min_m=float(v.min()), v_max_m=float(v.max()), v_range_m=float(np.ptp(v)),
                v_sd_m=float(v.std()), tracked_horizontal_span=distribution(spans)))
        pooled_v = np.concatenate(all_v)
        output[label] = dict(
            episodes=records,
            mask_horizontal_span_px=distribution([r["mask_horizontal_span_px"] for r in records]),
            v_range_m=distribution([r["v_range_m"] for r in records]),
            v_sd_m=distribution([r["v_sd_m"] for r in records]),
            pooled_v=dict(min=float(pooled_v.min()), max=float(pooled_v.max()),
                          p025=float(np.percentile(pooled_v, 2.5)),
                          p975=float(np.percentile(pooled_v, 97.5)),
                          range=float(np.ptp(pooled_v))),
            tracked_horizontal_span_median_px=distribution(
                [r["tracked_horizontal_span"]["median"] for r in records]))
    output["round3_over_round2"] = dict(
        mask_span_ratio=output["round3"]["mask_horizontal_span_px"]["mean"]
        / output["round2"]["mask_horizontal_span_px"]["mean"],
        v_range_ratio=output["round3"]["v_range_m"]["mean"] / output["round2"]["v_range_m"]["mean"],
        v_sd_ratio=output["round3"]["v_sd_m"]["mean"] / output["round2"]["v_sd_m"]["mean"])
    return output


def sampling_shortfall(root):
    summary = json.loads((root / "results.json").read_text(encoding="utf-8"))
    records = []
    for rep in range(10):
        episode_id = f"n_points_300_r{rep}"
        episode = summary["episodes"][episode_id]
        match = re.search(r"可采样(\d+)点", episode["failure_reason"])
        if match is None:
            raise ValueError(f"无法从{episode_id}的失败原因提取可用点数")
        available = int(match.group(1))
        records.append(dict(episode_id=episode_id, requested=300, available=available,
                            shortfall=300 - available, internal_status=episode["pipeline_status"]))
    output = dict(
        classification="可用采样点不足，不计入感知失败率",
        definition="SAM参考区域经掩码内缩、避手、参考三角形与深度过滤后的有效候选数；不是SAM完全未找到毛巾。",
        episodes=records, available_points=distribution([r["available"] for r in records]),
        n_insufficient=len(records), insufficient_fraction_of_all=len(records) / summary["n_episodes"],
        valid_output_episodes=summary["n_successful_episodes"],
        valid_output_fraction=summary["n_successful_episodes"] / summary["n_episodes"],
        perception_failure_count=0, perception_failure_rate=0.0,
        internal_label_note="NPZ/results.json内部历史状态仍为segmentation_failure；本报告按实际原因重新分类，不改写原始结果。")
    return output


def curve_statistics(curve, times, statistic):
    selected = time_window(times, 2.5, 4.3)
    transport = curve[selected]
    name, component = statistic.split(":")
    index = COMPS.index(component)
    if name == "abs_mean":
        return float(np.mean(np.abs(transport[:, index])))
    if name == "hf_energy":
        return float(high_frequency_energy(transport[:, index:index + 1])[0])
    raise ValueError(statistic)


def baseline_for(index, normal_stack, matched_normal_rep=None):
    """正常回合留一；零档是同种子的正常物理，也排除匹配回合；其他失败使用全部正常。"""
    if index == "normal" or matched_normal_rep is not None:
        keep = np.arange(len(normal_stack)) != matched_normal_rep
        return normal_stack[keep].mean(axis=0)
    return normal_stack.mean(axis=0)


def detection_analysis(root):
    load = load_episodes(root)
    output = {"method": {
        "normal_baseline": "每条正常曲线由其余9条正常曲线逐帧算术平均建立留一基线。",
        "failure_baseline": "非零失败档使用全部10条正常均值；level0与正常回合物理相同，按同rep排除匹配正常曲线，避免自身泄漏。",
        "residual": "每帧Full（诊断时另算Oracle(b)）减去对应正常基线，再按2.5–4.3 s搬运段计算绝对均值或>5 Hz去趋势FFT功率。",
        "absolute_statistic": "直接使用原曲线的同名统计量，不减基线。",
        "auc": " Mann–Whitney按回合并双组bootstrap 2000次；同时保留原始方向AUC和max(AUC,1-AUC)。"}}
    for source, key in (("full", FINAL_KEY), ("oracle", "eta_oracle_visible")):
        normal = [load(name) for name in NORMAL_IDS]
        normal_stack = np.stack([r[key] for r in normal])
        times = normal[0]["times"]
        source_output = {}
        for failure, statistic in STATISTICS.items():
            normal_absolute = [curve_statistics(r[key], times, statistic) for r in normal]
            normal_relative = [curve_statistics(
                normal_stack[i] - baseline_for("normal", normal_stack, i), times, statistic)
                for i in range(10)]
            failure_output = {}
            for level in range(4):
                ids = [f"core_{failure}_l{level}_r{rep}" for rep in range(10)]
                curves = [load(name)[key] for name in ids]
                absolute = [curve_statistics(curve, times, statistic) for curve in curves]
                relative = [curve_statistics(
                    curve - baseline_for("failure", normal_stack, rep if level == 0 else None),
                    times, statistic) for rep, curve in enumerate(curves)]
                record = {}
                for method, positive, negative in (("absolute", absolute, normal_absolute),
                                                   ("relative_normal_baseline", relative, normal_relative)):
                    seed = (20261111 if method == "absolute" else
                            20261113 + 1000 * level + 100 * list(STATISTICS).index(failure)
                            + 1 + (0 if source == "full" else 20))
                    auc = episode_auc(positive, negative, n_boot=2000, seed=seed)
                    auc["direction_free_auc"] = max(auc["auc"], 1 - auc["auc"])
                    record[method] = dict(auc=auc, positive_values=positive,
                                          positive_distribution=distribution(positive),
                                          negative_values=negative, negative_distribution=distribution(negative))
                if failure == "lateral" and source == "full":
                    oracle_curves = [load(name)["eta_oracle_visible"] for name in ids]
                    oracle_absolute = [curve_statistics(curve, times, statistic) for curve in oracle_curves]
                    selected = time_window(times, 2.5, 4.3)
                    signed_error = np.concatenate([
                        curve[selected, 2] - oracle[selected, 2]
                        for curve, oracle in zip(curves, oracle_curves)])
                    truth = np.concatenate([curve[selected, 2] for curve in oracle_curves])
                    estimate = np.concatenate([curve[selected, 2] for curve in curves])
                    record["diagnostic"] = dict(
                        oracle_abs_mean_values=oracle_absolute,
                        oracle_abs_mean_distribution=distribution(oracle_absolute),
                        full_over_oracle_abs_mean_ratio=float(np.mean(absolute) / np.mean(oracle_absolute)),
                        transport_theta_signed_error_mean=float(signed_error.mean()),
                        transport_theta_error_rmse=float(np.sqrt(np.mean(signed_error ** 2))),
                        transport_theta_pearson_r=float(np.corrcoef(estimate, truth)[0, 1]))
                failure_output[str(level)] = record
            source_output[failure] = failure_output
        output[source] = source_output
    return output


def alpha_and_compression(shape_path, round3_root):
    with np.load(shape_path, allow_pickle=False) as data:
        saved = {name: data[name] for name in data.files}
    config = EpisodeConfig(failure="normal", level=0, seed=0)
    cloth = create_cloth(config)
    positions = saved["positions"].astype(float)
    hands = saved["hands"].astype(float)
    times = saved["times"].astype(float)
    surface = top_surface_positions(positions, cloth.triangles(), config.thickness)
    ref = config.tau0_frame
    weights = np.ones(surface.shape[:2])
    actual, _ = descriptor_series(surface[ref], surface, weights, hands)
    flat_spacing = np.empty_like(surface)
    projected_flat = np.empty_like(surface)
    uv = cloth.uv.astype(float)
    patch_span = config.grasp_grid_intervals_u * config.length / (config.nx - 1)
    reference_q = grasp_frame(hands[ref, 0], hands[ref, 1])
    reference_origin = hands[ref].mean(axis=0)
    reference_local = (surface[ref] - reference_origin) @ reference_q
    reference_span = float(2 * np.abs(reference_local[cloth.pin_mask, 0]).max())
    for frame in range(len(times)):
        q = grasp_frame(hands[frame, 0], hands[frame, 1])
        origin = hands[frame].mean(axis=0)
        spacing = np.linalg.norm(hands[frame, 0] - hands[frame, 1])
        scale = (spacing + patch_span) / reference_span
        flat = np.column_stack([reference_local[:, 0] * scale, reference_local[:, 1],
                                np.zeros(len(reference_local))])
        flat_spacing[frame] = origin + flat @ q.T
        local = (surface[frame] - origin) @ q
        local[:, 2] = 0.0
        projected_flat[frame] = origin + local @ q.T
    eta_spacing, _ = descriptor_series(surface[ref], flat_spacing, weights, hands)
    eta_projection, _ = descriptor_series(surface[ref], projected_flat, weights, hands)
    reference_alpha = float(descriptor_series(surface[ref], surface[ref:ref + 1],
                                               weights[:1], hands[ref:ref + 1])[0][0, 0])
    windows = {"transport": time_window(times, 2.5, 4.3),
               "plateau": time_window(times, 3.8, 4.3)}
    decomposition = {"definition": {
        "reference": "tau0上表面与对应手坐标系，alpha_ref接近0。",
        "hand_spacing": "直接缩放tau0参考上表面的抓取平面u坐标，仅令抓取片外缘跨度=(实际手间距+离散抓取片u向宽度)；alpha_A-alpha_ref。",
        "drape_projection": "保留完整三维形态在当帧抓取平面内的实际坐标，仅把抓取法向坐标置零；alpha_B-alpha_A。",
        "remainder": "完整三维alpha-alpha_B；包括离面与Kabsch耦合，按构造使三项严格相加。",
        "caution": "这是固定顺序的反事实操作性分解，不是唯一物理因果分解。"},
        "patch_span_m": float(patch_span), "reference_span_m": reference_span,
        "reference_alpha": reference_alpha,
        "max_saved_oracle_alpha_abs_diff": None, "windows": {}}
    acceptance_path = round3_root / "checkpoints" / "physics_acceptance_curves.npz"
    if acceptance_path.exists():
        with np.load(acceptance_path, allow_pickle=False) as data:
            decomposition["max_saved_oracle_alpha_abs_diff"] = float(
                np.max(np.abs(actual[:, 0] - data["normal_eta"][:, 0])))
    for name, selected in windows.items():
        alpha = float(actual[selected, 0].mean())
        alpha_a = float(eta_spacing[selected, 0].mean())
        alpha_b = float(eta_projection[selected, 0].mean())
        hand = alpha_a - reference_alpha
        projection = alpha_b - alpha_a
        remainder = alpha - alpha_b
        decomposition["windows"][name] = dict(
            actual_alpha=alpha, actual_abs_alpha_percent=100 * abs(alpha),
            hand_spacing_alpha=hand, hand_spacing_abs_percent=100 * abs(hand),
            hand_spacing_share_of_abs=abs(hand) / abs(alpha),
            drape_projection_alpha=projection, drape_projection_abs_percent=100 * abs(projection),
            drape_projection_share_of_abs=abs(projection) / abs(alpha),
            remainder_alpha=remainder, remainder_abs_percent=100 * abs(remainder),
            remainder_share_of_abs=abs(remainder) / abs(alpha),
            closure_error=float(hand + projection + remainder - alpha),
            hand_spacing_m_mean=float(np.linalg.norm(hands[selected, 0] - hands[selected, 1], axis=1).mean()))

    material = cloth.kind < 2
    ia, ib, rest = cloth.ia[material], cloth.ib[material], cloth.rest[material]
    strain = np.linalg.norm(positions[:, ib] - positions[:, ia], axis=2) / rest[None] - 1
    mid_uv = (uv[ia] + uv[ib]) / 2
    pin_uv = uv[cloth.pin_mask]
    grip_distance = np.sqrt(((mid_uv[:, None, :] - pin_uv[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    compression = {"definition": {
        "strain": "norm(x_ib-x_ia)/rest-1，仅kind<2的结构/剪切材料边；压缩超过2%定义为strain<-0.02。",
        "incidence_fraction": "窗口内所有(帧,材料边)样本中strain<-0.02的比例。",
        "unique_edge_fraction": "窗口内至少一次strain<-0.02的材料边数/4870。",
        "grip_distance": "边中点的材料uv坐标到任一抓取顶点的最近欧氏距离；near_grip主口径为<=0.03 m。",
        "scope": "仅使用已保存的正常shape_episode完整网格；不将150个感知采样点冒充材料网格。"},
        "n_material_edges": int(material.sum()), "windows": {}}
    bins = [(0.0, 0.02), (0.02, 0.04), (0.04, 0.06), (0.06, 0.08), (0.08, np.inf)]
    for name, selected in {"full": np.ones(len(times), bool), **windows}.items():
        values = strain[selected]
        compressed = values < -0.02
        ever = compressed.any(axis=0)
        near = grip_distance <= 0.03 + 1e-12
        broadcast_distance = np.broadcast_to(grip_distance, values.shape)
        record = dict(
            n_frames=int(selected.sum()), n_frame_edge_samples=int(values.size),
            min_strain=float(values.min()), min_compression_percent=float(100 * values.min()),
            compression_over_2pct_incidence_fraction=float(compressed.mean()),
            compression_over_2pct_unique_edges=int(ever.sum()),
            compression_over_2pct_unique_edge_fraction=float(ever.mean()),
            compression_over_5pct_incidence_fraction=float((values < -0.05).mean()),
            near_grip_edge_baseline_fraction=float(near.mean()),
            near_grip_share_of_compressed_incidence=float(np.broadcast_to(near, values.shape)[compressed].mean()),
            near_grip_share_of_ever_compressed_edges=float(near[ever].mean()),
            near_grip_compression_rate=float(compressed[:, near].mean()),
            far_grip_compression_rate=float(compressed[:, ~near].mean()),
            compressed_grip_distance_quantiles_m=dict(zip(
                ["min", "p10", "p25", "median", "p75", "p90", "max"],
                [float(v) for v in np.percentile(broadcast_distance[compressed], [0, 10, 25, 50, 75, 90, 100])])),
            spatial_bins=[])
        flat_index = np.unravel_index(np.argmin(values), values.shape)
        frame_index = np.flatnonzero(selected)[flat_index[0]]
        edge_index = int(flat_index[1])
        record["minimum_location"] = dict(
            time_s=float(times[frame_index]), edge_index=edge_index,
            edge_midpoint_uv_m=mid_uv[edge_index].tolist(),
            nearest_grip_distance_m=float(grip_distance[edge_index]),
            world_midpoint_m=((positions[frame_index, ia[edge_index]] + positions[frame_index, ib[edge_index]]) / 2).tolist())
        for low, high in bins:
            in_bin = (grip_distance >= low) & (grip_distance < high)
            record["spatial_bins"].append(dict(
                grip_distance_min_m=float(low), grip_distance_max_m=None if np.isinf(high) else float(high),
                n_edges=int(in_bin.sum()), baseline_edge_fraction=float(in_bin.mean()),
                compression_rate_within_bin=float(compressed[:, in_bin].mean()),
                share_of_all_compressed_incidence=float(np.broadcast_to(in_bin, values.shape)[compressed].mean()),
                ever_compressed_edge_fraction=float(ever[in_bin].mean())))
        compression["windows"][name] = record
    return {"alpha_decomposition": decomposition, "compression": compression}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round2", default="results")
    parser.add_argument("--round3", default="results_round3")
    parser.add_argument("--shape", default="results/checkpoints/round3_shape/shape_episode.npz")
    args = parser.parse_args()
    round2, round3, shape = Path(args.round2), Path(args.round3), Path(args.shape)
    roots = [("round2", round2, ROUND2_KEY), ("round3", round3, FINAL_KEY)]
    output = {
        "source": "只读取第二、第三轮正式NPZ/JSON与已保存shape_episode；未重跑物理、SAM、CoTracker或正式批量。",
        "round3_final_branch": "mask_only_unsmoothed",
        "round3_final_key": FINAL_KEY,
        "round2_comparison_key": ROUND2_KEY,
        "branch_note": "第二轮正式NPZ没有第三轮新增的mask-only平滑/未平滑数组；因此同口径并列指相同合并样本、Oracle(b)参考与归一化定义，第二轮估计为正式eta_full，第三轮为最终eta_full_mask_unsmoothed。",
        "normalized_accuracy": normalized_accuracy(roots),
        "theta_geometry": theta_geometry(roots),
        "sampling_shortfall": sampling_shortfall(round3),
        "detection": detection_analysis(round3),
    }
    output.update(alpha_and_compression(shape, round3))
    path = round3 / "checkpoints" / "posthoc_final_analysis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
