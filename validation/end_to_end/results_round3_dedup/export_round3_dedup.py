"""核实重复回合，并按指定代表重算独立配置指标；不运行仿真、SAM 或 CoTracker。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ESTIMATE_KEY = "eta_full_mask_unsmoothed"
REFERENCE_KEY = "eta_oracle_visible"
COMPARE_FIELDS = (REFERENCE_KEY, ESTIMATE_KEY, "pred_tracks")
COMPONENTS = ("alpha", "beta", "theta", "kappa", "e_tot")
PRIMARY = ("alpha", "beta", "theta", "kappa")
SCALES = {"alpha": 100.0, "beta": 100.0, "theta": 1.0, "kappa": 1.0, "e_tot": 1000.0}
UNITS = {"alpha": "%", "beta": "%", "theta": "m^-1", "kappa": "m^-1", "e_tot": "mm"}
N_BOOT = 2000
BOOT_SEED = 20261111
ZERO_GROUP = ("core_normal_l0", "core_distance_l0", "core_lateral_l0", "core_jitter_l0")
DISTANCE_L2_GROUP = ("texture_rich", "occlusion_medium", "n_points_150")
REPRESENTATIVES = {ZERO_GROUP: "core_normal_l0", DISTANCE_L2_GROUP: "texture_rich"}
REMOVED_CONDITIONS = {"core_distance_l0", "core_lateral_l0", "core_jitter_l0", "occlusion_medium", "n_points_150"}
CONFIG_NAME_FIELDS = {"condition", "condition_name", "group", "group_name", "name", "episode_id", "experiment"}
STATISTICS = {"distance": "abs_mean:alpha", "lateral": "abs_mean:theta", "jitter": "hf_energy:alpha"}


def condition_of(episode_id):
    return re.sub(r"_r\d+$", "", episode_id)


def rep_of(episode_id):
    return int(re.search(r"_r(\d+)$", episode_id).group(1))


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        return "" if not math.isfinite(float(value)) else format(float(value), ".15g")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"{path.name} 没有可写入行")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in writer.fieldnames})


def load_source(source):
    results = json.loads((source / "results.json").read_text(encoding="utf-8"))
    posthoc = json.loads((source / "checkpoints/posthoc_final_analysis.json").read_text(encoding="utf-8"))
    if posthoc["round3_final_key"] != ESTIMATE_KEY:
        raise ValueError("posthoc 主分支不是 eta_full_mask_unsmoothed")
    episodes = {}
    for episode_id in results["episodes"]:
        with np.load(source / "episodes" / f"{episode_id}.npz", allow_pickle=False) as data:
            episodes[episode_id] = {
                "episode_id": episode_id,
                "condition": condition_of(episode_id),
                "rep": rep_of(episode_id),
                "config": json.loads(str(data["config_json"])),
                "arrays": {key: np.asarray(data[key]) for key in COMPARE_FIELDS},
                "pipeline_status": str(data["pipeline_status"]),
                "failure_reason": str(data["failure_reason"]),
            }
    if len(episodes) != 240:
        raise ValueError(f"预期240回合，实际{len(episodes)}")
    return results, posthoc, episodes


def usable(episode):
    estimate = episode["arrays"][ESTIMATE_KEY]
    reference = episode["arrays"][REFERENCE_KEY]
    return estimate.size > 0 and estimate.shape == reference.shape and bool(np.isfinite(estimate).any())


def canonical_array(array):
    """令 NaN 和正负零的哈希行为与 array_equal(equal_nan=True) 一致。"""
    work = np.array(array, copy=True)
    if np.issubdtype(work.dtype, np.floating):
        work[np.isnan(work)] = np.nan
        work[work == 0] = 0.0
    return np.ascontiguousarray(work)


def episode_fingerprint(episode):
    digest = hashlib.sha256()
    for key in COMPARE_FIELDS:
        array = canonical_array(episode["arrays"][key])
        digest.update(key.encode("utf-8"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def arrays_equal(left, right, key):
    return bool(np.array_equal(left["arrays"][key], right["arrays"][key], equal_nan=True))


def compare_pair(left, right, scope):
    config_left = {k: v for k, v in left["config"].items() if k not in CONFIG_NAME_FIELDS}
    config_right = {k: v for k, v in right["config"].items() if k not in CONFIG_NAME_FIELDS}
    removed = sorted((set(left["config"]) | set(right["config"])) & CONFIG_NAME_FIELDS)
    differing = sorted(k for k in set(config_left) | set(config_right) if config_left.get(k) != config_right.get(k))
    equal = {key: arrays_equal(left, right, key) for key in COMPARE_FIELDS}
    both_usable = usable(left) and usable(right)
    all_equal = all(equal.values())
    placeholder = all_equal and not both_usable
    return {
        "comparison_scope": scope,
        "episode_a": left["episode_id"],
        "episode_b": right["episode_id"],
        "condition_a": left["condition"],
        "condition_b": right["condition"],
        "rep_a": left["rep"],
        "rep_b": right["rep"],
        "same_rep": left["rep"] == right["rep"],
        "config_name_fields_removed": removed,
        "config_equal_without_condition_names": not differing,
        "config_differing_keys": differing,
        "config_differences": {key: [config_left.get(key), config_right.get(key)] for key in differing},
        "eta_oracle_visible_equal": equal[REFERENCE_KEY],
        "eta_oracle_visible_shape_a": list(left["arrays"][REFERENCE_KEY].shape),
        "eta_oracle_visible_shape_b": list(right["arrays"][REFERENCE_KEY].shape),
        "eta_full_mask_unsmoothed_equal": equal[ESTIMATE_KEY],
        "eta_full_mask_unsmoothed_shape_a": list(left["arrays"][ESTIMATE_KEY].shape),
        "eta_full_mask_unsmoothed_shape_b": list(right["arrays"][ESTIMATE_KEY].shape),
        "pred_tracks_equal": equal["pred_tracks"],
        "pred_tracks_shape_a": list(left["arrays"]["pred_tracks"].shape),
        "pred_tracks_shape_b": list(right["arrays"]["pred_tracks"].shape),
        "all_three_outputs_equal": all_equal,
        "both_have_valid_estimate": both_usable,
        "counts_as_independent_duplicate": all_equal and both_usable,
        "note": "三个字段均为全NaN失败占位，不能据此认定物理回合重复" if placeholder else "",
    }


def verify_duplicates(episodes):
    requested = []
    for group, scope in ((ZERO_GROUP, "specified_core_zero_group"),
                         (DISTANCE_L2_GROUP, "specified_distance_l2_reference_group")):
        for rep in range(10):
            for left, right in itertools.combinations(group, 2):
                requested.append((f"{left}_r{rep}", f"{right}_r{rep}", scope))
    requested_keys = {frozenset((left, right)) for left, right, _ in requested}
    fingerprint_groups = {}
    for episode_id, episode in episodes.items():
        fingerprint_groups.setdefault(episode_fingerprint(episode), []).append(episode_id)
    candidates = set()
    for group in fingerprint_groups.values():
        for left, right in itertools.combinations(group, 2):
            candidates.add(frozenset((left, right)))
    pair_specs = {(left, right): scope for left, right, scope in requested}
    for pair in sorted(candidates - requested_keys, key=lambda p: sorted(p)):
        left, right = sorted(pair)
        both_usable = usable(episodes[left]) and usable(episodes[right])
        pair_specs[(left, right)] = "additional_valid_duplicate" if both_usable else "additional_failed_placeholder_match"
    rows = [compare_pair(episodes[left], episodes[right], scope)
            for (left, right), scope in pair_specs.items()]
    scope_order = {"specified_core_zero_group": 0, "specified_distance_l2_reference_group": 1,
                   "additional_valid_duplicate": 2, "additional_failed_placeholder_match": 3}
    rows.sort(key=lambda row: (scope_order[row["comparison_scope"]], row["rep_a"], row["episode_a"], row["episode_b"]))
    actual = {frozenset((row["episode_a"], row["episode_b"])) for row in rows if row["counts_as_independent_duplicate"]}
    passed = actual == requested_keys and all(row["same_rep"] for row in rows if row["counts_as_independent_duplicate"])
    return rows, passed, len(fingerprint_groups), len(candidates)


def pooled_metrics(episode_list, tray_list):
    output = {}
    for index, component in enumerate(COMPONENTS):
        estimate = np.concatenate([ep["arrays"][ESTIMATE_KEY][:, index] for ep in episode_list])
        reference = np.concatenate([ep["arrays"][REFERENCE_KEY][:, index] for ep in episode_list])
        valid = np.isfinite(estimate) & np.isfinite(reference)
        estimate, reference = estimate[valid], reference[valid]
        if len(estimate) < 2:
            raise ValueError(f"池化分量 {component} 的有效帧少于2")
        ref_sd_raw = float(reference.std())
        rmse_raw = float(np.sqrt(np.mean((estimate - reference) ** 2)))
        tray = np.concatenate([ep["arrays"][ESTIMATE_KEY][:, index] for ep in tray_list])
        tray = tray[np.isfinite(tray)]
        tray_rms_raw = float(np.sqrt(np.mean(tray ** 2)))
        scale = SCALES[component]
        output[component] = {
            "n_episodes": len(episode_list), "n_valid_frames": int(len(estimate)),
            "ref_sd_raw": ref_sd_raw, "ref_sd": scale * ref_sd_raw,
            "rmse_raw": rmse_raw, "rmse": scale * rmse_raw,
            "nrmse_percent": 100.0 * rmse_raw / ref_sd_raw,
            "pearson_r": float(np.corrcoef(estimate, reference)[0, 1]),
            "tray_rms_raw": tray_rms_raw, "tray_rms": scale * tray_rms_raw,
            "n_tray_episodes": len(tray_list), "n_tray_frames": int(len(tray)),
            "snr": ref_sd_raw / tray_rms_raw,
        }
    return output


def point_metrics(episode_list, component_index, global_sd_raw):
    estimate = np.concatenate([ep["arrays"][ESTIMATE_KEY][:, component_index] for ep in episode_list])
    reference = np.concatenate([ep["arrays"][REFERENCE_KEY][:, component_index] for ep in episode_list])
    valid = np.isfinite(estimate) & np.isfinite(reference)
    estimate, reference = estimate[valid], reference[valid]
    if len(estimate) < 2:
        return {"n": int(len(estimate)), "rmse": None, "nrmse_global_pct": None,
                "nrmse_local_pct": None, "ref_sd_local": None, "pearson_r": None}
    rmse_raw = float(np.sqrt(np.mean((estimate - reference) ** 2)))
    local_sd_raw = float(reference.std())
    r = float(np.corrcoef(estimate, reference)[0, 1]) if estimate.std() > 0 and local_sd_raw > 0 else None
    return {
        "n": int(len(estimate)), "rmse": SCALES[COMPONENTS[component_index]] * rmse_raw,
        "nrmse_global_pct": 100.0 * rmse_raw / global_sd_raw if global_sd_raw > 0 else None,
        "nrmse_local_pct": 100.0 * rmse_raw / local_sd_raw if local_sd_raw > 0 else None,
        "ref_sd_local": SCALES[COMPONENTS[component_index]] * local_sd_raw, "pearson_r": r,
    }


def sufficient_statistics(episode_list, component_index):
    stats = []
    for episode in episode_list:
        estimate = episode["arrays"][ESTIMATE_KEY][:, component_index]
        reference = episode["arrays"][REFERENCE_KEY][:, component_index]
        valid = np.isfinite(estimate) & np.isfinite(reference)
        estimate, reference = estimate[valid], reference[valid]
        stats.append([len(estimate), np.sum((estimate - reference) ** 2), np.sum(estimate), np.sum(reference),
                      np.sum(estimate ** 2), np.sum(reference ** 2), np.sum(estimate * reference)])
    return np.asarray(stats, dtype=float)


def bootstrap_metrics(episode_list, global_sd_raw):
    output = {component: {"nrmse_ci95": [None, None], "r_ci95": [None, None],
                          "nrmse_bootstrap_valid": 0, "r_bootstrap_valid": 0} for component in PRIMARY}
    if not episode_list:
        return output
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, len(episode_list), size=(N_BOOT, len(episode_list)))
    for index, component in enumerate(PRIMARY):
        sampled = sufficient_statistics(episode_list, index)[draws].sum(axis=1)
        count, squared = sampled[:, 0], sampled[:, 1]
        sum_e, sum_t, sum_e2, sum_t2, sum_et = (sampled[:, i] for i in range(2, 7))
        rmse_raw = np.full(N_BOOT, np.nan)
        valid_rmse = count > 0
        rmse_raw[valid_rmse] = np.sqrt(squared[valid_rmse] / count[valid_rmse])
        nrmse = 100.0 * rmse_raw / global_sd_raw[component]
        valid_n = np.isfinite(nrmse)
        output[component]["nrmse_bootstrap_valid"] = int(valid_n.sum())
        if valid_n.any():
            output[component]["nrmse_ci95"] = [float(x) for x in np.nanpercentile(nrmse, [2.5, 97.5])]
        var_e = sum_e2 - sum_e ** 2 / np.maximum(count, 1)
        var_t = sum_t2 - sum_t ** 2 / np.maximum(count, 1)
        covariance = sum_et - sum_e * sum_t / np.maximum(count, 1)
        valid_r = (count >= 2) & (var_e > 0) & (var_t > 0)
        values = np.full(N_BOOT, np.nan)
        values[valid_r] = covariance[valid_r] / np.sqrt(var_e[valid_r] * var_t[valid_r])
        output[component]["r_bootstrap_valid"] = int(valid_r.sum())
        if valid_r.any():
            output[component]["r_ci95"] = [float(x) for x in np.nanpercentile(values, [2.5, 97.5])]
    return output


def category_for(condition, config):
    if condition == "core_normal_l0": return "nominal"
    if condition.startswith("core_distance_"): return "distance"
    if condition.startswith("core_lateral_"): return "lateral"
    if condition.startswith("core_jitter_"): return "jitter"
    if condition.startswith("texture_"): return "texture"
    if condition.startswith("occlusion_"): return "occlusion"
    if condition.startswith("n_points_"): return "M"
    if config["object_type"] == "tray": return "tray"
    raise ValueError(condition)


def blank_metrics():
    row = {}
    for component in PRIMARY:
        for suffix in ("rmse", "nrmse_global_pct", "nrmse_global_ci95_low", "nrmse_global_ci95_high",
                       "nrmse_local_pct", "ref_sd_local", "pearson_r", "pearson_r_ci95_low",
                       "pearson_r_ci95_high", "n_valid_frames", "nrmse_bootstrap_valid", "r_bootstrap_valid"):
            row[f"{component}_{suffix}"] = None
    for suffix in ("rmse", "pearson_r", "n_valid_frames"):
        row[f"e_tot_{suffix}"] = None
    for component in COMPONENTS:
        row[f"tray_{component}_rms"] = None
    return row


def per_config_rows(results, episodes, old_pool_ids, global_metrics):
    condition_order = [condition_of(group["episodes"][0]) for group in results["groups"].values()]
    kept_conditions = [condition for condition in condition_order if condition not in REMOVED_CONDITIONS]
    source_conditions = {condition: [condition] for condition in kept_conditions}
    source_conditions["core_normal_l0"] = list(ZERO_GROUP)
    source_conditions["texture_rich"] = list(DISTANCE_L2_GROUP)
    global_sd_raw = {component: global_metrics[component]["ref_sd_raw"] for component in COMPONENTS}
    pool_set = set(old_pool_ids)
    rows = []
    for condition in kept_conditions:
        episode_ids = [f"{condition}_r{rep}" for rep in range(10)]
        episode_list = [episodes[episode_id] for episode_id in episode_ids]
        config = episode_list[0]["config"]
        metric_episodes = [episode for episode in episode_list if usable(episode)]
        category = category_for(condition, config)
        row = {
            "representative_condition": condition,
            "source_conditions": source_conditions[condition],
            "n_source_conditions": len(source_conditions[condition]),
            "source_categories": sorted({category_for(name, episodes[f"{name}_r0"]["config"]) for name in source_conditions[condition]}),
            "category": category,
            "object_type": config["object_type"],
            "failure_mode": config["failure"], "level": config["level"],
            "texture": config["texture"], "occlusion": config["occlusion"],
            "requested_M": config["n_points"], "seed_values": [ep["config"]["seed"] for ep in episode_list],
            "n_independent_episodes": len(episode_list),
            "n_original_condition_episodes": 10 * len(source_conditions[condition]),
            "n_metric_episodes": len(metric_episodes),
            "n_pooled_dedup_episodes": sum(episode_id in pool_set and condition not in REMOVED_CONDITIONS for episode_id in episode_ids),
            "n_total_frames": sum(len(ep["arrays"][ESTIMATE_KEY]) for ep in episode_list),
            "estimate_key": ESTIMATE_KEY, "reference_key": REFERENCE_KEY,
            "exclusion_reason": "M=300的10回合可用候选点不足，无有效主估计，精度留空" if condition == "n_points_300" else ("刚性托盘零形变对照，不进入毛巾池化" if category == "tray" else ""),
            "representative_config_json": json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        }
        row.update(blank_metrics())
        if category == "tray":
            for index, component in enumerate(COMPONENTS):
                values = np.concatenate([ep["arrays"][ESTIMATE_KEY][:, index] for ep in episode_list])
                values = values[np.isfinite(values)]
                row[f"tray_{component}_rms"] = SCALES[component] * float(np.sqrt(np.mean(values ** 2)))
                row[f"{component}_n_valid_frames"] = int(len(values))
            rows.append(row)
            continue
        if not metric_episodes:
            rows.append(row)
            continue
        common = [np.isfinite(ep["arrays"][ESTIMATE_KEY]) & np.isfinite(ep["arrays"][REFERENCE_KEY]) for ep in metric_episodes]
        common = np.concatenate(common, axis=0)
        row["n_valid_frames"] = int(common.all(axis=1).sum())
        row["n_valid_frames_any_component"] = int(common.any(axis=1).sum())
        bootstrap = bootstrap_metrics(metric_episodes, global_sd_raw)
        for index, component in enumerate(COMPONENTS):
            point = point_metrics(metric_episodes, index, global_sd_raw[component])
            row[f"{component}_n_valid_frames"] = point["n"]
            row[f"{component}_rmse"] = point["rmse"]
            row[f"{component}_pearson_r"] = point["pearson_r"]
            if component in PRIMARY:
                row[f"{component}_nrmse_global_pct"] = point["nrmse_global_pct"]
                row[f"{component}_nrmse_local_pct"] = point["nrmse_local_pct"]
                row[f"{component}_ref_sd_local"] = point["ref_sd_local"]
                for prefix, key in (("nrmse_global", "nrmse_ci95"), ("pearson_r", "r_ci95")):
                    row[f"{component}_{prefix}_ci95_low"] = bootstrap[component][key][0]
                    row[f"{component}_{prefix}_ci95_high"] = bootstrap[component][key][1]
                row[f"{component}_nrmse_bootstrap_valid"] = bootstrap[component]["nrmse_bootstrap_valid"]
                row[f"{component}_r_bootstrap_valid"] = bootstrap[component]["r_bootstrap_valid"]
        rows.append(row)
    return rows


def pooled_rows(old_metrics, new_metrics, previous_values):
    rows = []
    for component in COMPONENTS:
        for metric in ("ref_sd", "rmse", "nrmse_percent", "pearson_r", "tray_rms", "snr"):
            old = old_metrics[component][metric]
            new = new_metrics[component][metric]
            previous = previous_values.get((component, metric))
            rows.append({
                "component": component,
                "unit": "%" if metric == "nrmse_percent" else ("1" if metric in ("pearson_r", "snr") else UNITS[component]),
                "metric": metric, "old_220_value": old, "new_dedup_value": new,
                "difference_new_minus_old": new - old,
                "relative_difference": (new - old) / old if old != 0 else None,
                "old_n_episodes": old_metrics[component]["n_episodes"],
                "new_n_episodes": new_metrics[component]["n_episodes"],
                "old_n_valid_frames": old_metrics[component]["n_valid_frames"],
                "new_n_valid_frames": new_metrics[component]["n_valid_frames"],
                "n_tray_episodes": new_metrics[component]["n_tray_episodes"],
                "n_tray_frames": new_metrics[component]["n_tray_frames"],
                "previous_export_value": previous,
                "old_recompute_matches_previous_export": None if previous is None else bool(np.isclose(old, previous, rtol=1e-12, atol=1e-12)),
            })
    return rows


def verification_section(rows, passed, fingerprint_count, candidate_count):
    zero = [row for row in rows if row["comparison_scope"] == "specified_core_zero_group"]
    distance = [row for row in rows if row["comparison_scope"] == "specified_distance_l2_reference_group"]
    additional_valid = [row for row in rows if row["comparison_scope"] == "additional_valid_duplicate"]
    placeholders = [row for row in rows if row["comparison_scope"] == "additional_failed_placeholder_match"]
    lines = [
        "## 第 1 步：逐对核实重复回合",
        "",
        "比较字段为 `eta_oracle_visible`、`eta_full_mask_unsmoothed` 和 `pred_tracks`；浮点比较使用 `numpy.array_equal(..., equal_nan=True)`，形状必须相同，同位置 NaN 视为相同。配置另行比较，不用配置差异推翻输出逐元素相同的事实。`config_json` 中不存在 condition/group/name/episode_id 等条件名字段，因此本次没有删除任何配置键；`failure`、`level` 等物理/标签字段均保留比较。",
        "",
        "全部240回合按三个数组的规范化 SHA-256 指纹分组，再对同指纹候选逐元素复核。规范化仅统一 NaN 载荷和正负零，最终结论以数组逐元素比较为准。",
        "",
        "| 核查范围 | 比较对数 | 三个数组全相同 | 配置相同 | 计为有效重复 |",
        "|---|---:|---:|---:|---:|",
        f"| 核心零档四条件、同 rep | {len(zero)} | {sum(r['all_three_outputs_equal'] for r in zero)} | {sum(r['config_equal_without_condition_names'] for r in zero)} | {sum(r['counts_as_independent_duplicate'] for r in zero)} |",
        f"| distance L2 鲁棒性三条件、同 rep | {len(distance)} | {sum(r['all_three_outputs_equal'] for r in distance)} | {sum(r['config_equal_without_condition_names'] for r in distance)} | {sum(r['counts_as_independent_duplicate'] for r in distance)} |",
        f"| 其他有效回合对 | {len(additional_valid)} | {sum(r['all_three_outputs_equal'] for r in additional_valid)} | {sum(r['config_equal_without_condition_names'] for r in additional_valid)} | {len(additional_valid)} |",
        f"| 其他失败占位相同对 | {len(placeholders)} | {sum(r['all_three_outputs_equal'] for r in placeholders)} | {sum(r['config_equal_without_condition_names'] for r in placeholders)} | 0 |",
        "",
        f"指纹分组共 {fingerprint_count} 组，产生 {candidate_count} 个同指纹候选对；`duplicates.csv` 保存指定90对及所有额外相同对。",
        "",
        "核心零档的数组相同，但配置不是全相同：与 `core_normal_l0` 比较时，`failure` 和 `keep_frames` 不同；其余零档之间的 `failure` 标签不同。`keep_frames` 只反映正常组保存代表帧。distance L2 三条件的配置完全相同。",
        "",
    ]
    if placeholders:
        lines.append(f"额外相同对全部来自 `n_points_300` 的失败占位：主估计/参考为全 NaN，`pred_tracks` 为形状 (181,300,2) 的全 NaN 数组。它们被完整列出，但不作为物理重复证据，也不据此合并 M=300 的10个独立采样尝试。")
        lines.append("")
    lines.append(f"**去重核实门槛：{'通过' if passed else '未通过'}。** 有效重复集合{'恰好为指定90对，且没有其他有效重复回合对' if passed else '与指定90对不一致，或出现跨 rep/额外有效重复；已停止重算'}。")
    lines.append("")
    return "\n".join(lines)


def final_section(old_metrics, new_metrics, per_config):
    new_n = new_metrics["alpha"]["n_episodes"]
    old_n = old_metrics["alpha"]["n_episodes"]
    lines = [
        "## 第 2 步：独立回合池化重算",
        "",
        "去重规则：核心零档只保留 `core_normal_l0`；distance L2 的 texture/occlusion/M 参照只保留 `texture_rich`。因此移除 `core_distance_l0`、`core_lateral_l0`、`core_jitter_l0`、`occlusion_medium`、`n_points_150` 的重复条目，每个被合并条件移除10个重复回合。",
        "",
        f"精度池化从 **{old_n}** 个条目降为 **{new_n}** 个独立毛巾回合；总序列帧数从 **{old_n * 181}** 降为 **{new_n * 181}**。托盘仍是10回合、1810帧，不参与毛巾池化。",
        "",
        "估计、参考、逐分量有限帧、单位、Ref SD 的 ddof=0、RMSE/r、Tray RMS 和 SNR 定义与上次完全相同。nRMSE 使用去重后重新计算的全局 Ref SD；逐条件全局 nRMSE 也使用这一新分母。",
        "",
        "| 分量 | 指标 | 旧220 | 去重后 | 差值 |",
        "|---|---|---:|---:|---:|",
    ]
    for component in COMPONENTS:
        for metric, label in (("ref_sd", "Ref SD"), ("rmse", "RMSE"), ("nrmse_percent", "nRMSE %"),
                              ("pearson_r", "r"), ("tray_rms", "Tray RMS"), ("snr", "SNR")):
            old, new = old_metrics[component][metric], new_metrics[component][metric]
            lines.append(f"| {component} | {label} | {old:.6f} | {new:.6f} | {new-old:+.6f} |")
    lines.extend([
        "",
        "完整精度、有效帧数、与上次导出的交叉核对见 `pooled_dedup.csv`。",
        "",
        "## 独立配置指标与 bootstrap",
        "",
        f"`per_config_dedup.csv` 共 **{len(per_config)} 行**：18个独立毛巾配置和1个托盘配置。`source_conditions` 记录每行对应的原24条件名称。核心正常行对应4个原条件，texture_rich 行对应3个原条件，其余各对应1个。",
        "",
        f"α/β/θ/κ 的全局 nRMSE 和 Pearson r 仍按完整回合有放回 bootstrap **{N_BOOT} 次**，种子 **{BOOT_SEED}**，报告2.5/97.5百分位；同一条件的四个分量共用回合索引。M=300 没有有效主估计，指标与 CI 留空；托盘只填 RMS。",
        "",
        "## AUC 样本核查（不重算）",
        "",
        "原分析 `eval/round3_posthoc_analysis.py:21,213-230` 固定负例为 `core_normal_l0_r0`–`r9`；9个非零档的正例分别为 `core_{distance|lateral|jitter}_l{1|2|3}_r0`–`r9`，视觉与 mesh Oracle 使用相同 ID。",
        "",
        "这些正例和负例均不属于被移除的五个重复条件；每个 AUC 格子内部都是10个不同正例和10个不同负例。正常负例在不同 AUC 格子之间复用是原设计，不影响逐格样本独立性。已保存 JSON 中每格 Full/Oracle 的 `n_positive=10`、`n_negative=10`、`bootstrap_replicates=2000`，AUC 和 CI 无需改变。",
        "",
        "## 第 3 步：论文样本数表述",
        "",
        "建议将样本量表述改为：",
        "",
        "> 端到端研究包含 **19 个独立配置**（18个毛巾配置和1个刚性托盘零形变对照），共保存 **190 个独立回合**。180个毛巾回合中，**170个**具有有效主估计并进入精度池化，共 **30,770 帧**；另外10个 M=300 回合因可用候选点不足而无有效估计。10个托盘回合用于零形变 RMS。17个有效独立毛巾配置进入池化。",
        "",
        "原“24条件、240回合、220池化回合”可保留为**实验标签或去重前保存条目数**，但不应再表述为独立配置/独立回合数。检测实验仍应单独表述为每个非零失效条件10个正例对10个正常负例，不能把170误写成每个 AUC 的样本数。",
        "",
        "## 缺失与限制",
        "",
        "- M=300 的全 NaN 数组相同不能证明其物理输入相同，故没有去重这10个失败回合，也没有补值。",
        "- 遮挡比例字段仍不存在，本脚本不估计遮挡百分比；完整代表配置保存在 `representative_config_json`。",
        "- AUC 没有重算；只核查原代码的样本 ID 构造和已保存样本数。",
        "- 未运行仿真、SAM 或 CoTracker，未写入 `results_round3/` 或上一次导出目录。",
        "",
        f"完成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}。",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="round3 根目录，须含 results.json、checkpoints 和全部 240 个 episodes/*.npz")
    parser.add_argument("--previous", type=Path, required=True,
                        help="上一次导出目录，须含 pooled_check.csv 供旧 220 回合交叉核对")
    parser.add_argument("--output", type=Path, required=True,
                        help="新的导出目录，不得位于原始结果或上一次导出目录内")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source, previous, output = args.source.resolve(), args.previous.resolve(), args.output.resolve()
    if source == output or source in output.parents or previous == output or previous in output.parents:
        raise ValueError("新输出目录不能位于原始结果或上一次导出目录内")
    output.mkdir(parents=True, exist_ok=True)

    results, posthoc, episodes = load_source(source)
    duplicate_rows, passed, fingerprint_count, candidate_count = verify_duplicates(episodes)
    write_csv(output / "duplicates.csv", duplicate_rows)
    verify_report = verification_section(duplicate_rows, passed, fingerprint_count, candidate_count)
    header = "<!-- 2026-12-21 15:56:17：创建 round3 去重重算报告；仅写入新导出目录。 -->\n# Round3 独立回合去重重算报告\n\n"
    if not passed or args.verify_only:
        (output / "REPORT.md").write_text(header + verify_report, encoding="utf-8")
        print(f"重复核实完成：{len(duplicate_rows)}行；门槛{'通过' if passed else '未通过'}。")
        return 0 if passed else 2

    old_pool_ids = posthoc["normalized_accuracy"]["round3"]["episode_ids"]
    if len(old_pool_ids) != 220:
        raise ValueError("旧池化集合不是220回合")
    new_pool_ids = [episode_id for episode_id in old_pool_ids if condition_of(episode_id) not in REMOVED_CONDITIONS]
    if len(new_pool_ids) != 170:
        raise ValueError(f"去重池化回合数不是170，而是{len(new_pool_ids)}")
    tray_ids = [episode_id for episode_id in results["episodes"] if episode_id.startswith("tray_")]
    old_metrics = pooled_metrics([episodes[episode_id] for episode_id in old_pool_ids], [episodes[episode_id] for episode_id in tray_ids])
    new_metrics = pooled_metrics([episodes[episode_id] for episode_id in new_pool_ids], [episodes[episode_id] for episode_id in tray_ids])

    previous_values = {}
    with (previous / "pooled_check.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            previous_values[(row["component"], row["metric"])] = float(row["reproduced_value"])
    comparison = pooled_rows(old_metrics, new_metrics, previous_values)
    if not all(row["old_recompute_matches_previous_export"] for row in comparison):
        raise ValueError("旧220回合重算与上次导出不一致，停止")
    write_csv(output / "pooled_dedup.csv", comparison)
    per_config = per_config_rows(results, episodes, old_pool_ids, new_metrics)
    if len(per_config) != 19:
        raise ValueError("独立配置数不是19")
    write_csv(output / "per_config_dedup.csv", per_config)
    (output / "pooled_dedup_episodes.txt").write_text("\n".join(new_pool_ids) + "\n", encoding="utf-8")

    # 只核查AUC样本构造和已保存计数，不重算AUC。
    removed_ids = {f"{condition}_r{rep}" for condition in REMOVED_CONDITIONS for rep in range(10)}
    normal_ids = {f"core_normal_l0_r{rep}" for rep in range(10)}
    for failure in STATISTICS:
        for level in (1, 2, 3):
            positive_ids = {f"core_{failure}_l{level}_r{rep}" for rep in range(10)}
            if len(positive_ids) != 10 or positive_ids & normal_ids or (positive_ids | normal_ids) & removed_ids:
                raise ValueError("AUC 样本包含重复/被移除回合")
            for source_name in ("full", "oracle"):
                record = posthoc["detection"][source_name][failure][str(level)]["relative_normal_baseline"]["auc"]
                if record["n_positive"] != 10 or record["n_negative"] != 10 or record["bootstrap_replicates"] != 2000:
                    raise ValueError("已保存AUC样本数或bootstrap次数不符合预期")
    report = header + verify_report + final_section(old_metrics, new_metrics, per_config)
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"去重重算完成：170个池化毛巾回合，19个独立配置，190个独立保存回合；AUC未重算。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
