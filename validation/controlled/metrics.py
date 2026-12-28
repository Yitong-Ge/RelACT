# 2026-12-06 15:14:08 CST 修正检测统计辅助函数的分量单位参数；此前 15:13:08 准备零形变/全失败输出，15:02:45 补充 selectivity 汇总，14:41:47 新建统计草案。
"""统计只使用 status=ok 的 trial，同时始终公开请求数、失败数和失败原因。"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from conditions import COMPONENTS, Condition
from config import Settings


def _pearson(estimate: np.ndarray, truth: np.ndarray) -> float | None:
    if len(truth) < 2 or truth.std() == 0.0 or estimate.std() == 0.0:
        return None
    value = float(np.corrcoef(estimate, truth)[0, 1])
    return value if np.isfinite(value) else None


def _rmse_metrics(estimate: np.ndarray, truth: np.ndarray, denominator: float | None) -> dict[str, Any]:
    error = estimate - truth
    rmse = float(np.sqrt(np.mean(error ** 2)))
    return {
        "mean": float(estimate.mean()),
        "rmse": rmse,
        "nrmse": float(rmse / denominator) if denominator is not None else None,
        "nrmse_denominator": denominator,
        "bias": float(error.mean()),
        "pearson_r": _pearson(estimate, truth),
    }


def _null_rmse_metrics(denominator: float | None) -> dict[str, Any]:
    return {
        "mean": None,
        "rmse": None,
        "nrmse": None,
        "nrmse_denominator": denominator,
        "bias": None,
        "pearson_r": None,
    }


def _detection_component(
    component: str, estimate: np.ndarray, truth: np.ndarray, ddof: int, multiplier: float
) -> dict[str, Any]:
    mean_native = float(estimate.mean()) if len(estimate) else None
    rmse_native = float(np.sqrt(np.mean((estimate - truth) ** 2))) if len(estimate) else None
    std_native = float(estimate.std(ddof=ddof)) if len(estimate) > ddof else None
    limit_native = float(multiplier * std_native) if std_native is not None else None
    is_strain = component in {"alpha", "beta"}
    report_scale = 100.0 if is_strain else 1.0
    return {
        "mean_native": mean_native,
        "rmse_native": rmse_native,
        "std_native": std_native,
        "limit_native": limit_native,
        "mean_report": mean_native * report_scale if mean_native is not None else None,
        "rmse_report": rmse_native * report_scale if rmse_native is not None else None,
        "std_report": std_native * report_scale if std_native is not None else None,
        "limit_report": limit_native * report_scale if limit_native is not None else None,
        "report_unit": "percent" if is_strain else "m^-1",
        "alpha_beta_percent_conversion": "native*100" if is_strain else "not_applicable",
    }


def summarize_condition(condition: Condition, base: Settings, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [record for record in records if record["status"] == "ok"]
    failed = [record for record in records if record["status"] != "ok"]
    summary: dict[str, Any] = {
        "condition_id": condition.condition_id,
        "family": condition.family,
        "n_trials_requested": len(records),
        "n_successful": len(ok),
        "n_failed": len(failed),
        "failure_counts": dict(Counter(record["status"] for record in failed)),
        "metric_status": "complete" if not failed else "partial_with_failures",
        "metric_population": "status==ok；失败未删除且未重试",
        "truth_mode": condition.truth_mode,
        "noise_mode": condition.noise_mode,
        "seed_stream": condition.seed_stream,
    }
    if not ok:
        summary["components"] = {
            component: _null_rmse_metrics(
                float(base.get(f"deformation.{component}_half_range")) / np.sqrt(3.0)
                if condition.truth_mode == "random" else None
            )
            for component in COMPONENTS
        }
        summary["nrmse_definition"] = (
            "RMSE/(half_range/sqrt(3))，仅 random truth；理论均匀分布分母，不使用样本经验标准差"
            if condition.truth_mode == "random" else "nRMSE 不适用于 single/zero truth"
        )
        summary["valid_points_successful"] = None
        summary["e_tot"] = None
        if condition.family == "selectivity":
            excited = condition.excited_component
            summary["selectivity"] = {
                "excited_component": excited,
                "signed_excitation": condition.excitation_sign * float(
                    base.get(f"deformation.{excited}_half_range")),
                "responses": {
                    response: {
                        "mean_raw": None,
                        "std_raw_ddof1": None,
                        "normalizer_response_half_range": float(
                            base.get(f"deformation.{response}_half_range")),
                        "normalized_response": None,
                    }
                    for response in COMPONENTS
                },
                "definition": "C[s,i,j]=mean(est_i)/range_i；s=±1 分开保存，不符号对齐、不取绝对值、不对称化",
            }
        if condition.family == "detection":
            ddof = int(base.get("metrics.detection_std_ddof"))
            multiplier = float(base.get("metrics.detection_sigma_multiplier"))
            summary["detection"] = {
                component: _detection_component(
                    component, np.array([]), np.array([]), ddof, multiplier)
                for component in COMPONENTS
            }
            summary["detection"]["definition"] = (
                f"{multiplier:g}*sample_std(ddof={ddof})；zero truth 且 nuisance=off；nRMSE 因真值标准差为零而不定义"
            )
            summary["detection"]["validated_detection_threshold"] = False
            summary["detection"]["interpretation"] = (
                "2×SD 仅描述零形变估计离散度，不是经过独立验证的检测阈值"
            )
            summary["detection"]["e_tot_noise_floor_mm"] = None
        return summary

    truth = np.array([[record["truth"][key] for key in COMPONENTS] for record in ok], dtype=np.float64)
    estimate = np.array([[record["estimate"][key] for key in COMPONENTS] for record in ok], dtype=np.float64)
    etot_true = np.array([record["etot_true"] for record in ok], dtype=np.float64)
    etot_estimate = np.array([record["estimate"]["e_tot"] for record in ok], dtype=np.float64)
    valid_counts = np.array([record["counts"]["n_valid"] for record in ok], dtype=np.int64)
    summary["valid_points_successful"] = {
        "min": int(valid_counts.min()),
        "median": float(np.median(valid_counts)),
        "max": int(valid_counts.max()),
    }

    components: dict[str, Any] = {}
    for index, component in enumerate(COMPONENTS):
        half_range = float(base.get(f"deformation.{component}_half_range"))
        denominator = half_range / np.sqrt(3.0) if condition.truth_mode == "random" else None
        components[component] = _rmse_metrics(estimate[:, index], truth[:, index], denominator)
    summary["components"] = components
    summary["nrmse_definition"] = (
        "RMSE/(half_range/sqrt(3))，仅 random truth；理论均匀分布分母，不使用样本经验标准差"
        if condition.truth_mode == "random" else "nRMSE 不适用于 single/zero truth"
    )
    summary["e_tot"] = _rmse_metrics(etot_estimate, etot_true, None)
    summary["e_tot"]["rmse_mm"] = 1000.0 * summary["e_tot"]["rmse"]
    summary["e_tot"]["bias_mm"] = 1000.0 * summary["e_tot"]["bias"]

    if condition.family == "selectivity":
        excited = condition.excited_component
        excitation = condition.excitation_sign * float(base.get(f"deformation.{excited}_half_range"))
        responses = {}
        for index, response in enumerate(COMPONENTS):
            response_range = float(base.get(f"deformation.{response}_half_range"))
            responses[response] = {
                "mean_raw": float(estimate[:, index].mean()),
                "std_raw_ddof1": float(estimate[:, index].std(ddof=1)) if len(ok) > 1 else None,
                "normalizer_response_half_range": response_range,
                "normalized_response": float(estimate[:, index].mean() / response_range),
            }
        summary["selectivity"] = {
            "excited_component": excited,
            "signed_excitation": excitation,
            "responses": responses,
            "definition": "C[s,i,j]=mean(est_i)/range_i；s=±1 分开保存，不符号对齐、不取绝对值、不对称化",
        }
        for component in COMPONENTS:
            components[component]["nrmse"] = None
            components[component]["nrmse_denominator"] = None

    if condition.family == "detection":
        ddof = int(base.get("metrics.detection_std_ddof"))
        multiplier = float(base.get("metrics.detection_sigma_multiplier"))
        summary["detection"] = {
            component: _detection_component(
                component, estimate[:, index], truth[:, index], ddof, multiplier)
            for index, component in enumerate(COMPONENTS)
        }
        summary["detection"]["definition"] = (
            f"{multiplier:g}*sample_std(ddof={ddof})；zero truth 且 nuisance=off；nRMSE 因真值标准差为零而不定义"
        )
        summary["detection"]["validated_detection_threshold"] = False
        summary["detection"]["interpretation"] = (
            "2×SD 仅描述零形变估计离散度，不是经过独立验证的检测阈值"
        )
        summary["detection"]["e_tot_noise_floor_mm"] = float(1000.0 * etot_estimate.mean())
        for component in COMPONENTS:
            components[component]["nrmse"] = None
            components[component]["nrmse_denominator"] = None
    return summary


def assemble_selectivity(
    conditions: list[Condition], summaries: list[dict[str, Any]]
) -> dict[str, Any]:
    """按响应行、激励列组装正负端点矩阵；失败列保留 null 和计数。"""
    summary_by_id = {summary["condition_id"]: summary for summary in summaries}
    expected_ids = {
        condition.condition_id for condition in conditions if condition.family == "selectivity"
    }
    result: dict[str, Any] = {
        "components": list(COMPONENTS),
        "component_units": {
            "alpha": "dimensionless", "beta": "dimensionless",
            "theta": "m^-1", "kappa": "m^-1",
        },
        "normalized_matrix_unit": "dimensionless",
        "orientation": "matrix[i][j]：i=响应分量，j=激励分量",
        "normalization": "mean(est_i)/response_half_range_i；不符号对齐、不取绝对值、不合并正负端点",
        "groups": {},
    }
    used_ids: set[str] = set()
    for noise_mode in ("noise_free", "default"):
        for sign, sign_name in ((1, "positive"), (-1, "negative")):
            group_conditions = [
                condition for condition in conditions
                if condition.family == "selectivity" and condition.noise_mode == noise_mode
                and condition.excitation_sign == sign
            ]
            if len(group_conditions) != len(COMPONENTS) or {
                condition.excited_component for condition in group_conditions
            } != set(COMPONENTS):
                raise ValueError(f"selectivity 分组不完整: {noise_mode}, {sign:+d}")
            matrix = []
            raw_mean_matrix = []
            condition_ids = []
            failure_counts: Counter[str] = Counter()
            n_requested = n_successful = n_failed = 0
            for excited in COMPONENTS:
                condition = next(item for item in group_conditions if item.excited_component == excited)
                summary = summary_by_id[condition.condition_id]
                used_ids.add(condition.condition_id)
                condition_ids.append(condition.condition_id)
                n_requested += summary["n_trials_requested"]
                n_successful += summary["n_successful"]
                n_failed += summary["n_failed"]
                failure_counts.update(summary["failure_counts"])
                responses = summary.get("selectivity", {}).get("responses", {})
                for row, response in enumerate(COMPONENTS):
                    if excited == COMPONENTS[0]:
                        matrix.append([])
                        raw_mean_matrix.append([])
                    values = responses.get(response, {})
                    matrix[row].append(values.get("normalized_response"))
                    raw_mean_matrix[row].append(values.get("mean_raw"))
            group_name = f"{noise_mode}_{sign_name}"
            result["groups"][group_name] = {
                "noise_mode": noise_mode,
                "excitation_sign": sign,
                "condition_ids_by_excited_column": condition_ids,
                "normalized_matrix": matrix,
                "raw_mean_matrix": raw_mean_matrix,
                "n_trials_requested": n_requested,
                "n_successful": n_successful,
                "n_failed": n_failed,
                "failure_counts": dict(failure_counts),
                "metric_status": "complete" if n_failed == 0 else "partial_with_failures",
            }
    if used_ids != expected_ids:
        raise ValueError("存在未纳入正负端点汇总的 selectivity 条件")
    return result
