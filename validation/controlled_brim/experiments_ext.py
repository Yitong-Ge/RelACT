# 2026-12-15 19:03:46 将既有 sheet 默认结果的 r 字段规范为 pearson_r，并补入固定 nRMSE 分母与 400 次计数。
# 2026-12-15 19:02:51 修正纯弯曲自检的 z 期望值，移除 theta=0 时不存在的 v 项；实验映射与协议不变。
# 2026-12-15 18:57:43 新增实验 A 帽檐四分量/遮挡/跨度与实验 B 大形变单分量/组合/默认噪声扫描，固定种子并输出完整数值表。
"""运行两组补充实验；所有结果写入新的时间戳目录。

复现：
  python experiments_ext.py
固定规模：实验 A 每条件 400 次；实验 B 默认噪声每幅度 200 次。
"""
import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

from descriptor import deformation_descriptor
from simulator import Config, RANGES, Truth, _material_points
from simulator_ext import (
    amplitude_to_truth,
    arc_length_diagnostics,
    exact_large_deformation,
    sample_four_component_truth,
    simulate_exact_large_deformation,
    simulate_ring_four_component,
)

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parent.parent
COMPS = ("alpha", "beta", "theta", "kappa")
SCALE = {key: RANGES[key] / np.sqrt(3.0) for key in COMPS}
SEEDS = {
    "a_ring_default": 101,
    "a_ring_occlusion": 102,
    "a_material_span": 103,
    "b_noise_free_base": 201,
    "b_default_noise_base": 301,
    "b_combined_base": 401,
}
OCCLUSIONS = (0.0, 0.1, 0.2, 0.3, 0.4)
AMPLITUDES = {
    "theta": np.arange(5.0, 120.0 + 0.1, 5.0),
    "kappa": np.arange(10.0, 180.0 + 0.1, 10.0),
    "alpha": np.linspace(-0.20, 0.20, 17),
    "beta": np.linspace(-0.15, 0.15, 13),
}
COMBINED_END_ANGLES = (30.0, 60.0, 100.0)
COMBINED_ALPHA = 0.13


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    """将 numpy 标量和非有限浮点转换为严格 JSON 值。"""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_safe(row.get(key)) for key in fieldnames})


def component_stats(est, true):
    est = np.asarray(est, dtype=float)
    true = np.asarray(true, dtype=float)
    output = {}
    for index, key in enumerate(COMPS):
        error = est[:, index] - true[:, index]
        rmse = float(np.sqrt(np.mean(error ** 2)))
        if np.std(true[:, index]) > 0 and np.std(est[:, index]) > 0:
            pearson = float(np.corrcoef(est[:, index], true[:, index])[0, 1])
        else:
            pearson = float("nan")
        output[key] = {
            "rmse": rmse,
            "bias": float(np.mean(error)),
            "pearson_r": pearson,
            "nrmse": rmse / SCALE[key],
            "nrmse_denominator": SCALE[key],
            "trials": int(len(est)),
        }
    return output


def run_ring(cfg, trials, seed):
    rng = np.random.default_rng(seed)
    est, true, etot_est, etot_true, spans, visible = [], [], [], [], [], []
    for _ in range(trials):
        truth = sample_four_component_truth(rng)
        sim = simulate_ring_four_component(cfg, truth, rng)
        descriptor = deformation_descriptor(
            sim["x_ref"], sim["x"], sim["w"], sim["p_l"], sim["p_r"]
        )
        descriptor_true = deformation_descriptor(
            sim["x_ref_true"], sim["x_true"], (sim["w"] > 0).astype(float),
            sim["p_l"], sim["p_r"]
        )
        est.append([descriptor[key] for key in COMPS])
        true.append([getattr(truth, key) for key in COMPS])
        etot_est.append(descriptor["e_tot"])
        etot_true.append(descriptor_true["e_tot"])
        spans.append(sim["v_span"])
        visible.append(float(np.mean(sim["w"] > 0)))
    return {
        "est": np.asarray(est),
        "true": np.asarray(true),
        "etot_est": np.asarray(etot_est),
        "etot_true": np.asarray(etot_true),
        "v_span": np.asarray(spans),
        "valid_fraction": np.asarray(visible),
    }


def span_summary(values, full_grid_span, nominal_span):
    values = np.asarray(values, dtype=float)
    return {
        "trials": int(len(values)),
        "sampled_mean_m": float(np.mean(values)),
        "sampled_std_m": float(np.std(values, ddof=1)),
        "sampled_min_m": float(np.min(values)),
        "sampled_max_m": float(np.max(values)),
        "full_grid_span_m": float(full_grid_span),
        "nominal_span_m": float(nominal_span),
    }


def measure_material_spans(seed, trials):
    spans = {}
    for shape in ("ring", "sheet"):
        cfg = Config(shape=shape)
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(trials):
            sample_four_component_truth(rng)
            uv, _ = _material_points(cfg, rng)
            values.append(np.ptp(uv[:, 1]))
        uv_full, _ = _material_points(replace(cfg, n_points=10000),
                                      np.random.default_rng(seed))
        nominal = 2 * cfg.ring_r_out if shape == "ring" else cfg.width
        spans[shape] = span_summary(values, np.ptp(uv_full[:, 1]), nominal)
    return spans


def summarize_sweep(amplitudes, estimates, truths, component, trials):
    """比例与相对误差使用均值估计；同时保存逐试次相对指标。"""
    target_index = COMPS.index(component)
    rows = []
    for amp, est, true in zip(amplitudes, estimates, truths):
        target_est = est[:, target_index]
        truth_value = float(true[target_index])
        mean_est = float(np.mean(target_est))
        if truth_value == 0.0:
            ratio = float("nan")
            rel_error = float("nan")
            trial_rel = np.full(trials, np.nan)
            relative_rmse = float("nan")
        else:
            ratio = mean_est / truth_value
            rel_error = abs(mean_est - truth_value) / abs(truth_value)
            trial_rel = np.abs(target_est - truth_value) / abs(truth_value)
            relative_rmse = float(np.sqrt(np.mean((target_est - truth_value) ** 2)) /
                                  abs(truth_value))
        rows.append({
            "component": component,
            "amplitude": float(amp),
            "amplitude_unit": "deg" if component in ("theta", "kappa") else "dimensionless",
            "truth": truth_value,
            "trials": int(trials),
            "estimate_mean": mean_est,
            "estimate_std": float(np.std(target_est, ddof=1)) if trials > 1 else 0.0,
            "estimate_sem": (float(np.std(target_est, ddof=1) / np.sqrt(trials))
                             if trials > 1 else 0.0),
            "estimate_over_truth": float(ratio),
            "relative_error_of_mean": float(rel_error),
            "mean_trial_absolute_relative_error": (float(np.mean(trial_rel))
                                                    if truth_value != 0.0 else float("nan")),
            "relative_rmse": relative_rmse,
            "all_estimate_mean": {key: float(np.mean(est[:, i]))
                                  for i, key in enumerate(COMPS)},
            "all_estimate_std": {key: (float(np.std(est[:, i], ddof=1)) if trials > 1 else 0.0)
                                 for i, key in enumerate(COMPS)},
        })
    return rows


def run_b_sweep(setting, base_seed, trials):
    if setting == "noise_free":
        cfg = replace(Config(), noise_free=True, occlusion=0.0)
    elif setting == "default_noise":
        cfg = Config()
    else:
        raise ValueError(setting)
    output = {}
    raw = {}
    for component_index, component in enumerate(COMPS):
        seed = base_seed + component_index
        rng = np.random.default_rng(seed)
        amplitudes = AMPLITUDES[component]
        estimates, truths = [], []
        for amplitude in amplitudes:
            truth, _ = amplitude_to_truth(component, amplitude, cfg.length)
            component_estimates = []
            for _ in range(trials):
                sim = simulate_exact_large_deformation(cfg, truth, rng)
                descriptor = deformation_descriptor(
                    sim["x_ref"], sim["x"], sim["w"], sim["p_l"], sim["p_r"]
                )
                component_estimates.append([descriptor[key] for key in COMPS])
            estimates.append(component_estimates)
            truths.append([getattr(truth, key) for key in COMPS])
        estimates = np.asarray(estimates, dtype=float)
        truths = np.asarray(truths, dtype=float)
        output[component] = {
            "seed": seed,
            "rows": summarize_sweep(amplitudes, estimates, truths, component, trials),
        }
        raw[component] = {
            "amplitude": np.asarray(amplitudes),
            "est": estimates,
            "true": truths,
        }
        print(f"B {setting} {component}: {len(amplitudes)} 幅度 × {trials} 次", flush=True)
    return output, raw


def threshold_rows(sweeps):
    output = []
    for setting, components in sweeps.items():
        for component, payload in components.items():
            rows = payload["rows"]
            if component in ("alpha", "beta"):
                branches = {
                    "negative": sorted((row for row in rows if row["amplitude"] < 0),
                                       key=lambda row: abs(row["amplitude"])),
                    "positive": sorted((row for row in rows if row["amplitude"] > 0),
                                       key=lambda row: row["amplitude"]),
                }
            else:
                branches = {"positive": sorted(rows, key=lambda row: row["amplitude"])}
            for branch, branch_rows in branches.items():
                for threshold in (0.10, 0.20):
                    crossing = next((row for row in branch_rows
                                     if row["relative_error_of_mean"] > threshold), None)
                    output.append({
                        "setting": setting,
                        "component": component,
                        "branch": branch,
                        "threshold": threshold,
                        "exceeded": crossing is not None,
                        "first_amplitude": crossing["amplitude"] if crossing else None,
                        "amplitude_unit": "deg" if component in ("theta", "kappa") else "dimensionless",
                        "truth_at_crossing": crossing["truth"] if crossing else None,
                        "relative_error_at_crossing": (crossing["relative_error_of_mean"]
                                                       if crossing else None),
                        "grid_step": (float(np.median(np.diff([row["amplitude"]
                                                               for row in branch_rows])))
                                      if len(branch_rows) > 1 else None),
                        "criterion": "扫描网格上均值估计相对误差首次严格大于阈值；alpha/beta 分正负支并按 |幅度| 递增",
                    })
    return output


def run_combined():
    cfg = replace(Config(), noise_free=True, occlusion=0.0)
    rows, estimates, truths = [], [], []
    for index, end_angle in enumerate(COMBINED_END_ANGLES):
        seed = SEEDS["b_combined_base"] + index
        rng = np.random.default_rng(seed)
        theta = float(np.deg2rad(end_angle) / cfg.length)
        truth = Truth(alpha=COMBINED_ALPHA, theta=theta)
        sim = simulate_exact_large_deformation(cfg, truth, rng)
        descriptor = deformation_descriptor(
            sim["x_ref"], sim["x"], sim["w"], sim["p_l"], sim["p_r"]
        )
        est = [descriptor[key] for key in COMPS]
        true = [getattr(truth, key) for key in COMPS]
        estimates.append([est])
        truths.append(true)
        rows.append({
            "seed": seed,
            "end_relative_angle_deg": end_angle,
            "truth": {key: true[i] for i, key in enumerate(COMPS)},
            "estimate": {key: est[i] for i, key in enumerate(COMPS)},
            "error": {key: est[i] - true[i] for i, key in enumerate(COMPS)},
            "estimate_over_truth": {
                key: (est[i] / true[i] if true[i] != 0.0 else float("nan"))
                for i, key in enumerate(COMPS)
            },
        })
    return rows, {"end_angle_deg": np.asarray(COMBINED_END_ANGLES),
                  "est": np.asarray(estimates), "true": np.asarray(truths)}


def self_test():
    """几何恒等式自检，不运行 XPBD，也不写已有结果。"""
    cfg = Config()
    uv = np.array([[-0.2, -0.15], [0.0, 0.0], [0.2, 0.15]])
    zero = exact_large_deformation(uv, Truth(), cfg)
    np.testing.assert_allclose(zero[:, 0], uv[:, 0], atol=1e-14)
    np.testing.assert_allclose(zero[:, 1], uv[:, 1], atol=1e-14)
    np.testing.assert_allclose(zero[:, 2], 0.0, atol=1e-14)
    line = np.column_stack([np.linspace(-cfg.length / 2, cfg.length / 2, 1001),
                            np.zeros(1001)])
    for truth, expected in (
        (Truth(kappa=7.853981633974483), cfg.length),
        (Truth(theta=5.235987755982989), cfg.length),
        (Truth(alpha=0.13, theta=4.363323129985824), 1.13 * cfg.length),
    ):
        assert abs(arc_length_diagnostics(line, truth, cfg) - expected) < 2e-7
    truth = Truth(kappa=2.0)
    deformed = exact_large_deformation(uv, truth, cfg)
    np.testing.assert_allclose(deformed[:, 0], np.sin(2.0 * uv[:, 0]) / 2.0)
    np.testing.assert_allclose(deformed[:, 2],
                               (1.0 - np.cos(2.0 * uv[:, 0])) / 2.0)
    print("几何自检通过：零形变、弯曲公式、扭转及组合中心线弧长。")


def flatten_sweep_rows(sweeps):
    rows = []
    for setting, components in sweeps.items():
        for component, payload in components.items():
            for row in payload["rows"]:
                flat = {key: value for key, value in row.items()
                        if key not in ("all_estimate_mean", "all_estimate_std")}
                flat["setting"] = setting
                flat["seed"] = payload["seed"]
                for key in COMPS:
                    flat[f"mean_{key}"] = row["all_estimate_mean"][key]
                    flat[f"std_{key}"] = row["all_estimate_std"][key]
                rows.append(flat)
    return rows


def flatten_combined(rows):
    output = []
    for row in rows:
        flat = {"seed": row["seed"], "end_relative_angle_deg": row["end_relative_angle_deg"]}
        for key in COMPS:
            flat[f"truth_{key}"] = row["truth"][key]
            flat[f"estimate_{key}"] = row["estimate"][key]
            flat[f"error_{key}"] = row["error"][key]
            flat[f"ratio_{key}"] = row["estimate_over_truth"][key]
        output.append(flat)
    return output


def make_summary_markdown(results):
    """仅列协议、数值、表格与图路径，不作验证结论。"""
    lines = [
        "# 补充实验数值汇总", "",
        f"- 输出时间：`{results['metadata']['created_at']}`",
        f"- 实验 A：每条件 {results['metadata']['trials_a']} 次。",
        f"- 实验 B：无噪声每幅度 1 次；默认噪声每幅度 {results['metadata']['trials_b_noise']} 次。",
        "- `alpha/beta` 的 RMSE、bias 为无量纲；`theta/kappa` 单位为 m⁻¹。",
        "- nRMSE 分母固定为原 `RANGES/√3`，与 sheet 默认结果一致。",
        "- 随机种子、幅度网格、配置、代码哈希见 `summary.json` 与 `run_metadata.json`。", "",
        "## 实验 A：四分量默认条件", "",
        "| 几何 | 分量 | RMSE | Bias | Pearson r | nRMSE [%] | 次数 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for geometry, key in (("sheet（既有默认结果）", "sheet_default_reference"),
                          ("ring（四分量场）", "ring_default")):
        stats = results["experiment_a"][key]
        for comp in COMPS:
            stat = stats[comp]
            lines.append(f"| {geometry} | {comp} | {stat['rmse']:.8g} | {stat['bias']:.8g} | "
                         f"{stat['pearson_r']:.6f} | {100 * stat['nrmse']:.4f} | {stat['trials']} |")
    lines += ["", "## 实验 A：遮挡扫描 nRMSE", "",
              "| Occlusion | alpha [%] | beta [%] | theta [%] | kappa [%] |",
              "|---:|---:|---:|---:|---:|"]
    for row in results["experiment_a"]["occlusion"]:
        lines.append(f"| {100 * row['occlusion']:.0f}% | " + " | ".join(
            f"{100 * row[comp]['nrmse']:.4f}" for comp in COMPS) + " |")
    lines += ["", "图：`figures/fig_a_ring_occlusion.pdf`。", "",
              "## 实验 A：材料点集 v 方向跨度", "",
              "| 几何 | 标称跨度 [m] | 完整候选网格跨度 [m] | 400 次采样均值 [m] | 采样标准差 [m] | 最小 [m] | 最大 [m] |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for shape in ("ring", "sheet"):
        row = results["experiment_a"]["v_span"][shape]
        lines.append(f"| {shape} | {row['nominal_span_m']:.6f} | {row['full_grid_span_m']:.6f} | "
                     f"{row['sampled_mean_m']:.8f} | {row['sampled_std_m']:.8f} | "
                     f"{row['sampled_min_m']:.6f} | {row['sampled_max_m']:.6f} |")
    lines += ["", "## 实验 B：比例与均值估计相对误差", "",
              "比例为 `mean(estimate)/truth`；相对误差为 `|mean(estimate)-truth|/|truth|`。",
              "真值为零时二者不定义；完整均值、标准差、逐试次相对指标见 `tables/b_sweep_metrics.csv`。", ""]
    for comp in COMPS:
        lines += [f"### {comp}", "",
                  "| 幅度 | 无噪声比例 | 无噪声相对误差 [%] | 默认噪声比例 | 默认噪声相对误差 [%] |",
                  "|---:|---:|---:|---:|---:|"]
        free = {row["amplitude"]: row for row in results["experiment_b"]["sweeps"]["noise_free"][comp]["rows"]}
        noisy = {row["amplitude"]: row for row in results["experiment_b"]["sweeps"]["default_noise"][comp]["rows"]}
        for amp in AMPLITUDES[comp]:
            amp_key = float(amp)
            f = free[amp_key]
            n = noisy[amp_key]
            amp_text = f"{amp:.1f}°" if comp in ("theta", "kappa") else f"{amp:.4f}"
            def ratio_text(row):
                return "—" if row["estimate_over_truth"] is None else f"{row['estimate_over_truth']:.8g}"
            def error_text(row):
                return "—" if row["relative_error_of_mean"] is None else f"{100 * row['relative_error_of_mean']:.6g}"
            lines.append(f"| {amp_text} | {ratio_text(f)} | {error_text(f)} | "
                         f"{ratio_text(n)} | {error_text(n)} |")
        lines.append("")
    lines += ["图：`figures/fig_b_sweep_noise_free.pdf`、`figures/fig_b_sweep_default_noise.pdf`。",
              "", "## 实验 B：首次超过相对误差阈值的扫描幅度", "",
              "按预定网格判定，不在网格点之间插值；alpha/beta 的正负支分别按 |幅度| 递增扫描。", "",
              "| 条件 | 分量 | 分支 | 10% 首次幅度 | 20% 首次幅度 |",
              "|---|---|---|---:|---:|"]
    threshold_map = {}
    for row in results["experiment_b"]["thresholds"]:
        threshold_map[(row["setting"], row["component"], row["branch"], row["threshold"])] = row
    for setting in ("noise_free", "default_noise"):
        for comp in COMPS:
            branches = ("negative", "positive") if comp in ("alpha", "beta") else ("positive",)
            for branch in branches:
                texts = []
                for threshold in (0.10, 0.20):
                    row = threshold_map[(setting, comp, branch, threshold)]
                    if not row["exceeded"]:
                        texts.append("未超过")
                    elif comp in ("theta", "kappa"):
                        texts.append(f"{row['first_amplitude']:.1f}°")
                    else:
                        texts.append(f"{row['first_amplitude']:+.4f}")
                lines.append(f"| {setting} | {comp} | {branch} | {texts[0]} | {texts[1]} |")
    lines += ["", "## 实验 B：13% 拉伸与扭转组合（无噪声）", "",
              "| 两端相对转角 | alpha 估计 | beta 估计 | theta 估计 [m⁻¹] | kappa 估计 [m⁻¹] | alpha 比例 | theta 比例 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in results["experiment_b"]["combined"]:
        lines.append(f"| {row['end_relative_angle_deg']:.0f}° | {row['estimate']['alpha']:.8g} | "
                     f"{row['estimate']['beta']:.8g} | {row['estimate']['theta']:.8g} | "
                     f"{row['estimate']['kappa']:.8g} | {row['estimate_over_truth']['alpha']:.8g} | "
                     f"{row['estimate_over_truth']['theta']:.8g} |")
    lines += ["", "真值：alpha=0.13，beta=0，kappa=0；theta=转角弧度/0.40 m。",
              "串扰的误差值见 `tables/b_combined.csv`。",
              "图：`figures/fig_b_combined_twist_stretch.pdf`。", "",
              "## XPBD 端到端代码位置（仅静态检查）", "",
              "- `e2e_validation/sim/xpbd.py`：XPBD 矩形布料网格与积分。",
              "- `e2e_validation/sim/physics.py`：`create_cloth` 调用 `XPBDCloth`，`simulate_episode` 接入回合。",
              "- `e2e_validation/sim/episode.py`：物理网格接入渲染、深度与真值输出。",
              "- `e2e_validation/perception/pipeline.py`、`e2e_validation/eval/run_batch.py`：感知与批量评估链路。",
              "- 帽檐（环形）几何支持：**不支持**；`EpisodeConfig.object_type` 仅列 `cloth/tray`，`XPBDCloth` 为 `nx×ny` 矩形网格，无 ring/帽檐分支。",
              "- 本次未运行 XPBD 代码。", ""]
    return "\n".join(lines)


def make_latex_tables(results, tables_dir):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Geometry & Component & RMSE & Bias & Pearson $r$ & nRMSE [\%] \\", r"\midrule"]
    for geometry, key in (("Sheet", "sheet_default_reference"), ("Ring", "ring_default")):
        for comp in COMPS:
            stat = results["experiment_a"][key][comp]
            lines.append(f"{geometry} & $\\{comp}$ & {stat['rmse']:.6g} & {stat['bias']:.6g} & "
                         f"{stat['pearson_r']:.4f} & {100 * stat['nrmse']:.3f} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables_dir / "tab_a_accuracy.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Occlusion & $\alpha$ & $\beta$ & $\theta$ & $\kappa$ \\", r"\midrule"]
    for row in results["experiment_a"]["occlusion"]:
        lines.append(f"{100 * row['occlusion']:.0f}\\% & " + " & ".join(
            f"{100 * row[comp]['nrmse']:.3f}" for comp in COMPS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables_dir / "tab_a_occlusion_nrmse.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="必须是不存在的新目录；默认使用时间戳")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    descriptor_hash_before = sha256(BASE / "descriptor.py")
    existing_results_path = BASE / "results" / "results.json"
    existing_hash_before = sha256(existing_results_path)
    existing = json.loads(existing_results_path.read_text(encoding="utf-8"))
    base_config = Config()
    if existing["config_default"] != asdict(base_config) or existing["trials"] != 400:
        raise RuntimeError("既有 sheet 默认结果与当前 Config/400 次条件不一致")

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out).resolve() if args.out else BASE / f"supplement_ext_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    data_dir = out / "data"
    tables_dir = out / "tables"
    figures_dir = out / "figures"
    data_dir.mkdir()
    tables_dir.mkdir()
    figures_dir.mkdir()

    metadata = {
        "created_at": created_at,
        "trials_a": 400,
        "trials_b_noise": 200,
        "random_seeds": SEEDS,
        "occlusions": OCCLUSIONS,
        "amplitudes": {key: value.tolist() for key, value in AMPLITUDES.items()},
        "combined_end_angles_deg": COMBINED_END_ANGLES,
        "combined_alpha": COMBINED_ALPHA,
        "config_default": asdict(base_config),
        "ranges": RANGES,
        "protocol": {
            "ring_field": "g=[[alpha,beta],[beta,eps_v]], z=0.5*(kappa0+kappa)*u^2+theta*u*v",
            "exact_order": "s=(1+alpha)u+beta*v; bend(s); twist(theta*s)",
            "noise_free": "Config(noise_free=True, occlusion=0.0)",
            "default_noise": "完整 Config()，含默认 occlusion=0.20",
            "ratio": "mean(estimate)/truth",
            "relative_error": "abs(mean(estimate)-truth)/abs(truth)",
            "threshold": "预定扫描网格首次严格超过；不插值；alpha/beta 正负支分开",
        },
        "descriptor_sha256": descriptor_hash_before,
        "existing_results_path": str(existing_results_path),
        "existing_results_sha256": existing_hash_before,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    write_json(out / "run_metadata.json", metadata)
    results = {"metadata": metadata, "experiment_a": {}, "experiment_b": {}}

    print("A ring 默认条件：400 次", flush=True)
    ring_default = run_ring(replace(base_config, shape="ring"), 400, SEEDS["a_ring_default"])
    results["experiment_a"]["ring_default"] = component_stats(ring_default["est"], ring_default["true"])
    results["experiment_a"]["sheet_default_reference"] = {
        comp: {
            "rmse": existing["default"][comp]["rmse"],
            "bias": existing["default"][comp]["bias"],
            "pearson_r": existing["default"][comp]["r"],
            "nrmse": existing["default"][comp]["nrmse"],
            "nrmse_denominator": SCALE[comp],
            "trials": existing["trials"],
        } for comp in COMPS
    }
    np.savez_compressed(data_dir / "a_ring_default.npz", **ring_default)

    occlusion_runs = []
    for occlusion in OCCLUSIONS:
        print(f"A ring occlusion={occlusion:.1f}：400 次", flush=True)
        run = run_ring(replace(base_config, shape="ring", occlusion=occlusion),
                       400, SEEDS["a_ring_occlusion"])
        stats = component_stats(run["est"], run["true"])
        occlusion_runs.append({"occlusion": occlusion, **stats})
        np.savez_compressed(data_dir / f"a_ring_occlusion_{occlusion:.1f}.npz", **run)
    results["experiment_a"]["occlusion"] = occlusion_runs
    results["experiment_a"]["v_span"] = measure_material_spans(SEEDS["a_material_span"], 400)

    sweeps = {}
    for setting, seed, trials in (("noise_free", SEEDS["b_noise_free_base"], 1),
                                  ("default_noise", SEEDS["b_default_noise_base"], 200)):
        sweep, raw = run_b_sweep(setting, seed, trials)
        sweeps[setting] = sweep
        for component, arrays in raw.items():
            np.savez_compressed(data_dir / f"b_{setting}_{component}.npz", **arrays)
    results["experiment_b"]["sweeps"] = sweeps
    results["experiment_b"]["thresholds"] = threshold_rows(sweeps)
    combined, combined_raw = run_combined()
    results["experiment_b"]["combined"] = combined
    np.savez_compressed(data_dir / "b_combined.npz", **combined_raw)

    accuracy_rows = []
    for geometry, key in (("sheet", "sheet_default_reference"), ("ring", "ring_default")):
        for comp in COMPS:
            accuracy_rows.append({"geometry": geometry, "component": comp,
                                  **results["experiment_a"][key][comp]})
    write_csv(tables_dir / "a_accuracy_comparison.csv",
              ["geometry", "component", "rmse", "bias", "pearson_r", "nrmse",
               "nrmse_denominator", "trials"], accuracy_rows)
    occlusion_rows = []
    for row in occlusion_runs:
        for comp in COMPS:
            occlusion_rows.append({"occlusion": row["occlusion"], "component": comp, **row[comp]})
    write_csv(tables_dir / "a_occlusion_metrics.csv",
              ["occlusion", "component", "rmse", "bias", "pearson_r", "nrmse",
               "nrmse_denominator", "trials"], occlusion_rows)
    span_rows = [{"geometry": shape, **results["experiment_a"]["v_span"][shape]}
                 for shape in ("ring", "sheet")]
    write_csv(tables_dir / "a_v_span.csv", ["geometry", "trials", "nominal_span_m",
              "full_grid_span_m", "sampled_mean_m", "sampled_std_m", "sampled_min_m",
              "sampled_max_m"], span_rows)
    sweep_fields = ["setting", "seed", "component", "amplitude", "amplitude_unit", "truth",
                    "trials", "estimate_mean", "estimate_std", "estimate_sem",
                    "estimate_over_truth", "relative_error_of_mean",
                    "mean_trial_absolute_relative_error", "relative_rmse"]
    sweep_fields += [f"{stat}_{comp}" for comp in COMPS for stat in ("mean", "std")]
    write_csv(tables_dir / "b_sweep_metrics.csv", sweep_fields, flatten_sweep_rows(sweeps))
    write_csv(tables_dir / "b_thresholds.csv",
              ["setting", "component", "branch", "threshold", "exceeded", "first_amplitude",
               "amplitude_unit", "truth_at_crossing", "relative_error_at_crossing", "grid_step",
               "criterion"], results["experiment_b"]["thresholds"])
    combined_flat = flatten_combined(combined)
    combined_fields = ["seed", "end_relative_angle_deg"] + [
        f"{stat}_{comp}" for comp in COMPS for stat in ("truth", "estimate", "error", "ratio")]
    write_csv(tables_dir / "b_combined.csv", combined_fields, combined_flat)
    make_latex_tables(results, tables_dir)

    from plots_ext import generate_all
    generate_all(results, figures_dir)
    write_json(out / "summary.json", results)
    (out / "SUMMARY.md").write_text(make_summary_markdown(json_safe(results)), encoding="utf-8")

    descriptor_hash_after = sha256(BASE / "descriptor.py")
    existing_hash_after = sha256(existing_results_path)
    if descriptor_hash_after != descriptor_hash_before or existing_hash_after != existing_hash_before:
        raise RuntimeError("冻结 descriptor 或既有 results.json 的哈希发生变化")
    print(f"输出目录：{out}", flush=True)


if __name__ == "__main__":
    main()
