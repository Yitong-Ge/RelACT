# 2026-12-14 17:50:02 参数化用户复核主表、新输出目录和实际排除段；更新锚点来源状态及图注；L、Δ、三组窗口、圆弧求根、相关与5000次固定块bootstrap定义均不变。
# 2026-12-14 17:26:55 将检查图纵轴单位改为 m^-1，消除 Noto CJK 缺少上标负号导致的方框；统计定义不变。
# 2026-12-14 17:25:03 显式注册 Noto CJK 字体，修复检查图中文、希腊字母与 ASCII 缺字；统计定义不变。
# 2026-12-14 17:19:15 新增 dual1214_ep0001 的 κ 方向、圆弧参考及固定 1 秒块 bootstrap 分析；不修改上游结果。
"""按用户冻结的口径计算 κ 相关、圆弧模型参考与不确定性。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

REFERENCE_IDX = 158
L_M = 0.30
DROOP_START, DROOP_END = 132, 264
LOW_TWIST_DEG = 15.0
BOOTSTRAP_COUNT = 5000
BOOTSTRAP_SEED = 20261214


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    xc = x - x.mean()
    yc = y - y.mean()
    denominator = math.sqrt(float(xc @ xc) * float(yc @ yc))
    return float((xc @ yc) / denominator) if denominator > 0 else float("nan")


def average_rank(x: np.ndarray) -> np.ndarray:
    """与 scipy.stats.rankdata(method='average') 相同的有限一维数组平均秩。"""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    _, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    average = first + 1.0 + (counts - 1.0) / 2.0
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.repeat(average, counts)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(average_rank(x), average_rank(y))


def arc_kappa(d_grip: np.ndarray, length: float = L_M) -> tuple[np.ndarray, float]:
    """在 κL∈[0,π] 分支解 sinc(κL/2)=d/L；d≥L 时返回 0。"""
    d = np.asarray(d_grip, dtype=float)
    if np.any(~np.isfinite(d)) or np.any(d <= 0):
        raise RuntimeError("d_grip 必须全部为有限正数")
    curved = d < length
    target = d[curved] / length
    low = np.zeros_like(target)
    high = np.full_like(target, np.pi)
    for _ in range(80):
        middle = (low + high) / 2.0
        sinc = np.sin(middle) / middle
        move_left = sinc < target
        high = np.where(move_left, middle, high)
        low = np.where(move_left, low, middle)
    x = (low + high) / 2.0
    result = np.zeros_like(d)
    result[curved] = 2.0 * x / length
    residual = np.abs(np.sin(x) / x - target) if len(x) else np.array([0.0])
    return result, float(residual.max(initial=0.0))


def describe_delta(values: np.ndarray, indices: np.ndarray, times: np.ndarray) -> dict:
    return {
        "n": int(len(values)),
        "median_m": float(np.median(values)),
        "q1_m": float(np.percentile(values, 25)),
        "q3_m": float(np.percentile(values, 75)),
        "min_m": float(np.min(values)),
        "max_m": float(np.max(values)),
        "frame_indices": indices.astype(int).tolist(),
        "time_range_s": [float(times.min()), float(times.max())],
    }


def ratio_summary(kappa: np.ndarray, reference: np.ndarray) -> dict:
    keep = reference > 1.0
    ratios = kappa[keep] / reference[keep]
    if not len(ratios):
        raise RuntimeError("没有 κ_ref>1 m^-1 的比值样本")
    q1, q3 = np.percentile(ratios, [25, 75])
    return {
        "selection": "κ_ref > 1 m^-1；保留 κ 原始符号，不取绝对值",
        "n": int(len(ratios)),
        "median": float(np.median(ratios)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
    }


def correlation_result(x: np.ndarray, y: np.ndarray, boot_pearson: np.ndarray,
                       boot_spearman: np.ndarray) -> dict:
    result = {"n": int(len(x))}
    for name, observed, samples in (
        ("pearson", pearson(x, y), boot_pearson),
        ("spearman", spearman(x, y), boot_spearman),
    ):
        finite = samples[np.isfinite(samples)]
        if not len(finite):
            raise RuntimeError(f"{name} 没有有效 bootstrap 结果")
        low, high = np.percentile(finite, [2.5, 97.5])
        result[name] = {
            "r": float(observed),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "bootstrap_valid_replicates": int(len(finite)),
        }
    return result


def empty_boot() -> dict:
    return {
        "extension_pearson": np.empty(BOOTSTRAP_COUNT),
        "extension_spearman": np.empty(BOOTSTRAP_COUNT),
        "reference_window_pearson": np.empty(BOOTSTRAP_COUNT),
        "reference_window_spearman": np.empty(BOOTSTRAP_COUNT),
        "full_median_pearson": np.empty(BOOTSTRAP_COUNT),
        "full_median_spearman": np.empty(BOOTSTRAP_COUNT),
    }


def make_markdown(stats: dict) -> str:
    lines = [
        f"<!-- {stats['created']} 按用户复核锚点及实际上游排除段重跑 κ 圆弧参考分析；统计定义不变。 -->",
        "# dual1214_ep0001：κ 方向、圆弧参考与不确定性",
        "",
        "> 本目录使用用户复核后的锚点版本。逐帧/逐点来源见上游 `annotations_used.json`；这里只汇报结果和依据，不判定验证成功或失败。",
        "",
        "## 数据与口径",
        "",
        f"- 唯一输入主表：`{stats['input']['descriptor_vs_fk_csv']}`；{stats['input']['frame_count']} 帧，源时间 {stats['input']['source_time_range_s'][0]:.6f}–{stats['input']['source_time_range_s'][1]:.6f} s。",
        "- 参考构型 idx158（15.077658691 s），100 个参考点；`band` 为受力带 33 点，`all` 为全部 100 点，点集沿用时固定。",
        f"- 排除 idx{stats['input']['exclusion']['start_record_idx']}–{stats['input']['exclusion']['end_record_idx']}（含端点），共 {stats['input']['exclusion']['excluded_frame_count']} 帧；原因：{stats['input']['exclusion']['reason']}。CSV 保留这些行，但不进入相关和比值统计。",
        "- κ 是 Kabsch 刚体对齐后的面外残差对基向量 `[1,u,v,0.5u²,uv]` 加权最小二乘拟合的 `0.5u²` 系数，单位 m⁻¹。保留原始符号，没有取绝对值。",
        "- 仅使用 `analysis_included=True`、相应点集 `fit_success=True` 且配对变量有限的帧；零滞后，不平滑、不补值、不剔除离群点、不调参。",
        "",
        "### 三组样本",
        "",
        "1. `all_valid`：全时段全部满足相应拟合有效条件的帧。",
        "2. `droop_idx132_264`：在上述有效条件上叠加 `132≤idx≤264`（约 12.609–25.185 s），来源为此前选取的“展开参考→下垂→重新展开→再次下垂”段。",
        "3. `low_twist_abs_lt15deg`：在上述有效条件上叠加全时段 `|fk_relative_twist_delta_deg|<15°`；这是事后选取的子集，**不是**与下垂段的交集。",
        "",
        "## A. 与 FK 伸缩量相关",
        "",
        "下表为零滞后结果；括号内为 95% 块状 bootstrap 百分位区间。",
        "",
        "| 组别 | 点集 | n | Pearson r [95% CI] | Spearman ρ [95% CI] |",
        "|---|---|---:|---:|---:|",
    ]
    group_names = {"all_valid": "全部有效帧", "droop_idx132_264": "下垂段", "low_twist_abs_lt15deg": "低扭转"}
    for group in group_names:
        for prefix in ("band", "all"):
            item = stats["groups"][group][prefix]["direction_vs_fk_relative_extension"]
            p, s = item["pearson"], item["spearman"]
            lines.append(f"| {group_names[group]} | {prefix}_kappa | {item['n']} | {p['r']:.4f} [{p['ci95_low']:.4f}, {p['ci95_high']:.4f}] | {s['r']:.4f} [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}] |")
    lines += [
        "",
        "## B. 弧长模型参考 κ_ref",
        "",
        "假设两布侧抓持点间布段为长度不变、常曲率的平面圆弧，实测布长固定为 **L=0.30 m**。以弦长 `d_grip` 解：",
        "",
        "```text",
        "sin(κ_ref L / 2) / (κ_ref L / 2) = d_grip / L",
        "d_grip = fk_d_m - Δ",
        "```",
        "",
        "求根分支为 `κ_ref L∈[0,π]`；`d_grip≥L` 时 `κ_ref=0`。`fk_d_m` 是掌心 FK 距离，不能直接作为布侧弦长。",
        "",
    ]
    primary = stats["delta"]["reference_window"]
    full = stats["delta"]["full_median"]
    lines += [
        f"- **主分析 Δ={primary['median_m']:.9f} m**：取未排除且 FK/锚点距离有限的 idx158±1 s 帧（n={primary['n']}，实际时间 {primary['time_range_s'][0]:.6f}–{primary['time_range_s'][1]:.6f} s）中 `fk_d_m-anchor_distance_m` 的中位数。",
        f"- **敏感性对照 Δ={full['median_m']:.9f} m**：同一差值在全部未排除且两距离有限帧上的全程中位数（n={full['n']}）。没有替换主分析。",
        "- Δ 估计本身只要求 FK 和锚点距离有限，不要求描述子拟合成功；进入相关/比值统计时仍要求相应 κ 拟合成功且未排除。",
        "",
        "### 主 Δ 下的 κ 与 κ_ref",
        "",
        "比值仅在 `κ_ref>1 m⁻¹` 的相应有效帧计算；IQR=Q3−Q1。",
        "",
        "| 组别 | 点集 | n | Pearson r [95% CI] | Spearman ρ [95% CI] | κ/κ_ref 中位数 | Q1 | Q3 | IQR | 比值 n |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in group_names:
        for prefix in ("band", "all"):
            item = stats["groups"][group][prefix]["arc_model"]["reference_window_delta"]
            p, s, ratio = item["pearson"], item["spearman"], item["kappa_over_kappa_ref"]
            lines.append(f"| {group_names[group]} | {prefix}_kappa | {item['n']} | {p['r']:.4f} [{p['ci95_low']:.4f}, {p['ci95_high']:.4f}] | {s['r']:.4f} [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}] | {ratio['median']:.4f} | {ratio['q1']:.4f} | {ratio['q3']:.4f} | {ratio['iqr']:.4f} | {ratio['n']} |")
    lines += [
        "",
        "全程中位数 Δ 的完整敏感性结果（相关、区间、比值、`d_grip≥L` 帧数）均在 `kappa_stats.json`，逐帧敏感性列也写入 `kappa_timeseries.csv`。",
        "",
        "## C. 块状 bootstrap",
        "",
        f"- 每个相关系数使用 {BOOTSTRAP_COUNT} 次重采样，随机种子 `{BOOTSTRAP_SEED}`，生成器 NumPy PCG64。",
        "- 按真实源时间的非重叠 `floor(t/1 s)` 秒块划分；先应用各组及各点集有效帧筛选，再对非空秒块做有放回抽样，块内所有配对观测一起保留。抽到的非空块数等于该样本原始非空块数，因此每次样本量可随块大小变化。",
        "- Pearson 与 Spearman 的 95% 区间均取 5000 次统计量的 2.5% 和 97.5% 百分位；Spearman 在每次重采样后重新计算平均秩。两种 Δ 共用同一次块抽样。",
        "- L、Δ、锚点、点集、分组和时间窗在重采样中固定；区间不包含 L 实测误差、Δ 系统误差或视觉标注误差。比值仅报告点估计，未另做区间。",
        "",
        "## 输出文件",
        "",
        "- `kappa_stats.json`：全部相关系数与区间、样本数、比值统计、Δ 来源、`d_grip≥L` 计数、输入哈希和 bootstrap 细节。",
        "- `kappa_timeseries.csv`：608 行逐帧数据。`d_grip`/`kappa_ref` 是主 Δ 结果；`d_grip_full_median`/`kappa_ref_full_median` 是全程 Δ 敏感性对照。κ 单位 m⁻¹，距离单位 m。",
        "- `kappa_droop_check.png`：下垂段 band_kappa、主 Δ 的 κ_ref 和 FK 伸缩量核对图，不是论文终图。",
        "",
        "## 局限",
        "",
        "- 圆弧参考来自假设模型，不是独立物理曲率真值；真实毛巾不规则、垂坠、扭转，未必满足单段平面常曲率。",
        "- L=0.30 m 为用户实测常数；未逐帧测量，也未建模局部滑移或抓持点间有效布长变化。",
        "- Δ 把掌心与布侧抓持点的三维距离差压成一个常数；锚点是视觉估计/插值，逐点来源见上游记录。主 Δ 与全程 Δ 只构成该取法的敏感性对照。",
        "- FK 来自 URDF 和实测臂关节角，不是独立实测手掌位姿；没有相机—机器人外参验证。",
        f"- 上游按 idx{stats['input']['exclusion']['start_record_idx']}–{stats['input']['exclusion']['end_record_idx']} 的实际排除标记筛选；`all_valid` 不额外按抓持语义删帧。",
        "- 低扭转阈值为事后选取；三组结果不是独立重复实验。所有结果只汇报关联及模型对照，不据此判定验证成功或失败。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="按既有定义重跑κ相关、圆弧参考与固定真实时间块bootstrap")
    parser.add_argument("--input", type=Path, required=True, help="用户复核主分析的descriptor_vs_fk.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font-path", type=Path, default=None,
                        help="中文诊断图字体；缺省时从 Matplotlib 字体库查找 Noto Sans CJK JP")
    args = parser.parse_args()
    input_csv = args.input.resolve()
    output = args.output.resolve()
    created = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    output.mkdir(parents=True, exist_ok=False)
    frame = pd.read_csv(input_csv)
    if len(frame) != 608 or not np.array_equal(frame["idx"].to_numpy(), np.arange(608)):
        raise RuntimeError("输入不是 idx0–607 的 608 帧主表")
    t = frame["t"].to_numpy(float)
    idx = frame["idx"].to_numpy(int)
    if not np.all(np.diff(t) > 0):
        raise RuntimeError("源时间不是严格递增")
    analysis_config_path = input_csv.parent / "analysis_config.json"
    analysis_config = json.loads(analysis_config_path.read_text(encoding="utf-8"))
    exclusion = analysis_config["analysis_exclusion"]
    excluded = ((idx >= exclusion["start_record_idx"])
                & (idx <= exclusion["end_record_idx"]))
    included = frame["analysis_included"].to_numpy(bool)
    if not np.array_equal(included, ~excluded):
        raise RuntimeError("输入主表的排除标记与analysis_config.json不一致")
    csv_exclusion_reasons = frame["exclusion_reason"].fillna("").to_numpy(str)
    if (not np.all(csv_exclusion_reasons[excluded] == exclusion["reason"])
            or np.any(csv_exclusion_reasons[included] != "")):
        raise RuntimeError("输入主表的逐帧排除原因与analysis_config.json不一致")
    annotations_used_path = input_csv.parent / "annotations_used.json"
    annotations_used = json.loads(annotations_used_path.read_text(encoding="utf-8"))
    if analysis_config["annotations_sha256"] != sha256(Path(analysis_config["annotations"])):
        raise RuntimeError("上游记录的锚点文件SHA256与当前文件不一致")

    fk_d = frame["fk_d_m"].to_numpy(float)
    extension = frame["fk_relative_extension"].to_numpy(float)
    twist_deg = frame["fk_relative_twist_delta_deg"].to_numpy(float)
    anchor = frame["anchor_distance_m"].to_numpy(float)
    difference = fk_d - anchor
    ref_t = float(t[REFERENCE_IDX])
    finite_delta = included & np.isfinite(difference)
    window_mask = finite_delta & (np.abs(t - ref_t) <= 1.0 + 1e-12)
    if not window_mask.any():
        raise RuntimeError("参考 ±1 s 窗口没有 Δ 样本")
    delta_window = describe_delta(difference[window_mask], idx[window_mask], t[window_mask])
    delta_full = describe_delta(difference[finite_delta], idx[finite_delta], t[finite_delta])
    delta_values = {
        "reference_window_delta": float(delta_window["median_m"]),
        "full_median_delta": float(delta_full["median_m"]),
    }
    d_grip = {name: fk_d - value for name, value in delta_values.items()}
    arc = {}
    arc_residual = {}
    for name, values in d_grip.items():
        arc[name], arc_residual[name] = arc_kappa(values)

    group_masks = {
        "all_valid": np.ones(len(frame), dtype=bool),
        "droop_idx132_264": (idx >= DROOP_START) & (idx <= DROOP_END),
        "low_twist_abs_lt15deg": np.abs(twist_deg) < LOW_TWIST_DEG,
    }
    group_definitions = {
        "all_valid": "included & fit_success & finite paired values",
        "droop_idx132_264": "all_valid conditions & 132<=idx<=264",
        "low_twist_abs_lt15deg": "all_valid conditions & abs(fk_relative_twist_delta_deg)<15; global, not intersected with droop segment",
    }
    d_grip_counts = {}
    for delta_name in delta_values:
        over = d_grip[delta_name] >= L_M
        group_counts = {}
        for group, group_mask in group_masks.items():
            group_counts[group] = {}
            for prefix in ("band", "all"):
                fit = frame[f"{prefix}_fit_success"].to_numpy(bool)
                valid = group_mask & included & fit & np.isfinite(frame[f"{prefix}_kappa"].to_numpy(float)) & np.isfinite(extension)
                group_counts[group][prefix] = {
                    "n_eligible": int(valid.sum()),
                    "d_grip_ge_L_count": int((valid & over).sum()),
                    "d_grip_ge_L_indices": idx[valid & over].astype(int).tolist(),
                }
        d_grip_counts[delta_name] = {
            "all_608_frames": int(over.sum()),
            "all_608_indices": idx[over].astype(int).tolist(),
            "nonexcluded_frames": int((over & included).sum()),
            "groups": group_counts,
        }

    stats = {
        "status": "user_reviewed_anchors_reanalysis_complete",
        "status_zh": "用户复核锚点重跑结果",
        "created": created,
        "input": {
            "descriptor_vs_fk_csv": str(input_csv),
            "descriptor_vs_fk_sha256": sha256(input_csv),
            "analysis_config": str(analysis_config_path),
            "analysis_config_sha256": sha256(analysis_config_path),
            "annotations_used": str(annotations_used_path),
            "annotations_used_sha256": sha256(annotations_used_path),
            "annotation_source": analysis_config["annotations"],
            "annotation_source_sha256": analysis_config["annotations_sha256"],
            "user_confirmed_frame_indices": annotations_used.get("user_confirmed_frame_indices", []),
            "active_anchor_record_indices": [int(item["record_idx"]) for item in annotations_used["grasp_keyframes"]],
            "unused_release_anchor_record_indices": [int(item["record_idx"]) for item in annotations_used.get("unused_release_anchor_records", [])],
            "analysis_script": str(Path(__file__).resolve()),
            "analysis_script_sha256": sha256(Path(__file__).resolve()),
            "frame_count": 608,
            "source_time_range_s": [float(t[0]), float(t[-1])],
            "reference_idx": REFERENCE_IDX,
            "reference_time_s": ref_t,
            "exclusion": exclusion,
            "excluded_indices": idx[excluded].astype(int).tolist(),
            "active_anchor_last_record_idx": analysis_config["active_anchor_last_record_idx"],
            "beyond_active_anchor_range_rule": analysis_config["beyond_active_anchor_range_rule"],
        },
        "definitions": {
            "L_m": L_M,
            "L_provenance": "用户实测，固定常数",
            "d_grip": "fk_d_m - Δ；m",
            "arc_equation": "sin(kappa_ref*L/2)/(kappa_ref*L/2)=d_grip/L",
            "arc_root_branch": "kappa_ref*L in [0,pi]",
            "d_grip_ge_L_rule": "kappa_ref=0",
            "kappa_units": "m^-1",
            "kappa_sign": "保留原始符号，不取绝对值",
            "lag": 0,
            "outlier_removal": "none",
            "smoothing": "none",
            "ratio_selection": "kappa_ref>1 m^-1 within each valid group",
            "ratio_iqr": "Q3-Q1; numpy.percentile linear interpolation",
        },
        "delta": {
            "reference_window": {
                **delta_window,
                "quantity": "fk_d_m-anchor_distance_m",
                "selection": "included & finite FK/anchor difference & abs(t-t_idx158)<=1 s; descriptor fit success not required for Δ estimation",
            },
            "full_median": {
                **delta_full,
                "quantity": "fk_d_m-anchor_distance_m",
                "selection": "included & finite FK/anchor difference across full episode; descriptor fit success not required for Δ estimation",
            },
        },
        "group_definitions": group_definitions,
        "d_grip_ge_L_counts": d_grip_counts,
        "arc_inversion_max_absolute_sinc_residual": arc_residual,
        "bootstrap": {
            "method": "fixed non-overlapping real-time blocks; sample nonempty second bins with replacement after group/fit filtering",
            "block_length_s": 1.0,
            "block_id": "floor(t/1.0)",
            "resamples": BOOTSTRAP_COUNT,
            "seed": BOOTSTRAP_SEED,
            "generator": "numpy.random.default_rng(PCG64)",
            "interval": "percentile 2.5%,97.5%",
            "spearman": "average ranks recomputed within each resample",
            "paired_columns": "all variables from a sampled frame stay paired; both Δ variants share the same resamples",
            "fixed_not_resampled": ["L", "Δ", "anchors", "point sets", "group windows"],
            "rng_call_order": "all_valid, droop_idx132_264, low_twist_abs_lt15deg; band then all within each group",
        },
        "groups": {},
    }

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for group, group_mask in group_masks.items():
        stats["groups"][group] = {}
        for prefix in ("band", "all"):
            kappa = frame[f"{prefix}_kappa"].to_numpy(float)
            fit = frame[f"{prefix}_fit_success"].to_numpy(bool)
            valid = group_mask & included & fit & np.isfinite(kappa) & np.isfinite(extension) & np.isfinite(fk_d)
            selected = np.flatnonzero(valid)
            second_ids = np.floor(t[selected]).astype(int)
            unique_seconds = np.unique(second_ids)
            blocks = [selected[second_ids == second] for second in unique_seconds]
            if len(blocks) < 2:
                raise RuntimeError(f"{group}/{prefix} 的 bootstrap 块不足")
            boot = empty_boot()
            for replicate in range(BOOTSTRAP_COUNT):
                draw = rng.integers(0, len(blocks), size=len(blocks))
                sample = np.concatenate([blocks[block] for block in draw])
                k = kappa[sample]
                e = extension[sample]
                ref_primary = arc["reference_window_delta"][sample]
                ref_full = arc["full_median_delta"][sample]
                boot["extension_pearson"][replicate] = pearson(k, e)
                boot["extension_spearman"][replicate] = pearson(average_rank(k), average_rank(e))
                boot["reference_window_pearson"][replicate] = pearson(k, ref_primary)
                boot["reference_window_spearman"][replicate] = pearson(average_rank(k), average_rank(ref_primary))
                boot["full_median_pearson"][replicate] = pearson(k, ref_full)
                boot["full_median_spearman"][replicate] = pearson(average_rank(k), average_rank(ref_full))

            k = kappa[valid]
            e = extension[valid]
            ref_primary = arc["reference_window_delta"][valid]
            ref_full = arc["full_median_delta"][valid]
            stats["groups"][group][prefix] = {
                "n_frames_in_group_before_fit_filter": int((group_mask & included).sum()),
                "n_nonempty_1s_blocks": int(len(blocks)),
                "block_sizes": [int(len(block)) for block in blocks],
                "direction_vs_fk_relative_extension": correlation_result(
                    k, e, boot["extension_pearson"], boot["extension_spearman"]),
                "arc_model": {
                    "reference_window_delta": {
                        "delta_m": delta_values["reference_window_delta"],
                        **correlation_result(k, ref_primary, boot["reference_window_pearson"], boot["reference_window_spearman"]),
                        "kappa_over_kappa_ref": ratio_summary(k, ref_primary),
                    },
                    "full_median_delta": {
                        "delta_m": delta_values["full_median_delta"],
                        **correlation_result(k, ref_full, boot["full_median_pearson"], boot["full_median_spearman"]),
                        "kappa_over_kappa_ref": ratio_summary(k, ref_full),
                    },
                },
            }

    with (output / "kappa_stats.json").open("x", encoding="utf-8") as stream:
        json.dump(stats, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")

    columns = [
        "t", "idx", "excluded", "exclusion_reason",
        "band_kappa", "band_fit_success", "band_invalid_reason",
        "all_kappa", "all_fit_success", "all_invalid_reason",
        "fk_relative_extension", "fk_relative_twist_delta_deg", "fk_d_m", "anchor_distance_m",
        "d_grip", "kappa_ref", "d_grip_full_median", "kappa_ref_full_median",
    ]
    timeseries = pd.DataFrame({
        "t": t,
        "idx": idx,
        "excluded": excluded,
        "exclusion_reason": np.where(excluded, exclusion["reason"], ""),
        "band_kappa": frame["band_kappa"],
        "band_fit_success": frame["band_fit_success"],
        "band_invalid_reason": frame["band_invalid_reason"].fillna(""),
        "all_kappa": frame["all_kappa"],
        "all_fit_success": frame["all_fit_success"],
        "all_invalid_reason": frame["all_invalid_reason"].fillna(""),
        "fk_relative_extension": extension,
        "fk_relative_twist_delta_deg": twist_deg,
        "fk_d_m": fk_d,
        "anchor_distance_m": anchor,
        "d_grip": d_grip["reference_window_delta"],
        "kappa_ref": arc["reference_window_delta"],
        "d_grip_full_median": d_grip["full_median_delta"],
        "kappa_ref_full_median": arc["full_median_delta"],
    })[columns]
    timeseries.to_csv(output / "kappa_timeseries.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)

    font_path = args.font_path
    if font_path is None:
        font_path = Path(font_manager.findfont("Noto Sans CJK JP", fallback_to_default=False))
    font_manager.fontManager.addfont(font_path)
    font_name = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "text.color": "#0b0b0b",
        "axes.labelcolor": "#52514e",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    })
    droop = (idx >= DROOP_START) & (idx <= DROOP_END)
    plot_t = t[droop]
    plot_band = frame["band_kappa"].to_numpy(float)[droop]
    plot_ref = arc["reference_window_delta"][droop]
    plot_extension = extension[droop]
    blue, orange = "#2a78d6", "#eb6834"
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#fcfcfb")
    for axis in axes:
        axis.set_facecolor("#fcfcfb")
        axis.grid(True, color="#e1e0d9", linewidth=0.5, linestyle="-")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#c3c2b7")
        axis.spines[["left", "bottom"]].set_linewidth(0.6)
    axes[0].plot(plot_t, plot_band, color=blue, linewidth=1.2, solid_capstyle="round", label="band_kappa（受力带拟合）")
    axes[0].plot(plot_t, plot_ref, color=orange, linewidth=1.2, solid_capstyle="round", label="κ_ref（圆弧模型，主 Δ）")
    axes[0].set_ylabel("κ（m^-1）")
    axes[0].legend(loc="upper left", frameon=False, labelcolor="#52514e")
    axes[0].set_title("下垂段 idx132–264：κ 时间曲线核对（用户复核锚点重跑）", loc="left", fontsize=14, fontweight="bold")
    valid_end = np.flatnonzero(np.isfinite(plot_band))
    if len(valid_end):
        end = valid_end[-1]
        axes[0].plot(plot_t[end], plot_band[end], "o", color=blue, markersize=4.5, markeredgecolor="#fcfcfb", markeredgewidth=1.0)
        axes[0].annotate("band κ", (plot_t[end], plot_band[end]), xytext=(8, 8), textcoords="offset points", color="#52514e", fontsize=9)
    axes[0].annotate("κ_ref", (plot_t[-1], plot_ref[-1]), xytext=(8, -12), textcoords="offset points", color="#52514e", fontsize=9)
    axes[1].plot(plot_t, plot_extension, color=blue, linewidth=1.2, solid_capstyle="round")
    axes[1].set_ylabel("FK 相对伸缩量")
    axes[1].set_xlabel("相机源时间 t（s）")
    axes[1].set_title("fk_relative_extension（独立纵轴，不与 κ 共轴）", loc="left", fontsize=10, color="#52514e")
    fig.text(0.01, 0.01, f"L=0.30 m；Δ={delta_values['reference_window_delta']:.6f} m（idx158±1 s 中位数）；仅供核对，非论文终图；锚点逐点来源见上游记录。", fontsize=9, color="#52514e")
    fig.tight_layout(rect=[0, 0.035, 1, 1])
    fig.savefig(output / "kappa_droop_check.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    (output / "README.md").write_text(make_markdown(stats), encoding="utf-8")

    print(f"OUTPUT={output}")
    print(f"DELTA_REFERENCE={delta_values['reference_window_delta']:.12f}; N={delta_window['n']}")
    print(f"DELTA_FULL={delta_values['full_median_delta']:.12f}; N={delta_full['n']}")
    print(f"D_GRIP_GE_L={json.dumps({name: values['all_608_frames'] for name, values in d_grip_counts.items()})}")
    for group in group_masks:
        for prefix in ("band", "all"):
            item = stats["groups"][group][prefix]
            direction = item["direction_vs_fk_relative_extension"]
            model = item["arc_model"]["reference_window_delta"]
            ratio = model["kappa_over_kappa_ref"]
            print(json.dumps({
                "group": group, "set": prefix, "n": direction["n"],
                "extension_pearson": direction["pearson"], "extension_spearman": direction["spearman"],
                "ref_pearson": model["pearson"], "ref_spearman": model["spearman"], "ratio": ratio,
            }, ensure_ascii=False))


if __name__ == "__main__":
    main()
