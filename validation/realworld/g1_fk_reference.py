# 2026-12-14 23:12:11 无20度跳变时补充旧/新最大相邻变化RGB对，记录Log范围与分支计数，并将诊断图图例移出绘图区；统计定义不变。
# 2026-12-14 23:09:30 移除运行环境不存在的SciPy依赖，改用NumPy四元数主值SO(3)对数并以Rodrigues反变换核对；统计定义不变。
# 2026-12-14 23:06:59 首次运行前修正FK实际字段核对、删除冗余打印并简化连续分支投影表达式；统计定义不变。
# 2026-12-14 23:00:56 按用户一次性冻结的 Δκ_ref、新FK扭转/剪切定义计算三组统计、1秒块bootstrap、角度跳变诊断及figure_export；只读上游，不覆盖已有结果。
"""dual1214_ep0001：Δκ_ref、新 FK 扭转/剪切参考量、诊断与导出。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from redaction import original_sha256

REFERENCE_IDX = 158
DROOP_START, DROOP_END = 132, 264
LOW_TWIST_DEG = 15.0
BOOTSTRAP_COUNT = 5000
BOOTSTRAP_SEED = 20261214
JUMP_DEG = 20.0
GROUP_ORDER = ("all_valid", "droop_idx132_264", "low_twist_abs_lt15deg")
DELTA_ORDER = ("reference_window_delta", "full_median_delta")
DELTA_LABEL = {
    "reference_window_delta": "主Δ（idx158±1 s中位数）",
    "full_median_delta": "全程中位数Δ",
}
GROUP_LABEL = {
    "all_valid": "全部有效帧",
    "droop_idx132_264": "下垂段idx132–264",
    "low_twist_abs_lt15deg": "低扭转（旧字段绝对值<15°）",
}
COLORS = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


def quaternion_from_rotation(rotation: np.ndarray) -> np.ndarray:
    """旋转矩阵到(w,x,y,z)单位四元数；采用最大对角元分支保证数值稳定。"""
    m = np.asarray(rotation, dtype=float)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.array([
            0.25 * scale, (m[2, 1] - m[1, 2]) / scale,
            (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale,
        ])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 0.0)) * 2.0
        quaternion = np.array([
            (m[2, 1] - m[1, 2]) / scale, 0.25 * scale,
            (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale,
        ])
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 0.0)) * 2.0
        quaternion = np.array([
            (m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale,
            0.25 * scale, (m[1, 2] + m[2, 1]) / scale,
        ])
    else:
        scale = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 0.0)) * 2.0
        quaternion = np.array([
            (m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale,
            (m[1, 2] + m[2, 1]) / scale, 0.25 * scale,
        ])
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return quaternion


def rotation_log_batch(rotations: np.ndarray) -> np.ndarray:
    """单位四元数实现的主值SO(3)对数，旋转矢量模长在[0,π]。"""
    result = np.empty((len(rotations), 3), dtype=float)
    for index, rotation in enumerate(rotations):
        quaternion = quaternion_from_rotation(rotation)
        vector_norm = float(np.linalg.norm(quaternion[1:]))
        angle = 2.0 * math.atan2(vector_norm, float(quaternion[0]))
        if vector_norm < 1e-15:
            result[index] = 2.0 * quaternion[1:] / quaternion[0]
        else:
            result[index] = quaternion[1:] * (angle / vector_norm)
    return result


def rotation_angle_batch(rotations: np.ndarray) -> np.ndarray:
    angles = np.empty(len(rotations), dtype=float)
    for index, rotation in enumerate(rotations):
        quaternion = quaternion_from_rotation(rotation)
        angles[index] = 2.0 * math.atan2(float(np.linalg.norm(quaternion[1:])), float(quaternion[0]))
    return angles


def rotvec_to_rotation(rotvec: np.ndarray) -> np.ndarray:
    """独立Rodrigues指数映射，用于验证上述主值Log。"""
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-14:
        skew = np.array([
            [0.0, -rotvec[2], rotvec[1]],
            [rotvec[2], 0.0, -rotvec[0]],
            [-rotvec[1], rotvec[0], 0.0],
        ])
        return np.eye(3) + skew + 0.5 * (skew @ skew)
    axis = rotvec / angle
    skew = np.array([
        [0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    def convert(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=convert, allow_nan=False)
        stream.write("\n")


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
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    _, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    average = first + 1.0 + (counts - 1.0) / 2.0
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.repeat(average, counts)
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(average_rank(x), average_rank(y))


def interval(samples: np.ndarray) -> dict:
    finite = np.asarray(samples, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"ci95_low": None, "ci95_high": None, "bootstrap_valid_replicates": 0}
    low, high = np.percentile(finite, [2.5, 97.5])
    return {
        "ci95_low": float(low), "ci95_high": float(high),
        "bootstrap_valid_replicates": int(len(finite)),
    }


def correlation_result(x: np.ndarray, y: np.ndarray,
                       boot_p: np.ndarray, boot_s: np.ndarray) -> dict:
    return {
        "n": int(len(x)),
        "pearson": {"r": pearson(x, y), **interval(boot_p)},
        "spearman": {"rho": spearman(x, y), **interval(boot_s)},
    }


def ratio_values(kappa: np.ndarray, delta_ref: np.ndarray) -> dict:
    keep = np.isfinite(kappa) & np.isfinite(delta_ref) & (delta_ref > 1.0)
    ratios = kappa[keep] / delta_ref[keep]
    if not len(ratios):
        return {"n": 0, "median": None, "q1": None, "q3": None, "iqr": None}
    q1, q3 = np.percentile(ratios, [25, 75])
    return {
        "n": int(len(ratios)), "median": float(np.median(ratios)),
        "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
    }


def ols_values(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """y = slope*x + intercept；调用方提供有限配对。"""
    if len(x) < 2:
        return float("nan"), float("nan")
    xc = x - x.mean()
    denominator = float(xc @ xc)
    if denominator <= 0:
        return float("nan"), float("nan")
    slope = float((xc @ (y - y.mean())) / denominator)
    intercept = float(y.mean() - slope * x.mean())
    return slope, intercept


def make_blocks(selected: np.ndarray, t: np.ndarray) -> list[np.ndarray]:
    second_ids = np.floor(t[selected]).astype(int)
    return [selected[second_ids == second] for second in np.unique(second_ids)]


def compute_new_fk_references(fk: np.lib.npyio.NpzFile,
                              frame: pd.DataFrame) -> tuple[dict, dict]:
    poses = fk["palm_poses_torso"]
    if poses.shape != (608, 2, 4, 4):
        raise RuntimeError("FK palm_poses_torso 形状不是(608,2,4,4)")
    if not np.isfinite(poses).all():
        raise RuntimeError("FK 手掌位姿含非有限值")
    left, right = poses[:, 0], poses[:, 1]
    p_l, p_r = left[:, :3, 3], right[:, :3, 3]
    r_l, r_r = left[:, :3, :3], right[:, :3, :3]
    for name, rotations in (("left", r_l), ("right", r_r)):
        if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-10):
            raise RuntimeError(f"{name} 掌旋转矩阵非正交")
        if not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-10):
            raise RuntimeError(f"{name} 掌旋转矩阵行列式不为1")
    delta = p_l - p_r
    d = np.linalg.norm(delta, axis=1)
    if np.any(d <= 0):
        raise RuntimeError("掌心距离必须为正")
    a = delta / d[:, None]
    r_rel = r_r.transpose(0, 2, 1) @ r_l
    delta_r = r_rel[REFERENCE_IDX].transpose(1, 0) @ r_rel
    phi = rotation_log_batch(delta_r)
    reconstructed = np.asarray([rotvec_to_rotation(vector) for vector in phi])
    log_reconstruction_max_error = float(np.max(np.abs(reconstructed - delta_r)))
    if log_reconstruction_max_error > 5e-8:
        raise RuntimeError(f"NumPy主值Log的Rodrigues反变换误差过大: {log_reconstruction_max_error}")
    phi_torso = np.einsum("nij,nj->ni", r_r, phi)
    psi = np.einsum("ni,ni->n", phi_torso, a)
    q = np.einsum("nji,nj->ni", r_r, delta)
    q_ref = q[REFERENCE_IDX]
    q_hat = q_ref / np.linalg.norm(q_ref)
    delta_q = q - q_ref
    lateral = delta_q - (delta_q @ q_hat)[:, None] * q_hat
    local_y = np.array([0.0, 1.0, 0.0])
    e_y = local_y - float(local_y @ q_hat) * q_hat
    if np.linalg.norm(e_y) < 1e-8:
        raise RuntimeError("右掌局部+y与q(158)共线，预定剪切基退化")
    e_y /= np.linalg.norm(e_y)
    e_z = np.cross(q_hat, e_y)
    shear_y = lateral @ e_y
    shear_z = lateral @ e_z
    old_raw_twist = fk["relative_twist_rad"]
    old_delta_twist = old_raw_twist - old_raw_twist[REFERENCE_IDX]
    if not np.allclose(d, frame["fk_d_m"].to_numpy(float), rtol=0, atol=1e-12):
        raise RuntimeError("FK距离与主分析fk_d_m不一致")
    if not np.allclose(old_delta_twist, frame["fk_relative_twist_delta_rad"].to_numpy(float), rtol=0, atol=1e-12):
        raise RuntimeError("旧扭转差与主分析字段不一致")
    if not np.allclose(fk["offset_perpendicular_m"], frame["fk_offset_perp_m"].to_numpy(float), rtol=0, atol=1e-12):
        raise RuntimeError("旧剪切与主分析字段不一致")
    values = {
        "fk_d_m": d,
        "new_twist_psi_rad": psi,
        "new_twist_psi_deg": np.degrees(psi),
        "new_twist_over_d_rad_per_m": psi / d,
        "new_shear_m": np.linalg.norm(lateral, axis=1),
        "new_shear_over_d": np.linalg.norm(lateral, axis=1) / d,
        "new_shear_y_m": shear_y,
        "new_shear_y_over_d": shear_y / d,
        "new_shear_z_m": shear_z,
        "new_shear_z_over_d": shear_z / d,
        "old_twist_raw_rad": old_raw_twist,
        "old_twist_delta_deg": np.degrees(old_delta_twist),
        "old_twist_delta_over_d_rad_per_m": frame["fk_twist_delta_over_d_rad_per_m"].to_numpy(float),
        "old_shear_over_d": frame["fk_offset_perp_over_d"].to_numpy(float),
        "q_right_palm_m": q,
        "delta_q_right_palm_m": delta_q,
        "lateral_right_palm_m": lateral,
        "phi_principal_right_local_rad": phi,
        "delta_rotation_matrix": delta_r,
        "r_rel": r_rel,
        "r_l": r_l,
        "r_r": r_r,
    }
    definitions = {
        "poses_order": "palm_poses_torso[:,0]=left_hand_palm_link；[:,1]=right_hand_palm_link",
        "rotation_convention": "R为手掌局部坐标到torso_link；p_torso=R*p_local",
        "a": "a(t)=normalize(p_L(t)-p_R(t))，torso_link",
        "R_rel": "R_rel(t)=R_R(t)^T R_L(t)",
        "delta_R": "ΔR(t)=R_rel(158)^T R_rel(t)",
        "phi": "φ(t)=Log(ΔR(t))，NumPy四元数实现的主值旋转矢量，rad；逐帧Rodrigues反变换核对",
        "log_rodrigues_reconstruction_max_absolute_matrix_error": log_reconstruction_max_error,
        "new_twist": "ψ(t)=[R_R(t)φ(t)]·a(t)；ψ(158)=0",
        "new_theta_reference": "ψ(t)/d(t)，rad/m",
        "q": "q(t)=R_R(t)^T[p_L(t)-p_R(t)]，右掌局部坐标，m",
        "delta_q": "Δq(t)=q(t)-q(158)",
        "lateral": "lateral=Δq-[Δq·q_hat]q_hat；q_hat=q(158)/||q(158)||",
        "new_beta_unsigned_reference": "||lateral(t)||/d(t)，无量纲",
        "e_y": "normalize([0,1,0]-([0,1,0]·q_hat)q_hat)，右掌局部+y在q_hat垂面的投影",
        "e_z": "q_hat×e_y；e_y,e_z为单位正交向量并均垂直q_hat",
        "new_beta_signed_reference": "(lateral·e_y)/d(t)，无量纲；计算前指定，未按相关结果选方向",
        "new_beta_second_signed_component": "(lateral·e_z)/d(t)，无量纲，仅同时导出",
        "old_theta_reference": "[relative_twist_rad(t)-relative_twist_rad(158)]/d(t)，rad/m；旧角使用固定idx158轴与R_R R_L^T",
        "old_beta_reference": "offset_perpendicular_m/d(t)，无量纲；相对idx158固定轴的无符号模长",
        "sign_choice_reason": "右掌局部+y是URDF固定横向轴；e_y保留其在q(158)垂面的方向，e_z只补全右手正交基。没有相机—机器人外参验证，不宣称与视觉β完成物理符号配准。",
        "q_ref_right_palm_m": q_ref.tolist(),
        "q_hat": q_hat.tolist(),
        "e_y": e_y.tolist(),
        "e_z": e_z.tolist(),
        "basis_orthogonality_max_abs": float(max(abs(e_y @ e_z), abs(e_y @ q_hat), abs(e_z @ q_hat))),
    }
    return values, definitions


def bootstrap_kappa(frame: pd.DataFrame, included: np.ndarray,
                    group_masks: dict, delta_refs: dict,
                    absolute_refs: dict, old_kappa_stats: dict) -> dict:
    kappa = frame["band_kappa"].to_numpy(float)
    extension = frame["fk_relative_extension"].to_numpy(float)
    fit = frame["band_fit_success"].to_numpy(bool)
    t = frame["t"].to_numpy(float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    output = {"groups": {}}
    for group in GROUP_ORDER:
        valid = group_masks[group] & included & fit & np.isfinite(kappa) & np.isfinite(extension)
        for delta_name in DELTA_ORDER:
            valid &= np.isfinite(delta_refs[delta_name])
        selected = np.flatnonzero(valid)
        blocks = make_blocks(selected, t)
        if len(blocks) < 2:
            raise RuntimeError(f"{group} 的κ bootstrap块不足")
        boot = {
            delta_name: {
                key: np.full(BOOTSTRAP_COUNT, np.nan)
                for key in ("ratio_median", "ratio_q1", "ratio_q3", "ratio_iqr", "slope", "intercept")
            } for delta_name in DELTA_ORDER
        }
        for replicate in range(BOOTSTRAP_COUNT):
            draw = rng.integers(0, len(blocks), size=len(blocks))
            sample = np.concatenate([blocks[block] for block in draw])
            k = kappa[sample]
            for delta_name in DELTA_ORDER:
                reference = delta_refs[delta_name][sample]
                ratio = ratio_values(k, reference)
                for name in ("median", "q1", "q3", "iqr"):
                    boot[delta_name]["ratio_" + name][replicate] = (
                        np.nan if ratio["n"] == 0 else ratio[name]
                    )
                slope, intercept = ols_values(reference, k)
                boot[delta_name]["slope"][replicate] = slope
                boot[delta_name]["intercept"][replicate] = intercept
        group_result = {
            "n": int(len(selected)), "n_nonempty_1s_blocks": len(blocks),
            "block_sizes": [int(len(block)) for block in blocks],
            "delta_variants": {},
        }
        for delta_name in DELTA_ORDER:
            reference = delta_refs[delta_name][selected]
            k = kappa[selected]
            ratio = ratio_values(k, reference)
            if ratio["n"] == 0:
                raise RuntimeError(f"{group}/{delta_name} 没有Δκ_ref>1样本")
            slope, intercept = ols_values(reference, k)
            old_arc = old_kappa_stats["groups"][group]["band"]["arc_model"][delta_name]
            absolute = absolute_refs[delta_name][selected]
            invariant = {
                "pearson_absolute_kappa_ref": pearson(k, absolute),
                "pearson_delta_kappa_ref": pearson(k, reference),
                "spearman_absolute_kappa_ref": spearman(k, absolute),
                "spearman_delta_kappa_ref": spearman(k, reference),
                "matches_existing_absolute_pearson": bool(np.isclose(
                    pearson(k, absolute), old_arc["pearson"]["r"], rtol=0, atol=1e-12)),
                "matches_existing_absolute_spearman": bool(np.isclose(
                    spearman(k, absolute), old_arc["spearman"]["r"], rtol=0, atol=1e-12)),
            }
            if not (invariant["matches_existing_absolute_pearson"] and invariant["matches_existing_absolute_spearman"]):
                raise RuntimeError(f"{group}/{delta_name} 与既有绝对κ_ref相关不一致")
            group_result["delta_variants"][delta_name] = {
                "delta_m": old_kappa_stats["delta"][
                    "reference_window" if delta_name == "reference_window_delta" else "full_median"
                ]["median_m"],
                "ratio": {
                    "selection": "在本组band有效帧内仅保留Δκ_ref>1 m^-1；保留κ原始符号",
                    **ratio,
                    "median_bootstrap": interval(boot[delta_name]["ratio_median"]),
                    "q1_bootstrap": interval(boot[delta_name]["ratio_q1"]),
                    "q3_bootstrap": interval(boot[delta_name]["ratio_q3"]),
                    "iqr_bootstrap": interval(boot[delta_name]["ratio_iqr"]),
                },
                "ols_band_kappa_on_delta_kappa_ref": {
                    "selection": "本组全部band有效帧；不使用Δκ_ref>1阈值",
                    "equation": "band_kappa = slope*Δκ_ref + intercept",
                    "n": int(len(selected)), "slope": slope, "intercept_m^-1": intercept,
                    "slope_bootstrap": interval(boot[delta_name]["slope"]),
                    "intercept_bootstrap": interval(boot[delta_name]["intercept"]),
                },
                "constant_offset_correlation_invariance_check": invariant,
            }
        output["groups"][group] = group_result
    output["rng_state_after_kappa"] = None  # 状态不序列化；顺序由bootstrap元数据固定
    # 将同一生成器交给后续θ/β统计，避免重设种子造成隐含的重采样复用。
    output["_rng"] = rng
    return output


def bootstrap_theta_beta(frame: pd.DataFrame, included: np.ndarray,
                         group_masks: dict, fk_values: dict, rng) -> dict:
    t = frame["t"].to_numpy(float)
    output = {"groups": {}}
    pair_definitions = {
        "theta_new": ("theta", "new_twist_over_d_rad_per_m"),
        "theta_old": ("theta", "old_twist_delta_over_d_rad_per_m"),
        "beta_new_signed_y": ("beta", "new_shear_y_over_d"),
        "beta_old_unsigned": ("beta", "old_shear_over_d"),
    }
    for group in GROUP_ORDER:
        output["groups"][group] = {}
        for prefix in ("band", "all"):
            fit = frame[f"{prefix}_fit_success"].to_numpy(bool)
            descriptor = {name: frame[f"{prefix}_{name}"].to_numpy(float) for name in ("theta", "beta")}
            valid = group_masks[group] & included & fit
            for value in descriptor.values():
                valid &= np.isfinite(value)
            for reference in fk_values.values():
                if np.asarray(reference).shape == (608,):
                    valid &= np.isfinite(reference)
            selected = np.flatnonzero(valid)
            blocks = make_blocks(selected, t)
            if len(blocks) < 2:
                raise RuntimeError(f"{group}/{prefix} 的θ/β bootstrap块不足")
            boot = {
                name: {"pearson": np.full(BOOTSTRAP_COUNT, np.nan),
                       "spearman": np.full(BOOTSTRAP_COUNT, np.nan)}
                for name in pair_definitions
            }
            for replicate in range(BOOTSTRAP_COUNT):
                draw = rng.integers(0, len(blocks), size=len(blocks))
                sample = np.concatenate([blocks[block] for block in draw])
                for name, (visual_name, fk_name) in pair_definitions.items():
                    x = descriptor[visual_name][sample]
                    y = fk_values[fk_name][sample]
                    boot[name]["pearson"][replicate] = pearson(x, y)
                    boot[name]["spearman"][replicate] = spearman(x, y)
            result = {
                "n": int(len(selected)), "n_nonempty_1s_blocks": len(blocks),
                "block_sizes": [int(len(block)) for block in blocks],
            }
            for name, (visual_name, fk_name) in pair_definitions.items():
                result[name] = {
                    "visual": f"{prefix}_{visual_name}", "fk_reference": fk_name,
                    **correlation_result(
                        descriptor[visual_name][selected], fk_values[fk_name][selected],
                        boot[name]["pearson"], boot[name]["spearman"]),
                }
            output["groups"][group][prefix] = result
    return output


def equivalent_branch_unwrap(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """仅为诊断选择等价φ+2πk*axis；不改写用户指定的主值φ统计。"""
    result = np.empty_like(phi)
    branch_k = np.zeros(len(phi), dtype=int)
    result[0] = phi[0]
    for index in range(1, len(phi)):
        norm = np.linalg.norm(phi[index])
        if norm < 1e-12:
            result[index] = phi[index]
            continue
        axis = phi[index] / norm
        candidates = [phi[index] + 2.0 * np.pi * k * axis for k in range(-3, 4)]
        distances = [np.linalg.norm(candidate - result[index - 1]) for candidate in candidates]
        choice = int(np.argmin(distances))
        branch_k[index] = choice - 3
        result[index] = candidates[choice]
    return result, branch_k


def export_rotation_diagnostics(output: Path, episode: Path, frame: pd.DataFrame,
                                values: dict) -> dict:
    directory = output / "diagnostics"
    directory.mkdir()
    t = frame["t"].to_numpy(float)
    idx = frame["idx"].to_numpy(int)
    phi = values["phi_principal_right_local_rad"]
    delta_r = values["delta_rotation_matrix"]
    r_rel, r_l, r_r = values["r_rel"], values["r_l"], values["r_r"]
    phi_continuous, branch_k = equivalent_branch_unwrap(phi)
    psi_continuous = np.degrees(np.einsum(
        "ni,ni->n", np.einsum("nij,nj->ni", r_r, phi_continuous),
        # 与主计算完全相同的a(t)，这里由右掌局部q恢复torso方向。
        np.einsum("nij,nj->ni", r_r, values["q_right_palm_m"]) / values["fk_d_m"][:, None],
    ))
    old_deg = values["old_twist_delta_deg"]
    new_deg = values["new_twist_psi_deg"]
    principal_angle = np.degrees(np.linalg.norm(phi, axis=1))
    n = len(idx)
    left_step = np.full(n, np.nan)
    right_step = np.full(n, np.nan)
    rel_step = np.full(n, np.nan)
    left_step[1:] = np.degrees(rotation_angle_batch(r_l[:-1].transpose(0, 2, 1) @ r_l[1:]))
    right_step[1:] = np.degrees(rotation_angle_batch(r_r[:-1].transpose(0, 2, 1) @ r_r[1:]))
    rel_step[1:] = np.degrees(rotation_angle_batch(r_rel[:-1].transpose(0, 2, 1) @ r_rel[1:]))
    continuity = pd.DataFrame({
        "previous_idx": np.r_[-1, idx[:-1]], "idx": idx,
        "previous_t_s": np.r_[np.nan, t[:-1]], "t_s": t,
        "old_twist_delta_deg": old_deg, "old_adjacent_change_deg": np.r_[np.nan, np.diff(old_deg)],
        "new_psi_deg": new_deg, "new_adjacent_change_deg": np.r_[np.nan, np.diff(new_deg)],
        "principal_delta_R_angle_deg": principal_angle,
        "principal_phi_x_rad": phi[:, 0], "principal_phi_y_rad": phi[:, 1], "principal_phi_z_rad": phi[:, 2],
        "equivalent_unwrap_k": branch_k,
        "equivalent_branch_changed_from_previous": np.r_[False, branch_k[1:] != branch_k[:-1]],
        "branch_continuous_psi_deg_diagnostic_only": psi_continuous,
        "branch_continuous_adjacent_change_deg": np.r_[np.nan, np.diff(psi_continuous)],
        "left_palm_adjacent_geodesic_deg": left_step,
        "right_palm_adjacent_geodesic_deg": right_step,
        "R_rel_adjacent_geodesic_deg": rel_step,
    })
    continuity.to_csv(directory / "rotation_continuity_all_adjacent.csv", index=False, encoding="utf-8-sig")
    old_jump = np.abs(np.diff(old_deg)) > JUMP_DEG
    new_jump = np.abs(np.diff(new_deg)) > JUMP_DEG
    jumps = np.flatnonzero(old_jump | new_jump) + 1
    jump_table = continuity.iloc[jumps].copy()
    jump_table.insert(0, "old_jump_gt20deg", old_jump[jumps - 1])
    jump_table.insert(1, "new_jump_gt20deg", new_jump[jumps - 1])
    jump_table["principal_branch_flip_signature"] = (
        (principal_angle[jumps - 1] + principal_angle[jumps] > 350.0)
        & (np.linalg.norm(phi[jumps - 1] + phi[jumps], axis=1)
           < np.linalg.norm(phi[jumps - 1] - phi[jumps], axis=1))
    )
    jump_table.to_csv(directory / "angle_jumps_gt20deg.csv", index=False, encoding="utf-8-sig")
    rgb_dir = directory / "angle_rgb_pairs"
    rgb_dir.mkdir()
    old_peak = int(np.argmax(np.abs(np.diff(old_deg))) + 1)
    new_peak = int(np.argmax(np.abs(np.diff(new_deg))) + 1)
    # 有阈值跳变时逐对导出；没有时仍抽取旧/新各自最大相邻变化作RGB核查。
    rgb_pairs = jumps.tolist() if len(jumps) else sorted({old_peak, new_peak})
    manifest = []
    for current in rgb_pairs:
        previous = current - 1
        images = []
        for index in (previous, current):
            path = episode / "colors" / f"{index:06d}_color_0.jpg"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"无法读取跳变RGB: {path}")
            images.append(image)
        pair = np.concatenate(images, axis=1)
        cv2.rectangle(pair, (0, 0), (pair.shape[1], 64), (20, 20, 20), -1)
        for column, index in enumerate((previous, current)):
            text = (f"idx{index}  t={t[index]:.6f}s  old={old_deg[index]:.3f}deg  "
                    f"new={new_deg[index]:.3f}deg  Log={principal_angle[index]:.3f}deg")
            cv2.putText(pair, text, (12 + column * images[0].shape[1], 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(pair, f"change: old={old_deg[current]-old_deg[previous]:+.3f}deg  "
                          f"new={new_deg[current]-new_deg[previous]:+.3f}deg  "
                          f"Rrel step={rel_step[current]:.3f}deg  unwrap k {branch_k[previous]}->{branch_k[current]}",
                    (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
        filename = f"idx_{previous:04d}_to_{current:04d}.jpg"
        if not cv2.imwrite(str(rgb_dir / filename), pair, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"无法写入跳变RGB对照: {filename}")
        manifest.append({
            "previous_idx": int(previous), "current_idx": int(current),
            "previous_t_s": float(t[previous]), "current_t_s": float(t[current]),
            "old_change_deg": float(old_deg[current] - old_deg[previous]),
            "new_change_deg": float(new_deg[current] - new_deg[previous]),
            "R_rel_adjacent_geodesic_deg": float(rel_step[current]),
            "equivalent_unwrap_k_previous": int(branch_k[previous]),
            "equivalent_unwrap_k_current": int(branch_k[current]),
            "file": f"angle_rgb_pairs/{filename}",
            "selection_reason": "相邻角变化>20°" if current in jumps else (
                "旧扭转差最大相邻变化" if current == old_peak else "新ψ最大相邻变化"
            ),
            "rgb_source_files": [
                str(episode / "colors" / f"{index:06d}_color_0.jpg") for index in (previous, current)
            ],
        })
    write_json(directory / "angle_rgb_manifest.json", manifest)
    return {
        "jump_threshold_deg": JUMP_DEG,
        "old_jump_count": int(old_jump.sum()), "new_jump_count": int(new_jump.sum()),
        "union_jump_pair_count": int(len(jumps)),
        "old_jump_current_indices": idx[1:][old_jump].astype(int).tolist(),
        "new_jump_current_indices": idx[1:][new_jump].astype(int).tolist(),
        "union_current_indices": idx[jumps].astype(int).tolist(),
        "principal_branch_flip_signature_indices": idx[jumps][jump_table["principal_branch_flip_signature"].to_numpy(bool)].astype(int).tolist(),
        "old_max_abs_adjacent_change": {
            "previous_idx": int(old_peak - 1), "current_idx": int(old_peak),
            "signed_change_deg": float(old_deg[old_peak] - old_deg[old_peak - 1]),
        },
        "new_max_abs_adjacent_change": {
            "previous_idx": int(new_peak - 1), "current_idx": int(new_peak),
            "signed_change_deg": float(new_deg[new_peak] - new_deg[new_peak - 1]),
        },
        "principal_delta_R_angle_range_deg": [float(principal_angle.min()), float(principal_angle.max())],
        "equivalent_unwrap_nonzero_k_frame_count": int(np.count_nonzero(branch_k)),
        "equivalent_branch_change_count": int(np.count_nonzero(branch_k[1:] != branch_k[:-1])),
        "R_rel_max_adjacent_geodesic": {
            "previous_idx": int(np.nanargmax(rel_step) - 1), "current_idx": int(np.nanargmax(rel_step)),
            "angle_deg": float(np.nanmax(rel_step)),
        },
        "angle_rgb_pair_count": len(manifest),
        "angle_rgb_selection": "阈值跳变并集；若为空，则旧扭转差与新ψ各自最大相邻变化各一对（去重）",
        "equivalent_branch_unwrap": "仅诊断：从idx0主值φ开始，在φ+2πk axis (k=-3..3)中选与前一连续分支欧氏距离最近者；主统计始终使用主值φ",
        "causal_note": "超过20°不自动等于卷绕；需结合R_rel测地步长、左右掌测地步长、主值分支与RGB对照。",
    }


def configure_matplotlib(font_path: Path | None = None) -> None:
    if font_path is None:
        font_path = Path(font_manager.findfont("Noto Sans CJK JP", fallback_to_default=False))
    font_manager.fontManager.addfont(font_path)
    font_name = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font_name, "DejaVu Sans"],
        "axes.unicode_minus": False, "text.color": INK,
        "axes.labelcolor": SECONDARY, "xtick.color": MUTED, "ytick.color": MUTED,
    })


def style_axis(axis, ylabel: str) -> None:
    axis.set_facecolor(SURFACE)
    axis.grid(True, color=GRID, linewidth=0.5, linestyle="-")
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(AXIS)
    axis.spines[["left", "bottom"]].set_linewidth(0.6)
    axis.set_ylabel(ylabel, color=SECONDARY)
    axis.margins(x=0.01)


def add_context(axis, t: np.ndarray, idx: np.ndarray) -> None:
    axis.axvspan(t[500], t[-1], color="#f0efec", zorder=0)
    axis.axvline(t[REFERENCE_IDX], color=MUTED, linewidth=0.7, zorder=1)
    axis.axvline(t[480], color=MUTED, linewidth=0.7, zorder=1)


def export_plots(output: Path, frame: pd.DataFrame, values: dict,
                 rotation: dict, font_path: Path | None = None) -> None:
    configure_matplotlib(font_path)
    t = frame["t"].to_numpy(float)
    idx = frame["idx"].to_numpy(int)
    old = values["old_twist_delta_deg"]
    new = values["new_twist_psi_deg"]
    principal = np.degrees(np.linalg.norm(values["phi_principal_right_local_rad"], axis=1))
    old_jumps = np.flatnonzero(np.abs(np.diff(old)) > JUMP_DEG) + 1
    new_jumps = np.flatnonzero(np.abs(np.diff(new)) > JUMP_DEG) + 1
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10), sharex=True, facecolor=SURFACE)
    for axis in axes:
        add_context(axis, t, idx)
    style_axis(axes[0], "旧扭转差（°）")
    axes[0].plot(t, old, color=COLORS["blue"], linewidth=1.4, label="旧：固定轴扭转角−idx158")
    axes[0].scatter(t[old_jumps], old[old_jumps], s=34, marker="x", linewidths=1.5,
                    color=COLORS["orange"], label=f"相邻变化>20°（{len(old_jumps)}处）")
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=SECONDARY)
    style_axis(axes[1], "新 ψ（°）")
    axes[1].plot(t, new, color=COLORS["blue"], linewidth=1.4, label="新：R_R·Log(ΔR) 投影到a(t)")
    axes[1].scatter(t[new_jumps], new[new_jumps], s=34, marker="x", linewidths=1.5,
                    color=COLORS["orange"], label=f"相邻变化>20°（{len(new_jumps)}处）")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=SECONDARY)
    style_axis(axes[2], "角度（°）")
    axes[2].plot(t, principal, color=COLORS["blue"], linewidth=1.4, label="||Log(ΔR)|| 主值角")
    axes[2].set_xlabel("真实相机源时间 t（s）")
    axes[2].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=SECONDARY)
    fig.suptitle("新旧扭转参考量与主值Log诊断（非论文终图）", x=0.07, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.07, 0.012,
             "灰底：idx500–607排除；竖线：idx158参考、idx480最后活动锚点。跳变逐对数值见rotation_continuity_all_adjacent.csv与angle_jumps_gt20deg.csv。",
             color=SECONDARY, fontsize=9)
    fig.tight_layout(rect=[0.03, 0.04, 0.78, 0.96], h_pad=1.2)
    fig.savefig(output / "diagnostics" / "twist_reference_diagnostic.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.2), sharex=True, facecolor=SURFACE)
    for axis in axes:
        add_context(axis, t, idx)
    style_axis(axes[0], "无符号剪切 / d")
    axes[0].plot(t, values["old_shear_over_d"], color=COLORS["blue"], linewidth=1.4,
                 label="旧：固定轴垂直偏移模长/d")
    axes[0].plot(t, values["new_shear_over_d"], color=COLORS["orange"], linewidth=1.4,
                 label="新：Δq侧向模长/d")
    axes[0].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=SECONDARY)
    style_axis(axes[1], "新有符号剪切 / d")
    axes[1].plot(t, values["new_shear_y_over_d"], color=COLORS["blue"], linewidth=1.4,
                 label="e_y分量/d（预定用于β相关）")
    axes[1].plot(t, values["new_shear_z_over_d"], color=COLORS["orange"], linewidth=1.4,
                 label="e_z=q_hat×e_y分量/d（同时导出）")
    axes[1].set_xlabel("真实相机源时间 t（s）")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=SECONDARY)
    fig.suptitle("新旧剪切参考量诊断（非论文终图）", x=0.07, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.07, 0.012, "全部数值见figure_export/timeseries.csv；未平滑、未按相关结果选择方向。", color=SECONDARY, fontsize=9)
    fig.tight_layout(rect=[0.03, 0.045, 0.78, 0.95], h_pad=1.2)
    fig.savefig(output / "diagnostics" / "shear_reference_diagnostic.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def export_keyframes(main_dir: Path, output: Path) -> list[dict]:
    source_root = main_dir / "keyframes"
    target_root = output / "figure_export" / "keyframes"
    target_root.mkdir(parents=True)
    old_manifest = {int(item["record_idx"]): item for item in json.loads((source_root / "manifest.json").read_text(encoding="utf-8"))}
    new_manifest = []
    for index in (103, 158, 185, 211):
        source = source_root / f"idx_{index:04d}"
        target = target_root / f"idx_{index:04d}"
        target.mkdir()
        files = ["rgb.png", "tracking_points.csv", "anchors.json"]
        if index == REFERENCE_IDX:
            files.append("sam_mask.png")
        for name in files:
            shutil.copy2(source / name, target / name)
        points = pd.read_csv(target / "tracking_points.csv")
        required = {"point_id", "x_px", "y_px", "model_visibility", "group", "depth_valid", "valid_for_descriptor"}
        if len(points) != 100 or not required.issubset(points.columns):
            raise RuntimeError(f"idx{index} 关键帧点表不符合100点及字段要求")
        anchors = json.loads((target / "anchors.json").read_text(encoding="utf-8"))
        item = {
            **old_manifest[index],
            "selection_reason": "本次figure_export用户指定",
            "source_keyframe_directory": str(source),
            "files_sha256": {name: sha256(target / name) for name in files},
            "tracking_point_count": 100,
            "overlay_not_copied": True,
            "anchors": anchors,
        }
        item.pop("overlay_file", None)
        new_manifest.append(item)
    write_json(target_root / "manifest.json", new_manifest)
    return new_manifest


def export_timeseries(main: pd.DataFrame, kappa: pd.DataFrame, values: dict,
                      output: Path) -> pd.DataFrame:
    result = pd.DataFrame({
        "t": main["t"], "idx": main["idx"],
        "analysis_included": main["analysis_included"],
        "analysis_excluded": ~main["analysis_included"].to_numpy(bool),
        "analysis_valid_both": main["analysis_included"].to_numpy(bool) & main["fit_success_both"].to_numpy(bool),
        "exclusion_reason": main["exclusion_reason"].fillna(""),
        "fit_success_both": main["fit_success_both"],
    })
    for prefix in ("band", "all"):
        for name in ("alpha", "kappa", "theta", "beta"):
            result[f"{prefix}_{name}"] = main[f"{prefix}_{name}"]
        result[f"{prefix}_fit_success"] = main[f"{prefix}_fit_success"]
        result[f"{prefix}_invalid_reason"] = main[f"{prefix}_invalid_reason"].fillna("")
    result["fk_relative_extension"] = main["fk_relative_extension"]
    result["fk_d_m"] = main["fk_d_m"]
    result["d_grip_m"] = kappa["d_grip"]
    result["d_grip_full_median_m"] = kappa["d_grip_full_median"]
    result["kappa_ref_m^-1"] = kappa["kappa_ref"]
    result["delta_kappa_ref_m^-1"] = kappa["kappa_ref"] - kappa.loc[REFERENCE_IDX, "kappa_ref"]
    result["kappa_ref_full_median_m^-1"] = kappa["kappa_ref_full_median"]
    result["delta_kappa_ref_full_median_m^-1"] = kappa["kappa_ref_full_median"] - kappa.loc[REFERENCE_IDX, "kappa_ref_full_median"]
    for name in (
        "new_twist_psi_rad", "new_twist_psi_deg", "new_twist_over_d_rad_per_m",
        "new_shear_m", "new_shear_over_d", "new_shear_y_m", "new_shear_y_over_d",
        "new_shear_z_m", "new_shear_z_over_d", "old_twist_raw_rad", "old_twist_delta_deg",
        "old_twist_delta_over_d_rad_per_m", "old_shear_over_d",
    ):
        result[name] = values[name]
    result["old_fk_relative_twist_delta_deg_for_low_twist_group"] = main["fk_relative_twist_delta_deg"]
    result.to_csv(output / "figure_export" / "timeseries.csv", index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    return result


def compact_correlation(item: dict) -> dict:
    return {
        "n": item["n"],
        "pearson_r": item["pearson"]["r"],
        "pearson_ci95": [item["pearson"]["ci95_low"], item["pearson"]["ci95_high"]],
        "spearman_rho": item["spearman"]["rho"],
        "spearman_ci95": [item["spearman"]["ci95_low"], item["spearman"]["ci95_high"]],
    }


def make_readme(stats: dict) -> str:
    lines = [
        f"<!-- {stats['created']} 新建Δκ_ref、新FK参考量统计与导出；上游目录只读。 -->",
        "# dual1214_ep0001：Δκ_ref、新 FK 参考量与 figure_export",
        "",
        "本目录只汇报数值、定义与诊断依据，不判定验证成功或失败，不包含最终论文图。所有已有主分析、κ分析、FK、标注和RGB-D目录均未覆盖。",
        "",
        "## 1. 固定口径",
        "",
        "- 608帧，参考idx158；`band`为idx158固定的33点受力带，`all`为100点。零滞后，不平滑、不补深度、不插值原始深度、不剔除离群点。",
        "- 排除idx500–607（含端点），原因：人工判定释放段（保守取500，手部指令仍为非零）。",
        "- idx481–499不在该排除段内，但超出最后活动锚点idx480，按真实源时间不外插，因此没有有效视觉描述子；`analysis_included=True`不等于描述子拟合有效。",
        "- 三组：`all_valid`、`droop_idx132_264`、`low_twist_abs_lt15deg`。低扭转仍用旧字段`|fk_relative_twist_delta_deg|<15°`，是全时段事后子集，不与下垂段取交集。",
        "- 从κ_ref减去同一常数得到Δκ_ref，不改变Pearson或Spearman；脚本逐组做了数值一致性核对。",
        "",
        "### κ",
        "",
        "- 两种Δ分别计算`Δκ_ref(t)=κ_ref(t)-κ_ref(idx158)`；主Δ和全程中位数Δ不相互替换。",
        "- 只对`band_kappa`报告`band_kappa/Δκ_ref`；比值仅在本组有效帧中取`Δκ_ref>1 m^-1`，IQR=Q3−Q1。",
        "- OLS为`band_kappa=slope*Δκ_ref+intercept`，使用本组全部band有效帧，不套用比值的>1阈值。",
        "",
        "### 新 FK 扭转与剪切",
        "",
        "```text",
        "a(t)=normalize(p_L(t)-p_R(t))",
        "R_rel(t)=R_R(t)^T R_L(t)",
        "ΔR(t)=R_rel(158)^T R_rel(t)",
        "φ(t)=Log(ΔR(t))  （主值旋转矢量）",
        "ψ(t)=[R_R(t)φ(t)]·a(t)",
        "新θ参考=ψ(t)/d(t)",
        "q(t)=R_R(t)^T[p_L(t)-p_R(t)]",
        "Δq(t)=q(t)-q(158)",
        "lateral=Δq-[Δq·q_hat]q_hat, q_hat=q(158)/||q(158)||",
        "新β无符号参考=||lateral||/d(t)",
        "e_y=normalize(local_y-[local_y·q_hat]q_hat), local_y=[0,1,0]",
        "e_z=q_hat×e_y",
        "新β有符号相关参考=(lateral·e_y)/d(t)",
        "```",
        "",
        "β相关方向在看到新统计结果前固定为`e_y`：它继承URDF右掌局部+y在`q(158)`垂面的投影；`e_z`仅补全右手正交基并同时导出。没有按相关高低选方向。相机—机器人外参未验证，因此不宣称该符号已与视觉β完成物理配准。",
        "",
        "## 2. Bootstrap",
        "",
        "- 每个统计量5000次，NumPy PCG64，seed=20261214；真实源时间`floor(t/1s)`非重叠块，先筛选组与拟合有效性，再对非空秒块有放回抽样，块内配对观测一起保留。",
        "- 区间为5000次统计量的2.5%/97.5%百分位。Spearman每次重算平均秩；回归每次重新估计斜率和截距；比值每次在重采样后的样本内重新应用`Δκ_ref>1`。",
        "- 两种Δ共用同一次κ块抽样；新旧θ/β共用同一次相应点集块抽样。RNG顺序：先κ三组，再θ/β三组、每组band后all。L、Δ、锚点、点集、分组与时间窗固定不重采样。",
        "- 下垂段κ–FK伸缩量结果直接保留既有κ分析的点估计和区间，并核对点估计；没有为凑一致而改随机调用顺序。",
        "",
        "## 3. figure_export 文件",
        "",
        "### `timeseries.csv`",
        "",
        "608行，UTF-8 BOM。空数值表示无效/不可用，布尔与原因列保留区分。",
        "",
        "| 字段 | 含义/单位 |",
        "|---|---|",
        "| `t`, `idx` | 真实相机源时间（s）、原始记录索引 |",
        "| `analysis_included`, `analysis_excluded` | 是否未被用户排除段排除；不代表拟合成功 |",
        "| `analysis_valid_both` | 未排除且band/all均拟合成功 |",
        "| `band/all_alpha,kappa,theta,beta` | 视觉描述子；α/β无量纲，κ/θ单位m^-1 |",
        "| `band/all_fit_success`, `*_invalid_reason` | 各点集拟合状态及失败原因 |",
        "| `fk_relative_extension` | `(d(t)-d(158))/d(158)`，无量纲 |",
        "| `fk_d_m`, `d_grip_m`, `d_grip_full_median_m` | FK掌心距离及两种Δ下布侧弦长估计，m |",
        "| `kappa_ref_m^-1`, `delta_kappa_ref_m^-1` | 主Δ绝对圆弧曲率及相对idx158变化，m^-1 |",
        "| `*_full_median_m^-1` | 全程中位数Δ的对应曲率量，m^-1 |",
        "| `new_twist_psi_rad/deg` | 新扭转ψ，rad或° |",
        "| `new_twist_over_d_rad_per_m` | 新θ参考ψ/d，rad/m |",
        "| `new_shear_m`, `new_shear_over_d` | 新侧向模长（m）及除以d（无量纲） |",
        "| `new_shear_y/z_m`, `new_shear_y/z_over_d` | 两个右掌垂直方向有符号分量（m）及除以d |",
        "| `old_*` | 旧扭转/剪切参考量及低扭转分组字段，供对照 |",
        "",
        "### `keyframes/`",
        "",
        "包含idx103、158、185、211。每帧`rgb.png`、`tracking_points.csv`（100点二维像素、模型可见性、深度有效性、descriptor有效性、force_band/droop分组、位掩码）和`anchors.json`（两个布侧锚点像素及深度有效性）；仅idx158附`sam_mask.png`，其他帧不冒用参考掩码。",
        "",
        "### `stats.json`",
        "",
        "保存全部κ比值/回归及区间、新旧θ/β三组相关及区间、下垂段κ–FK伸缩量核对、输入SHA256、逐点来源统计与跳变清单。",
        "",
        "## 4. 角度诊断",
        "",
        "`diagnostics/twist_reference_diagnostic.png`与`shear_reference_diagnostic.png`仅为诊断图；`timeseries.csv`和`rotation_continuity_all_adjacent.csv`是表数据对应。超过20°的并集逐对列于`angle_jumps_gt20deg.csv`，RGB对照在`angle_rgb_pairs/`；若无阈值跳变，仍导出旧/新各自最大相邻变化各一对。",
        "",
        "等价连续Log分支只用于卷绕诊断，主统计始终按用户定义使用主值φ。超过20°不自动等于卷绕，需同时检查R_rel和左右掌的相邻测地步长及RGB。",
        "",
        "## 5. 锚点来源与限制",
        "",
        f"- 活动锚点18帧；帧级用户确认15帧，逐点混合复核3帧（idx300/340/365）。36个活动点中：用户修正2点，用户确认助手建议2点，助手视觉标注且未单独用户确认2点（idx300 R、idx365 L），其余30点为用户确认状态。",
        "- idx500、515、532、560、607旧锚点归档且不参与分析；最终四点及逐点来源完整保存在上游标注和`stats.json`。",
        "- FK来自URDF和实测臂关节角，不是独立实测手掌位姿；布侧锚点是视觉估计，不是FK。",
        "- 圆弧模型不是独立物理曲率真值；三组不是独立重复实验。所有结果只用于汇报关联与模型对照。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="冻结定义下计算Δκ_ref、新FK参考量并导出，不覆盖上游")
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--kappa-dir", type=Path, required=True)
    parser.add_argument("--fk-dir", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font-path", type=Path, default=None,
                        help="中文诊断图字体；缺省时从 Matplotlib 字体库查找 Noto Sans CJK JP")
    args = parser.parse_args()
    main_dir, kappa_dir, fk_dir, episode = (
        args.main_dir.resolve(), args.kappa_dir.resolve(), args.fk_dir.resolve(), args.episode.resolve()
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "figure_export").mkdir()
    created = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    main_csv = main_dir / "descriptor_vs_fk.csv"
    kappa_csv = kappa_dir / "kappa_timeseries.csv"
    kappa_stats_path = kappa_dir / "kappa_stats.json"
    fk_path = fk_dir / "fk_hand_poses.npz"
    config_path = main_dir / "analysis_config.json"
    annotation_path = Path(json.loads(config_path.read_text(encoding="utf-8"))["annotations"])
    frame = pd.read_csv(main_csv)
    kappa = pd.read_csv(kappa_csv)
    old_kappa_stats = json.loads(kappa_stats_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    if len(frame) != 608 or not np.array_equal(frame["idx"].to_numpy(int), np.arange(608)):
        raise RuntimeError("主表不是idx0–607")
    if not np.array_equal(kappa["idx"].to_numpy(int), frame["idx"].to_numpy(int)):
        raise RuntimeError("κ表与主表idx不一致")
    if not np.allclose(kappa["t"].to_numpy(float), frame["t"].to_numpy(float), rtol=0, atol=1e-12):
        raise RuntimeError("κ表与主表真实时间不一致")
    if sha256(main_csv) != old_kappa_stats["input"]["descriptor_vs_fk_sha256"]:
        raise RuntimeError("主表SHA256与既有κ分析记录不一致")
    if original_sha256(annotation_path) != config["annotations_sha256"]:
        raise RuntimeError("最终标注SHA256与主分析配置不一致")
    with np.load(fk_path, allow_pickle=False) as fk:
        if len(fk["source_time_s"]) != 608:
            raise RuntimeError("FK不是608帧")
        if not np.allclose(fk["source_time_s"], frame["t"].to_numpy(float), rtol=0, atol=1e-12):
            raise RuntimeError("FK与主表真实时间不一致")
        if int(fk["reference_frame_index"]) != REFERENCE_IDX:
            raise RuntimeError("FK参考帧不是158")
        fk_values, fk_definitions = compute_new_fk_references(fk, frame)

    included = frame["analysis_included"].to_numpy(bool)
    exclusion = config["analysis_exclusion"]
    excluded = (frame["idx"].to_numpy(int) >= exclusion["start_record_idx"]) & (frame["idx"].to_numpy(int) <= exclusion["end_record_idx"])
    if not np.array_equal(included, ~excluded):
        raise RuntimeError("主表排除标记与配置不一致")
    group_masks = {
        "all_valid": np.ones(608, dtype=bool),
        "droop_idx132_264": frame["idx"].between(DROOP_START, DROOP_END).to_numpy(bool),
        "low_twist_abs_lt15deg": np.abs(frame["fk_relative_twist_delta_deg"].to_numpy(float)) < LOW_TWIST_DEG,
    }
    absolute_refs = {
        "reference_window_delta": kappa["kappa_ref"].to_numpy(float),
        "full_median_delta": kappa["kappa_ref_full_median"].to_numpy(float),
    }
    delta_refs = {name: values - values[REFERENCE_IDX] for name, values in absolute_refs.items()}

    kappa_results = bootstrap_kappa(frame, included, group_masks, delta_refs, absolute_refs, old_kappa_stats)
    rng = kappa_results.pop("_rng")
    kappa_results.pop("rng_state_after_kappa")
    theta_beta_results = bootstrap_theta_beta(frame, included, group_masks, fk_values, rng)

    droop_extension = {}
    for prefix in ("band", "all"):
        old = old_kappa_stats["groups"]["droop_idx132_264"][prefix]["direction_vs_fk_relative_extension"]
        valid = group_masks["droop_idx132_264"] & included & frame[f"{prefix}_fit_success"].to_numpy(bool)
        k = frame[f"{prefix}_kappa"].to_numpy(float)
        e = frame["fk_relative_extension"].to_numpy(float)
        valid &= np.isfinite(k) & np.isfinite(e)
        observed_p, observed_s = pearson(k[valid], e[valid]), spearman(k[valid], e[valid])
        if not (np.isclose(observed_p, old["pearson"]["r"], rtol=0, atol=1e-12)
                and np.isclose(observed_s, old["spearman"]["r"], rtol=0, atol=1e-12)):
            raise RuntimeError(f"下垂段{prefix} κ–FK伸缩量点估计与既有结果不一致")
        droop_extension[prefix] = {
            **old, "source": str(kappa_stats_path),
            "point_estimates_recomputed_and_matched": True,
            "ci_provenance": "原样保留既有5000次1秒块bootstrap区间",
        }

    rotation_summary = export_rotation_diagnostics(output, episode, frame, fk_values)
    export_plots(output, frame, fk_values, rotation_summary, args.font_path)
    export_timeseries(frame, kappa, fk_values, output)
    keyframes = export_keyframes(main_dir, output)

    frame_origin_counts = Counter(str(item.get("origin")) for item in annotations["grasp_keyframes"])
    point_origin_counts = Counter(
        str(point.get("origin")) for item in annotations["grasp_keyframes"]
        for point in item["point_provenance"].values()
    )
    point_status_counts = Counter(
        str(point.get("review_status")) for item in annotations["grasp_keyframes"]
        for point in item["point_provenance"].values()
    )
    stats = {
        "status": "frozen_delta_kappa_and_new_fk_reference_analysis_complete",
        "created": created,
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "inputs": {
            "main_dir": str(main_dir), "main_csv": str(main_csv), "main_csv_sha256": sha256(main_csv),
            "main_config": str(config_path), "main_config_sha256": sha256(config_path),
            "kappa_dir": str(kappa_dir), "kappa_timeseries": str(kappa_csv), "kappa_timeseries_sha256": sha256(kappa_csv),
            "kappa_stats": str(kappa_stats_path), "kappa_stats_sha256": sha256(kappa_stats_path),
            "fk_npz": str(fk_path), "fk_npz_sha256": sha256(fk_path),
            "annotations": str(annotation_path), "annotations_sha256": sha256(annotation_path),
            "episode": str(episode),
        },
        "reference_idx": REFERENCE_IDX,
        "exclusion": exclusion,
        "beyond_active_anchor": {
            "last_active_anchor_idx": config["active_anchor_last_record_idx"],
            "rule": config["beyond_active_anchor_range_rule"],
            "idx481_499": "未被500–607排除段覆盖，但超出锚点范围且不外插，无有效视觉描述子",
        },
        "groups": {
            "all_valid": "未排除、相应点集fit_success且配对变量有限",
            "droop_idx132_264": "all_valid & 132<=idx<=264",
            "low_twist_abs_lt15deg": "all_valid & abs(old fk_relative_twist_delta_deg)<15；全时段，不与下垂段取交集",
        },
        "bootstrap": {
            "resamples": BOOTSTRAP_COUNT, "seed": BOOTSTRAP_SEED, "generator": "numpy.random.default_rng(PCG64)",
            "block": "floor(real source t/1s)，先筛选再抽非空块，有放回，块内所有配对保留",
            "interval": "2.5%,97.5%百分位；线性percentile",
            "rng_call_order": "κ：all_valid,droop,low_twist；随后θ/β同三组、每组band,all。每次抽样两种Δ或新旧参考共用。",
            "ratio_rule_inside_bootstrap": "每个重采样内重新应用Δκ_ref>1；比值n可变化",
            "regression_rule": "本组全部有效帧；不应用Δκ_ref>1",
            "fixed": ["L=0.30m", "Δ", "anchors", "point sets", "group windows", "reference definitions"],
        },
        "fk_reference_definitions": fk_definitions,
        "kappa": {
            "constant_offset_note": "从κ_ref减去同一常数不改变Pearson/Spearman；比值和OLS截距不是相关，因此按新Δκ_ref重算。",
            **kappa_results,
        },
        "droop_kappa_vs_fk_relative_extension_crosscheck": droop_extension,
        "theta_beta_correlations": theta_beta_results,
        "rotation_diagnostics": rotation_summary,
        "annotation_provenance": {
            "active_anchor_frame_count": len(annotations["grasp_keyframes"]),
            "active_anchor_indices": [int(item["record_idx"]) for item in annotations["grasp_keyframes"]],
            "user_confirmed_frame_count": len(annotations["user_confirmed_frame_indices"]),
            "user_confirmed_frame_indices": annotations["user_confirmed_frame_indices"],
            "mixed_point_provenance_frame_indices": [300, 340, 365],
            "frame_origin_counts": dict(frame_origin_counts),
            "point_origin_counts": dict(point_origin_counts),
            "point_review_status_counts": dict(point_status_counts),
            "assistant_visual_not_individually_user_confirmed_points": [
                {"record_idx": 300, "side": "right"}, {"record_idx": 365, "side": "left"},
            ],
            "final_four_reviewed_point_records": annotations["user_corrected_point_records"],
            "unused_release_anchor_record_indices": [int(item["record_idx"]) for item in annotations["unused_release_anchor_records"]],
        },
        "keyframe_export": [
            {key: item[key] for key in ("record_idx", "source_time_s", "tracking_point_count", "sam_mask_available", "files_sha256")}
            for item in keyframes
        ],
        "no_final_paper_figures": True,
        "reporting_note": "只汇报结果和依据，不判定验证成功或失败。",
    }
    write_json(output / "figure_export" / "stats.json", stats)
    (output / "figure_export" / "README.md").write_text(make_readme(stats), encoding="utf-8")
    write_json(output / "run_summary.json", {
        "created": created, "output": str(output), "status": stats["status"],
        "script_sha256": stats["script_sha256"], "rotation_diagnostics": rotation_summary,
    })
    print(f"OUTPUT={output}")
    print(f"JUMPS={json.dumps(rotation_summary, ensure_ascii=False)}")
    for group in GROUP_ORDER:
        for delta_name in DELTA_ORDER:
            item = stats["kappa"]["groups"][group]["delta_variants"][delta_name]
            print(json.dumps({"section": "kappa", "group": group, "delta": delta_name,
                              "ratio": item["ratio"], "ols": item["ols_band_kappa_on_delta_kappa_ref"]}, ensure_ascii=False))
        for prefix in ("band", "all"):
            item = stats["theta_beta_correlations"]["groups"][group][prefix]
            for name in ("theta_new", "theta_old", "beta_new_signed_y", "beta_old_unsigned"):
                print(json.dumps({"section": "theta_beta", "group": group, "set": prefix,
                                  "pair": name, **compact_correlation(item[name])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
