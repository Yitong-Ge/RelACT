# 2026-12-15 17:25:03 预运行将剪切基列表内积改为np.dot，避免Python列表@运算类型错误；统计定义和RNG不变。
# 2026-12-15 17:22:24 新建dual1215 psi_fix事后修正真机只读计算；沿用冻结旧分组、theta、1秒块5000次bootstrap与seed，并仅报告剪切坐标代码事实。
"""在合成门条件通过后计算psi_fix、psi_chk对照、预定相关及偏相关；不改stage3。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from g1_fk_reference import (
    interval, make_blocks, pearson, rotation_log_batch, rotvec_to_rotation, spearman,
)
from g1_fk_diagnostics import new_fk_values


CODE_ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def numeric_column(rows: list[dict], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) if row[name] else np.nan for row in rows], float)


def selected_indices(rows: list[dict], group: str, point_set: str,
                     arrays: list[np.ndarray]) -> np.ndarray:
    valid = np.asarray([row["twist_group"] == group for row in rows], bool)
    if group == "all_valid":
        valid[:] = True
    valid &= np.asarray([row[f"{point_set}_fit_success"] == "True" for row in rows], bool)
    for array in arrays:
        valid &= np.isfinite(array)
    return np.flatnonzero(valid)


def residualize(values: np.ndarray, covariate: np.ndarray) -> np.ndarray | None:
    values = np.asarray(values, float)
    covariate = np.asarray(covariate, float)
    if len(values) < 4:
        return None
    design = np.column_stack([np.ones(len(values)), covariate])
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank < 2:
        return None
    return values - design @ coefficients


def partial_pearson(x: np.ndarray, y: np.ndarray, covariate: np.ndarray) -> float:
    x_residual = residualize(x, covariate)
    y_residual = residualize(y, covariate)
    if x_residual is None or y_residual is None:
        return float("nan")
    return pearson(x_residual, y_residual)


def bootstrap_statistic(selected: np.ndarray, times: np.ndarray, statistic,
                        rng: np.random.Generator, resamples: int) -> tuple[np.ndarray, dict]:
    blocks = make_blocks(selected, times)
    if len(blocks) < 2:
        raise RuntimeError("有效秒块不足2个，拒绝bootstrap")
    samples = np.full(resamples, np.nan)
    for replicate in range(resamples):
        draw = rng.integers(0, len(blocks), size=len(blocks))
        sample = np.concatenate([blocks[block] for block in draw])
        samples[replicate] = statistic(sample)
    metadata = {
        "n": int(len(selected)), "n_nonempty_1s_blocks": len(blocks),
        "block_sizes": [int(len(block)) for block in blocks],
        "selected_frame_indices": selected.astype(int).tolist(),
    }
    return samples, metadata


def statistic_result(point_estimate: float, samples: np.ndarray, metadata: dict) -> dict:
    return {"n": metadata["n"], "pearson_r": float(point_estimate), **interval(samples), **metadata}


def sign_with_tolerance(values: np.ndarray, tolerance: float) -> np.ndarray:
    result = np.zeros(len(values), int)
    result[values > tolerance] = 1
    result[values < -tolerance] = -1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    config_path = output / "analysis_config_posthoc.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["status"] != "frozen_before_psi_fix_and_real_correlation_computation":
        raise RuntimeError("事后修正配置不是在计算前冻结的状态")
    synthetic_path = Path(config["synthetic_gate"])
    synthetic = json.loads(synthetic_path.read_text(encoding="utf-8"))
    if not synthetic["gate"]["allow_conditional_real_data_step"]:
        raise RuntimeError("合成门条件未通过，禁止真机事后修正计算")
    for name in (
        "psi_fix_timeseries.csv", "analysis_summary.json", "bootstrap_samples.npz", "export_manifest.json",
    ):
        if (output / name).exists():
            raise FileExistsError(f"拒绝覆盖：{output / name}")

    frozen_dir = Path(config["stage3_frozen_dir"])
    frozen_config_path = frozen_dir / "analysis_config_frozen.json"
    frozen_config = json.loads(frozen_config_path.read_text(encoding="utf-8"))
    frozen_csv_path = frozen_dir / "descriptor_vs_fk.csv"
    rows = list(csv.DictReader(frozen_csv_path.open(encoding="utf-8-sig")))
    if len(rows) != 121:
        raise RuntimeError("stage3冻结CSV不是121行")
    fk_dir = Path(frozen_config["fk_dir"])
    fk_path = fk_dir / "fk_hand_poses.npz"
    with np.load(fk_path, allow_pickle=False) as data:
        fk = {key: data[key].copy() for key in data.files}
    poses = fk["palm_poses_torso"]
    times = np.asarray(fk["source_time_s"], float)
    csv_times = numeric_column(rows, "source_time_s")
    if not np.allclose(times, csv_times, rtol=0, atol=1e-12):
        raise RuntimeError("FK与stage3真实源时间不一致")

    old, old_definitions = new_fk_values(poses, 0)
    if not np.allclose(old["psi_rad"], numeric_column(rows, "new_twist_psi_rad"), rtol=0, atol=1e-12):
        raise RuntimeError("重算stage3旧psi与冻结CSV不一致")
    r_l, r_r = poses[:, 0, :3, :3], poses[:, 1, :3, :3]
    phi = old["phi"]
    psi_fix = np.einsum("ni,ni->n", np.einsum("nij,nj->ni", r_l, phi), old["a"])
    if not np.allclose(r_l, r_r @ old["r_rel"], rtol=0, atol=1e-12):
        raise RuntimeError("R_L != R_R R_rel")
    d = old["d"]
    d0 = d[0]
    delta_d_over_d0 = (d - d0) / d0
    psi_fix_over_d = psi_fix / d

    d_left = r_l @ r_l[0].T
    d_right = r_r @ r_r[0].T
    d_rel = d_left @ d_right.transpose(0, 2, 1)
    omega_chk = rotation_log_batch(d_rel)
    reconstructed = np.asarray([rotvec_to_rotation(vector) for vector in omega_chk])
    chk_reconstruction_error = float(np.max(np.abs(reconstructed - d_rel)))
    if chk_reconstruction_error > 5e-8:
        raise RuntimeError("psi_chk主值Log反变换误差过大")
    psi_chk = np.einsum("ni,ni->n", omega_chk, old["a"])
    tolerance = float(config["statistics"]["sign_zero_threshold_rad"])
    sign_fix = sign_with_tolerance(psi_fix, tolerance)
    sign_chk = sign_with_tolerance(psi_chk, tolerance)
    same_sign = sign_fix == sign_chk
    nonzero = (sign_fix != 0) & (sign_chk != 0)
    chk_comparison = {
        "pearson_r": pearson(psi_fix, psi_chk), "spearman_rho": spearman(psi_fix, psi_chk),
        "sign_zero_threshold_rad": tolerance,
        "all_121_frames": {
            "same_sign_count": int(same_sign.sum()), "same_sign_fraction": float(same_sign.mean()),
            "opposite_sign_count": int(((sign_fix * sign_chk) < 0).sum()),
            "both_zero_count": int(((sign_fix == 0) & (sign_chk == 0)).sum()),
        },
        "both_nonzero_frames": {
            "n": int(nonzero.sum()), "same_sign_count": int(same_sign[nonzero].sum()),
            "same_sign_fraction": float(same_sign[nonzero].mean()),
        },
    }
    r_rel0_vector = rotation_log_batch(old["r_rel"][0][None])[0]
    r_rel0_angle = float(np.linalg.norm(r_rel0_vector))
    r_rel0 = {
        "matrix": old["r_rel"][0], "rotvec_rad": r_rel0_vector,
        "angle_rad": r_rel0_angle, "angle_deg": float(np.degrees(r_rel0_angle)),
        "unit_axis_in_reference_right_palm_frame": r_rel0_vector / r_rel0_angle,
        "unit_axis_in_torso": r_r[0] @ (r_rel0_vector / r_rel0_angle),
    }

    timeseries_rows = []
    for index in range(121):
        timeseries_rows.append({
            "frame_index": index, "record_idx": index, "source_time_s": times[index],
            "twist_group_frozen_from_psi_old": rows[index]["twist_group"],
            "fk_d_m": d[index], "delta_d_over_d0": delta_d_over_d0[index],
            "psi_old_rad": old["psi_rad"][index], "psi_old_deg": old["psi_deg"][index],
            "psi_fix_rad": psi_fix[index], "psi_fix_deg": np.degrees(psi_fix[index]),
            "psi_fix_over_d_rad_per_m": psi_fix_over_d[index],
            "psi_chk_rad": psi_chk[index], "psi_chk_deg": np.degrees(psi_chk[index]),
            "psi_fix_sign": int(sign_fix[index]), "psi_chk_sign": int(sign_chk[index]),
            "same_sign_with_1e-12_rad_zero_threshold": bool(same_sign[index]),
        })
    write_csv(output / "psi_fix_timeseries.csv", timeseries_rows)

    theta = {"band": numeric_column(rows, "band_theta"), "all": numeric_column(rows, "all_theta")}
    fit_all = np.asarray([row["all_fit_success"] == "True" for row in rows], bool)
    fit_band = np.asarray([row["band_fit_success"] == "True" for row in rows], bool)
    if not np.array_equal(fit_all, fit_band):
        raise RuntimeError("本数据两个点集拟合有效帧不一致，需重新明确共享样本口径")
    resamples = int(config["statistics"]["resamples"])
    seed = int(config["statistics"]["seed"])
    rng_theta = np.random.default_rng(seed)
    rng_partial = np.random.default_rng(seed)
    rng_distance = np.random.default_rng(seed)
    theta_results = {}
    bootstrap_arrays = {}
    for ordered_name in config["statistics"]["theta_primary_pairs_in_order"]:
        group, point_set = ordered_name.split("/")
        selected = selected_indices(rows, group, point_set, [theta[point_set], psi_fix_over_d])
        samples, metadata = bootstrap_statistic(
            selected, times,
            lambda sample, ps=point_set: pearson(theta[ps][sample], psi_fix_over_d[sample]),
            rng_theta, resamples,
        )
        theta_results[ordered_name] = statistic_result(
            pearson(theta[point_set][selected], psi_fix_over_d[selected]), samples, metadata,
        )
        bootstrap_arrays[f"theta_{group}_{point_set}"] = samples
    partial_results = {}
    distance_results = {}
    for group in config["statistics"]["partial_groups_in_order"]:
        selected = selected_indices(rows, group, "all", [theta["all"], psi_fix_over_d, delta_d_over_d0])
        samples, metadata = bootstrap_statistic(
            selected, times,
            lambda sample: partial_pearson(
                theta["all"][sample], psi_fix_over_d[sample], delta_d_over_d0[sample],
            ),
            rng_partial, resamples,
        )
        partial_results[group] = statistic_result(
            partial_pearson(theta["all"][selected], psi_fix_over_d[selected], delta_d_over_d0[selected]),
            samples, metadata,
        )
        bootstrap_arrays[f"partial_theta_all_{group}"] = samples
    for group in config["statistics"]["distance_groups_in_order"]:
        selected = selected_indices(rows, group, "all", [theta["all"], psi_fix_over_d, delta_d_over_d0])
        samples, metadata = bootstrap_statistic(
            selected, times,
            lambda sample: pearson(delta_d_over_d0[sample], psi_fix_over_d[sample]),
            rng_distance, resamples,
        )
        distance_results[group] = statistic_result(
            pearson(delta_d_over_d0[selected], psi_fix_over_d[selected]), samples, metadata,
        )
        bootstrap_arrays[f"distance_{group}"] = samples
    with (output / "bootstrap_samples.npz").open("xb") as stream:
        np.savez_compressed(stream, **bootstrap_arrays)

    summary = {
        "schema_version": config["schema_version"],
        "posthoc_provenance": "ψ_fix是对stage3实现错误的事后修正，修正依据是合成测试，而非真机相关性。",
        "scope": "只读事后修正；不修改stage3，不重算视觉theta，不按真机相关性选择公式、样本或参数",
        "synthetic_gate": synthetic["gate"],
        "r_rel0_axis_angle": r_rel0,
        "idx74": {
            "psi_old_rad": old["psi_rad"][74], "psi_old_deg": old["psi_deg"][74],
            "psi_fix_rad": psi_fix[74], "psi_fix_deg": np.degrees(psi_fix[74]),
            "psi_fix_over_d_rad_per_m": psi_fix_over_d[74],
            "psi_chk_rad": psi_chk[74], "psi_chk_deg": np.degrees(psi_chk[74]),
            "d_m": d[74], "delta_d_over_d0": delta_d_over_d0[74],
            "theta_all_per_m": theta["all"][74], "theta_band_per_m": theta["band"][74],
        },
        "psi_fix_ranges": {
            "psi_fix_deg_min_max": [float(np.degrees(psi_fix.min())), float(np.degrees(psi_fix.max()))],
            "psi_fix_over_d_rad_per_m_min_max": [float(psi_fix_over_d.min()), float(psi_fix_over_d.max())],
            "delta_d_over_d0_min_max": [float(delta_d_over_d0.min()), float(delta_d_over_d0.max())],
        },
        "psi_fix_vs_psi_chk": chk_comparison,
        "theta_vs_psi_fix_over_d": theta_results,
        "theta_all_partial_delta_d_over_d0": partial_results,
        "delta_d_over_d0_vs_psi_fix_over_d": distance_results,
        "shear_code_facts": {
            "q_t": "q(t)=R_R(t)^T[p_L(t)-p_R(t)]，在t时刻右掌局部系表达",
            "q_ref": "q_ref=q(0)，在idx0右掌局部系表达",
            "delta_q": "delta_q=q(t)-q_ref，直接相减",
            "common_frame_transform": "代码未使用R_R(0)^T R_R(t)或其逆把q(t)与q_ref变换到同一右掌姿态后再相减",
            "q_hat": "q_hat=q_ref/||q_ref||，固定为idx0数值向量",
            "e_y": "local_y=[0,1,0]；e_y=normalize(local_y-(local_y·q_hat)q_hat)，固定数值向量",
            "e_z": "e_z=q_hat×e_y，固定数值向量",
            "lateral": "lateral=delta_q-(delta_q·q_hat)q_hat",
            "signed_shear": "shear_y=lateral·e_y；shear_z=lateral·e_z；均除以当前d得到over_d",
            "frame_change_fact": "右掌局部基随R_R(t)变化；q(t)与q_ref虽然都是三分量右掌系坐标，但其基向量在torso中随时间不同",
            "q_hat_e_y_e_z_orthogonality_max_abs": float(max(
                abs(np.dot(old_definitions["q_hat"], old_definitions["e_y"])),
                abs(np.dot(old_definitions["q_hat"], old_definitions["e_z"])),
                abs(np.dot(old_definitions["e_y"], old_definitions["e_z"])),
            )),
        },
        "bootstrap": {
            "resamples": resamples, "seed": seed,
            "families": ["theta", "partial", "distance"],
            "theta_order": config["statistics"]["theta_primary_pairs_in_order"],
            "partial_order": config["statistics"]["partial_groups_in_order"],
            "distance_order": config["statistics"]["distance_groups_in_order"],
            "samples_file": "bootstrap_samples.npz",
        },
        "inputs": {
            "posthoc_config": config_path, "posthoc_config_sha256": sha256(config_path),
            "synthetic_test": synthetic_path, "synthetic_test_sha256": sha256(synthetic_path),
            "stage3_config_sha256": sha256(frozen_config_path),
            "stage3_descriptor_csv_sha256": sha256(frozen_csv_path),
            "fk_hand_poses": fk_path, "fk_hand_poses_sha256": sha256(fk_path),
        },
        "code": [
            {"path": path, "sha256": sha256(path)} for path in (
                Path(__file__), CODE_ROOT / "g1_fk_diagnostics.py",
                CODE_ROOT / "g1_fk_reference.py",
            )
        ],
        "rodrigues_reconstruction_psi_chk_max_absolute_matrix_error": chk_reconstruction_error,
    }
    write_json(output / "analysis_summary.json", summary)
    manifest = []
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "export_manifest.json":
            manifest.append({"path": str(path.relative_to(output)), "sha256": sha256(path)})
    write_json(output / "export_manifest.json", {"files": manifest})
    print(json.dumps(json_safe({
        "output": output, "r_rel0": r_rel0, "idx74": summary["idx74"],
        "psi_fix_vs_psi_chk": chk_comparison, "theta": theta_results,
        "partial": partial_results, "distance": distance_results,
        "shear_code_facts": summary["shear_code_facts"],
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
