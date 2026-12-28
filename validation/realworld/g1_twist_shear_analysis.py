# 2026-12-16 16:54:12 仅修复grasp_keyframe_exact逐元素导出：左右两值分别写_L/_R，其他形状逐元素展开；不使用any/all，不改任何计算、配置或参数。
# 2026-12-16 16:45:58 新建dual1216第3步描述子与预注册统计脚本；复用未修改descriptor.py，固定idx0、band/all、单episode全部有效帧、四个family的PCG64秒块bootstrap，不划子段、不合并、不增加指标。
"""计算dual1216两个单episode的视觉描述子及全部预注册主要/辅助指标。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from g1_axial_analysis import make_groups
from g1_fk_reference import interval, make_blocks, pearson
from perception.real_episode import DESCRIPTOR_COMPONENTS, RealEpisode, compute_descriptor_series, validate_annotations
from redaction import original_sha256
from g1_psi_correction import partial_pearson


EXPECTED_CONFIG_SHA256 = "dd5b89b2a931801799dbb0b72092348803f8bbc8afed0f09b21e9c389c26d0ac"
EXPECTED_DESCRIPTOR_SHA256 = "2a8092af6d13734b4b66640cb3000b10376c8353957ac31ad37606a11f9d5383"
GROUPS = ("twist", "shear")
POINT_SETS = ("band", "all")
FAMILIES = ("primary", "twist_partial", "specificity", "alpha_distance")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        if not rows:
            raise RuntimeError(f"空CSV必须显式给字段：{path}")
        fields = list(rows[0])
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_or_blank(value) -> float | str:
    value = float(value)
    return value if math.isfinite(value) else ""


def selected_indices(fit: np.ndarray, arrays: list[np.ndarray]) -> np.ndarray:
    valid = fit.copy()
    for array in arrays:
        valid &= np.isfinite(array)
    return np.flatnonzero(valid)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--readonly-dir", type=Path, required=True,
                        help="directory containing twist/episode_0001/fk_hand_poses_and_preregistered_references.npz")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_dir():
        raise RuntimeError("第3步目录不存在")
    precompute_path = run_dir / "precompute_manifest.json"
    precompute = json.loads(precompute_path.read_text(encoding="utf-8"))
    config_path = Path(precompute["preregistered_config"])
    descriptor_path = Path(precompute["descriptor"])
    if original_sha256(config_path) != EXPECTED_CONFIG_SHA256:
        raise RuntimeError("预注册配置SHA256变化")
    if sha256(descriptor_path) != EXPECTED_DESCRIPTOR_SHA256:
        raise RuntimeError("descriptor.py SHA256变化")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["statistics"]["rng_family_order"] != list(FAMILIES):
        raise RuntimeError("统计family顺序与预注册不一致")
    readonly = args.readonly_dir.resolve()
    component = {name: DESCRIPTOR_COMPONENTS.index(name) for name in DESCRIPTOR_COMPONENTS}
    group_data = {}
    group_outputs = {}

    for group in GROUPS:
        group_dir = run_dir / group / "episode_0001"
        perception_dir = group_dir / "perception"
        analysis_dir = group_dir / "analysis"
        if analysis_dir.exists():
            raise FileExistsError(f"拒绝覆盖分析目录：{analysis_dir}")
        analysis_dir.mkdir()
        annotations_path = group_dir / "annotations_user_confirmed.json"
        if original_sha256(annotations_path) != precompute["groups"][group]["annotations_sha256"]:
            raise RuntimeError(f"{group}最终用户确认标注SHA256变化")
        annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
        if len(annotations["grasp_keyframes"]) != 9:
            raise RuntimeError(f"{group}最终标注不是9帧")
        for frame in annotations["grasp_keyframes"]:
            if not frame.get("user_confirmed"):
                raise RuntimeError(f"{group}存在未确认关键帧")
            for side in ("left", "right"):
                if not frame.get(f"{side}_user_confirmed") or frame[f"{side}_origin"] != "user_confirmed":
                    raise RuntimeError(f"{group}存在未确认锚点")
        perception_config = json.loads((perception_dir / "config.json").read_text(encoding="utf-8"))
        expected_perception = {
            "n_points": 100, "grid_stride": 6, "mask_erode_px": 3, "sampling_seed": 0,
            "min_depth_m": 0.1, "max_depth_m": 5.0, "max_rgb_depth_gap_ms": 50.0,
            "min_grasp_separation_m": 0.02, "min_grasp_gravity_angle_deg": 5.0,
            "max_fit_condition_number": 100000000.0,
        }
        for key, expected in expected_perception.items():
            if perception_config[key] != expected:
                raise RuntimeError(f"{group}感知参数{key}与固定流程不一致")
        episode = RealEpisode(
            Path(perception_config["episode"]), float(perception_config["max_rgb_depth_gap_ms"]),
            Path(perception_config["session_metadata"]),
        )
        episode.limit_frames(int(perception_config["start_new_frame"]), perception_config["end_new_frame"])
        annotations = validate_annotations(annotations, episode)
        reference = int(annotations["reference_frame_index"])
        if reference != 0:
            raise RuntimeError(f"{group}参考帧不是idx0")
        with np.load(perception_dir / "perception_arrays.npz", allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in data.files}
        fk_path = readonly / group / "episode_0001/fk_hand_poses_and_preregistered_references.npz"
        with np.load(fk_path, allow_pickle=False) as data:
            fk = {key: data[key].copy() for key in data.files}
        times = arrays["source_time_s"]
        record_idx = arrays["record_idx"]
        if len(times) != len(episode.frames) or not np.array_equal(record_idx, np.arange(len(times))):
            raise RuntimeError(f"{group}感知帧索引异常")
        if not np.allclose(times, fk["source_time_s"], rtol=0, atol=1e-12):
            raise RuntimeError(f"{group}感知与FK真实源时间不一致")
        if int(arrays["reference_frame_index"]) != 0:
            raise RuntimeError(f"{group}感知参考帧不是idx0")
        if arrays["tracks_px"].shape != (len(times), 100, 2):
            raise RuntimeError(f"{group}不是100个固定点ID")

        raw_depths = [episode.read_rgb_depth(frame)[1] for frame in episode.frames]
        base_validity = arrays["validity"]
        all_result = compute_descriptor_series(
            episode, annotations,
            {"points_camera_m": arrays["points_camera_m"], "validity": base_validity},
            raw_depths, reference, annotations["gravity_up_camera"], perception_config,
        )
        force_group, group_report = make_groups(
            arrays["reference_pixels_xy"],
            all_result["grasp_pixels_visual_estimate"][reference, 0],
            all_result["grasp_pixels_visual_estimate"][reference, 1],
        )
        if int(force_group.sum()) != 33 or int((~force_group).sum()) != 67:
            raise RuntimeError(f"{group} band/all点数不是33/67")
        group_report["definition"] = config["visual"]["band"]
        group_report["reference_frame_index"] = 0
        band_result = compute_descriptor_series(
            episode, annotations,
            {"points_camera_m": arrays["points_camera_m"], "validity": base_validity & force_group[None, :]},
            raw_depths, reference, annotations["gravity_up_camera"], perception_config,
        )
        results = {"band": band_result, "all": all_result}
        visual = {
            prefix: {name: result["values"][:, component[name]] for name in DESCRIPTOR_COMPONENTS}
            for prefix, result in results.items()
        }
        references = {
            "theta_ref": fk["theta_ref_rad_per_m"], "beta_ref": fk["beta_ref"],
            "delta_d_over_d0": fk["delta_d_over_d0"],
        }
        rows, failure_rows = [], []
        for index in range(len(times)):
            row = {
                "frame_index": index, "record_idx": int(record_idx[index]), "source_time_s": float(times[index]),
                "analysis_included_if_pairwise_valid": True,
                "all_valid_point_count": int(base_validity[index].sum()),
                "band_valid_point_count": int((base_validity[index] & force_group).sum()),
            }
            exact = np.asarray(all_result["grasp_keyframe_exact"][index])
            if exact.shape == (2,):
                for side, value in zip(("L", "R"), exact):
                    row[f"grasp_keyframe_exact_{side}"] = bool(value)
            else:
                for element_index, value in enumerate(exact.ravel()):
                    row[f"grasp_keyframe_exact_{element_index}"] = bool(value)
            for prefix, result in results.items():
                row[f"{prefix}_fit_success"] = bool(result["valid"][index])
                row[f"{prefix}_invalid_reason"] = result["invalid_reason"][index]
                if not result["valid"][index]:
                    failure_rows.append({
                        "frame_index": index, "record_idx": int(record_idx[index]),
                        "source_time_s": float(times[index]), "point_set": prefix,
                        "invalid_reason": result["invalid_reason"][index],
                        "valid_point_count": row[f"{prefix}_valid_point_count"],
                    })
                for name in DESCRIPTOR_COMPONENTS:
                    row[f"{prefix}_{name}"] = finite_or_blank(result["values"][index, component[name]])
            row.update({
                "fk_d_m": float(fk["d_m"][index]), "fk_d0_m": float(fk["d0_m"]),
                "delta_d_over_d0": float(fk["delta_d_over_d0"][index]),
                "psi_fix_rad": float(fk["psi_fix_rad"][index]),
                "theta_ref_rad_per_m": float(fk["theta_ref_rad_per_m"][index]),
                "beta_ref": float(fk["beta_ref"][index]),
            })
            rows.append(row)
        write_csv(analysis_dir / "descriptor_vs_fk.csv", rows)
        write_csv(
            analysis_dir / "fit_failures.csv", failure_rows,
            ["frame_index", "record_idx", "source_time_s", "point_set", "invalid_reason", "valid_point_count"],
        )
        normal = np.asarray(group_report["droop_side_normal_xy"], float)
        left = np.asarray(group_report["reference_left_xy"], float)
        signed_droop = (arrays["reference_pixels_xy"] - left) @ normal
        point_rows = []
        for point_id, pixel in enumerate(arrays["reference_pixels_xy"]):
            point_rows.append({
                "point_id": point_id, "reference_frame_index": 0,
                "reference_x_px": float(pixel[0]), "reference_y_px": float(pixel[1]),
                "group": "band" if force_group[point_id] else "droop",
                "signed_droop_distance_px": float(signed_droop[point_id]),
                "nonnegative_droop_side": bool(signed_droop[point_id] >= 0),
                "reference_depth_valid": bool(arrays["reference_point_valid"][point_id]),
            })
        write_csv(analysis_dir / "point_groups.csv", point_rows)
        with (analysis_dir / "descriptor_vs_fk.npz").open("xb") as stream:
            np.savez_compressed(
                stream, source_time_s=times, record_idx=record_idx, force_band=force_group,
                reference_pixels_xy=arrays["reference_pixels_xy"],
                all_values=all_result["values"], band_values=band_result["values"],
                all_valid=all_result["valid"], band_valid=band_result["valid"],
                all_invalid_reason=all_result["invalid_reason"].astype(str),
                band_invalid_reason=band_result["invalid_reason"].astype(str),
                grasp_pixels_visual_estimate=all_result["grasp_pixels_visual_estimate"],
                grasp_points_camera_m_visual_estimate=all_result["grasp_points_camera_m_visual_estimate"],
                grasp_depth_raw=all_result["grasp_depth_raw"], grasp_depth_valid=all_result["grasp_depth_valid"],
                grasp_keyframe_exact=all_result["grasp_keyframe_exact"],
                descriptor_components=np.asarray(DESCRIPTOR_COMPONENTS),
                d_m=fk["d_m"], d0_m=fk["d0_m"], delta_d_over_d0=fk["delta_d_over_d0"],
                psi_fix_rad=fk["psi_fix_rad"], theta_ref_rad_per_m=fk["theta_ref_rad_per_m"],
                beta_ref=fk["beta_ref"],
            )
        group_data[group] = {
            "times": times, "results": results, "visual": visual, "references": references,
        }
        group_outputs[group] = {
            "frame_count": len(times), "point_count": 100,
            "fit_success_count": {prefix: int(results[prefix]["valid"].sum()) for prefix in POINT_SETS},
            "fit_failure_count": {prefix: int((~results[prefix]["valid"]).sum()) for prefix in POINT_SETS},
            "band_point_count": int(force_group.sum()), "droop_point_count": int((~force_group).sum()),
            "point_group_report": group_report,
            "analysis_dir": str(analysis_dir),
            "perception_run_summary": str(perception_dir / "run_summary.json"),
            "perception_run_summary_sha256": sha256(perception_dir / "run_summary.json"),
            "perception_arrays_sha256": sha256(perception_dir / "perception_arrays.npz"),
            "fk_references_sha256": sha256(fk_path),
            "annotations_sha256": sha256(annotations_path),
        }

    resamples = int(config["statistics"]["resamples"])
    seed = int(config["statistics"]["seed"])
    rngs = {family: np.random.default_rng(seed) for family in FAMILIES}
    statistics = {family: {} for family in FAMILIES}
    bootstrap_arrays = {}
    call_log = []

    def run_metric(family: str, group: str, name: str, fit: np.ndarray,
                   arrays: list[np.ndarray], statistic) -> None:
        data = group_data[group]
        selected = selected_indices(fit, arrays)
        samples, metadata = bootstrap_statistic(
            selected, data["times"], statistic, rngs[family], resamples,
        )
        statistics[family].setdefault(group, {})[name] = statistic_result(
            statistic(selected), samples, metadata,
        )
        bootstrap_arrays[f"{family}__{group}__{name}"] = samples
        call_log.append({"family": family, "group": group, "item": name, "order": len(call_log)})

    for group in GROUPS:
        data = group_data[group]
        descriptor, reference = (("theta", "theta_ref") if group == "twist" else ("beta", "beta_ref"))
        for prefix in POINT_SETS:
            x, y = data["visual"][prefix][descriptor], data["references"][reference]
            run_metric(
                "primary", group, f"{descriptor}_{prefix}_vs_{reference}", data["results"][prefix]["valid"], [x, y],
                lambda sample, x=x, y=y: pearson(x[sample], y[sample]),
            )
    group = "twist"
    data = group_data[group]
    x, y, covariate = data["visual"]["all"]["theta"], data["references"]["theta_ref"], data["references"]["delta_d_over_d0"]
    run_metric(
        "twist_partial", group, "theta_all_vs_theta_ref_partial_delta_d_over_d0",
        data["results"]["all"]["valid"], [x, y, covariate],
        lambda sample: partial_pearson(x[sample], y[sample], covariate[sample]),
    )
    for group in GROUPS:
        data = group_data[group]
        descriptor, reference = (("beta", "theta_ref") if group == "twist" else ("theta", "beta_ref"))
        for prefix in POINT_SETS:
            x, y = data["visual"][prefix][descriptor], data["references"][reference]
            run_metric(
                "specificity", group, f"{descriptor}_{prefix}_vs_{reference}", data["results"][prefix]["valid"], [x, y],
                lambda sample, x=x, y=y: pearson(x[sample], y[sample]),
            )
    for group in GROUPS:
        data = group_data[group]
        y = data["references"]["delta_d_over_d0"]
        for prefix in POINT_SETS:
            x = data["visual"][prefix]["alpha"]
            run_metric(
                "alpha_distance", group, f"alpha_{prefix}_vs_delta_d_over_d0",
                data["results"][prefix]["valid"], [x, y],
                lambda sample, x=x, y=y: pearson(x[sample], y[sample]),
            )

    with (run_dir / "bootstrap_samples.npz").open("xb") as stream:
        np.savez_compressed(stream, **bootstrap_arrays)
    stats = {
        "schema_version": "dual1216_step03_preregistered_statistics_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "single_episode_descriptors_and_all_preregistered_metrics_complete",
        "preregistered_config": str(config_path), "preregistered_config_sha256": sha256(config_path),
        "descriptor": str(descriptor_path), "descriptor_sha256": sha256(descriptor_path),
        "reference_frame_index": 0, "analysis_window": config["analysis_window"],
        "per_episode_only": True, "combined_statistics": {
            "applicable": False, "computed": False,
            "reason": "用户登记偏差：每组实际只有一个裁剪后保留的episode，只按单episode报告，合并不适用",
        },
        "groups": group_outputs, "statistics": statistics,
        "bootstrap": {
            "estimator": "Pearson r", "resamples": resamples, "seed": seed,
            "generator": config["statistics"]["generator"], "block_rule": config["statistics"]["block_rule"],
            "ci95": config["statistics"]["ci95"], "constant_resample": config["statistics"]["constant_resample"],
            "family_order": list(FAMILIES), "within_family_order": config["statistics"]["analysis_order"],
            "actual_rng_call_order": call_log,
            "note": "每个family由相同seed新建独立PCG64；actual_rng_call_order为拼接展示，不表示共享RNG状态",
            "samples_file": "bootstrap_samples.npz", "expected_metric_count": 13,
            "actual_metric_count": len(bootstrap_arrays),
        },
        "no_subsegments": True, "no_extra_metrics": True, "no_lag_scan": True,
        "no_posthoc_parameter_or_pointset_change": True,
        "validation_success_or_failure_conclusion": None,
    }
    write_json(run_dir / "analysis_stats.json", stats)
    write_json(run_dir / "analysis_summary.json", {
        "status": stats["status"], "groups": group_outputs,
        "statistics": statistics, "combined_statistics": stats["combined_statistics"],
        "bootstrap": stats["bootstrap"], "validation_success_or_failure_conclusion": None,
    })
    code_paths = [
        Path(__file__), Path(make_groups.__code__.co_filename), Path(partial_pearson.__code__.co_filename),
        Path(pearson.__code__.co_filename), Path(compute_descriptor_series.__code__.co_filename), descriptor_path,
    ]
    write_json(run_dir / "code_version.json", {
        "numpy_version": np.__version__,
        "code": [{"path": path.resolve(), "sha256": sha256(path.resolve())} for path in code_paths],
        "preregistered_config": str(config_path), "preregistered_config_sha256": sha256(config_path),
        "precompute_manifest": str(precompute_path), "precompute_manifest_sha256": sha256(precompute_path),
    })
    print(json.dumps(safe({
        "status": stats["status"], "groups": group_outputs, "statistics": statistics,
    }), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
