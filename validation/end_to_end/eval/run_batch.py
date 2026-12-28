# 2026-11-13 16:07:23 修复全新输出目录不存在时无法写入manifest的问题；此前于13:24:57并列汇总四路Full，2026-11-12 15:59:10修正权重pooled。
"""第二轮批量实验：默认每条件10回合，已有逐回合结果可断点续用。"""
import argparse
import json
from pathlib import Path
import time
import zlib

import numpy as np
from scipy.stats import spearmanr
import torch

from eval.metrics import (COMPS, DISPLAY_SCALE, UNITS, component_metrics, detection_statistics,
                          episode_auc, episode_metrics, group_component_metrics, high_frequency_energy)
from perception.models import PerceptionModels
from perception.pipeline import run_pipeline, save_episode
from sim.config import EpisodeConfig, LEVEL_NAMES
from sim.episode import generate_episode


def make_conditions(reps=10):
    conditions = []
    for failure in ("normal", "distance", "lateral", "jitter"):
        for level in ((0,) if failure == "normal" else (0, 1, 2, 3)):
            for rep in range(reps):
                episode_id = f"core_{failure}_l{level}_r{rep}"
                conditions.append(dict(episode_id=episode_id, group="failure", failure=failure,
                                       level=level, rep=rep, cfg=EpisodeConfig(
                                           failure=failure, level=level, seed=1000 + rep,
                                           n_points=150, occlusion="medium", texture="rich",
                                           keep_frames=(rep == 0 and (failure == "normal" or level == 3)))))
    for factor, values in [("texture", ("rich", "medium", "weak")),
                           ("occlusion", ("none", "medium", "severe")),
                           ("n_points", (50, 100, 150, 300))]:
        order = ([(rep, value) for rep in range(reps) for value in values] if factor == "n_points"
                 else [(rep, value) for value in values for rep in range(reps)])
        for rep, value in order:
                kwargs = dict(failure="distance", level=2, seed=2000 + rep,
                              texture="rich", occlusion="medium", n_points=150)
                kwargs[factor] = value
                episode_id = f"{factor}_{value}_r{rep}"
                conditions.append(dict(episode_id=episode_id, group=factor, value=value, rep=rep,
                                       cfg=EpisodeConfig(**kwargs)))
    for rep in range(reps):
        conditions.append(dict(episode_id=f"tray_r{rep}", group="object", value="tray", rep=rep,
                               cfg=EpisodeConfig(object_type="tray", failure="normal", seed=3000 + rep,
                                                 texture="medium", occlusion="medium", n_points=150)))
    return conditions


def run_batch(reps, out_dir, resume=True, shard_index=0, num_shards=1):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    conditions = make_conditions(reps)
    manifest = [{**c, "cfg": c["cfg"].to_dict()} for c in conditions]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8") if shard_index == 0 else None
    models = None
    simulations = {}
    completed = {}
    data_cache_key, data_cache = None, None
    for index, condition in enumerate(conditions):
        episode_id, cfg = condition["episode_id"], condition["cfg"]
        target = out / "episodes" / f"{episode_id}.npz"
        signature_cfg = cfg.to_dict()
        signature_cfg.pop("keep_frames")
        if cfg.level == 0:
            signature_cfg["failure"] = "normal"
        signature = json.dumps(signature_cfg, sort_keys=True)
        render_cfg = signature_cfg.copy()
        for key in ("n_points", "mask_erode", "depth_consistency", "irls",
                    "temporal_consistency", "temporal_speed_threshold", "smoothing_window"):
            render_cfg.pop(key)
        render_key = json.dumps(render_cfg, sort_keys=True)
        if zlib.crc32(render_key.encode("utf-8")) % num_shards != shard_index:
            continue
        if resume and target.exists():
            completed[signature] = target
            print(f"[{index + 1}/{len(conditions)}] 复用 {episode_id}", flush=True)
            continue
        if signature in completed:
            loaded = np.load(completed[signature], allow_pickle=False)
            result = {k: loaded[k] for k in loaded.files}
            save_episode(result, cfg, episode_id, out / "episodes")
            print(f"[{index + 1}/{len(conditions)}] 复用完全相同配置 {episode_id}", flush=True)
            continue
        started = time.perf_counter()
        print(f"[{index + 1}/{len(conditions)}] 运行 {episode_id}", flush=True)
        frame_dir = out / "episodes" / episode_id / "frames" if cfg.keep_frames else None
        physics_failure = "normal" if cfg.level == 0 else cfg.failure
        physics_key = (cfg.object_type, physics_failure, cfg.level)
        if physics_key not in simulations:
            from sim.physics import simulate_episode
            simulations[physics_key] = simulate_episode(cfg)
        if render_key != data_cache_key:
            data_cache = generate_episode(cfg, frame_dir, simulation=simulations[physics_key])
            data_cache_key = render_key
        data = data_cache
        if models is None:
            models = PerceptionModels("cuda")
        result = run_pipeline(data, cfg, models)
        save_episode(result, cfg, episode_id, out / "episodes")
        completed[signature] = target
        print(f"完成 {episode_id}: 状态={str(result['pipeline_status'])}, SAM IoU={float(result['sam_iou']):.3f}, "
              f"跟踪={float(result['track_seconds']):.1f}s, 总耗时={time.perf_counter() - started:.1f}s", flush=True)
        del result
        torch.cuda.empty_cache()
    return manifest


def _aggregate(results, estimate_key="eta_full", reference_key="eta_oracle_visible", shared_oracle_std=None):
    return group_component_metrics(results, estimate_key, reference_key, shared_oracle_std)


def _tracking_summary(results):
    valid_results = [r for r in results if str(r["pipeline_status"]) == "ok"]
    if not valid_results:
        return dict(rmse_px=float("nan"), median_px=float("nan"), p95_px=float("nan"),
                    over_10px_fraction=float("nan"), n_visible_points=0,
                    visibility_accuracy=float("nan"), visibility_precision=float("nan"),
                    visibility_recall=float("nan"), n_metric_episodes=0)
    errors = [np.linalg.norm(r["pred_tracks"] - r["true_tracks"], axis=2)[r["true_visible"].astype(bool)]
              for r in valid_results]
    error = np.concatenate(errors)
    error = error[np.isfinite(error)]
    true_visible = np.concatenate([r["true_visible"].ravel() for r in valid_results]).astype(bool)
    pred_visible = np.concatenate([r["pred_visible"].ravel() for r in valid_results]).astype(bool)
    tp = np.count_nonzero(true_visible & pred_visible)
    tn = np.count_nonzero(~true_visible & ~pred_visible)
    return dict(rmse_px=float(np.sqrt(np.mean(error ** 2))), median_px=float(np.median(error)),
                p95_px=float(np.percentile(error, 95)), over_10px_fraction=float(np.mean(error > 10)),
                n_visible_points=int(len(error)), visibility_accuracy=float(np.mean(true_visible == pred_visible)),
                visibility_precision=float(tp / max(np.count_nonzero(pred_visible), 1)),
                visibility_recall=float(tp / max(np.count_nonzero(true_visible), 1)),
                n_metric_episodes=len(valid_results))


def _aggregate_weight_records(records):
    """按实际激活点数合并比例；n=0的回合不稀释离群点统计。"""
    n = int(sum(record["n"] for record in records))
    fields = ("zeroed_fraction", "downweighted_fraction", "mean_weight_ratio")
    output = {"n": n}
    for field in fields:
        output[field] = (float(sum(record["n"] * record[field] for record in records) / n)
                         if n else (1.0 if field == "mean_weight_ratio" else 0.0))
    return output


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def summarize(manifest, out_dir):
    out = Path(out_dir)
    all_results, summaries = {}, {}
    for item in manifest:
        loaded = np.load(out / "episodes" / f"{item['episode_id']}.npz", allow_pickle=False)
        result = {k: loaded[k] for k in loaded.files}
        all_results[item["episode_id"]] = result
        summaries[item["episode_id"]] = episode_metrics(result)
        summaries[item["episode_id"]]["condition"] = {k: v for k, v in item.items() if k != "cfg"}
        summaries[item["episode_id"]]["config"] = item["cfg"]
    groups = {}
    for item in manifest:
        if item["group"] == "failure":
            key = f"{item['failure']}_{LEVEL_NAMES[float(item['level'])]}"
        else:
            key = f"{item['group']}_{item['value']}"
        groups.setdefault(key, []).append(item["episode_id"])
    cloth_results = [all_results[i["episode_id"]] for i in manifest if i["cfg"]["object_type"] == "cloth"]
    shared_oracle_std = {c: float(np.nanstd(np.concatenate([r["eta_oracle_visible"][:, i] for r in cloth_results])))
                         for i, c in enumerate(COMPS)}
    group_metrics = {}
    for key, ids in groups.items():
        rs = [all_results[i] for i in ids]
        metric_rs = [r for r in rs if str(r["pipeline_status"]) == "ok"]
        group_metrics[key] = dict(
            episodes=ids,
            n_segmentation_failures=int(sum(summaries[i]["pipeline_status"] == "segmentation_failure" for i in ids)),
            segmentation_failure_episodes=[i for i in ids if summaries[i]["pipeline_status"] == "segmentation_failure"],
            n_metric_episodes=len(metric_rs),
            full_vs_oracle=_aggregate(metric_rs, shared_oracle_std=shared_oracle_std),
            full_unsmoothed_vs_oracle=_aggregate(metric_rs, "eta_full_unsmoothed", shared_oracle_std=shared_oracle_std),
            full_mask_smoothed_vs_oracle=_aggregate(metric_rs, "eta_full_mask_smoothed", shared_oracle_std=shared_oracle_std),
            full_mask_unsmoothed_vs_oracle=_aggregate(metric_rs, "eta_full_mask_unsmoothed", shared_oracle_std=shared_oracle_std),
            full_vs_grid_oracle=_aggregate(metric_rs, "eta_full", "eta_oracle", shared_oracle_std),
            sensor_vs_oracle=_aggregate(metric_rs, "eta_sensor", shared_oracle_std=shared_oracle_std),
            full_vs_sensor=_aggregate(metric_rs, "eta_full", "eta_sensor", shared_oracle_std),
            tracking=_tracking_summary(rs), sam_iou=float(np.mean([summaries[i]["sam_iou"] for i in ids])))
    # 模型项仅作补充诊断；主精度始终是Full相对Oracle。
    model_errors = {c: [] for c in COMPS[:4]}
    for item in manifest:
        if item["group"] != "failure":
            continue
        cfg, r = item["cfg"], all_results[item["episode_id"]]
        t = r["times"]
        ramp = np.clip((t - 1.6) / 2.2, 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        expected = np.zeros((len(t), 4))
        if cfg["failure"] == "distance":
            expected[:, 0] = cfg["level"] * 0.01 * ramp / cfg["grasp_spacing"]
        elif cfg["failure"] == "lateral":
            expected[:, 1] = cfg["level"] * 0.01 * ramp / cfg["grasp_spacing"]
            expected[:, 2] = np.deg2rad(5 * cfg["level"]) * ramp / cfg["grasp_spacing"]
        model_error = r["eta_oracle"][:, :4] - expected
        for i, c in enumerate(COMPS[:4]):
            model_errors[c].append(model_error[:, i])
    decomposition = {}
    core_rs = [all_results[i["episode_id"]] for i in manifest if i["group"] == "failure"]
    point_set = _aggregate(core_rs, "eta_oracle", "eta_oracle_points", shared_oracle_std)
    visibility = _aggregate(core_rs, "eta_oracle_points", "eta_oracle_visible", shared_oracle_std)
    depth = _aggregate(core_rs, "eta_sensor", shared_oracle_std=shared_oracle_std)
    tracking = _aggregate(core_rs, "eta_full", "eta_sensor", shared_oracle_std)
    for i, c in enumerate(COMPS[:4]):
        errors = np.concatenate(model_errors[c])
        decomposition[c] = dict(model_rmse_vs_injected=DISPLAY_SCALE[c] * float(np.sqrt(np.mean(errors ** 2))),
                                point_set_rmse=point_set[c]["rmse"], visibility_rmse=visibility[c]["rmse"],
                                depth_rmse=depth[c]["rmse"], tracking_rmse=tracking[c]["rmse"], unit=UNITS[c])
    monotonicity = {}
    for failure, component in [("distance", "alpha"), ("lateral", "beta"), ("jitter", "hf")]:
        levels, responses = [], []
        for level in (0, 1, 2, 3):
            ids = groups[f"{failure}_{LEVEL_NAMES[float(level)]}"]
            if failure == "jitter":
                response = float(np.nanmean([high_frequency_energy(all_results[i]["eta_oracle"][:, :4])[0] for i in ids]))
            else:
                index = COMPS.index(component)
                response = float(np.nanmean(np.concatenate([all_results[i]["eta_oracle"][:, index] for i in ids])))
            levels.append(level)
            responses.append(response)
        monotonicity[failure] = dict(levels=levels, oracle_response=responses, component=component,
                                     spearman_r=float(spearmanr(levels, responses).statistic))
    tray_ids = groups["object_tray"]
    tray_rs = [all_results[i] for i in tray_ids]
    tray_eta = np.concatenate([r["eta_full"] for r in tray_rs])
    tray = {c: dict(rms=DISPLAY_SCALE[c] * float(np.sqrt(np.nanmean(tray_eta[:, i] ** 2))),
                    rms_raw=float(np.sqrt(np.nanmean(tray_eta[:, i] ** 2))),
                    p95_abs=DISPLAY_SCALE[c] * float(np.nanpercentile(np.abs(tray_eta[:, i]), 95)),
                    unit=UNITS[c]) for i, c in enumerate(COMPS)}
    tray["high_frequency_absolute_energy_mean"] = np.nanmean(np.stack([
        high_frequency_energy(r["eta_full"][:, :4]) for r in tray_rs]), axis=0).tolist()
    snr = {c: float(shared_oracle_std[c] / tray[c]["rms_raw"]) if tray[c]["rms_raw"] > 0 else float("nan")
           for c in COMPS}
    robustness = {name: _aggregate(core_rs, f"eta_full_{name}", shared_oracle_std=shared_oracle_std)
                  for name in ("raw", "mask", "depth", "irls", "temporal", "all")}
    smoothing = dict(unsmoothed=_aggregate(core_rs, "eta_full_unsmoothed", shared_oracle_std=shared_oracle_std),
                     smoothed=_aggregate(core_rs, "eta_full", shared_oracle_std=shared_oracle_std))
    final_full_branches = {
        "all_robust_unsmoothed": _aggregate(core_rs, "eta_full_unsmoothed", shared_oracle_std=shared_oracle_std),
        "all_robust_smoothed": _aggregate(core_rs, "eta_full", shared_oracle_std=shared_oracle_std),
        "mask_only_unsmoothed": _aggregate(core_rs, "eta_full_mask_unsmoothed", shared_oracle_std=shared_oracle_std),
        "mask_only_smoothed": _aggregate(core_rs, "eta_full_mask_smoothed", shared_oracle_std=shared_oracle_std)}
    detection = {}
    normal_stats = [detection_statistics(all_results[i]) for i in groups["normal_zero"]]
    for failure in ("distance", "lateral", "jitter"):
        detection[failure] = {}
        for level in (0, 1, 2, 3):
            ids = groups[f"{failure}_{LEVEL_NAMES[float(level)]}"]
            positive_stats = [detection_statistics(all_results[i]) for i in ids]
            level_metrics = {}
            for statistic in normal_stats[0]:
                level_metrics[statistic] = episode_auc(
                    [s[statistic] for s in positive_stats], [s[statistic] for s in normal_stats])
            detection[failure][str(level)] = level_metrics
    weight_diagnostics = {}
    for name in ("mask", "depth", "irls", "temporal", "all"):
        records = [json.loads(str(r["robust_weight_stats_json"]))[name] for r in core_rs]
        weight_diagnostics[name] = {"overall": _aggregate_weight_records(records)}
        for key in records[0]:
            if isinstance(records[0][key], dict):
                weight_diagnostics[name][key] = _aggregate_weight_records(
                    [record[key] for record in records])
    failures = {i: dict(status=s["pipeline_status"], reason=s["failure_reason"])
                for i, s in summaries.items() if s["pipeline_status"] != "ok"}
    result = dict(schema_version=4,
                  oracle_definition="主参考Oracle(b)：Full同点、相同预测可见性；另保存全网格Oracle与同点全可见Oracle(a)",
                  seed_policy="同一failure的同一rep跨level共用seed=1000+rep；纹理/遮挡/深度与图像噪声均不随level改变",
                  n_episodes=len(manifest), n_successful_episodes=len(manifest) - len(failures),
                  n_segmentation_failures=len(failures), pipeline_failures=failures,
                  episodes=summaries, groups=group_metrics,
                  error_decomposition=decomposition, monotonicity=monotonicity,
                  robustness_core=robustness, robust_weight_diagnostics=weight_diagnostics,
                  robust_weight_aggregation="按激活点数pooled；n=0记录不计入比例，mean_weight_ratio按n加权",
                  smoothing_core=smoothing, final_full_branches=final_full_branches, failure_detection=detection,
                  normalization=dict(oracle_std_raw=shared_oracle_std,
                      scope="所有布料回合的同点Full可见性Oracle(b)合并", units={c: UNITS[c] for c in COMPS}),
                  signal_to_noise=snr, tray_false_positive=tray,
                  timing_mean={name: float(np.mean([s["timing"][name] for s in summaries.values()]))
                               for name in ("generation_s", "segmentation_s", "tracking_s",
                                            "fitting_oracle_s", "fitting_sensor_s", "fitting_full_s")})
    result = _json_safe(result)
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    if not args.summarize_only:
        run_batch(args.reps, args.out, not args.no_resume, args.shard_index, args.num_shards)
    if args.num_shards > 1 and not args.summarize_only:
        print(f"分片 {args.shard_index}/{args.num_shards} 完成；全部分片结束后运行 --summarize-only")
        return
    manifest = json.loads((Path(args.out) / "manifest.json").read_text(encoding="utf-8"))
    result = summarize(manifest, args.out)
    print(f"已汇总 {result['n_episodes']} 条回合到 {args.out}/results.json")


if __name__ == "__main__":
    main()
