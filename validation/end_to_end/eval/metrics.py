# 2026-11-13 19:28:09 支持整组回合均分割失败时返回NaN/空CI指标而非拼接空列表；此前于2026-11-12 15:39:07修正失败回合并可见性指标。
"""所有主要精度均以同点Full可见性Oracle为真值；NaN只按无效帧排除并记录数量。"""
import json
import numpy as np
from scipy.signal import detrend

COMPS = ("alpha", "beta", "theta", "kappa", "e_tot")
DISPLAY_SCALE = {"alpha": 100.0, "beta": 100.0, "theta": 1.0, "kappa": 1.0, "e_tot": 1000.0}
UNITS = {"alpha": "%", "beta": "%", "theta": "m^-1", "kappa": "m^-1", "e_tot": "mm"}


def component_metrics(estimate, reference, shared_oracle_std=None):
    """返回论文显示单位的绝对误差；shared_oracle_std始终以原始SI单位传入。"""
    estimate, reference = np.asarray(estimate), np.asarray(reference)
    out = {}
    for i, name in enumerate(COMPS):
        valid = np.isfinite(estimate[:, i]) & np.isfinite(reference[:, i])
        e, t = estimate[valid, i], reference[valid, i]
        scale = DISPLAY_SCALE[name]
        if len(e) < 2:
            out[name] = dict(n=int(len(e)), rmse=float("nan"), nrmse=float("nan"),
                             pearson_r=float("nan"), bias=float("nan"), unit=UNITS[name])
            continue
        error = e - t
        sd = float(t.std())
        denominator = sd if shared_oracle_std is None else float(shared_oracle_std[name])
        rmse_raw = float(np.sqrt(np.mean(error ** 2)))
        r = float(np.corrcoef(e, t)[0, 1]) if e.std() > 0 and sd > 0 else float("nan")
        out[name] = dict(n=int(len(e)), rmse=scale * rmse_raw, rmse_raw=rmse_raw,
                         nrmse=rmse_raw / denominator if denominator > 0 else float("nan"),
                         pearson_r=r, bias=scale * float(error.mean()),
                         bias_raw=float(error.mean()), oracle_std=scale * sd,
                         oracle_std_raw=sd, unit=UNITS[name])
    return out


def group_component_metrics(results, estimate_key="eta_full", reference_key="eta_oracle_visible",
                            shared_oracle_std=None, n_boot=2000, seed=20261111):
    """先串联得到点估计，再按完整回合有放回重采样RMSE，避免把帧当独立样本。"""
    if not results:
        empty = np.empty((0, len(COMPS)), dtype=float)
        out = component_metrics(empty, empty, shared_oracle_std)
        for name in COMPS:
            out[name]["rmse_ci95"] = [float("nan"), float("nan")]
            out[name]["bootstrap_episodes"] = 0
            out[name]["bootstrap_replicates"] = int(n_boot)
        return out
    estimates = [np.asarray(r[estimate_key], float) for r in results]
    references = [np.asarray(r[reference_key], float) for r in results]
    out = component_metrics(np.concatenate(estimates), np.concatenate(references), shared_oracle_std)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(results), size=(n_boot, len(results)))
    for i, name in enumerate(COMPS):
        squared, counts = [], []
        for estimate, reference in zip(estimates, references):
            valid = np.isfinite(estimate[:, i]) & np.isfinite(reference[:, i])
            error = estimate[valid, i] - reference[valid, i]
            squared.append(float(np.sum(error ** 2)))
            counts.append(int(len(error)))
        squared, counts = np.asarray(squared), np.asarray(counts, dtype=float)
        total = counts[draws].sum(axis=1)
        values = np.full(n_boot, np.nan)
        valid = total > 0
        values[valid] = np.sqrt(squared[draws][valid].sum(axis=1) / total[valid]) * DISPLAY_SCALE[name]
        out[name]["rmse_ci95"] = [float(np.nanpercentile(values, 2.5)),
                                  float(np.nanpercentile(values, 97.5))]
        out[name]["bootstrap_episodes"] = int(len(results))
        out[name]["bootstrap_replicates"] = int(n_boot)
    return out


def high_frequency_energy(eta, fps=30):
    """去线性趋势后>5 Hz的绝对FFT功率；幅度平方单位，不除以近零总能量。"""
    eta = np.asarray(eta, float)
    valid = np.isfinite(eta).all(axis=1)
    if valid.sum() < len(eta) * 0.8:
        return np.full(eta.shape[1], np.nan)
    eta = np.nan_to_num(eta, nan=0.0)
    freq = np.fft.rfftfreq(len(eta), 1 / fps)
    spectrum = np.fft.rfft(detrend(eta, axis=0, type="linear"), axis=0) / len(eta)
    return np.sum(np.abs(spectrum[freq > 5]) ** 2, axis=0)


def high_frequency_fraction(eta, fps=30):
    """仅用于有非零信号的布料抖动诊断，不用于刚性托盘误报。"""
    eta = np.asarray(eta, float)
    valid = np.isfinite(eta).all(axis=1)
    if valid.sum() < len(eta) * 0.8:
        return np.full(eta.shape[1], np.nan)
    eta = np.nan_to_num(eta, nan=0.0)
    freq = np.fft.rfftfreq(len(eta), 1 / fps)
    power = np.abs(np.fft.rfft(detrend(eta, axis=0, type="linear"), axis=0)) ** 2
    denominator = power[1:].sum(axis=0)
    return np.divide(power[freq > 5].sum(axis=0), denominator,
                     out=np.zeros(eta.shape[1]), where=denominator > 1e-20)


def detection_statistics(result, start=2.5, end=4.3):
    """每回合产生Full搬运段绝对均值与绝对高频能量，供失败检测使用。"""
    eta = np.asarray(result["eta_full"], float)
    selected = (result["times"] >= start) & (result["times"] <= end)
    transport = eta[selected]
    output = {}
    for i, name in enumerate(COMPS):
        values = np.abs(transport[:, i])
        output[f"abs_mean:{name}"] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
        output[f"hf_energy:{name}"] = float(high_frequency_energy(transport[:, i:i + 1])[0])
    return output


def episode_auc(positive, negative, n_boot=2000, seed=20261111):
    """Mann–Whitney AUC；两个组均按完整回合独立有放回重采样。"""
    positive = np.asarray(positive, float)
    negative = np.asarray(negative, float)
    positive, negative = positive[np.isfinite(positive)], negative[np.isfinite(negative)]
    if not len(positive) or not len(negative):
        return dict(auc=float("nan"), auc_ci95=[float("nan"), float("nan")],
                    n_positive=int(len(positive)), n_negative=int(len(negative)))
    def value(a, b):
        return np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None]))
    rng = np.random.default_rng(seed)
    pa = rng.integers(0, len(positive), size=(n_boot, len(positive)))
    nb = rng.integers(0, len(negative), size=(n_boot, len(negative)))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        draws[i] = value(positive[pa[i]], negative[nb[i]])
    return dict(auc=float(value(positive, negative)),
                auc_ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                n_positive=int(len(positive)), n_negative=int(len(negative)),
                bootstrap_replicates=int(n_boot))


def tracking_metrics(result):
    error = np.linalg.norm(result["pred_tracks"] - result["true_tracks"], axis=2)
    true_visible = result["true_visible"].astype(bool)
    pred_visible = result["pred_visible"].astype(bool)
    valid_error = true_visible & np.isfinite(error)
    tp = np.count_nonzero(true_visible & pred_visible)
    tn = np.count_nonzero(~true_visible & ~pred_visible)
    fp = np.count_nonzero(~true_visible & pred_visible)
    fn = np.count_nonzero(true_visible & ~pred_visible)
    times = result["times"]
    drift = []
    for start in np.arange(0, float(times[-1]) + 1e-6, 1.0):
        selected = (times >= start) & (times < start + 1)
        mask = valid_error & selected[:, None]
        drift.append(dict(time_s=float(start + 0.5), n=int(mask.sum()),
                          rmse_px=float(np.sqrt(np.mean(error[mask] ** 2))) if mask.any() else float("nan"),
                          median_px=float(np.median(error[mask])) if mask.any() else float("nan")))
    recovered, recovered_error = 0, []
    for point in range(true_visible.shape[1]):
        was_occluded = False
        for frame in range(len(times)):
            if not true_visible[frame, point]:
                was_occluded = True
            elif was_occluded:
                recovered += 1
                recovered_error.append(error[frame, point])
                was_occluded = False
    recovered_error = np.asarray(recovered_error)
    valid_errors = error[valid_error]
    has_samples = int(result["n_sample_points"]) > 0
    return dict(rmse_visible_px=float(np.sqrt(np.mean(valid_errors ** 2))) if len(valid_errors) else float("nan"),
                median_visible_px=float(np.median(valid_errors)) if len(valid_errors) else float("nan"),
                p95_visible_px=float(np.percentile(valid_errors, 95)) if len(valid_errors) else float("nan"),
                over_10px_fraction=float(np.mean(valid_errors > 10.0)) if len(valid_errors) else float("nan"),
                over_10px_count=int(np.count_nonzero(valid_errors > 10.0)),
                valid_visible_points=int(valid_error.sum()),
                visibility_accuracy=float((tp + tn) / true_visible.size) if has_samples else float("nan"),
                visibility_precision=float(tp / max(tp + fp, 1)) if has_samples else float("nan"),
                visibility_recall=float(tp / max(tp + fn, 1)) if has_samples else float("nan"),
                reappearance_count=int(recovered),
                recovery_within_5px=float(np.mean(recovered_error < 5)) if len(recovered_error) else float("nan"),
                reappearance_median_px=float(np.median(recovered_error)) if len(recovered_error) else float("nan"),
                drift=drift)


def episode_metrics(result):
    hf_oracle = high_frequency_fraction(result["eta_oracle_visible"][:, :4])
    hf_sensor = high_frequency_fraction(result["eta_sensor"][:, :4])
    hf_full = high_frequency_fraction(result["eta_full"][:, :4])
    variants = ("raw", "mask", "depth", "irls", "temporal", "all")
    robustness = {name: component_metrics(result[f"eta_full_{name}"], result["eta_oracle_visible"])
                  for name in variants if f"eta_full_{name}" in result}
    robust_weight_stats = json.loads(str(result["robust_weight_stats_json"])) if "robust_weight_stats_json" in result else {}
    return dict(pipeline_status=str(result["pipeline_status"]),
                failure_reason=str(result["failure_reason"]),
                n_sample_points=int(result["n_sample_points"]),
                full_vs_oracle=component_metrics(result["eta_full"], result["eta_oracle_visible"]),
                full_unsmoothed_vs_oracle=component_metrics(result["eta_full_unsmoothed"], result["eta_oracle_visible"]),
                full_vs_grid_oracle=component_metrics(result["eta_full"], result["eta_oracle"]),
                sensor_vs_oracle=component_metrics(result["eta_sensor"], result["eta_oracle_visible"]),
                full_vs_sensor=component_metrics(result["eta_full"], result["eta_sensor"]),
                robustness_vs_oracle=robustness, robust_weight_stats=robust_weight_stats,
                hf_energy_oracle=hf_oracle.tolist(), hf_energy_sensor=hf_sensor.tolist(),
                hf_energy_full=hf_full.tolist(),
                hf_absolute_energy_oracle=high_frequency_energy(result["eta_oracle_visible"][:, :4]).tolist(),
                hf_absolute_energy_full=high_frequency_energy(result["eta_full"][:, :4]).tolist(),
                hf_energy_abs_error_full=np.abs(hf_full - hf_oracle).tolist(),
                hf_energy_abs_error_sensor=np.abs(hf_sensor - hf_oracle).tolist(),
                tracking=tracking_metrics(result),
                sam_iou=float(result["sam_iou"]), sam_score=float(result["sam_score"]),
                timing=dict(generation_s=float(result["generation_seconds"]),
                            segmentation_s=float(result["segment_seconds"]),
                            tracking_s=float(result["track_seconds"]),
                            fitting_oracle_s=float(result["fit_oracle_seconds"]),
                            fitting_sensor_s=float(result["fit_sensor_seconds"]),
                            fitting_full_s=float(result["fit_full_seconds"]),
                            fitting_variants_s=np.asarray(result.get("fit_variant_seconds", [])).tolist()))
