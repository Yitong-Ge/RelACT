"""Synthetic tests for the generic rollout evaluation implementation."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from evaluate_rollouts import (cmh_test, high_frequency_energy_ratio,
                               peak_distance_deviation, wilson_interval)


def trajectory(left_x, coupling):
    ee = np.zeros((len(left_x), 14))
    ee[:, 0] = left_x
    ee[:, 7] = 0.0
    return ee, np.asarray(coupling)


def test_peak_distance_uses_each_interval_reference():
    ee, c = trajectory([0.0, 0.2, 0.21, 0.24, 0.0, 0.3, 0.28, 0.3],
                       [0, 1, 1, 1, 0, 1, 1, 1])
    assert peak_distance_deviation(ee, c) == pytest.approx(0.04)


def test_peak_distance_rejects_missing_coupling():
    ee, c = trajectory(np.linspace(0.0, 1.0, 10), np.zeros(10))
    with pytest.raises(ValueError, match="without a coupling interval"):
        peak_distance_deviation(ee, c)


def test_hfer_distinguishes_high_frequency_velocity():
    t = np.arange(2000) * 0.02
    c = np.ones(len(t))
    low, _ = trajectory(np.sin(2 * np.pi * 1.0 * t), c)
    high, _ = trajectory(np.sin(2 * np.pi * 10.0 * t), c)
    assert high_frequency_energy_ratio(low, c, cutoff=5.0) < 1e-6
    assert high_frequency_energy_ratio(high, c, cutoff=5.0) > 0.99


def test_hfer_handles_linear_and_zero_motion():
    t = np.arange(100) * 0.02
    c = np.ones(len(t))
    linear, _ = trajectory(0.1 * t, c)
    assert high_frequency_energy_ratio(linear, c) == pytest.approx(0.0)
    zero, _ = trajectory(np.zeros(len(t)), c)
    with pytest.raises(ValueError, match="zero total spectral energy"):
        high_frequency_energy_ratio(zero, c)
    with pytest.raises(ValueError, match="within-interval"):
        high_frequency_energy_ratio(linear, np.zeros(len(t)))


def test_wilson_matches_reported_hat_interval():
    low, high = wilson_interval(22, 25)
    assert round(100 * low, 1) == 70.0
    assert round(100 * high, 1) == 95.8


def test_cmh_identical_stratified_outcomes_have_zero_chi_square():
    records = []
    for task in ("hat", "towel"):
        for method in ("ACT", "RelAct"):
            for success in (1, 1, 0, 0, 0):
                records.append(dict(method=method, task=task, success=success))
    result = cmh_test(records, "ACT", "RelAct")
    assert result["chi_square"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)
    assert result["tasks"] == ["hat", "towel"]


def test_evaluation_cli_writes_metrics_and_cmh(tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    manifest = os.path.join(str(tmp_path), "manifest.csv")
    rows = []
    t = np.arange(200) * 0.02
    for method, freq, successes in (("ACT", 10.0, [1, 0]), ("RelAct", 1.0, [1, 1])):
        for i, success in enumerate(successes):
            name = f"{method}_{i}.npz"
            ee, c = trajectory(0.2 + 0.01 * np.sin(2 * np.pi * freq * t), np.ones(len(t)))
            np.savez(os.path.join(str(tmp_path), name), ee_state=ee, coupling=c)
            rows.append(dict(method=method, task="hat", rollout=name, success=success))
    with open(manifest, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "task", "rollout", "success"])
        writer.writeheader()
        writer.writerows(rows)
    out = os.path.join(str(tmp_path), "metrics")
    result = subprocess.run(
        [sys.executable, os.path.join(root, "evaluate_rollouts.py"),
         "--manifest", manifest, "--out_dir", out, "--cmh", "ACT", "RelAct"],
        cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.load(open(os.path.join(out, "statistics.json")))
    assert report["n_invalid_trajectories"] == 0
    assert report["cmh"]["tasks"] == ["hat"]
    assert len(report["summary"]) == 4
    with open(os.path.join(out, "rollout_metrics.csv"), newline="") as f:
        measured = list(csv.DictReader(f))
    assert float(measured[0]["hfer"]) > float(measured[2]["hfer"])
    assert "not the original statistics script" in report["implementation_status"]
