#!/usr/bin/env python3
"""Evaluate executed bimanual rollouts from NPZ files and a CSV manifest.

This is a transparent, general implementation of the metric definitions in the paper.
It is not claimed to be the original paper statistics pipeline, and it has not
been validated against the paper's raw rollout records.

Manifest columns:
    method,task,rollout,success
`rollout` is an NPZ path, absolute or relative to the manifest. Each NPZ must
contain `ee_state` (T, >=14) in the Kuavo layout and `coupling` (T,), with
positions in metres. `success` accepts 0/1 or false/true.

PD uses the first step of every coupling interval as its distance reference and
returns the largest deviation over all intervals. HFER differentiates positions
within each coupling interval, computes a real FFT per interval, and pools the
six arm-position velocity channels and intervals before taking the ratio above
the cutoff. This explicit interval convention avoids FFT discontinuities between
separate grasps; raw-data comparisons must use the same convention.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np

from labels.coupling import coupling_intervals


def _validate_trajectory(ee_state, coupling):
    ee_state = np.asarray(ee_state, dtype=np.float64)
    coupling = np.asarray(coupling, dtype=np.float64)
    if ee_state.ndim != 2 or ee_state.shape[1] < 14 or len(ee_state) == 0:
        raise ValueError("ee_state must have shape (T, >=14) with T > 0")
    if coupling.shape != (len(ee_state),):
        raise ValueError("coupling must have shape (T,) and match ee_state")
    if not np.isfinite(ee_state).all() or not np.isfinite(coupling).all():
        raise ValueError("ee_state and coupling must contain only finite values")
    return ee_state, coupling > 0.5


def _positions(ee_state):
    return np.concatenate([ee_state[:, 0:3], ee_state[:, 7:10]], axis=1)


def peak_distance_deviation(ee_state, coupling):
    """Return PD in metres, or raise ValueError if no coupled frame exists."""
    ee_state, coupled = _validate_trajectory(ee_state, coupling)
    intervals = coupling_intervals(coupled)
    if not intervals:
        raise ValueError("PD is undefined without a coupling interval")
    left = ee_state[:, 0:3]
    right = ee_state[:, 7:10]
    distance = np.linalg.norm(left - right, axis=1)
    return float(max(np.max(np.abs(distance[s:e] - distance[s])) for s, e in intervals))


def high_frequency_energy_ratio(ee_state, coupling, dt=0.02, cutoff=5.0):
    """Return the above-cutoff fraction of executed end-effector velocity energy.

    Only differences whose two endpoints lie in the same coupling interval are
    used. ValueError identifies empty, uncoupled, too-short, or zero-energy data.
    """
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    if not np.isfinite(cutoff) or cutoff < 0:
        raise ValueError("cutoff must be non-negative and finite")
    ee_state, coupled = _validate_trajectory(ee_state, coupling)
    positions = _positions(ee_state)
    total = 0.0
    high = 0.0
    n_vel = 0
    for s, e in coupling_intervals(coupled):
        if e - s < 2:
            continue
        velocity = np.diff(positions[s:e], axis=0) / dt
        spectrum = np.fft.rfft(velocity, axis=0)
        energy = np.abs(spectrum) ** 2
        freq = np.fft.rfftfreq(len(velocity), d=dt)
        total += float(energy.sum())
        high += float(energy[freq > cutoff].sum())
        n_vel += len(velocity)
    if n_vel == 0:
        raise ValueError("HFER needs at least one within-interval velocity sample")
    if total <= 0.0:
        raise ValueError("HFER is undefined for zero total spectral energy")
    return high / total


def wilson_interval(successes, total, z=1.96):
    """Normal-approximation Wilson score interval for a binomial proportion."""
    successes, total = int(successes), int(total)
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("require total > 0 and 0 <= successes <= total")
    if not np.isfinite(z) or z <= 0:
        raise ValueError("z must be positive and finite")
    p = successes / total
    den = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return center - half, center + half


def cmh_test(records, method_a, method_b):
    """Cochran--Mantel--Haenszel test of success, stratified by task.

    The chi-square statistic has one degree of freedom and no continuity
    correction. Its p-value uses erfc, so SciPy is not required.
    """
    strata = defaultdict(lambda: {method_a: [0, 0], method_b: [0, 0]})
    for row in records:
        if row["method"] in (method_a, method_b):
            cell = strata[row["task"]][row["method"]]
            cell[0 if int(row["success"]) else 1] += 1
    numerator = 0.0
    denominator = 0.0
    used = []
    for task in sorted(strata):
        (a, b), (c, d) = strata[task][method_a], strata[task][method_b]
        n1, n0, m1, m0 = a + b, c + d, a + c, b + d
        n = n1 + n0
        if n <= 1:
            continue
        numerator += a - n1 * m1 / n
        denominator += n1 * n0 * m1 * m0 / (n * n * (n - 1))
        used.append(task)
    if not used:
        raise ValueError("CMH needs at least one stratum with more than one rollout")
    if denominator <= 0.0:
        raise ValueError("CMH is undefined because the stratum denominator is zero")
    chi2 = numerator * numerator / denominator
    return dict(method_a=method_a, method_b=method_b, tasks=used,
                chi_square=float(chi2), degrees_of_freedom=1,
                p_value=float(math.erfc(math.sqrt(chi2 / 2.0))))


def _success(value):
    text = str(value).strip().lower()
    if text in ("1", "true", "yes"):
        return 1
    if text in ("0", "false", "no"):
        return 0
    raise ValueError(f"invalid success value: {value!r}")


def read_manifest(path):
    base = os.path.dirname(os.path.abspath(path))
    records = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"method", "task", "rollout", "success"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"manifest must contain columns {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            try:
                rollout = row["rollout"]
                if not os.path.isabs(rollout):
                    rollout = os.path.join(base, rollout)
                records.append(dict(method=row["method"], task=row["task"],
                                    rollout=os.path.abspath(rollout),
                                    success=_success(row["success"]), line=line))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"manifest line {line}: {exc}") from exc
    if not records:
        raise ValueError("manifest is empty")
    return records


def evaluate_record(record, dt, cutoff):
    out = dict(method=record["method"], task=record["task"], rollout=record["rollout"],
               success=record["success"], n_steps=0, n_coupled=0,
               pd_m=None, hfer=None, status="ok", error="")
    errors = []
    try:
        with np.load(record["rollout"], allow_pickle=False) as data:
            ee_state = np.asarray(data["ee_state"], dtype=np.float64)
            coupling = np.asarray(data["coupling"], dtype=np.float64)
        ee_state, coupled = _validate_trajectory(ee_state, coupling)
        out["n_steps"] = len(ee_state)
        out["n_coupled"] = int(coupled.sum())
    except (KeyError, OSError, ValueError) as exc:
        out.update(status="invalid", error=f"trajectory: {exc}")
        return out
    try:
        out["pd_m"] = peak_distance_deviation(ee_state, coupled)
    except ValueError as exc:
        errors.append(f"PD: {exc}")
    try:
        out["hfer"] = high_frequency_energy_ratio(ee_state, coupled, dt=dt, cutoff=cutoff)
    except ValueError as exc:
        errors.append(f"HFER: {exc}")
    if errors:
        out["status"] = "invalid"
        out["error"] = "; ".join(errors)
    return out


def _mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def summarize(rows, z):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["task"], "task")].append(row)
        groups[(row["method"], "", "overall")].append(row)
    summaries = []
    for (method, task, scope), items in sorted(groups.items()):
        successes = sum(int(x["success"]) for x in items)
        low, high = wilson_interval(successes, len(items), z=z)
        pd_valid = [x for x in items if x["pd_m"] is not None]
        hfer_valid = [x for x in items if x["hfer"] is not None]
        summaries.append(dict(method=method, task=task, scope=scope,
                              n_rollouts=len(items), successes=successes,
                              success_rate=successes / len(items),
                              wilson_low=low, wilson_high=high,
                              pd_n=len(pd_valid), pd_mean_m=_mean([x["pd_m"] for x in items]),
                              hfer_n=len(hfer_valid), hfer_mean=_mean([x["hfer"] for x in items])))
    return summaries


def _write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(a):
    records = read_manifest(a.manifest)
    rows = [evaluate_record(r, a.dt, a.cutoff) for r in records]
    summaries = summarize(rows, a.z)
    os.makedirs(a.out_dir, exist_ok=True)
    _write_csv(os.path.join(a.out_dir, "rollout_metrics.csv"), rows,
               ["method", "task", "rollout", "success", "n_steps", "n_coupled",
                "pd_m", "hfer", "status", "error"])
    _write_csv(os.path.join(a.out_dir, "summary.csv"), summaries,
               ["method", "task", "scope", "n_rollouts", "successes", "success_rate",
                "wilson_low", "wilson_high", "pd_n", "pd_mean_m", "hfer_n", "hfer_mean"])
    cmh = None
    if a.cmh:
        cmh = cmh_test(records, *a.cmh)
    result = dict(
        implementation_status=(
            "General implementation of the metric definitions in the paper; not the original "
            "statistics script and not validated against the paper's raw rollouts."
        ),
        parameters=dict(dt=a.dt, cutoff_hz=a.cutoff, wilson_z=a.z,
                        hfer_scope="within coupling intervals; spectra pooled across intervals"),
        manifest=os.path.abspath(a.manifest), summary=summaries, cmh=cmh,
        n_invalid_trajectories=sum(x["status"] != "ok" for x in rows),
    )
    with open(os.path.join(a.out_dir, "statistics.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--z", type=float, default=1.96)
    parser.add_argument("--cmh", nargs=2, metavar=("METHOD_A", "METHOD_B"),
                        help="compare success rates of two methods, stratified by task")
    main(parser.parse_args())
