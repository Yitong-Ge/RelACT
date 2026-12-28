# 2026-11-13 19:39:06 补充最终分支相对sensor的误差分解及托盘假阳性统计；此前于19:30:36并列计算四路Full检测AUC。
"""第三轮最终Full分支选择：精度直接读取results.json，检测由保存轨迹事后重算。"""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.metrics import (COMPS, DISPLAY_SCALE, UNITS, detection_statistics, episode_auc,
                          group_component_metrics, high_frequency_energy)


BRANCHES = {
    "all_robust_unsmoothed": "eta_full_unsmoothed",
    "all_robust_smoothed": "eta_full",
    "mask_only_unsmoothed": "eta_full_mask_unsmoothed",
    "mask_only_smoothed": "eta_full_mask_smoothed",
}
STATISTICS = {"distance": "abs_mean:alpha", "lateral": "abs_mean:theta", "jitter": "hf_energy:alpha"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", default="results_round3")
    args = parser.parse_args()
    root = Path(args.res)
    results = json.loads((root / "results.json").read_text(encoding="utf-8"))
    ids = {
        "normal": [f"core_normal_l0_r{rep}" for rep in range(10)],
        **{failure: {level: [f"core_{failure}_l{level}_r{rep}" for rep in range(10)]
                     for level in range(4)}
           for failure in STATISTICS},
    }
    cache = {}

    def load(episode_id):
        if episode_id not in cache:
            cache[episode_id] = np.load(root / "episodes" / f"{episode_id}.npz", allow_pickle=False)
        return cache[episode_id]

    selected_branch = "mask_only_unsmoothed"
    selected_key = BRANCHES[selected_branch]
    core_results = [load(episode_id) for episode_id in ids["normal"]]
    core_results += [load(episode_id) for failure in STATISTICS for level in range(4)
                     for episode_id in ids[failure][level]]
    tracking_vs_sensor = group_component_metrics(core_results, selected_key, "eta_sensor")
    tray_results = [load(f"tray_r{rep}") for rep in range(10)]
    tray_eta = np.concatenate([r[selected_key] for r in tray_results])
    tray = {c: dict(rms=DISPLAY_SCALE[c] * float(np.sqrt(np.nanmean(tray_eta[:, i] ** 2))),
                    rms_raw=float(np.sqrt(np.nanmean(tray_eta[:, i] ** 2))),
                    p95_abs=DISPLAY_SCALE[c] * float(np.nanpercentile(np.abs(tray_eta[:, i]), 95)),
                    unit=UNITS[c]) for i, c in enumerate(COMPS)}
    tray["high_frequency_absolute_energy_mean"] = np.nanmean(np.stack([
        high_frequency_energy(r[selected_key][:, :4]) for r in tray_results]), axis=0).tolist()
    output = {
        "source": "仅读取第三轮正式results.json与NPZ；未重跑物理、SAM或CoTracker",
        "selected_branch": selected_branch,
        "accuracy_core": results["final_full_branches"],
        "tracking_vs_sensor": tracking_vs_sensor,
        "tray_false_positive": tray,
        "detection": {},
        "auc_direction_note": "AUC=0与AUC=1都表示完全分离，方向相反；距离组正常α基线为负，增大手间距会使|α|下降，因此原abs_mean统计量AUC=0不是检测失败。",
    }
    for branch, key in BRANCHES.items():
        def stats(episode_id):
            result = load(episode_id)
            selected = {name: result[name] for name in ("times", "eta_full")}
            selected["eta_full"] = result[key]
            return detection_statistics(selected)

        normal = [stats(episode_id) for episode_id in ids["normal"]]
        branch_detection = {}
        for failure, statistic in STATISTICS.items():
            branch_detection[failure] = {}
            for level in range(4):
                positive = [stats(episode_id) for episode_id in ids[failure][level]]
                record = episode_auc([s[statistic] for s in positive],
                                     [s[statistic] for s in normal])
                record["statistic"] = statistic
                record["direction_free_auc"] = (float(max(record["auc"], 1.0 - record["auc"]))
                                                  if np.isfinite(record["auc"]) else float("nan"))
                branch_detection[failure][str(level)] = record
        output["detection"][branch] = branch_detection
    out = root / "checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "full_branch_selection.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
