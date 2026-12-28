# 2026-12-06 15:13:08 CST 最小测试准备：trial 数来源允许如实标为 new_design；此前 14:41:47 新建矩阵解析草案。
"""将人工可审查的 experiment_matrix.csv 转成确定性的实验条件。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import Settings

COMPONENTS = ("alpha", "beta", "theta", "kappa")
SWEEP_SETTINGS = {
    "depth_noise": "noise.depth_sigma_at_reference_m",
    "pixel_noise": "noise.pixel_sigma_px",
    "occlusion": "noise.occlusion_fraction",
    "n_points": "sampling.n_points",
}


def _bool(text: str) -> bool:
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(f"非法布尔值: {text!r}")


@dataclass(frozen=True)
class Condition:
    condition_id: str
    family: str
    truth_mode: str
    noise_mode: str
    excited_component: str
    excitation_sign: int
    sweep_key: str
    sweep_value: float | None
    n_trials: int
    seed_stream: str
    rigid: str
    use_depth: bool
    use_visibility_weights: bool
    nuisance: str

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Condition":
        return cls(
            condition_id=row["condition_id"],
            family=row["family"],
            truth_mode=row["truth_mode"],
            noise_mode=row["noise_mode"],
            excited_component=row["excited_component"],
            excitation_sign=int(row["excitation_sign"] or 0),
            sweep_key=row["sweep_key"],
            sweep_value=float(row["sweep_value"]) if row["sweep_value"] else None,
            n_trials=int(row["n_trials"]),
            seed_stream=row["seed_stream"],
            rigid=row["rigid"],
            use_depth=_bool(row["use_depth"]),
            use_visibility_weights=_bool(row["use_visibility_weights"]),
            nuisance=row["nuisance"],
        )

    def resolved_values(self, base: Settings) -> dict[str, Any]:
        values = dict(base.values)
        if self.noise_mode == "noise_free":
            values["noise.pixel_sigma_px"] = 0.0
            values["noise.depth_sigma_at_reference_m"] = 0.0
            values["noise.dropout_fraction"] = 0.0
            values["noise.fk_position_sigma_m"] = 0.0
            if base.get("noise_free.disable_occlusion"):
                values["noise.occlusion_fraction"] = 0.0
        elif self.noise_mode != "default":
            raise ValueError(f"未知 noise_mode: {self.noise_mode}")
        if self.sweep_key:
            values[SWEEP_SETTINGS[self.sweep_key]] = self.sweep_value
        if self.sweep_key == "n_points":
            values["sampling.n_points"] = int(values["sampling.n_points"])
        return values


def load_conditions(path: Path, base: Settings) -> list[Condition]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    conditions = [Condition.from_row(row) for row in rows]
    ids = [condition.condition_id for condition in conditions]
    if len(ids) != len(set(ids)):
        raise ValueError("condition_id 必须唯一")
    expected_trials = base.get("runtime.trials_per_cell")
    for row, condition in zip(rows, conditions, strict=True):
        if row["n_trials_source"] not in {"paper_statement", "new_design"} or row["matrix_source"] != "new_design":
            raise ValueError(f"{condition.condition_id} 的矩阵来源标注不符合约定")
        if condition.n_trials != expected_trials:
            raise ValueError(f"{condition.condition_id} 的 trial 数与配置不一致")
        if condition.truth_mode not in {"random", "single", "zero"}:
            raise ValueError(f"未知 truth_mode: {condition.truth_mode}")
        if condition.truth_mode == "single":
            if condition.excited_component not in COMPONENTS or condition.excitation_sign not in {-1, 1}:
                raise ValueError(f"单分量条件不完整: {condition.condition_id}")
        elif condition.excited_component or condition.excitation_sign:
            raise ValueError(f"非单分量条件不得携带激励: {condition.condition_id}")
        if condition.sweep_key and condition.sweep_key not in SWEEP_SETTINGS:
            raise ValueError(f"未知 sweep_key: {condition.sweep_key}")
        if condition.rigid not in {"kabsch", "translation"}:
            raise ValueError(f"未知刚体模式: {condition.rigid}")
        if condition.nuisance not in {"on", "off"}:
            raise ValueError(f"未知 nuisance 模式: {condition.nuisance}")
    return conditions
