# 2026-12-06 15:02:45 CST 静态修正实际输入配置哈希并增加 selectivity.json；此前 14:52:50 修正异常路径、环境及固定源码清单，14:41:47 新建入口；未运行。
"""新受控验证入口；不是历史 B 的复现。默认拒绝运行，须显式 --confirm-new-run。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
import socket
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from conditions import COMPONENTS, Condition, load_conditions
from config import load_settings
from metrics import assemble_selectivity, summarize_condition
from simulator import run_one_trial

COUNT_KEYS = (
    "n_candidates", "n_sampled", "n_occluded", "n_visible",
    "n_valid_reference", "n_valid_current", "n_valid_before_visibility", "n_valid",
)
RANK_KEYS = ("rank_inplane", "rank_outplane", "rank_reference_3d")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _derive_seed(seed_root: int, seed_stream: str, trial_index: int) -> str:
    payload = f"controlled-towel-v1|{seed_root}|{seed_stream}|{trial_index}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()[:32]


def _source_hashes(source_dir: Path, config_path: Path, matrix_path: Path) -> dict[str, str]:
    source_names = (
        "descriptor.py", "config.py", "conditions.py", "simulator.py", "metrics.py", "run_experiments.py",
    )
    hashes = {name: _sha256(source_dir / name) for name in source_names}
    hashes["experiment_config.json"] = _sha256(config_path)
    hashes["experiment_matrix.csv"] = _sha256(matrix_path)
    return hashes


def _save_npz(path: Path, condition: Condition, records: list[dict[str, Any]], cfg: dict[str, Any], seed_root: int) -> None:
    truth = np.full((len(records), len(COMPONENTS)), np.nan)
    estimate = np.full((len(records), len(COMPONENTS)), np.nan)
    etot_estimate = np.full(len(records), np.nan)
    etot_true = np.full(len(records), np.nan)
    for row, record in enumerate(records):
        if record["truth"] is not None:
            truth[row] = [record["truth"][key] for key in COMPONENTS]
        if record["estimate"] is not None:
            estimate[row] = [record["estimate"][key] for key in COMPONENTS]
            etot_estimate[row] = record["estimate"]["e_tot"]
        if record["etot_true"] is not None:
            etot_true[row] = record["etot_true"]
    arrays: dict[str, Any] = {
        "condition_id": np.array(condition.condition_id),
        "config_json": np.array(json.dumps(cfg, ensure_ascii=False, allow_nan=False)),
        "seed_root": np.array(seed_root, dtype=np.int64),
        "seed_stream": np.array(condition.seed_stream),
        "trial_index": np.array([record["trial_index"] for record in records], dtype=np.int64),
        "seed_hex": np.array([record["seed_hex"] for record in records]),
        "status": np.array([record["status"] for record in records]),
        "failure_reason": np.array([record["failure_reason"] for record in records]),
        "true": truth,
        "est": estimate,
        "etot_est": etot_estimate,
        "etot_true": etot_true,
    }
    for key in COUNT_KEYS:
        arrays[key] = np.array([record["counts"].get(key, np.nan) for record in records], dtype=np.float64)
    for key in RANK_KEYS:
        arrays[key] = np.array([record["ranks"].get(key, np.nan) for record in records], dtype=np.float64)
    np.savez_compressed(path, **arrays)


def _output_manifest(out: Path) -> None:
    lines = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "output_manifest.sha256":
            lines.append(f"{_sha256(path)}  {path.relative_to(out)}")
    (out / "output_manifest.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    if not args.confirm_new_run:
        raise ValueError("这是草案；核对后必须显式传入 --confirm-new-run，且只能写入全新输出目录")
    source_dir = Path(__file__).resolve().parent
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"输出目录必须不存在，禁止覆盖或静默续跑: {out}")
    out.mkdir(parents=True)

    logger = logging.getLogger("controlled_towel")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(out / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    settings = load_settings(args.config.resolve())
    conditions = load_conditions(args.matrix.resolve(), settings)
    seed_root = int(settings.get("runtime.seed_root"))
    hashes = _source_hashes(source_dir, args.config.resolve(), args.matrix.resolve())
    shutil.copy2(args.config.resolve(), out / "experiment_config.json")
    shutil.copy2(args.matrix.resolve(), out / "experiment_matrix.csv")
    (out / "code_manifest.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in hashes.items()), encoding="utf-8")
    _write_json(out / "environment.json", {
        "captured_at": _now(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "numpy_version": np.__version__,
        "installed_packages": sorted(
            ({"name": distribution.metadata["Name"], "version": distribution.version}
             for distribution in importlib.metadata.distributions()
             if distribution.metadata["Name"]),
            key=lambda package: package["name"].lower(),
        ),
        "command_argv": sys.argv,
        "working_directory": str(Path.cwd()),
    })
    _write_json(out / "run_metadata.json", {
        "experiment_id": settings.raw["experiment_id"],
        "experiment_type": "new_controlled_validation_not_historical_reproduction",
        "status": "running",
        "started_at": _now(),
        "seed_root": seed_root,
        "seed_derivation": "SHA256(controlled-towel-v1|seed_root|seed_stream|trial_index)[:32]",
        "retry_policy": "none",
        "source_hashes": hashes,
        "n_conditions": len(conditions),
        "n_trials_planned": sum(condition.n_trials for condition in conditions),
    })

    summaries = []
    logger.info("开始新受控验证：%d 条件，%d trials；不是历史结果复现", len(conditions), sum(c.n_trials for c in conditions))
    try:
        for condition in conditions:
            condition_dir = out / "conditions" / condition.condition_id
            condition_dir.mkdir(parents=True)
            cfg = condition.resolved_values(settings)
            _write_json(condition_dir / "condition.json", {
                "condition": asdict(condition),
                "resolved_values": cfg,
                "base_config_sha256": hashes["experiment_config.json"],
                "matrix_sha256": hashes["experiment_matrix.csv"],
            })
            logger.info("条件开始 %s", condition.condition_id)
            records = []
            with (condition_dir / "trials.jsonl").open("w", encoding="utf-8") as handle:
                for trial_index in range(condition.n_trials):
                    seed_hex = _derive_seed(seed_root, condition.seed_stream, trial_index)
                    record = run_one_trial(condition, settings, trial_index, seed_hex)
                    record.update({
                        "condition_id": condition.condition_id,
                        "family": condition.family,
                        "seed_root": seed_root,
                        "seed_stream": condition.seed_stream,
                    })
                    records.append(record)
                    handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    if record["status"] != "ok":
                        logger.warning("trial 失败 %s/%d %s: %s", condition.condition_id, trial_index,
                                       record["status"], record["failure_reason"])
            _save_npz(condition_dir / "samples.npz", condition, records, cfg, seed_root)
            summary = summarize_condition(condition, settings, records)
            _write_json(condition_dir / "summary.json", summary)
            summaries.append(summary)
            logger.info("条件结束 %s：成功 %d，失败 %d", condition.condition_id,
                        summary["n_successful"], summary["n_failed"])
        total_failures = sum(summary["n_failed"] for summary in summaries)
        selectivity = assemble_selectivity(conditions, summaries)
        _write_json(out / "selectivity.json", selectivity)
        _write_json(out / "summary.json", {
            "experiment_id": settings.raw["experiment_id"],
            "status": "completed" if total_failures == 0 else "completed_with_failures",
            "selectivity_file": "selectivity.json",
            "n_conditions": len(conditions),
            "n_trials": sum(summary["n_trials_requested"] for summary in summaries),
            "n_successful": sum(summary["n_successful"] for summary in summaries),
            "n_failed": total_failures,
            "failure_counts": dict(Counter(
                status for summary in summaries for status, count in summary["failure_counts"].items()
                for _ in range(count))),
            "conditions": summaries,
        })
        metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
        metadata.update(status="completed", finished_at=_now(), n_failed=total_failures)
        _write_json(out / "run_metadata.json", metadata)
        logger.info("运行结束：失败 %d；详情见 trials.jsonl 和 summary.json", total_failures)
    except Exception:
        logger.exception("运行级错误；保留已写出的全部 trial 和日志")
        metadata_path = out / "run_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata.update(status="run_level_error", finished_at=_now())
            _write_json(metadata_path, metadata)
        raise
    finally:
        logging.shutdown()
        _output_manifest(out)


def main() -> None:
    source_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=source_dir / "experiment_config.json")
    parser.add_argument("--matrix", type=Path, default=source_dir / "experiment_matrix.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirm-new-run", action="store_true",
                        help="确认这是经审查的新实验，而非历史复现")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
