# 2026-12-06 14:41:47 CST 新建独立毛巾受控实验配置读取与来源校验草案；未运行。
"""读取带逐设置来源的 JSON 配置；不允许无来源设置进入实验。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ALLOWED_SOURCES = frozenset({"verified_code", "paper_statement", "new_design"})


class Settings:
    """只读配置视图；实验条件覆盖在 values 的副本上进行。"""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.entries: dict[str, dict[str, Any]] = raw["settings"]
        for key, entry in self.entries.items():
            if set(entry) != {"value", "source", "reference"}:
                raise ValueError(f"设置 {key} 必须且只能包含 value/source/reference")
            if entry["source"] not in ALLOWED_SOURCES:
                raise ValueError(f"设置 {key} 的来源无效: {entry['source']}")
        self.values = {key: entry["value"] for key, entry in self.entries.items()}

    def get(self, key: str) -> Any:
        return self.values[key]

    def source(self, key: str) -> str:
        return self.entries[key]["source"]

    def reference(self, key: str) -> str:
        return self.entries[key]["reference"]


def load_settings(path: Path) -> Settings:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("status") != "draft_not_run":
        raise ValueError("本草案配置必须显式保持 status=draft_not_run；运行审批后另存运行配置")
    return Settings(raw)
