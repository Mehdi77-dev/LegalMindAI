"""Small, explicit UTF-8 readers/writers for persisted generation artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable


def read_utf8_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="strict")


def read_jsonl_utf8(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(read_utf8_text(path).splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_no} must be an object")
            rows.append(value)
    return rows


def write_jsonl_utf8(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv_utf8(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
