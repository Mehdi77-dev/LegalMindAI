"""Integrity keys for retrospective generation records."""
from __future__ import annotations

from typing import Any


def generation_record_key(source: str, row: dict[str, Any]) -> tuple[str, str, str, str]:
    condition = row.get("condition") if source == "phase06B" else row.get("variant_id")
    values = (source, row.get("model_id"), row.get("question_id"), condition)
    if any(value is None or str(value) == "" for value in values):
        raise ValueError(f"Generation record lacks a uniqueness field: source={source}")
    return tuple(str(value) for value in values)  # type: ignore[return-value]


def validate_unique_generation_records(source: str, rows: list[dict[str, Any]], expected: int) -> None:
    keys = [generation_record_key(source, row) for row in rows]
    if len(rows) != expected or len(set(keys)) != expected:
        raise ValueError(
            f"Expected {expected} unique {source} records; rows={len(rows)}, unique_keys={len(set(keys))}"
        )
