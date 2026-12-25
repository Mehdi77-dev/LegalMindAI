"""Tests unitaires hors-ligne pour le dataset d'évaluation et le benchmark Phase 5F.1."""

from __future__ import annotations

import ast
import importlib.util
import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_dataset_schema_splits_and_exclusions() -> None:
    q_path = ROOT / "data" / "evaluation" / "retrieval_questions.jsonl"
    j_path = ROOT / "data" / "evaluation" / "relevance_judgments.jsonl"
    r_path = ROOT / "data" / "evaluation" / "annotation_review_queue.jsonl"
    assert q_path.exists() and j_path.exists() and r_path.exists()

    questions = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 60 <= len(questions) <= 100
    dev_q = [q for q in questions if q["split"] == "dev"]
    test_q = [q for q in questions if q["split"] == "test"]
    assert len(dev_q) == 36 and len(test_q) == 36

    df_elig = pd.read_parquet(ROOT / "data" / "processed" / "subsets" / "retrieval_eligible.parquet")
    elig_ids = set(df_elig["article_id"].astype(str))

    required_keys = {
        "question_id",
        "question",
        "legal_domain",
        "question_type",
        "expected_article_ids",
        "relevance_grades",
        "supporting_passages",
        "answerable",
        "source_references",
        "annotation_status",
        "split",
    }
    for q in questions:
        assert required_keys.issubset(q.keys())
        assert q["annotation_status"] == "auto_assisted_pending_human_review"
        for aid in q["expected_article_ids"]:
            assert aid in elig_ids
            assert not aid.startswith("CON_LAW_31_08")


def test_benchmark_bundle_and_notebook_and_metrics() -> None:
    bundle = ROOT / "artifacts" / "colab" / "benchmark_input_bundle.zip"
    obsolete = ROOT / "artifacts" / "colab" / "benchmark_input_bundle.OBSOLETE_2026-12-21.zip"
    decisions = (ROOT / "data" / "evaluation" / "human_review_decisions.yaml").read_text(encoding="utf-8")
    if "decision: pending" in decisions:
        assert not bundle.exists()
        assert obsolete.exists()
        checked_bundle = obsolete
    else:
        assert bundle.exists()
        checked_bundle = bundle
    with zipfile.ZipFile(checked_bundle, "r") as zf:
        names = set(zf.namelist())
        assert {"benchmark_questions.jsonl", "configs/model_revisions.yaml", "bundle_manifest.json"}.issubset(names)

    nb = json.loads((ROOT / "notebooks" / "06_retrieval_benchmark_colab.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 11
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))

    script_p = ROOT / "scripts" / "25_import_colab_benchmark_results.py"
    spec = importlib.util.spec_from_file_location("import_bench", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    m = mod.compute_retrieval_metrics(["A2", "A1", "A3"], ["A1"], {"A1": 2})
    assert m["mrr"] == 0.5
    assert m["recall@1"] == 0.0
    assert m["recall@3"] == 1.0
