"""Lightweight regression checks for the isolated 5F.1 bis dataset candidate."""
from __future__ import annotations

import hashlib
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "data" / "versions" / "legal_articles_v1.1.0_candidate"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_candidate_preserves_ids_and_ocr_exclusion() -> None:
    old = {r["article_id"]: r for r in _rows(ROOT / "data" / "processed" / "legal_articles.jsonl")}
    new = _rows(VERSION / "legal_articles.jsonl")
    assert len(old) == len(new) == 2150
    assert {r["article_id"] for r in new} == set(old)
    assert len({r["article_id"] for r in new}) == len(new)
    assert sum(r["eligible_for_reliable_retrieval"] for r in new) == 1944
    assert all(r["cleaned_article_text"].strip() for r in new)
    for row in new:
        prior = old[row["article_id"]]
        assert (row["document_id"], row["article_number"], row["page_start"], row["page_end"], row["source_sha256"]) == (
            prior["document_id"], prior["article_number"], prior["page_start"], prior["page_end"], prior["source_sha256"]
        )
        if not row["eligible_for_reliable_retrieval"]:
            assert row["cleaned_article_text"] == prior["cleaned_article_text"]
        elif row["cleaned_article_text"] != prior["cleaned_article_text"]:
            assert row["previous_cleaned_article_text"] == prior["cleaned_article_text"]
    by_id = {r["article_id"]: r for r in new}
    assert "concurrence déloyale" not in by_id["OBL_DOC_1913_ART_0085"]["cleaned_article_text"]
    assert "Si le bien restitué" not in by_id["OBL_DOC_1913_ART_0269"]["cleaned_article_text"]
    assert by_id["OBL_DOC_1913_ART_0319"]["cleaned_article_text"].endswith("8. La résiliation volontaire.")
    assert by_id["LAB_LAW_65_99_ART_0395"]["cleaned_article_text"].endswith("deux années.")


def test_candidate_manifest_and_colab_input_hashes() -> None:
    manifest = json.loads((VERSION / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_articles"] == 2150
    assert manifest["eligible_articles"] == 1944
    assert manifest["excluded_ocr_articles"] == 206
    assert manifest["editorial_blocks_separated"] == len(_rows(VERSION / "editorial_notes.jsonl"))
    for name, expected in manifest["output_sha256"].items():
        assert hashlib.sha256((VERSION / name).read_bytes()).hexdigest() == expected
    assert (ROOT / "artifacts" / "colab" / "corpus_v1.1.0_candidate_input.zip").exists()


def test_colab_rebuild_sources_parse_without_running_models() -> None:
    notebook = json.loads((ROOT / "notebooks" / "07_rebuild_corrected_corpus_colab.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    for name in ("colab_rebuild_corrected_corpus.py", "29_import_corrected_colab_results.py"):
        ast.parse((ROOT / "scripts" / name).read_text(encoding="utf-8"))
