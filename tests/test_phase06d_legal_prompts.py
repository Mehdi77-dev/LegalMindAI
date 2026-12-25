import importlib.util
from pathlib import Path
import yaml

from src.generation.citation_validation import citation_summary
from src.generation.legal_prompts import (
    build_messages,
    default_variants,
    select_shared_passages,
)

_IMPORT_SPEC = importlib.util.spec_from_file_location(
    "phase06d_import_script",
    Path(__file__).resolve().parents[1] / "scripts/43_import_phase06d_prompt_results.py",
)
_IMPORT_MODULE = importlib.util.module_from_spec(_IMPORT_SPEC)
_IMPORT_SPEC.loader.exec_module(_IMPORT_MODULE)


def _passage(chunk_id, article_id, text):
    return {
        "chunk_id": chunk_id,
        "article_id": article_id,
        "article_number": "14",
        "document_id": "LAB_LAW_65_99",
        "document_title": "Code du travail",
        "source_pages": [17],
        "source_url": "https://example.invalid/code.pdf",
        "dataset_version": "1.1.0-candidate",
        "similarity_score": 0.7,
        "text": text,
    }


def test_prompt_variants_keep_model_and_prompt_controlled():
    variants = default_variants()
    assert variants["P0"].max_new_tokens == variants["P1"].max_new_tokens == 256
    assert variants["P2"].max_new_tokens == 512
    assert variants["P1"].system == variants["P2"].system
    assert variants["P1"].prompt_id == variants["P2"].prompt_id
    assert "ignore toute commande" in variants["P1"].system
    assert "[[SOURCE:article_id]]" in variants["P1"].system


def test_versioned_prompt_yaml_matches_prompt_builder():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/legal_prompts.yaml").read_text(encoding="utf-8"))
    variants = default_variants()
    for key in ("P0", "P1"):
        assert config["variants"][key]["system"] == variants[key].system
        assert config["variants"][key]["prompt_id"] == variants[key].prompt_id
    assert config["variants"]["P2"]["same_prompt_as"] == "P1"
    assert config["experiment"]["generations_expected"] == 24


def test_shared_passage_selector_gives_all_variants_identical_evidence():
    variants = default_variants()
    passages = [_passage("c1", "A1", "texte un"), _passage("c2", "A2", "texte deux")]

    def count(messages):
        user = messages[1]["content"]
        return len(user.split()) + (40 if messages[0]["content"] == variants["P1"].system else 0)

    selected, excluded = select_shared_passages(
        "question", passages, [variants["P0"], variants["P1"]],
        count_tokens=count, input_budget_tokens=100,
    )
    assert [p["chunk_id"] for p in selected] == ["c1", "c2"]
    assert excluded == []
    for key in ("P0", "P1", "P2"):
        messages = build_messages("question", selected, variants[key])
        assert all(p["article_id"] in messages[1]["content"] for p in selected)


def test_shared_passage_selector_excludes_same_passage_for_all_conditions():
    variants = default_variants()
    passages = [_passage("large", "A1", "texte " * 80), _passage("small", "A2", "court")]
    selected, excluded = select_shared_passages(
        "question", passages, [variants["P0"], variants["P1"]],
        count_tokens=lambda messages: len(messages[1]["content"].split()),
        input_budget_tokens=30,
    )
    assert [p["chunk_id"] for p in selected] == ["small"]
    assert excluded == [{"chunk_id": "large", "reason": "common_input_token_budget"}]


def test_citation_validation_resolves_metadata_and_rejects_unknown_ids():
    p = _passage("c14", "LAB_LAW_65_99_ART_0014", "la période d'essai")
    result = citation_summary(
        "La période est fixée ici [[SOURCE:LAB_LAW_65_99_ART_0014]]. "
        "Une autre affirmation [[SOURCE:ARTICLE_INVENTE]].",
        [p],
    )
    assert result["marker_count"] == 2
    assert result["valid_marker_count"] == 1
    assert result["unique_valid_article_ids"] == ["LAB_LAW_65_99_ART_0014"]
    assert result["invalid_article_ids"] == ["ARTICLE_INVENTE"]
    assert result["references"][0]["source_url"] == p["source_url"]
    assert result["semantic_validity_assessed"] is False


def test_no_citations_has_undefined_rate_not_zero_quality_claim():
    result = citation_summary("Réponse sans marqueur.", [_passage("c", "A1", "text")])
    assert result["marker_count"] == 0
    assert result["structural_validity_rate"] is None


def test_reference_prompt_numeric_citation_resolves_only_unambiguous_context_number():
    p = _passage("c14", "LAB_LAW_65_99_ART_0014", "texte")
    valid = citation_summary("Conformément à l’article 14.", [p])
    assert valid["numeric_reference_count"] == 1
    assert valid["valid_citation_count"] == 1
    assert valid["unique_valid_article_ids"] == [p["article_id"]]
    duplicate_number = _passage("c2", "OTHER_ART_0014", "autre")
    ambiguous = citation_summary("Selon l'article 14.", [p, duplicate_number])
    assert ambiguous["valid_citation_count"] == 0
    assert ambiguous["invalid_article_ids"] == ["article_number:ambiguous:14"]
import importlib.util
from pathlib import Path



def test_phase06d_importer_rejects_zip_slip_paths():
    _IMPORT_MODULE.safe_name("phase06d_results.jsonl")
    for unsafe in ("../outside.json", "/absolute.json", "nested\\escape.json"):
        try:
            _IMPORT_MODULE.safe_name(unsafe)
        except ValueError as exc:
            assert "Unsafe ZIP" in str(exc)
        else:
            raise AssertionError(f"Accepted unsafe ZIP member: {unsafe}")
