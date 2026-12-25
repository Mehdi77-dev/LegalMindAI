"""Tests unitaires hors réseau pour le segmenteur juridique (Phase 3C)."""

from __future__ import annotations

import json
from pathlib import Path

from src.preprocessing.legal_segmenter import segment_document_articles


def _write_cleaned_fixture(path: Path, pages: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for p in pages:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")


def test_segmenter_handles_variants_multipage_toc_and_collisions(tmp_path: Path) -> None:
    """Teste Article premier, bis/ter, multipage, faux débuts, TOC et collisions."""
    cleaned_path = tmp_path / "TECH_LAW.jsonl"
    pages = [
        {
            "page_id": "TECH_LAW_PAGE_0001",
            "document_id": "TECH_LAW",
            "legal_domain": "labor_law",
            "legal_reference": "Loi tech",
            "document_type": "original_text",
            "language": "fr",
            "page_number": 1,
            "page_index": 0,
            "extraction_method": "pymupdf_text_dict",
            "raw_text": "",
            "cleaned_text": (
                "Préambule du texte.\n"
                "Article 1 ......... 10\n"
                "TITRE PREMIER : DISPOSITIONS\n"
                "Article premier : Disposition initiale.\n"
                "Article 2 bis : Début de l'article sur page 1."
            ),
        },
        {
            "page_id": "TECH_LAW_PAGE_0002",
            "document_id": "TECH_LAW",
            "legal_domain": "labor_law",
            "legal_reference": "Loi tech",
            "document_type": "original_text",
            "language": "fr",
            "page_number": 2,
            "page_index": 1,
            "extraction_method": "pymupdf_text_dict",
            "raw_text": "",
            "cleaned_text": (
                "Suite de l'article 2 bis conformément à l'article 1.\n"
                "Article 2 bis : Collision volontaire pour test.\n"
                "Art. 3 ter : Dernier article."
            ),
        },
    ]
    _write_cleaned_fixture(cleaned_path, pages)

    articles, unassigned, summary = segment_document_articles(cleaned_path)
    assert summary["article_count"] == 4
    assert [a["article_id"] for a in articles] == [
        "TECH_LAW_ART_0001",
        "TECH_LAW_ART_0002_BIS",
        "TECH_LAW_ART_0002_BIS_DUP2",
        "TECH_LAW_ART_0003_TER",
    ]
    assert articles[0]["title"] == "TITRE PREMIER : DISPOSITIONS"
    assert articles[1]["segmentation_status"] == "multipage"
    assert articles[1]["page_start"] == 1 and articles[1]["page_end"] == 2
    assert "article_id_collision" in articles[2]["quality_flags"]
    assert any(u["segment_type"] == "front_matter_and_preamble" for u in unassigned)


def test_ocr_uncertainty_propagation(tmp_path: Path) -> None:
    """Vérifie la propagation des incertitudes OCR vers les articles concernés."""
    cleaned_path = tmp_path / "OCR_LAW.jsonl"
    _write_cleaned_fixture(
        cleaned_path,
        [
            {
                "page_id": "OCR_LAW_PAGE_0001",
                "document_id": "OCR_LAW",
                "legal_domain": "consumer_protection",
                "page_number": 1,
                "page_index": 0,
                "extraction_method": "tesseract_ocr_colab",
                "human_review_required": True,
                "quality_flags": ["contains_low_confidence_words"],
                "raw_text": "",
                "cleaned_text": "Article 1 : Texte OCR incertain.",
            }
        ],
    )
    articles, _, _ = segment_document_articles(cleaned_path, ocr_review_pages={"OCR_LAW_PAGE_0001"})
    assert len(articles) == 1
    assert articles[0]["human_review_required"] is True
    assert articles[0]["verification_status"] == "ocr_review_required"
    assert articles[0]["eligible_for_reliable_retrieval"] is False


def test_attached_bis_quoted_articles_and_ocr_leading_noise(tmp_path: Path) -> None:
    """Teste bis collé (195bis), citation entre guillemets et bruit OCR ('‘ Article 136')."""
    cleaned_path = tmp_path / "MIX_LAW.jsonl"
    _write_cleaned_fixture(
        cleaned_path,
        [
            {
                "page_id": "MIX_LAW_PAGE_0001",
                "document_id": "MIX_LAW",
                "legal_domain": "consumer_protection",
                "page_number": 1,
                "page_index": 0,
                "extraction_method": "tesseract_ocr_colab",
                "human_review_required": True,
                "quality_flags": [],
                "raw_text": "",
                "cleaned_text": (
                    "‘ Article 136 : Texte OCR récupéré.\n"
                    "Article 195bis : Suffixe bis sans espace.\n"
                    "Article 42 « Citation d'un autre texte juridique. »\n"
                    "Article 30\n« Citation sur ligne suivante. »"
                ),
            }
        ],
    )
    articles, _, _ = segment_document_articles(cleaned_path, ocr_review_pages={"MIX_LAW_PAGE_0001"})
    assert [a["article_id"] for a in articles] == ["MIX_LAW_ART_0136", "MIX_LAW_ART_0195_BIS"]
    assert "Article 42 « Citation" in articles[1]["cleaned_article_text"]
    assert "Article 30\n« Citation sur ligne suivante." in articles[1]["cleaned_article_text"]


def test_unresolved_collision_excludes_both_original_and_dup(tmp_path: Path) -> None:
    """Vérifie qu'une collision non résolue exclut l'article d'origine et son _DUP2."""
    cleaned_path = tmp_path / "COLL_LAW.jsonl"
    _write_cleaned_fixture(
        cleaned_path,
        [
            {
                "page_id": "COLL_LAW_PAGE_0001",
                "document_id": "COLL_LAW",
                "legal_domain": "labor_law",
                "page_number": 1,
                "page_index": 0,
                "extraction_method": "pymupdf_text_dict",
                "raw_text": "",
                "cleaned_text": "Article 10 : Premier.\nArticle 10 : Collision non résolue.",
            }
        ],
    )
    articles, _, _ = segment_document_articles(cleaned_path)
    assert [a["article_id"] for a in articles] == ["COLL_LAW_ART_0010", "COLL_LAW_ART_0010_DUP2"]
    assert all(a["eligible_for_reliable_retrieval"] is False for a in articles)
    assert all(a["human_review_required"] is True for a in articles)


def test_con_law_31_08_articles_65_70_79_present_and_traceable() -> None:
    """Test de régression : Articles 65, 70 et 79 présents, uniques et tracés."""
    seg_path = Path(__file__).resolve().parent.parent / "data" / "interim" / "segmented_articles" / "consumer_protection" / "CON_LAW_31_08.jsonl"
    arts = {
        a["article_id"]: a
        for a in (json.loads(l) for l in seg_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    assert "CON_LAW_31_08_ART_0065" in arts
    assert "CON_LAW_31_08_ART_0070" in arts
    assert "CON_LAW_31_08_ART_0079" in arts
    assert "CON_LAW_31_08_ART_0070_DUP2" not in arts

    art65 = arts["CON_LAW_31_08_ART_0065"]
    assert art65["article_number"] == "65"
    assert art65["article_number_raw"] == "Atticle 65"
    assert "human_visual_correction_applied" in art65["quality_flags"]
    assert art65["eligible_for_reliable_retrieval"] is False
    assert art65["verification_status"] == "ocr_review_required"

    art70 = arts["CON_LAW_31_08_ART_0070"]
    assert art70["article_number"] == "70"
    assert "service après-vente" in art70["cleaned_article_text"]

    art79 = arts["CON_LAW_31_08_ART_0079"]
    assert art79["article_number"] == "79"
    assert art79["article_number_raw"] == "Article 70"
    assert "ouverture de crédit" in art79["cleaned_article_text"]
    assert "human_visual_correction_applied" in art79["quality_flags"]
    assert art79["eligible_for_reliable_retrieval"] is False
    assert art79["verification_status"] == "ocr_review_required"



