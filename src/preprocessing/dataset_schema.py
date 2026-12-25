"""Schéma Pydantic officiel du dataset juridique final (Phase 3D — LegalMind AI)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DATASET_SCHEMA_VERSION = "1.0.0"
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class SourceFragment(BaseModel):
    """Fragment source d'un article sur une page donnée."""

    model_config = ConfigDict(extra="forbid")

    page_id: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    line_count: int = Field(..., ge=1)


class DocumentaryCorrectionRef(BaseModel):
    """Référence traçable vers une correction documentaire versionnée."""

    model_config = ConfigDict(extra="forbid")

    correction_id: str = Field(..., min_length=1)
    correction_type: str = Field(..., min_length=1)
    evidence_capture: str = Field(..., min_length=1)
    validation_date: str = Field(..., min_length=1)
    verification_scope: str = Field(..., min_length=1)


class LegalArticleRecord(BaseModel):
    """Enregistrement standardisé d'un article juridique dans le dataset final."""

    model_config = ConfigDict(extra="forbid")

    # IDENTIFICATION
    article_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    legal_reference: str = Field(..., min_length=1)
    document_type: Literal[
        "original_text",
        "consolidated_text",
        "amending_text",
        "implementing_decree",
    ]
    document_title: str = Field(..., min_length=1)
    legal_domain: Literal["labor_law", "obligations_contracts", "consumer_protection"]
    country: str = Field(..., min_length=1)
    language: Literal["fr"]
    corpus_scope: Literal["initial_fr_corpus"]

    # STRUCTURE JURIDIQUE
    article_number: str = Field(..., min_length=1)
    article_number_raw: str = Field(..., min_length=1)
    article_title: str | None = None
    book: str | None = None
    part: str | None = None
    title: str | None = None
    chapter: str | None = None
    section: str | None = None
    subsection: str | None = None

    # CONTENU
    raw_article_text: str = Field(..., min_length=1)
    cleaned_article_text: str = Field(..., min_length=1)
    character_count: int = Field(..., ge=1)
    word_count: int = Field(..., ge=1)

    # PROVENANCE
    source_url: str = Field(..., min_length=1)
    source_sha256: str = Field(..., min_length=64, max_length=64)
    source_relative_path: str = Field(..., min_length=1)
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    source_page_ids: list[str] = Field(..., min_length=1)
    source_fragments: list[SourceFragment] = Field(..., min_length=1)
    publication_date: str | None = None
    consolidation_date: str | None = None
    version_status: str = Field(..., min_length=1)

    # QUALITÉ
    extraction_method: Literal["pymupdf_text_dict", "tesseract_ocr_colab"]
    segmentation_status: Literal["single_page", "multipage"]
    verification_status: Literal["native_text", "ocr_review_required", "human_verified"]
    human_review_required: bool
    ocr_quality_flags: list[str] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)
    eligible_for_reliable_retrieval: bool
    retrieval_exclusion_reasons: list[str] = Field(default_factory=list)
    legal_currency_status: str = Field(..., min_length=1)

    # REPRODUCTIBILITÉ & CORRECTIONS
    segmentation_pipeline_version: str = Field(..., min_length=1)
    dataset_schema_version: str = Field(..., min_length=1)
    dataset_version: str = Field(..., min_length=1)
    processed_at_utc: str = Field(..., min_length=1)
    documentary_corrections: list[DocumentaryCorrectionRef] = Field(default_factory=list)

    @field_validator("publication_date", "consolidation_date")
    @classmethod
    def validate_iso_date_or_none(cls, value: str | None) -> str | None:
        """Valide que toute date non nulle est au format ISO YYYY-MM-DD."""
        if value is not None and not ISO_DATE_RE.match(value):
            raise ValueError(f"Date ISO invalide (attendu YYYY-MM-DD) : {value}")
        return value

    @model_validator(mode="after")
    def validate_cross_field_consistency(self) -> "LegalArticleRecord":
        """Vérifie les invariants entre pages, textes et éligibilité OCR."""
        if self.page_end < self.page_start:
            raise ValueError(f"page_end ({self.page_end}) < page_start ({self.page_start})")
        if self.character_count != len(self.cleaned_article_text):
            raise ValueError("character_count incohérent avec cleaned_article_text")
        if self.word_count != len(self.cleaned_article_text.split()):
            raise ValueError("word_count incohérent avec cleaned_article_text")
        if self.verification_status == "ocr_review_required" and self.eligible_for_reliable_retrieval:
            raise ValueError("Un article OCR non validé ne peut pas être éligible au retrieval fiable.")
        if not self.eligible_for_reliable_retrieval and not self.retrieval_exclusion_reasons:
            raise ValueError("Tout article exclu du retrieval fiable doit avoir un motif d'exclusion.")
        if self.eligible_for_reliable_retrieval and self.retrieval_exclusion_reasons:
            raise ValueError("Un article éligible ne doit pas contenir de motif d'exclusion.")
        return self
