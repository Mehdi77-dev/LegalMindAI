"""Tests unitaires hors réseau pour le nettoyeur non destructif (Phase 3C)."""

from __future__ import annotations

import unicodedata

from src.preprocessing.text_cleaner import clean_page_text


def test_unicode_nfc_and_ligatures_normalized() -> None:
    """Vérifie la normalisation NFC et le remplacement des ligatures."""
    nfd_text = unicodedata.normalize("NFD", "Décret ﬁxant l’oﬀre\u00a0:\u0007")
    cleaned, trans = clean_page_text(nfd_text)
    assert unicodedata.is_normalized("NFC", cleaned)
    assert "fixant" in cleaned
    assert "offre" in cleaned
    assert "\u0007" not in cleaned
    rules = {t["rule"] for t in trans}
    assert "unicode_nfc" in rules
    assert "ligatures_and_nbsp" in rules
    assert "remove_control_chars" in rules


def test_preserves_accents_negations_dates_amounts_and_notes() -> None:
    """Vérifie la préservation stricte des éléments juridiques critiques."""
    sample = (
        "Article 15 : Le salarié ne peut pas percevoir moins de 3 500,00 DH "
        "(soit 60 % du SMIG) à compter du 01/01/2025, selon la loi n° 65-99.\n"
        "1- Note juridique importante à conserver."
    )
    cleaned, _ = clean_page_text(sample)
    assert "ne peut pas" in cleaned
    assert "3 500,00 DH" in cleaned
    assert "60 %" in cleaned
    assert "01/01/2025" in cleaned
    assert "65-99" in cleaned
    assert "1- Note juridique importante" in cleaned


def test_removes_running_headers_and_rejoins_hyphenated_words() -> None:
    """Vérifie la suppression des en-têtes BO/numéros de page et la césure."""
    sample = "- 4 -\nBULLETIN OFFICIEL\nL'employeur doit respec-\nter la loi n° 65-99."
    cleaned, trans = clean_page_text(sample)
    assert "- 4 -" not in cleaned
    assert "BULLETIN OFFICIEL" not in cleaned
    assert "respecter la loi n° 65-99." in cleaned
    rules = {t["rule"] for t in trans}
    assert "remove_running_headers_and_page_numbers" in rules
    assert "rejoin_hyphenated_words" in rules
