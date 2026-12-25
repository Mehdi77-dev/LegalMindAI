"""Tests unitaires hors réseau pour le workflow Colab OCR (Phase 3B-COLAB-1)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_ocr_legal_documents_colab.ipynb"
PREPARE_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "06_prepare_colab_ocr_bundle.py"
IMPORT_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "07_import_colab_ocr_results.py"
INPUT_BUNDLE_PATH = PROJECT_ROOT / "artifacts" / "colab" / "ocr_input_bundle.zip"


def _load_module(name: str, path: Path):
    """Charge dynamiquement un script Python par son chemin."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_colab_notebook_structure_and_python_syntax() -> None:
    """Vérifie la structure nbformat et la syntaxe Python de chaque cellule du notebook."""
    assert NOTEBOOK_PATH.is_file()
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 10

    full_text = ""
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        full_text += src + "\n"
        if cell["cell_type"] == "code" and not src.lstrip().startswith("!"):
            ast.parse(src)

    assert "tesseract-ocr-fra" in full_text
    assert "files.upload()" in full_text
    assert "files.download(" in full_text


def test_input_bundle_contains_only_con_law_31_08_and_no_secrets() -> None:
    """Vérifie que ocr_input_bundle.zip exclut les autres lois et tout secret."""
    assert INPUT_BUNDLE_PATH.is_file()
    with zipfile.ZipFile(INPUT_BUNDLE_PATH, "r") as zf:
        names = set(zf.namelist())

    assert names == {
        "data/raw/consumer_protection/CON_LAW_31_08.pdf",
        "configs/ocr.yaml",
        "configs/project.yaml",
        "data/raw/metadata/con_law_31_08_source_meta.json",
    }
    assert not any(".env" in n or "LAB_" in n or "OBL_" in n or "AR_REF" in n for n in names)


def _create_valid_output_bundle(tmp_path: Path, pdf_sha: str) -> Path:
    """Construit une archive ocr_output_bundle.zip technique valide dans tmp_path."""
    raw_manifest_dir = tmp_path / "data" / "raw" / "metadata"
    raw_manifest_dir.mkdir(parents=True, exist_ok=True)
    (raw_manifest_dir / "raw_manifest.json").write_text(
        json.dumps({"documents": [{"document_id": "CON_LAW_31_08", "sha256": pdf_sha}]}),
        encoding="utf-8",
    )

    pages_lines = []
    for idx in range(25):
        pages_lines.append(
            json.dumps(
                {
                    "page_id": f"CON_LAW_31_08_PAGE_{idx + 1:04d}",
                    "document_id": "CON_LAW_31_08",
                    "legal_domain": "consumer_protection",
                    "source_sha256": pdf_sha,
                    "page_number": idx + 1,
                    "page_index": idx,
                    "raw_text": f"Texte technique page {idx + 1}",
                    "character_count": 20,
                    "word_count": 4,
                    "extraction_method": "tesseract_ocr_colab",
                    "ocr_engine": "tesseract",
                    "ocr_dpi": 200,
                    "ocr_psm": 3,
                    "ocr_mean_confidence": 85.0,
                    "human_review_required": False,
                }
            )
        )

    files_content = {
        "data/interim/extracted_pages/consumer_protection/CON_LAW_31_08.jsonl": "\n".join(pages_lines) + "\n",
        "data/interim/raw_text/consumer_protection/CON_LAW_31_08.txt": "Texte brut\n",
        "data/interim/layout/consumer_protection/CON_LAW_31_08.jsonl": "{}\n",
        "data/interim/metadata/ocr_quality_report.json": json.dumps({"pages_processed": 25}),
        "data/interim/metadata/ocr_review_queue.jsonl": "",
        "reports/ocr_configuration_comparison.md": "# Comparaison\n",
    }

    output_files_meta = {}
    for rel, content in files_content.items():
        raw_bytes = content.encode("utf-8")
        output_files_meta[rel] = {
            "relative_path": rel,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "size_bytes": len(raw_bytes),
        }

    manifest_json = json.dumps(
        {
            "pipeline_version": "1.0.0",
            "document_id": "CON_LAW_31_08",
            "source_sha256": pdf_sha,
            "ocr_config": {"dpi": 200, "psm": 3},
            "output_files": output_files_meta,
        }
    )

    bundle_path = tmp_path / "ocr_output_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w") as zf:
        for rel, content in files_content.items():
            zf.writestr(rel, content)
        zf.writestr("data/interim/metadata/ocr_manifest.json", manifest_json)

    return bundle_path


def test_import_rejects_zip_slip_and_phase3a_overwrite(tmp_path: Path) -> None:
    """Vérifie le rejet des chemins dangereux et de la modification Phase 3A."""
    importer = _load_module("import_colab", IMPORT_SCRIPT_PATH)

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", "evil")
    with zipfile.ZipFile(evil_zip, "r") as zf:
        with pytest.raises(ValueError, match="Chemin dangereux"):
            importer.validate_zip_members(zf, tmp_path)

    p3a_zip = tmp_path / "p3a.zip"
    with zipfile.ZipFile(p3a_zip, "w") as zf:
        zf.writestr("data/interim/extracted_pages/labor_law/LAB_LAW_65_99.jsonl", "{}")
    with zipfile.ZipFile(p3a_zip, "r") as zf:
        with pytest.raises(ValueError, match="protection Phase 3A"):
            importer.validate_zip_members(zf, tmp_path)


def test_import_valid_bundle_and_idempotence(tmp_path: Path) -> None:
    """Vérifie l'importation valide des 25 pages et l'idempotence."""
    importer = _load_module("import_colab", IMPORT_SCRIPT_PATH)
    bundle_path = _create_valid_output_bundle(tmp_path, pdf_sha="a" * 64)

    res1 = importer.import_ocr_bundle(bundle_path, project_root=tmp_path)
    assert res1["status"] == "imported"
    assert res1["pages_verified"] == 25

    res2 = importer.import_ocr_bundle(bundle_path, project_root=tmp_path)
    assert res2["status"] == "skipped_idempotent"
