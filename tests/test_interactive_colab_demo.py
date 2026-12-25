from __future__ import annotations

import json
import sys
import types

import pytest

from src.analysis.colab_interactive_demo import ask_and_render, extract_verified_bundle


def install_display_double(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    rendered: list[str] = []
    package = types.ModuleType("IPython")
    package.__path__ = []  # type: ignore[attr-defined]
    display_module = types.ModuleType("IPython.display")

    class Markdown:
        def __init__(self, text: str):
            self.data = text

    def display(item):
        rendered.append(getattr(item, "data", str(item)))

    display_module.Markdown = Markdown  # type: ignore[attr-defined]
    display_module.display = display  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", package)
    monkeypatch.setitem(sys.modules, "IPython.display", display_module)
    return rendered


class ReusableServiceDouble:
    def __init__(self):
        self.questions: list[str] = []

    def run(self, question: str) -> dict:
        self.questions.append(question)
        return {
            "schema_version": "phase06g6_delivery_v1",
            "public": {
                "status": "answer_allowed_unverified",
                "answer": "Réponse publiée <script>alert('x')</script>",
                "display_kind": "legal_answer",
                "sources": [{"article_id": "A1", "article_number": "7", "document_id": "DOC", "source_pages": [1], "source_url": "https://example.invalid/source"}],
            },
            "audit": {
                "raw_response": "Réponse brute",
                "generation_attempted": True,
                "publication": {"publication_allowed": True, "legal_answer_allowed": True, "reason_codes": []},
                "included_articles": ["A1"],
                "retrieved_passages": [{"article_id": "A1", "article_number": "7", "document_id": "DOC", "document_title": "Texte", "chunk_id": "C1", "source_pages": [1], "source_url": "https://example.invalid/source", "similarity_score": 0.7, "text": "Extrait <script> non exécutable"}],
                "excluded_passages": [],
                "latency_ms": {"query_encoding": 1.0, "faiss_search_and_hydration": 2.0, "generation": 3.0, "pipeline_total": 6.0},
            },
        }


def test_reuses_initialized_service_for_multiple_questions_and_checkpoints(tmp_path, monkeypatch):
    rendered = install_display_double(monkeypatch)
    service = ReusableServiceDouble()
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("", encoding="utf-8")
    session = {"service": service, "encoder_load_ms": 12.0, "generator_load_ms": 17.5}

    ask_and_render(session, "Question libre une", trace_path, "bundle-sha")
    ask_and_render(session, "Question libre deux", trace_path, "bundle-sha")

    assert service.questions == ["Question libre une", "Question libre deux"]
    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["result"]["audit"]["raw_response"] == "Réponse brute"
    assert records[0]["result"]["public"]["answer"].startswith("Réponse publiée")
    assert "Passage effectivement transmis" in "\n".join(rendered)


def test_display_exposes_published_sources_and_escapes_user_and_document_text(tmp_path, monkeypatch):
    rendered = install_display_double(monkeypatch)
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("", encoding="utf-8")
    session = {"service": ReusableServiceDouble(), "encoder_load_ms": 10.0, "generator_load_ms": 10.0}

    ask_and_render(session, "Question <script> dangereuse", trace_path, "bundle-sha")

    output = "\n".join(rendered)
    assert "&lt;script&gt;" in output
    assert "`A1` — article 7" in output
    assert "structurellement résolues" in output
    assert "Extrait &lt;script&gt; non exécutable" in output


def test_technical_exception_is_traced_as_error_not_functional_abstention(tmp_path, monkeypatch):
    rendered = install_display_double(monkeypatch)

    class BrokenService:
        def run(self, question):
            raise RuntimeError("FAISS unavailable")

    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("", encoding="utf-8")
    record = ask_and_render({"service": BrokenService(), "encoder_load_ms": 0.0, "generator_load_ms": 0.0},
                            "Question", trace_path, "bundle-sha")

    saved = json.loads(trace_path.read_text(encoding="utf-8").strip())
    assert record["technical_error"]["stage"] == "service.run"
    assert record["technical_error"]["class"] == "RuntimeError"
    assert "FAISS unavailable" in record["technical_error"]["message"]
    assert "Traceback" in record["technical_error"]["traceback"]
    assert saved == record
    assert "Erreur technique non masquée" in "\n".join(rendered)
    assert "abstention" not in "\n".join(rendered).lower()


def test_bundle_extraction_rejects_zip_slip_before_extracting(tmp_path):
    archive = tmp_path / "unsafe.zip"
    outside = tmp_path / "escaped.txt"
    import zipfile
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped.txt", "no")

    with pytest.raises(ValueError, match="Unsafe ZIP member path"):
        extract_verified_bundle(archive, tmp_path / "extract")
    assert not outside.exists()
