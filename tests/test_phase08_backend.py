from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.app.main import InferenceUnavailable, JsonlTrace, create_app


class FakeGateway:
    def __init__(self, envelope=None, error=None):
        self.envelope = envelope
        self.error = error
        self.questions = []

    def availability(self):
        return {"configured": True, "available": self.error is None}

    def answer(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.envelope


def envelope(answer="Réponse de démonstration.", *, legal=True):
    return {
        "schema_version": "phase06g6_delivery_v1",
        "public": {
            "status": "answered" if legal else "out_of_scope",
            "answer": answer,
            "display_kind": "legal_answer" if legal else "abstention",
            "publication_allowed": True,
            "legal_answer_allowed": legal,
            "sources": [{
                "article_id": "DOC_ART_1", "article_number": "1", "document_id": "DOC",
                "document_title": "Dahir formant Code des obligations et contrats",
                "chunk_id": "DOC_ART_1__C000", "passage_text": "Passage test.",
                "pages": [1], "official_url": "https://example.invalid/source",
            }] if legal else [],
        },
        "audit": {"raw_response": "Texte brut privé", "guardrail_decision": {"reason_codes": []},
                   "latency_ms": {}, "token_counts": {}, "models": {}, "policy_version": "test"},
    }


def test_answer_contract_and_private_raw_trace(tmp_path):
    gateway = FakeGateway(envelope())
    trace_path = tmp_path / "traces" / "phase08.jsonl"
    client = TestClient(create_app(gateway, trace=JsonlTrace(str(trace_path))))
    response = client.post("/api/qa", json={"question": "Quelle est la règle ?"})
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "Réponse de démonstration."
    assert data["sources"][0]["article_number"] == "1"
    assert "raw_response" not in data
    row = json.loads(trace_path.read_text(encoding="utf-8"))
    assert row["raw_response"] == "Texte brut privé"
    assert row["displayed_response"] == data["answer"]


def test_abstention_is_displayed_without_sources():
    client = TestClient(create_app(FakeGateway(envelope("Ce sujet est hors périmètre.", legal=False))))
    response = client.post("/api/qa", json={"question": "Question hors corpus ?"})
    assert response.status_code == 200
    assert response.json()["legal_answer_allowed"] is False
    assert response.json()["answer"] == "Ce sujet est hors périmètre."
    assert response.json()["sources"] == []


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_invalid_question_rejected(question):
    response = TestClient(create_app(FakeGateway(envelope()))).post("/api/qa", json={"question": question})
    assert response.status_code == 422


def test_unavailable_inference_is_explicit_503(tmp_path):
    trace_path = tmp_path / "unavailable.jsonl"
    client = TestClient(create_app(
        FakeGateway(error=InferenceUnavailable("not configured")), trace=JsonlTrace(str(trace_path))
    ))
    assert client.get("/api/health").json()["application"] == "available"
    assert client.get("/api/ready").status_code == 503
    response = client.post("/api/qa", json={"question": "Question ?"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "inference_unavailable"
    row = json.loads(trace_path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["raw_response"] is None
    assert row["displayed_response"] is None
    assert row["generation_attempted"] is False


def test_abstention_does_not_claim_legal_answer():
    client = TestClient(create_app(FakeGateway(envelope("Je ne peux pas répondre avec ce corpus.", legal=False))))
    data = client.post("/api/qa", json={"question": "Question ?"}).json()
    assert data["publication_allowed"] is True
    assert data["legal_answer_allowed"] is False
