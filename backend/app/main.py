"""Thin HTTP presentation layer for the frozen LegalMind delivery service.

This module never imports Transformers, PyTorch, FAISS, or model adapters.
Inference is delegated to an explicitly configured private endpoint.
"""
from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator


class InferenceUnavailable(RuntimeError):
    """No inference endpoint is configured or reachable."""


class InferenceProtocolError(RuntimeError):
    """The configured endpoint did not return the delivery service contract."""


class InferenceGateway(Protocol):
    def availability(self) -> dict[str, Any]: ...
    def answer(self, question: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class GatewaySettings:
    answer_url: str | None
    health_url: str | None
    token: str | None
    timeout_seconds: float

    @classmethod
    def from_env(cls) -> "GatewaySettings":
        raw_timeout = os.getenv("LEGALMIND_INFERENCE_TIMEOUT_SECONDS", "90")
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise ValueError("LEGALMIND_INFERENCE_TIMEOUT_SECONDS must be numeric") from exc
        if not 1 <= timeout <= 600:
            raise ValueError("LEGALMIND_INFERENCE_TIMEOUT_SECONDS must be between 1 and 600")
        return cls(
            answer_url=os.getenv("LEGALMIND_INFERENCE_URL") or None,
            health_url=os.getenv("LEGALMIND_INFERENCE_HEALTH_URL") or None,
            token=os.getenv("LEGALMIND_INFERENCE_TOKEN") or None,
            timeout_seconds=timeout,
        )


class HttpInferenceGateway:
    """Relay to an endpoint wrapping Phase06G6DeliveryService."""

    def __init__(self, settings: GatewaySettings):
        self.settings = settings

    def _request(self, url: str, *, body: bytes | None = None) -> Any:
        headers = {"Accept": "application/json"}
        method = "GET"
        if body is not None:
            method = "POST"
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self.settings.token:
            headers["Authorization"] = f"Bearer {self.settings.token}"
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout_seconds) as response:
                payload = response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise InferenceUnavailable(f"Inference endpoint request failed: {exc}") from exc
        try:
            return json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InferenceProtocolError("Inference endpoint did not return UTF-8 JSON") from exc

    def availability(self) -> dict[str, Any]:
        if not self.settings.answer_url:
            return {"configured": False, "available": False, "reason": "inference_endpoint_not_configured"}
        if not self.settings.health_url:
            return {"configured": True, "available": None, "reason": "health_probe_not_configured"}
        try:
            result = self._request(self.settings.health_url)
        except (InferenceUnavailable, InferenceProtocolError) as exc:
            return {"configured": True, "available": False, "reason": str(exc)}
        if not isinstance(result, dict):
            return {"configured": True, "available": None, "reason": "health_contract_must_be_json_object"}
        available = result.get("inference_available")
        if not isinstance(available, bool):
            return {"configured": True, "available": None, "reason": "health_contract_missing_inference_available"}
        return {"configured": True, "available": available, "reason": result.get("reason")}

    def answer(self, question: str) -> dict[str, Any]:
        if not self.settings.answer_url:
            raise InferenceUnavailable("LEGALMIND_INFERENCE_URL is not configured")
        payload = json.dumps({"question": question}, ensure_ascii=False).encode("utf-8")
        result = self._request(self.settings.answer_url, body=payload)
        if not isinstance(result, dict):
            raise InferenceProtocolError("Endpoint response must be a JSON object")
        if result.get("schema_version") != "phase06g6_delivery_v1" or not isinstance(result.get("public"), dict):
            raise InferenceProtocolError("Endpoint response does not match phase06g6_delivery_v1")
        public = result["public"]
        if not isinstance(public.get("answer"), str) or not isinstance(public.get("sources", []), list):
            raise InferenceProtocolError("Endpoint public answer/sources fields are invalid")
        if not isinstance(result.get("audit"), dict):
            raise InferenceProtocolError("Endpoint response is missing its audit object")
        return result


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La question ne peut pas être vide.")
        return value


class SourceView(BaseModel):
    article_id: str | None = None
    article_number: str | None = None
    document_id: str | None = None
    document_title: str | None = None
    chunk_id: str | None = None
    text: str | None = None
    pages: list[int | str] = Field(default_factory=list)
    url: str | None = None


class AnswerResponse(BaseModel):
    request_id: str
    status: str
    answer: str
    display_kind: str | None = None
    publication_allowed: bool
    legal_answer_allowed: bool
    sources: list[SourceView]
    inference_available: bool = True


class JsonlTrace:
    """Optional local audit trace. Disabled unless a file path is configured."""

    def __init__(self, path: str | None):
        self.path = Path(path).expanduser() if path else None
        self._lock = threading.Lock()

    def append(self, value: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(line + "\n")


def _source_views(items: list[Any], passages: list[Any] | None = None) -> list[dict[str, Any]]:
    allowed = {"article_id", "article_number", "document_id", "document_title", "chunk_id", "text", "pages", "url"}
    result: list[dict[str, Any]] = []
    passages = passages or []
    for item in items:
        if not isinstance(item, dict):
            continue
        source = {key: item[key] for key in allowed if key in item}
        matching = [passage for passage in passages if isinstance(passage, dict) and (
            (source.get("chunk_id") and passage.get("chunk_id") == source["chunk_id"])
            or (source.get("article_id") and passage.get("parent_article_id", passage.get("article_id")) == source["article_id"])
        )]
        if matching:
            passage = matching[0]
            aliases = {
                "article_id": ("parent_article_id", "article_id"),
                "article_number": ("article_number",),
                "document_id": ("document_id",),
                "document_title": ("document_title",),
                "chunk_id": ("chunk_id",),
                "text": ("text", "passage_text", "chunk_text"),
                "pages": ("pages", "source_pages"),
                "url": ("url", "official_url", "source_url"),
            }
            for output_key, input_keys in aliases.items():
                if source.get(output_key) in (None, "", []):
                    for input_key in input_keys:
                        if passage.get(input_key) not in (None, "", []):
                            source[output_key] = passage[input_key]
                            break
        # Accommodate the canonical service's source excerpt naming without
        # altering the legal text.
        if "text" not in source and isinstance(item.get("passage_text"), str):
            source["text"] = item["passage_text"]
        if "url" not in source and isinstance(item.get("official_url"), str):
            source["url"] = item["official_url"]
        if "url" not in source and isinstance(item.get("source_url"), str):
            source["url"] = item["source_url"]
        if "pages" not in source and isinstance(item.get("source_pages"), list):
            source["pages"] = item["source_pages"]
        result.append(source)
    return result


def create_app(gateway: InferenceGateway | None = None, *, trace: JsonlTrace | None = None) -> FastAPI:
    gateway = gateway or HttpInferenceGateway(GatewaySettings.from_env())
    trace = trace or JsonlTrace(os.getenv("LEGALMIND_TRACE_FILE"))
    app = FastAPI(title="LegalMind AI Demo API", version="0.1.0")
    origins = [origin.strip() for origin in os.getenv("LEGALMIND_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",") if origin.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"application": "available", "inference": gateway.availability()}

    @app.get("/api/ready")
    def ready() -> dict[str, Any]:
        status = gateway.availability()
        if status.get("available") is not True:
            raise HTTPException(status_code=503, detail={"code": "inference_unavailable", **status})
        return {"application": "available", "inference": status}

    @app.post("/api/qa", response_model=AnswerResponse)
    def ask(payload: QuestionRequest, request: Request) -> AnswerResponse:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        try:
            envelope = gateway.answer(payload.question)
        except InferenceUnavailable as exc:
            trace.append({"schema_version": "phase08_trace_v1", "request_id": request_id,
                          "question": payload.question, "raw_response": None,
                          "displayed_response": None, "status": "inference_unavailable",
                          "generation_attempted": False, "error": str(exc)})
            raise HTTPException(status_code=503, detail={"code": "inference_unavailable", "message": str(exc), "request_id": request_id}) from exc
        except InferenceProtocolError as exc:
            trace.append({"schema_version": "phase08_trace_v1", "request_id": request_id,
                          "question": payload.question, "raw_response": None,
                          "displayed_response": None, "status": "inference_protocol_error",
                          "generation_attempted": False, "error": str(exc)})
            raise HTTPException(status_code=502, detail={"code": "inference_protocol_error", "message": str(exc), "request_id": request_id}) from exc
        except Exception as exc:
            # Do not return upstream raw content or stack traces to the browser.
            trace.append({"schema_version": "phase08_trace_v1", "request_id": request_id,
                          "question": payload.question, "raw_response": None,
                          "displayed_response": None, "status": "inference_request_failed",
                          "generation_attempted": False,
                          "error": {"class": type(exc).__name__, "message": str(exc)}})
            raise HTTPException(status_code=502, detail={"code": "inference_request_failed", "message": type(exc).__name__, "request_id": request_id}) from exc

        public = envelope["public"]
        displayed = public["answer"]
        audit = envelope["audit"]
        sources = _source_views(public.get("sources", []), audit.get("retrieved_passages", []))
        trace.append({
            "schema_version": "phase08_trace_v1", "request_id": request_id,
            "question": payload.question, "raw_response": audit.get("raw_response"),
            "displayed_response": displayed, "status": public.get("status"),
            "generation_attempted": bool(audit.get("generation_attempted", False)),
            "truncated": bool(audit.get("truncated", False)),
            "publication_allowed": bool(public.get("publication_allowed")),
            "legal_answer_allowed": bool(public.get("legal_answer_allowed")),
            "sources": sources, "guardrail_decision": audit.get("guardrail_decision"),
            "latency_ms": audit.get("latency_ms"), "token_counts": audit.get("token_counts"),
            "models": audit.get("models"), "policy_version": audit.get("policy_version"),
        })
        return AnswerResponse(
            request_id=request_id,
            status=str(public.get("status", "unknown")),
            answer=displayed,
            display_kind=public.get("display_kind"),
            publication_allowed=bool(public.get("publication_allowed")),
            legal_answer_allowed=bool(public.get("legal_answer_allowed")),
            sources=[SourceView.model_validate(item) for item in sources],
        )

    return app


app = create_app()
