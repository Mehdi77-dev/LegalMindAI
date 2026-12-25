"""Stable synchronous service contract for the future API layer."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any
import time

from src.generation.guardrails import GuardrailEngine
from src.generation.rag_pipeline import RAGPipeline, TextGenerator


class RunMode(str, Enum):
    LLM_ONLY = "llm_only"
    RAG_BASELINE = "rag_baseline_p0"
    RAG_GUARDED = "rag_guarded"


@dataclass
class RAGService:
    retriever: Any
    encoder: Any
    generator: TextGenerator | None
    guardrails: GuardrailEngine | None = None
    input_budget_tokens: int = 2048
    top_k: int = 5

    def run(self, question: str, mode: RunMode | str = RunMode.RAG_BASELINE) -> dict[str, Any]:
        try:
            selected_mode = RunMode(mode)
        except ValueError as exc:
            raise ValueError(f"Unsupported RAG mode: {mode}") from exc
        if selected_mode == RunMode.RAG_GUARDED and self.guardrails is None:
            raise RuntimeError("rag_guarded mode requires an explicit GuardrailEngine")
        q = str(question or "").strip()
        if selected_mode == RunMode.LLM_ONLY:
            result = self._run_llm_only(q)
        else:
            guarded = selected_mode == RunMode.RAG_GUARDED
            pipeline = RAGPipeline(
                self.retriever, self.encoder, self.generator,
                input_budget_tokens=self.input_budget_tokens,
                top_k=self.top_k,
                guardrail_engine=self.guardrails if guarded else None,
            )
            result = pipeline.run(q)
        return self._contract(q, selected_mode, result)

    def _run_llm_only(self, question: str) -> dict[str, Any]:
        base = {"status": "generation_error", "answer": None, "citations": [], "retrieved_passages": [],
                "included_articles": [], "excluded_passages": [], "latency_ms": {}, "token_counts": {},
                "models": {"generator": None}, "warnings": ["Aucune source juridique n'a été fournie au mode llm_only."],
                "truncated": False, "generation_attempted": False}
        if not question:
            base["status"] = "invalid_question"
            base["warnings"].append("La question est vide.")
            return base
        if self.generator is None:
            base["status"] = "generator_unavailable"
            return base
        base["models"]["generator"] = {"model_id": self.generator.model_id, "revision": self.generator.revision}
        try:
            start = time.perf_counter()
            base["generation_attempted"] = True
            generated = self.generator.generate(question, "")
            base["latency_ms"]["generation"] = float(generated.get("generation_ms", (time.perf_counter() - start) * 1000))
            base["answer"] = str(generated.get("text", ""))
            base["token_counts"] = {"output": generated.get("output_tokens")}
            base["truncated"] = bool(generated.get("truncated", False))
            base["status"] = "generated_truncated" if base["truncated"] else ("generated" if base["answer"].strip() else "generation_error")
        except Exception as exc:
            base["status"] = "generation_error"
            base["warnings"].append(f"{type(exc).__name__}: {exc}")
        return base

    @staticmethod
    def _contract(question: str, mode: RunMode, result: dict[str, Any]) -> dict[str, Any]:
        status = str(result.get("status", "generation_error"))
        publishable = status in {"generated", "answered", "partial_answer"}
        citations = result.get("citations", []) or []
        public = {
            "status": status,
            "answer": result.get("answer") if publishable else None,
            "citations": citations,
            "sources": citations,
            "warnings": list(result.get("warnings", [])),
            "limitations": list(result.get("decision", {}).get("limitations", [])),
        }
        return {
            "schema_version": "1.0",
            "mode": mode.value,
            "public": public,
            "audit": {
                "question": question,
                "raw_answer": result.get("answer"),
                "retrieved_passages": result.get("retrieved_passages", []),
                "included_articles": result.get("included_articles", []),
                "excluded_passages": result.get("excluded_passages", []),
                "pre_generation_decision": result.get("pre_generation_decision"),
                "decision": result.get("decision"),
                "citation_audit": result.get("citation_audit"),
                "latency_ms": result.get("latency_ms", {}),
                "token_counts": result.get("token_counts", {}),
                "models": result.get("models", {}),
                "truncated": bool(result.get("truncated", False)),
                "generation_attempted": bool(result.get("generation_attempted", False)),
                "warnings": list(result.get("warnings", [])),
            },
        }
