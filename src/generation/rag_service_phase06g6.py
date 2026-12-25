"""Opt-in 6G.6 delivery candidate; the historical RAGService stays untouched."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import hashlib
from pathlib import Path
import platform
import time
from typing import Any

import yaml

from src.generation.phase06g6_evaluation import evaluate_record
from src.generation.publication_contract_v2_experimental import decide_publication_v2
from src.generation.rag_pipeline_delivery import RAGPipeline
from src.generation.guardrails_v3_experimental import ExperimentalGuardrailsV3


def _versions() -> dict[str, Any]:
    result: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "accelerate", "huggingface-hub", "tokenizers", "safetensors", "sentence-transformers", "faiss-cpu", "numpy"):
        try:
            result[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result[package] = None
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _configured_prompt(config: dict[str, Any]) -> str:
    """Return the P0 text from the candidate's canonical YAML location."""
    try:
        prompt = config["generator"]["system"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Candidate config is missing generator.system (P0 prompt)") from exc
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Candidate config generator.system must be a non-empty string")
    return prompt


@dataclass
class Phase06G6DeliveryService:
    """RAG pipeline plus 6G.6 policy, injected with runtime components.

    No model is constructed by this class. Colab owns encoder/generator loading;
    tests can inject lightweight doubles.
    """
    retriever: Any
    encoder: Any
    generator: Any | None
    scope_config: dict[str, Any]
    alias_config: dict[str, Any]
    config: dict[str, Any]

    @classmethod
    def from_config(cls, config_path: str | Path, *, retriever: Any, encoder: Any,
                    generator: Any | None, scope_config: dict[str, Any],
                    alias_config: dict[str, Any]) -> "Phase06G6DeliveryService":
        config_path = Path(config_path).resolve()
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if config.get("profile_id") != "legalmind_phase06g6_delivery_candidate_v1":
            raise ValueError("Unexpected 6G.6 candidate profile")
        project_root = config_path.parents[1]
        scope_file = project_root / config["guardrails"]["scope_policy"]
        aliases_file = project_root / config["guardrails"]["attribution_aliases"]
        effective_scope = yaml.safe_load(scope_file.read_text(encoding="utf-8"))
        effective_aliases = yaml.safe_load(aliases_file.read_text(encoding="utf-8"))
        if scope_config != effective_scope or alias_config != effective_aliases:
            raise ValueError("Injected policy/alias configuration differs from the hashed candidate files")
        verified_hashes = {}
        for item in config.get("integrity", {}).get("files", []):
            artifact = (project_root / item["path"]).resolve()
            if not artifact.is_file():
                raise FileNotFoundError(f"Candidate artifact missing: {item['path']}")
            actual_sha = _sha256(artifact)
            if actual_sha.casefold() != str(item["sha256"]).casefold():
                raise ValueError(f"Candidate SHA-256 mismatch: {item['path']}")
            verified_hashes[item["path"]] = actual_sha
        for item in config.get("integrity", {}).get("modules", []):
            module_path = (project_root / item["path"]).resolve()
            if not module_path.is_file():
                raise FileNotFoundError(f"Candidate service module missing: {item['path']}")
            actual_sha = _sha256(module_path)
            if actual_sha.casefold() != str(item["sha256"]).casefold():
                raise ValueError(f"Candidate module SHA-256 mismatch: {item['path']}")
            verified_hashes[item["path"]] = actual_sha
        expected_r = config["retriever"]
        if (getattr(encoder, "model_id", None), getattr(encoder, "revision", None), getattr(encoder, "dimension", None)) != (
                expected_r["model_id"], expected_r["revision"], int(expected_r["dimension"])):
            raise ValueError("Injected query encoder does not match the frozen BGE-M3 candidate")
        if generator is not None:
            expected_g = config["generator"]
            actual = (getattr(generator, "model_id", None), getattr(generator, "revision", None),
                      getattr(generator, "max_new_tokens", None))
            if actual != (expected_g["model_id"], expected_g["revision"], int(expected_g["max_new_tokens"])):
                raise ValueError("Injected generator model/revision/output budget does not match the candidate config")
            # The delivery candidate keeps the P0 system text under
            # generator.system (the same location used by the Colab adapter).
            prompt_system = _configured_prompt(config)
            actual_prompt = getattr(generator, "system_prompt", None)
            if actual_prompt is not None and actual_prompt != prompt_system:
                raise ValueError("Injected generator prompt differs from P0")
            device = getattr(generator, "device", None)
            if device is not None and not str(device).startswith("cuda"):
                raise ValueError("This delivery candidate requires a Colab CUDA device for FP16")
            model = getattr(generator, "model", None)
            if model is not None:
                try:
                    dtype = str(next(model.parameters()).dtype)
                except (AttributeError, StopIteration, TypeError) as exc:
                    raise ValueError("Cannot verify injected generator parameter dtype") from exc
                if dtype != "torch.float16":
                    raise ValueError(f"Injected generator dtype {dtype} != torch.float16")
        runtime_actual = _versions()
        runtime_mismatches = {name: {"expected": str(expected), "actual": runtime_actual.get(name)}
            for name, expected in config.get("runtime_versions", {}).get("target_package_set", {}).items()
            if runtime_actual.get(name) != str(expected)}
        if runtime_mismatches:
            raise RuntimeError(f"Effective runtime versions differ from candidate pins: {runtime_mismatches}")
        config["_runtime_provenance"] = {"config_path": str(config_path),
            "config_sha256": _sha256(config_path), "verified_artifact_sha256": verified_hashes,
            "effective_versions": runtime_actual, "runtime_version_mismatches": runtime_mismatches}
        return cls(retriever, encoder, generator, scope_config, alias_config, config)

    def run(self, question: str) -> dict[str, Any]:
        q = str(question or "").strip()
        scope_guard = ExperimentalGuardrailsV3(self.scope_config)
        started = time.perf_counter()
        pre = scope_guard.precheck(q)
        if not pre.get("generation_allowed", False):
            publication = decide_publication_v2(generation_attempted=False,
                generation_status=str(pre["status"]), raw_response=None, finish_reason=None,
                truncated=False, attribution=None, guardrail_decision=pre)
            return self._result(
                question=q,
                decision=pre,
                pipeline=None,
                publication=publication,
                evaluation={},
                latencies=None,
                token_counts=None,
            )

        pipeline = RAGPipeline(self.retriever, self.encoder, self.generator,
            input_budget_tokens=int(self.config["context"]["input_budget_tokens"]),
            top_k=int(self.config["retriever"]["top_k_parent_articles"]), guardrail_engine=None)
        result = pipeline.run(q)
        result["latency_ms"]["pipeline_total"] = (time.perf_counter() - started) * 1000
        attempted = bool(result.get("generation_attempted"))
        raw = result.get("answer")
        truncated = bool(result.get("truncated", False))
        finish_reason = result.get("finish_reason")
        if attempted:
            evaluation = evaluate_record(q, result.get("retrieved_passages", []), generation_attempted=True,
                generation_status="generated" if raw else "generation_error", raw_response=raw,
                finish_reason=finish_reason, truncated=truncated, scope_config=self.scope_config,
                alias_config=self.alias_config)
            publication = evaluation["publication"]
            guard_decision = evaluation["guardrail_decision"]
        else:
            status = str(result.get("status") or "generation_error")
            guard_decision = {"status": status, "reason_code": result.get("status_reason", status),
                              "signals": {"pipeline_warnings": result.get("warnings", [])}}
            publication = decide_publication_v2(generation_attempted=False,
                generation_status=status, raw_response=raw, finish_reason=finish_reason,
                truncated=truncated, attribution=None, guardrail_decision=guard_decision)
            evaluation = None
        return self._result(
            question=q,
            decision=guard_decision,
            pipeline=result,
            publication=publication,
            evaluation=evaluation or {},
            latencies=result.get("latency_ms"),
            token_counts=result.get("token_counts"),
        )

    def _result(self, question: str, decision: dict[str, Any], pipeline: dict[str, Any] | None,
                publication: dict[str, Any], evaluation: dict[str, Any], latencies: dict[str, Any] | None,
                token_counts: dict[str, Any] | None) -> dict[str, Any]:
        pipeline = pipeline or {}
        latency_values: dict[str, Any] = {
            "query_encoding": None,
            "faiss_search_and_hydration": None,
            "generation": None,
            "pipeline_total": None,
        }
        latency_values.update(latencies or {})
        token_values: dict[str, Any] = {"input": None, "output": None}
        token_values.update(token_counts or {})
        refs = (evaluation.get("citation_audit") or {}).get("references", [])
        public = {"status": publication["decision"], "answer": publication["displayed_text"],
                  "citations": refs if publication["legal_answer_allowed"] else [],
                  "sources": refs if publication["legal_answer_allowed"] else [],
                  "publication_allowed": publication["publication_allowed"],
                  "legal_answer_allowed": publication["legal_answer_allowed"],
                  "display_kind": publication.get("display_kind")}
        return {"schema_version": "phase06g6_delivery_v1", "mode": "rag_guarded_phase06g6_candidate",
            "public": public,
            "audit": {"question": question, "raw_response": publication.get("raw_response"),
                "publication": publication, "guardrail_decision": decision,
                "pipeline_status": pipeline.get("status"), "error": pipeline.get("error"),
                "citation_audit": evaluation.get("citation_audit"), "citation_mentions": evaluation.get("citation_mentions", []),
                "attribution": evaluation.get("attribution"),
                "retrieved_passages": pipeline.get("retrieved_passages", []),
                "included_articles": pipeline.get("included_articles", []),
                "excluded_passages": pipeline.get("excluded_passages", []),
                "latency_ms": latency_values, "token_counts": token_values,
                "generation_attempted": bool(publication.get("generation_attempted")),
                "truncated": bool(publication.get("truncated")),
                "models": {"retriever": {"model_id": self.config["retriever"]["model_id"],
                    "revision": self.config["retriever"]["revision"]},
                    "generator": {"model_id": self.config["generator"]["model_id"],
                    "revision": self.config["generator"]["revision"]}},
                "policy_version": publication["policy_version"], "runtime_versions": _versions(),
                "configuration_provenance": self.config.get("_runtime_provenance", {}),
                "warnings": ["Résolution structurelle des sources; soutien sémantique non validé.",
                    "Versions runtime enregistrées au moment de l'exécution; consulter le manifeste."]}}
