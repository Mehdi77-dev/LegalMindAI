"""Colab-only helpers for interactive use of the frozen Phase 6G.6 service.

This module is shipped as demo tooling. It does not change the candidate
service, prompts, retrieval artifacts, or experimental results.
"""
from __future__ import annotations

import datetime
import gc
import hashlib
from html import escape as html_escape
import importlib
import json
from pathlib import Path, PurePosixPath
import shutil
import time
import traceback
import zipfile
from typing import Any

import faiss
import numpy as np
import yaml


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_name(name: str) -> None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not name:
        raise ValueError(f"Unsafe ZIP member path: {name!r}")


def _reject_eval_labels(value: Any, location: str, forbidden: set[str]) -> None:
    if isinstance(value, dict):
        bad = forbidden.intersection(str(key) for key in value)
        if bad:
            raise ValueError(f"Evaluation label/reference fields are forbidden in demo bundle at {location}: {sorted(bad)}")
        for key, child in value.items():
            _reject_eval_labels(child, f"{location}.{key}", forbidden)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_eval_labels(child, f"{location}[{index}]", forbidden)


def extract_verified_bundle(zip_path: str | Path, destination: str | Path) -> tuple[Path, dict, str]:
    archive = Path(zip_path)
    destination = Path(destination).resolve()
    forbidden = {"answerable", "expected_article_ids", "candidate_article_ids", "relevance_grades",
                 "supporting_passages", "expected_answer", "reference_answer", "gold_answer",
                 "human_review_decision", "annotation_status"}
    input_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP members")
        for name in names:
            _safe_name(name)
        manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        if manifest.get("schema_version") != "legalmind_interactive_demo_bundle_v1":
            raise ValueError("Unexpected interactive demo bundle schema")
        if manifest.get("test_questions_included") is not False or manifest.get("evaluation_labels_or_references_included") is not False:
            raise ValueError("Bundle manifest does not attest to test/label exclusion")
        declared = {item["path"]: item for item in manifest["files"]}
        if len(declared) != len(manifest["files"]) or "bundle_manifest.json" in declared:
            raise ValueError("Duplicate or self-referential bundle manifest path")
        if set(declared) | {"bundle_manifest.json"} != set(names):
            raise ValueError("ZIP member inventory differs from bundle manifest")
        for name, item in declared.items():
            data = zf.read(name)
            if len(data) != int(item["size_bytes"]) or sha256_bytes(data) != item["sha256"]:
                raise ValueError(f"SHA-256/size mismatch for {name}")
            target = destination.joinpath(*PurePosixPath(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            if name.endswith(".jsonl"):
                for line_no, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
                    if line.strip():
                        _reject_eval_labels(json.loads(line), f"{name}:{line_no}", forbidden)
    candidate_path = destination / "configs/phase06g6_delivery_candidate.yaml"
    candidate = yaml.safe_load(candidate_path.read_text(encoding="utf-8-sig"))
    if candidate.get("profile_id") != "legalmind_phase06g6_delivery_candidate_v1":
        raise ValueError("Unexpected delivery candidate profile")
    if candidate.get("dataset", {}).get("test_questions_included") is not False:
        raise ValueError("Candidate does not explicitly exclude test questions")
    # The ZIP manifest protects every member, and this second check enforces
    # every independently pinned Phase 6G.6 file/module before any model loads.
    candidate_refs = list(candidate.get("integrity", {}).get("files", [])) + list(candidate.get("integrity", {}).get("modules", []))
    for item in candidate_refs:
        name = str(item.get("path", ""))
        _safe_name(name)
        target = destination.joinpath(*PurePosixPath(name).parts)
        if not target.is_file():
            raise FileNotFoundError(f"Candidate-declared file missing from demo bundle: {name}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != str(item.get("sha256", "")).casefold():
            raise ValueError(f"Candidate-declared integrity mismatch: {name}")
    prompt_path = destination / candidate["generator"]["prompt_config"]
    if hashlib.sha256(prompt_path.read_bytes()).hexdigest() != str(candidate["generator"]["prompt_sha256"]).casefold():
        raise ValueError("P0 prompt hash differs from the frozen candidate")
    # Import the real local closure now, while no model is constructed. This
    # catches missing helpers/config imports before Qwen/BGE download or load.
    import sys
    sys.path.insert(0, str(destination))
    module_names = []
    for item in candidate_refs:
        path = item["path"]
        if not path.startswith("src/") or not path.endswith(".py"):
            continue
        if path.endswith("/__init__.py"):
            module_names.append(path[:-len("/__init__.py")].replace("/", "."))
        else:
            module_names.append(path[:-3].replace("/", "."))
    module_names.append("src.analysis.colab_interactive_demo")
    imported = [importlib.import_module(name) for name in dict.fromkeys(module_names)]
    if not all(Path(module.__file__).resolve().is_relative_to(destination) for module in imported):
        raise ImportError("A required local service module escaped the verified bundle extraction")
    return destination, manifest, input_sha


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def _safe_display(value: Any) -> str:
    """Escape HTML and Markdown syntax before placing corpus/user text in Markdown."""
    escaped = html_escape(str(value if value is not None else ""), quote=True)
    special = set("\\`*_{}[]()#+-.!|")
    return "".join("\\" + char if char in special else char for char in escaped)


def initialize_frozen_service(bundle_root: str | Path) -> dict[str, Any]:
    """Load BGE on CPU and Qwen on the Colab GPU; return reusable session state."""
    import torch
    from src.generation.colab_adapters import BgeM3QueryEncoder, QwenGenerator
    from src.generation.rag_service_phase06g6 import Phase06G6DeliveryService
    from src.retrieval.rag_index import CanonicalFaissRetriever

    root = Path(bundle_root).resolve()
    candidate_path = root / "configs/phase06g6_delivery_candidate.yaml"
    candidate = yaml.safe_load(candidate_path.read_text(encoding="utf-8-sig"))
    if candidate.get("profile_id") != "legalmind_phase06g6_delivery_candidate_v1":
        raise ValueError("Unexpected candidate profile")
    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU unavailable; Qwen 3B FP16 is not started on CPU")
    free_vram, total_vram = torch.cuda.mem_get_info(0)
    if free_vram < 7 * 1024**3:
        raise RuntimeError(f"Insufficient free GPU memory for Qwen 3B FP16: {free_vram} bytes")
    try:
        available_ram = int(Path("/proc/meminfo").read_text(encoding="ascii").split("MemAvailable:", 1)[1].split()[0]) * 1024
    except (OSError, IndexError, ValueError):
        available_ram = None
    if available_ram is not None and available_ram < 5 * 1024**3:
        raise RuntimeError(f"Insufficient available Colab host RAM for CPU BGE-M3: {available_ram} bytes")

    retriever_cfg = candidate["retriever"]
    index = faiss.read_index(str(root / retriever_cfg["artifacts"]["index"]["path"]))
    if not isinstance(index, faiss.IndexFlatIP):
        raise ValueError(f"Expected frozen FAISS IndexFlatIP, got {type(index).__name__}")
    mapping = _read_jsonl(root / retriever_cfg["artifacts"]["row_mapping"]["path"])
    chunks = _read_jsonl(root / retriever_cfg["artifacts"]["canonical_chunks"]["path"])
    articles = _read_jsonl(root / "artifacts/versions/embeddings_v1.1.0_candidate/retrieval_eligible.jsonl")
    expected_inventory = (int(retriever_cfg["dimension"]), int(candidate["dataset"]["canonical_chunks"]),
                          int(candidate["dataset"]["canonical_chunks"]), int(candidate["dataset"]["eligible_articles"]))
    if (int(index.d), int(index.ntotal), len(chunks), len(articles)) != expected_inventory:
        raise ValueError("Runtime index/corpus counts differ from the frozen candidate")
    retriever = CanonicalFaissRetriever(index, mapping, chunks, articles,
        model_id=retriever_cfg["model_id"], model_revision=retriever_cfg["revision"],
        dimension=int(retriever_cfg["dimension"]), dataset_version=candidate["dataset"]["version"],
        max_parent_articles=int(retriever_cfg["top_k_parent_articles"]),
        max_passages_per_parent=int(retriever_cfg["max_passages_per_parent"]))

    # BGE remains on host RAM, leaving GPU capacity for Qwen across the loop.
    encoder_load_start = time.perf_counter()
    encoder = BgeM3QueryEncoder(retriever_cfg["model_id"], retriever_cfg["revision"],
                                device="cpu", release_after_encode=False)
    encoder_load_ms = (time.perf_counter() - encoder_load_start) * 1000
    try:
        available_ram = int(Path("/proc/meminfo").read_text(encoding="ascii").split("MemAvailable:", 1)[1].split()[0]) * 1024
    except (OSError, IndexError, ValueError):
        available_ram = None
    if available_ram is not None and available_ram < 6 * 1024**3:
        raise RuntimeError(f"Less than 6 GiB host RAM remains after CPU BGE-M3 load: {available_ram} bytes; Qwen load stopped")
    generator_cfg = candidate["generator"]
    load_start = time.perf_counter()
    generator = QwenGenerator(generator_cfg["model_id"], generator_cfg["revision"],
        device="cuda", precision="fp16", max_new_tokens=int(generator_cfg["max_new_tokens"]),
        system_prompt=generator_cfg["system"])
    generator_load_ms = (time.perf_counter() - load_start) * 1000
    if str(next(generator.model.parameters()).dtype) != "torch.float16":
        raise RuntimeError("Qwen parameter dtype is not FP16")

    scope = yaml.safe_load((root / candidate["guardrails"]["scope_policy"]).read_text(encoding="utf-8-sig"))
    aliases = yaml.safe_load((root / candidate["guardrails"]["attribution_aliases"]).read_text(encoding="utf-8-sig"))
    service = Phase06G6DeliveryService.from_config(candidate_path, retriever=retriever, encoder=encoder,
        generator=generator, scope_config=scope, alias_config=aliases)
    return {"service": service, "candidate": candidate, "encoder_load_ms": encoder_load_ms,
            "generator_load_ms": generator_load_ms,
            "gpu": torch.cuda.get_device_name(0), "gpu_free_bytes_after_load": torch.cuda.mem_get_info(0)[0]}


def release_session_models(session: dict[str, Any]) -> None:
    """Explicitly release loaded demo models; never called between questions."""
    service = session.get("service")
    if service is not None:
        generator = getattr(service, "generator", None)
        encoder = getattr(service, "encoder", None)
        service.generator = None
        if generator is not None and hasattr(generator, "close"):
            generator.close()
        if encoder is not None and hasattr(encoder, "model"):
            encoder.model = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def ask_and_render(session: dict[str, Any], question: str, trace_path: str | Path,
                   input_bundle_sha256: str) -> dict:
    """Run one real question, render its decision/sources, checkpoint raw+public trace."""
    from IPython.display import Markdown, display

    service = session["service"]
    try:
        result = service.run(question)
        record = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "question": question, "input_bundle_sha256": input_bundle_sha256,
                  "encoder_load_ms": session["encoder_load_ms"],
                  "generator_load_ms": session["generator_load_ms"], "result": result}
    except Exception as exc:
        record = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "question": question, "input_bundle_sha256": input_bundle_sha256,
                  "encoder_load_ms": session["encoder_load_ms"],
                  "technical_error": {"stage": "service.run", "class": type(exc).__name__, "message": str(exc),
                                      "traceback": traceback.format_exc()}}
        with Path(trace_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
        display(Markdown(f"### Erreur technique non masquée\n`{_safe_display(type(exc).__name__)}: {_safe_display(str(exc))}`"))
        return record

    with Path(trace_path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()

    audit = result.get("audit", {})
    public = result.get("public", {})
    if audit.get("error"):
        err = audit["error"]
        display(Markdown(f"### Erreur technique\n**{_safe_display(err.get('class', ''))}: {_safe_display(err.get('message', ''))}**\nLa trace conserve le traceback complet ; ce n’est pas une abstention."))
    else:
        display(Markdown(f"### Question\n{_safe_display(question)}\n\n### Décision\n`{_safe_display(public.get('status', ''))}` — {_safe_display(public.get('display_kind', ''))}\n\n### Réponse / abstention affichée\n{_safe_display(public.get('answer') or 'Aucun texte affichable.')}"))
    if audit.get("truncated"):
        display(Markdown("**Attention :** la sortie a atteint sa limite de génération. La politique peut bloquer sa publication juridique ; aucune fin de phrase ni source n’est ajoutée automatiquement."))
    publication = audit.get("publication", {})
    display(Markdown(f"**Publication permise :** `{_safe_display(publication.get('publication_allowed'))}` · **réponse juridique permise :** `{_safe_display(publication.get('legal_answer_allowed'))}` · **motifs :** `{_safe_display(publication.get('reason_codes', []))}`"))
    citation_sources = public.get("sources", [])
    if citation_sources:
        display(Markdown("**Citations structurellement résolues (elles ne prouvent pas le soutien sémantique) :**\n\n" +
                        "\n".join(f"- `{_safe_display(item.get('article_id', item.get('source_id', '')))}` — article {_safe_display(item.get('article_number', ''))} · document {_safe_display(item.get('document_id', ''))} · pages {_safe_display(item.get('source_pages', []))} · {_safe_display(item.get('source_url', ''))}"
                                  for item in citation_sources)))
    latency = audit.get("latency_ms", {})
    display(Markdown(f"**Durées (ms)** encodage `{_safe_display(latency.get('query_encoding'))}` · FAISS/hydratation `{_safe_display(latency.get('faiss_search_and_hydration'))}` · génération `{_safe_display(latency.get('generation'))}` · pipeline `{_safe_display(latency.get('pipeline_total'))}` · chargement initial Qwen `{session['generator_load_ms']:.1f}`"))
    token_counts = audit.get("token_counts", {})
    display(Markdown(f"**Tokens** entrée `{_safe_display(token_counts.get('input'))}` · sortie `{_safe_display(token_counts.get('output'))}` · troncature `{_safe_display(audit.get('truncated', False))}`"))
    included_articles = set(audit.get("included_articles", []))
    excluded_chunks = {item.get("chunk_id") for item in audit.get("excluded_passages", [])}
    passages = [p for p in audit.get("retrieved_passages", [])
                if p.get("article_id") in included_articles and p.get("chunk_id") not in excluded_chunks]
    title = "Passage effectivement transmis au générateur"
    if not audit.get("generation_attempted"):
        title = "Résultat retrieval, non transmis au générateur"
        passages = audit.get("retrieved_passages", [])
        display(Markdown("Aucun passage n’a été transmis au générateur : arrêt avant génération."))
    if not passages:
        display(Markdown("Aucun passage documentaire associé à cette décision."))
    for passage in passages:
        display(Markdown(f"**{_safe_display(title)} — {_safe_display(passage.get('document_title'))}, article {_safe_display(passage.get('article_number'))}**\nDocument `{_safe_display(passage.get('document_id'))}` · article_id `{_safe_display(passage.get('article_id'))}` · chunk `{_safe_display(passage.get('chunk_id'))}` · pages `{_safe_display(passage.get('source_pages', []))}` · score cosinus `{_safe_display(passage.get('similarity_score'))}`\nURL : {_safe_display(passage.get('source_url'))}\n\n> {_safe_display(passage.get('text', ''))}"))
    if audit.get("excluded_passages"):
        display(Markdown("**Passages écartés :** " + json.dumps(audit["excluded_passages"], ensure_ascii=False)))
    return record


def export_trace(session: dict[str, Any], trace_path: str | Path, input_bundle_sha256: str,
                 runtime: dict, output_zip: str | Path = "/content/legalmind_interactive_demo_output_bundle.zip") -> dict:
    trace = Path(trace_path)
    candidate = session["candidate"]
    config = candidate["generator"]
    manifest = {"schema_version": "legalmind_interactive_demo_trace_v1",
        "input_bundle_sha256": input_bundle_sha256, "profile_id": candidate["profile_id"],
        "retriever": {"model_id": candidate["retriever"]["model_id"], "revision": candidate["retriever"]["revision"]},
        "generator": {"model_id": config["model_id"], "revision": config["revision"],
                      "precision": "fp16", "max_new_tokens": 512, "prompt_variant": "P0"},
        "encoder_load_ms": session["encoder_load_ms"], "generator_load_ms": session["generator_load_ms"], "runtime": runtime,
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "record_count": sum(bool(line.strip()) for line in trace.read_text(encoding="utf-8").splitlines()),
        "note": "Réponses réelles de la session interactive. Réponse brute et réponse affichée restent distinctes."}
    manifest_path = Path("/content/legalmind_interactive_demo_trace_manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    output = Path(output_zip)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(trace, arcname=trace.name)
        archive.write(manifest_path, arcname=manifest_path.name)
    return {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "record_count": manifest["record_count"], "manifest": manifest}
