"""Summarize imported Phase 6D outputs against dev-only candidate labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

from src.generation.citation_validation import citation_summary

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("P0", "P1", "P2")


def p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, int(0.95 * len(ordered) + 0.999999) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-zip", type=Path, required=True)
    parser.add_argument("--input-bundle", type=Path, default=ROOT / "artifacts/colab/phase06d_prompt_input_bundle.zip")
    args = parser.parse_args()
    sha = hashlib.sha256(args.output_zip.read_bytes()).hexdigest()
    run_dir = ROOT / "artifacts/colab/imported_phase06d" / sha
    results = [json.loads(line) for line in (run_dir / "phase06d_results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    output_manifest = json.loads((run_dir / "phase06d_output_manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(args.input_bundle.read_bytes()).hexdigest() != output_manifest.get("input_bundle_sha256"):
        raise ValueError("Analysis input bundle does not match imported output provenance")
    with zipfile.ZipFile(args.input_bundle) as zf:
        input_manifest = json.loads(zf.read("phase06d_input_manifest.json"))
        pilot_rows = [json.loads(line) for line in zf.read("pilot_questions.jsonl").decode("utf-8").splitlines() if line.strip()]
    pilot_by_id = {q["question_id"]: q for q in pilot_rows}
    if set(pilot_by_id) != set(input_manifest.get("question_ids", [])) or input_manifest.get("test_questions_included") != 0:
        raise ValueError("Input bundle is not the expected test-free Phase 6D source")
    questions = [json.loads(line) for line in (ROOT / "data/evaluation/retrieval_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = {q["question_id"]: q for q in questions if q.get("split") == "dev" and q["question_id"] in {r["question_id"] for r in results}}
    if len(selected) != 8 or any(r.get("split") != "dev" for r in results):
        raise ValueError("Phase 6D analysis requires exactly the eight dev questions and no test row")
    if len(results) != 24 or len({(r["question_id"], r["variant_id"]) for r in results}) != 24:
        raise ValueError("Expected exactly 24 unique prompt generations")
    for r in results:
        available = {p["chunk_id"]: p for p in pilot_by_id[r["question_id"]]["retrieved_passages"]}
        try:
            context = [available[cid] for cid in r["context_passage_ids"]]
        except KeyError as exc:
            raise ValueError(f"Output references a passage absent from input: {r['question_id']} {exc}") from exc
        r["citation_validation"] = citation_summary(r["generated_text"], context)
    for qid in selected:
        subset = [r for r in results if r["question_id"] == qid]
        if {r["variant_id"] for r in subset} != set(VARIANTS) or len({tuple(r["context_passage_ids"]) for r in subset}) != 1:
            raise ValueError(f"Missing variant or context mismatch for {qid}")
    out = ROOT / "reports/generation/phase06d"
    out.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    for variant in VARIANTS:
        group = [r for r in results if r["variant_id"] == variant]
        latencies = [float(r["generation_ms"]) for r in group]
        rates = [float(r["tokens_per_second"]) for r in group if r.get("tokens_per_second") is not None]
        marker_count = sum(int(r["citation_validation"]["marker_count"]) for r in group)
        numeric_count = sum(int(r["citation_validation"]["numeric_reference_count"]) for r in group)
        citation_count = sum(int(r["citation_validation"]["citation_count"]) for r in group)
        valid_count = sum(int(r["citation_validation"]["valid_citation_count"]) for r in group)
        candidate_total = candidate_hit = 0
        for r in group:
            expected = set(selected[r["question_id"]].get("expected_article_ids", []))
            cited = set(r["citation_validation"].get("unique_valid_article_ids", []))
            candidate_total += len(expected)
            candidate_hit += len(expected & cited)
        metric_rows.append({
            "variant_id": variant, "question_count": len(group),
            "successful_generations": sum(bool(r["generated_text"].strip()) and not r.get("error") for r in group),
            "failed_generations": sum(not bool(r["generated_text"].strip()) or bool(r.get("error")) for r in group),
            "nonempty_rate": sum(bool(r["generated_text"].strip()) for r in group) / len(group),
            "truncation_rate": sum(bool(r["truncated"]) for r in group) / len(group),
            "mean_output_tokens": statistics.mean(float(r["output_tokens"]) for r in group),
            "mean_output_characters": statistics.mean(len(r["generated_text"]) for r in group),
            "model_load_seconds": group[0].get("model_load_seconds"),
            "gpu_peak_allocated_bytes_max": max((int(r["gpu_peak_allocated_bytes"]) for r in group if r.get("gpu_peak_allocated_bytes") is not None), default=None),
            "generation_latency_mean_ms": statistics.mean(latencies),
            "generation_latency_median_ms": statistics.median(latencies),
            "generation_latency_p95_ms_nearest_rank": p95(latencies),
            "mean_tokens_per_second": statistics.mean(rates) if rates else None,
            "citation_markers": marker_count, "numeric_article_references": numeric_count,
            "unique_citations": citation_count, "structurally_valid_citations": valid_count,
            "citation_structural_validity_rate": valid_count / citation_count if citation_count else None,
            "candidate_reference_article_coverage": candidate_hit / candidate_total if candidate_total else None,
            "candidate_reference_articles_total": candidate_total,
            "candidate_reference_articles_cited": candidate_hit,
            "semantic_validity_assessed": False,
        })
    with (out / "phase06d_quantitative_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0]))
        writer.writeheader(); writer.writerows(metric_rows)
    detail_fields = ["question_id", "variant_id", "question", "legal_domain", "question_type", "answerable", "generated_text", "context_passage_ids", "excluded_passages", "input_tokens", "output_tokens", "generation_ms", "tokens_per_second", "truncated", "citation_validation", "unsupported_assertions_human", "context_fidelity_human", "french_quality_human", "appropriate_abstention_human", "excessive_refusal_human", "review_notes"]
    with (out / "phase06d_qualitative_review_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        for r in results:
            q = selected[r["question_id"]]
            writer.writerow({
                "question_id": r["question_id"], "variant_id": r["variant_id"],
                "question": q["question"], "legal_domain": q.get("legal_domain"),
                "question_type": q.get("question_type"), "answerable": q.get("answerable"),
                "generated_text": r["generated_text"],
                "context_passage_ids": json.dumps(r.get("context_passage_ids", []), ensure_ascii=False),
                "excluded_passages": json.dumps(r.get("excluded_passages", []), ensure_ascii=False),
                "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
                "generation_ms": r.get("generation_ms"), "tokens_per_second": r.get("tokens_per_second"),
                "truncated": r.get("truncated"),
                "citation_validation": json.dumps(r["citation_validation"], ensure_ascii=False),
            })
    print(json.dumps({"status": "analyzed", "generations": len(results), "summary": str(out / "phase06d_quantitative_summary.csv"), "qualitative_template": str(out / "phase06d_qualitative_review_template.csv"), "semantic_or_legal_validation": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
