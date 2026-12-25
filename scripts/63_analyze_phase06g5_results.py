"""Analyze imported Phase 6G.5 G0/G1 traces without loading a model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--import-dir", type=Path, required=True)
    a = p.parse_args()
    source = a.import_dir / "phase06g5_results.jsonl"
    if not source.is_file():
        raise FileNotFoundError(source)
    import_manifest_path = a.import_dir / "import_manifest.json"
    import_manifest = json.loads(import_manifest_path.read_text(encoding="utf-8"))
    if import_manifest.get("output_sha256") != a.import_dir.name:
        raise ValueError("Import directory is not bound to its output ZIP SHA")
    rows = [json.loads(s) for s in source.read_text(encoding="utf-8").splitlines() if s.strip()]
    keys = [(r.get("question_id"), r.get("condition")) for r in rows]
    if len(rows) != 32 or len(set(keys)) != 32 or {c for _, c in keys} != {"G0", "G1"}:
        raise ValueError("Expected a complete 16-question paired G0/G1 file")
    paired = {}
    for r in rows:
        paired.setdefault(r["question_id"], {})[r["condition"]] = r
    if any(set(x) != {"G0", "G1"} for x in paired.values()):
        raise ValueError("Unpaired question-condition records")
    out = ROOT / "reports/generation/phase06g5"
    per = []
    qual = []
    for r in rows:
        pub = r.get("publication") or {}
        att = r.get("citation_attribution") or {}
        per.append({"question_id": r["question_id"], "condition": r["condition"],
            "generation_attempted": r.get("generation_attempted"), "generation_status": r.get("generation_status"),
            "finish_reason": r.get("finish_reason"), "truncated": r.get("truncated"), "input_tokens": r.get("input_tokens"),
            "output_tokens": r.get("output_tokens"), "generation_ms": r.get("generation_ms"),
            "query_encoding_ms": (r.get("retrieval_timing") or {}).get("query_encoding_ms"),
            "search_ms": (r.get("retrieval_timing") or {}).get("search_ms"),
            "citation_status": (r.get("citation_audit") or {}).get("status"), "attribution_status": att.get("status"),
            "publication_decision": pub.get("decision"), "publication_allowed": pub.get("publication_allowed"),
            "raw_response": r.get("raw_response"), "published_response": pub.get("published_response"),
            "passage_ids": ";".join(r.get("included_passage_ids") or []), "exclusions_json": json.dumps(r.get("excluded_passages") or [], ensure_ascii=False)})
        qual.append({"question_id": r["question_id"], "condition": r["condition"], "review_status": "pending",
            "reviewer_type": "assistive_review_template_not_human_validation", "question": "", "provided_passages": json.dumps(r.get("retrieved_passages") or [], ensure_ascii=False),
            "raw_response": r.get("raw_response") or "", "published_response": pub.get("published_response") or "",
            "fact_accuracy_notes": "", "conditions_exceptions_negations_notes": "", "unsupported_claims_notes": "",
            "citation_attribution_notes": "", "completeness_notes": "", "false_refusal_notes": "", "reviewer_decision": "pending"})
    write_csv(out / "per_question_results.csv", per)
    write_csv(out / "qualitative_review_template.csv", qual)
    summaries = []
    pairs = []
    for condition in ("G0", "G1"):
        subset = [r for r in rows if r["condition"] == condition]
        attempts = [r for r in subset if r.get("generation_attempted")]
        generation = [float(r["generation_ms"]) for r in attempts if r.get("generation_ms") is not None]
        tokens = [int(r["output_tokens"]) for r in attempts if r.get("output_tokens") is not None]
        summaries.append({"condition": condition, "question_condition_records": len(subset),
            "generation_attempts": len(attempts), "pre_generation_blocks": sum(not bool(r.get("generation_attempted")) for r in subset),
            "generation_errors": sum(r.get("generation_status") == "generation_error" for r in subset),
            "truncated_count": sum(bool(r.get("truncated")) for r in attempts),
            "publication_allowed_count": sum(bool((r.get("publication") or {}).get("publication_allowed")) for r in subset),
            "publication_blocked_count": sum(not bool((r.get("publication") or {}).get("publication_allowed")) for r in subset),
            "generation_latency_mean_ms": statistics.mean(generation) if generation else None,
            "generation_latency_median_ms": statistics.median(generation) if generation else None,
            "generation_latency_p95_ms": sorted(generation)[max(0, __import__("math").ceil(.95*len(generation))-1)] if generation else None,
            "output_tokens_mean_attempted": statistics.mean(tokens) if tokens else None,
            "denominator_question_conditions": len(subset), "denominator_attempts": len(attempts)})
    for qid, pair in sorted(paired.items()):
        x, y = pair["G0"], pair["G1"]
        pairs.append({"question_id": qid, "g0_attempted": x.get("generation_attempted"), "g1_attempted": y.get("generation_attempted"),
            "g0_truncated": x.get("truncated"), "g1_truncated": y.get("truncated"),
            "g0_generation_ms": x.get("generation_ms"), "g1_generation_ms": y.get("generation_ms"),
            "g0_output_tokens": x.get("output_tokens"), "g1_output_tokens": y.get("output_tokens"),
            "g0_publication": (x.get("publication") or {}).get("decision"), "g1_publication": (y.get("publication") or {}).get("decision"),
            "g0_publication_allowed": (x.get("publication") or {}).get("publication_allowed"),
            "g1_publication_allowed": (y.get("publication") or {}).get("publication_allowed"),
            "same_passage_ids": x.get("included_passage_ids") == y.get("included_passage_ids"),
            "same_prompt": x.get("prompt_id") == y.get("prompt_id") and x.get("prompt_revision") == y.get("prompt_revision")})
    write_csv(out / "summary_by_condition.csv", summaries)
    write_csv(out / "paired_comparisons.csv", pairs)
    summary = {"records": len(rows), "question_count": len(paired), "test_rows": 0,
        "conditions": summaries, "paired_rows": len(pairs),
        "input_bundle_sha256": json.loads((a.import_dir / "run_manifest.json").read_text(encoding="utf-8")).get("input_bundle_sha256"),
        "output_bundle_sha256": import_manifest.get("output_sha256"),
        "all_pairs_same_passage_ids": all(x["same_passage_ids"] for x in pairs),
        "all_pairs_same_prompt": all(x["same_prompt"] for x in pairs),
        "qualitative_review_status": "pending_assisted_template_only", "no_global_quality_score": True}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "records": len(rows), "questions": len(paired), "test_rows": 0}))


if __name__ == "__main__":
    main()
