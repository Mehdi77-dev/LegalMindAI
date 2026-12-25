"""Analyze an imported final Phase 7 run locally; explicit test gate required."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]
QUESTION_FILE = ROOT / "data/evaluation/retrieval_questions.jsonl"
JUDGMENT_FILE = ROOT / "data/evaluation/relevance_judgments.jsonl"
DECISION_FILE = ROOT / "data/evaluation/human_review_decisions.yaml"
OUT = ROOT / "reports/phase07"
FIG = ROOT / "reports/figures/phase07"
KS = (1, 3, 5, 10)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def p95_nearest_rank(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def metrics(ranked: list[str], expected: list[str], grades: dict[str, int]) -> dict[str, float]:
    relevant = set(expected)
    first = next((i for i, aid in enumerate(ranked, 1) if aid in relevant), None)
    result = {"mrr": 1.0 / first if first else 0.0}
    for k in KS:
        top = ranked[:k]
        hits = sum(aid in relevant for aid in top)
        result[f"recall@{k}"] = hits / len(relevant) if relevant else 0.0
        result[f"precision@{k}"] = hits / k
        result[f"hit_rate@{k}"] = float(hits > 0)
    for k in (3, 5, 10):
        dcg = sum((2 ** int(grades.get(aid, 0)) - 1) / math.log2(rank + 1)
                  for rank, aid in enumerate(ranked[:k], 1))
        ideal_grades = sorted((int(grade) for grade in grades.values()), reverse=True)[:k]
        idcg = sum((2 ** grade - 1) / math.log2(rank + 1)
                   for rank, grade in enumerate(ideal_grades, 1))
        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-dir", type=Path, required=True)
    parser.add_argument("--confirm-final-test-analysis", action="store_true")
    args = parser.parse_args()
    if not args.confirm_final_test_analysis:
        raise ValueError("Test analysis requires --confirm-final-test-analysis after the final run is imported")
    imported = args.import_dir.resolve()
    import_manifest = json.loads((imported / "import_manifest.json").read_text(encoding="utf-8"))
    if import_manifest.get("selected_split") != "test" or import_manifest.get("annotations_included") is not False:
        raise ValueError("The import is not a label-free final test run")
    with zipfile.ZipFile(imported / "phase07_output_bundle.zip") as archive:
        run_manifest = json.loads(archive.read("run_manifest.json").decode("utf-8-sig"))
        retrieval = read_jsonl_bytes(archive.read("phase07_retrieval_results.jsonl"))
        generation = read_jsonl_bytes(archive.read("phase07_generation_results.jsonl"))
        runtime = json.loads(archive.read("runtime_manifest.json").decode("utf-8-sig"))
    if run_manifest.get("selected_split") != "test" or run_manifest.get("annotations_included") is not False:
        raise ValueError("Run manifest violates the label-free test contract")

    questions = {row["question_id"]: row for row in read_jsonl(QUESTION_FILE) if row.get("split") == "test"}
    if len(questions) != 36:
        raise ValueError(f"Expected 36 official test questions, found {len(questions)}")
    if any(row.get("question_id") not in questions or row.get("split") != "test" for row in retrieval + generation):
        raise ValueError("Imported output contains unknown or non-test question ID")
    judgments = [row for row in read_jsonl(JUDGMENT_FILE) if row.get("split") == "test"]
    by_question: dict[str, dict[str, int]] = {}
    for row in judgments:
        by_question.setdefault(str(row["question_id"]), {})[str(row["article_id"])] = int(row["relevance_grade"])
    for qid, q in questions.items():
        expected = {str(x) for x in q.get("expected_article_ids", [])}
        observed = set(by_question.get(qid, {}))
        if q.get("answerable") is True and (not expected or expected != observed):
            raise ValueError(f"Candidate test judgments missing/mismatched for {qid}")
        if q.get("answerable") is False and (expected or observed):
            raise ValueError(f"Out-of-scope test question has expected/judged articles: {qid}")

    retrieval_by_q: dict[str, list[dict]] = {}
    for row in retrieval:
        retrieval_by_q.setdefault(row["question_id"], []).append(row)
    metric_rows, oos_rows = [], []
    for qid, q in questions.items():
        for row in retrieval_by_q.get(qid, []):
            ranked = [str(item["article_id"]) for item in row.get("ranked_articles", [])]
            if q.get("answerable") is True:
                for metric, value in metrics(ranked, q["expected_article_ids"], q["relevance_grades"]).items():
                    metric_rows.append({"question_id": qid, "method_id": row["method_id"],
                                        "legal_domain": q.get("legal_domain"), "question_type": q.get("question_type"),
                                        "metric": metric, "value": value, "split": "test",
                                        "reference_status": "candidate_pending_or_reviewed_as_recorded"})
            else:
                oos_rows.append({"question_id": qid, "method_id": row["method_id"],
                                 "top1_article_id": ranked[0] if ranked else None,
                                 "top1_score": row.get("ranked_articles", [{}])[0].get("score") if ranked else None,
                                 "split": "test", "note": "OOS retrieval diagnostic; no relevance score"})

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    metric_path = OUT / "retrieval_per_question_metrics.csv"
    with metric_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(metric_rows[0]) if metric_rows else ["question_id", "method_id", "legal_domain", "question_type", "metric", "value", "split", "reference_status"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(metric_rows)
    oos_path = OUT / "retrieval_oos_diagnostics.csv"
    with oos_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["question_id", "method_id", "top1_article_id", "top1_score", "split", "note"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(oos_rows)

    aggregate: dict[str, dict[str, dict[str, float | int]]] = {}
    groups: dict[tuple[str, str], list[float]] = {}
    for row in metric_rows:
        groups.setdefault((row["method_id"], row["metric"]), []).append(float(row["value"]))
    for (method, metric), values in groups.items():
        aggregate.setdefault(method, {})[metric] = {"n": len(values), "mean": statistics.mean(values)}

    retrieval_latency_summary = {}
    for method in sorted({row["method_id"] for row in retrieval}):
        method_rows = [row for row in retrieval if row.get("method_id") == method]
        stages = sorted({stage for row in method_rows for stage in row.get("latency_ms", {})})
        retrieval_latency_summary[method] = {}
        for stage in stages:
            values = [float(row["latency_ms"][stage]) for row in method_rows
                      if row.get("latency_ms", {}).get(stage) is not None]
            retrieval_latency_summary[method][stage] = {
                "n": len(values), "mean": statistics.mean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "p95_nearest_rank": p95_nearest_rank(values),
            }

    gen_summary = {}
    qualitative_rows = []
    for condition in ("llm_only", "rag_baseline", "rag_guarded"):
        rows = [row for row in generation if row.get("condition") == condition]
        attempted = [row for row in rows if row.get("generation_attempted") is True]
        succeeded = [row for row in rows if row.get("generation_succeeded") is True]
        latencies = [float(row["latency_ms"]["generation"]) for row in attempted
                     if row.get("latency_ms", {}).get("generation") is not None]
        citation_audits = [row.get("citation_audit") for row in rows if isinstance(row.get("citation_audit"), dict)]
        resolved_citation_count = sum(int(audit.get("valid_citation_count", len(audit.get("references", []))))
                                      for audit in citation_audits)
        unresolved_citation_count = sum(
            len(audit.get("invalid_article_ids", [])) + len(audit.get("unknown_source_ids", []))
            + len(audit.get("ambiguous_article_numbers", [])) + len(audit.get("number_mismatches", []))
            for audit in citation_audits)
        gen_summary[condition] = {
            "records": len(rows), "attempted_generations": len(attempted),
            "successful_nonempty_generations": len(succeeded),
            "pre_generation_blocks": sum(not row.get("generation_attempted", False) for row in rows),
            "errors": sum(row.get("generation_status") == "error" for row in rows),
            "truncated_attempts": sum(bool(row.get("truncated")) for row in attempted),
            "generation_latency_ms": {"n": len(latencies), "mean": statistics.mean(latencies) if latencies else None,
                                      "median": statistics.median(latencies) if latencies else None,
                                      "p95_nearest_rank": p95_nearest_rank(latencies)},
            "output_tokens_n": sum(row.get("token_counts", {}).get("output") is not None for row in attempted),
            "output_tokens_mean": statistics.mean([int(row["token_counts"]["output"]) for row in attempted
                if row.get("token_counts", {}).get("output") is not None]) if any(row.get("token_counts", {}).get("output") is not None for row in attempted) else None,
            "publication_allowed_records": sum(bool(row.get("publication_allowed")) for row in rows),
            "citation_audit_records": len(citation_audits),
            "citation_records_with_resolved_sources": sum(bool(audit.get("valid_citation_count", 0) or audit.get("references")) for audit in citation_audits),
            "resolved_citation_references": resolved_citation_count,
            "unresolved_or_ambiguous_citation_mentions": unresolved_citation_count,
            "citation_structure_is_not_semantic_support": True,
        }
        for row in rows:
            qualitative_rows.append({
                "question_id": row.get("question_id"), "condition": condition,
                "legal_domain": questions[row["question_id"]].get("legal_domain"),
                "question_type": questions[row["question_id"]].get("question_type"),
                "answerable_candidate": questions[row["question_id"]].get("answerable"),
                "generation_status": row.get("generation_status"), "raw_response": row.get("raw_response"),
                "published_response": row.get("published_response"), "decision": row.get("decision"),
                "reason_codes": json.dumps(row.get("reason_codes", []), ensure_ascii=False),
                "retrieved_passages": json.dumps(row.get("retrieved_passages", []), ensure_ascii=False),
                "citations": json.dumps(row.get("citations", []), ensure_ascii=False),
                "review_status": "pending_human_review", "accuracy_review": "", "fidelity_review": "",
                "completeness_review": "", "unsupported_claims_review": "", "contradiction_review": "",
                "citation_claim_alignment_review": "", "abstention_review": "", "review_notes": "",
            })
    qual_path = OUT / "generation_qualitative_review_template.csv"
    with qual_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(qualitative_rows[0]) if qualitative_rows else ["question_id", "condition"])
        writer.writeheader(); writer.writerows(qualitative_rows)

    summary = {"protocol_id": "legalmind_phase07_final_evaluation_v1", "split": "test",
        "question_count": len(questions), "covered_question_count": sum(q.get("answerable") is True for q in questions.values()),
        "out_of_scope_question_count": sum(q.get("answerable") is False for q in questions.values()),
        "annotations_status": "candidate_pending_or_human_decision_as_recorded",
        "metrics_are_not_legal_validation": True, "unjudged_articles_are_not_asserted_irrelevant": True,
        "retrieval": aggregate, "retrieval_latency_ms": retrieval_latency_summary,
        "out_of_scope_diagnostics": {"records": len(oos_rows)},
        "generation": gen_summary, "runtime_manifest": runtime,
        "limits": ["Candidate relevance labels may be incomplete and pending.",
                   "Structural citation resolution is not claim support.",
                   "The 206 OCR articles and reliable consumer law remain excluded."]}
    (OUT / "phase07_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _make_figures(aggregate, gen_summary, retrieval_latency_summary)
    print(json.dumps({"status": "analysis_complete", "split": "test", "questions": len(questions),
                      "retrieval_metrics": len(metric_rows), "generation_records": len(generation),
                      "output_dir": str(OUT)}, ensure_ascii=False, indent=2))
    return 0


def read_jsonl_bytes(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]


def _make_figures(aggregate: dict, generation: dict, retrieval_latency: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = list(aggregate)
    values = [aggregate[m].get("recall@5", {}).get("mean", 0.0) for m in methods]
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
    ax.bar(methods, values, color="#3b6ea8"); ax.set_ylabel("Recall@5 (références candidates)")
    ax.set_title("Phase 7 — Retrieval sur test gelé"); ax.tick_params(axis="x", rotation=60); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "retrieval_recall_at5.png", dpi=250, facecolor="white"); plt.close(fig)
    mrr = [aggregate[m].get("mrr", {}).get("mean", 0.0) for m in methods]
    ndcg = [aggregate[m].get("ndcg@10", {}).get("mean", 0.0) for m in methods]
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
    x = list(range(len(methods))); width = .27
    ax.bar([v-width for v in x], mrr, width, label="MRR", color="#51896f")
    ax.bar(x, values, width, label="Recall@5", color="#3b6ea8")
    ax.bar([v+width for v in x], ndcg, width, label="nDCG@10", color="#c6813f")
    ax.set_xticks(x, methods, rotation=60, ha="right"); ax.set_ylim(0, 1)
    ax.set_ylabel("Moyenne (références candidates)"); ax.set_title("Phase 7 — Retrieval, métriques principales")
    ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(FIG / "retrieval_metrics_comparison.png", dpi=250, facecolor="white"); plt.close(fig)
    retrieval_methods = list(retrieval_latency)
    retrieval_medians = [retrieval_latency[m].get("hybrid_total", {}).get("median")
                         or retrieval_latency[m].get("dense_search", {}).get("median")
                         or retrieval_latency[m].get("bm25_search", {}).get("median") for m in retrieval_methods]
    fig, ax = plt.subplots(figsize=(12, 5), facecolor="white")
    ax.bar(retrieval_methods, [v or 0 for v in retrieval_medians], color="#6b7eae")
    ax.set_ylabel("Latence médiane mesurée (ms)"); ax.set_title("Phase 7 — Latence retrieval par méthode")
    ax.tick_params(axis="x", rotation=60); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(FIG / "retrieval_latency_median.png", dpi=250, facecolor="white"); plt.close(fig)
    conditions = list(generation)
    medians = [generation[c]["generation_latency_ms"]["median"] or 0 for c in conditions]
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    ax.bar(conditions, medians, color="#51896f"); ax.set_ylabel("Latence génération médiane (ms; tentatives uniquement)")
    ax.set_title("Phase 7 — Latence génération par condition"); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(FIG / "generation_latency_median.png", dpi=250, facecolor="white"); plt.close(fig)
    output_tokens = [generation[c].get("output_tokens_mean") or 0 for c in conditions]
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    ax.bar(conditions, output_tokens, color="#9272a8")
    ax.set_ylabel("Tokens de sortie moyens (tentatives avec mesure)")
    ax.set_title("Phase 7 — Longueur générée par condition")
    ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(FIG / "generation_output_tokens.png", dpi=250, facecolor="white"); plt.close(fig)
    allowed = [generation[c].get("publication_allowed_records", 0) for c in conditions]
    blocked = [generation[c].get("records", 0) - allowed[i] for i, c in enumerate(conditions)]
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    ax.bar(conditions, allowed, label="Publication autorisée par contrat", color="#51896f")
    ax.bar(conditions, blocked, bottom=allowed, label="Non autorisée / absence d'autorisation", color="#b7665f")
    ax.set_ylabel("Enregistrements (pas un score d'exactitude)")
    ax.set_title("Phase 7 — Décisions structurelles de publication")
    ax.legend(); ax.grid(axis="y", alpha=.25); fig.tight_layout()
    fig.savefig(FIG / "generation_publication_counts.png", dpi=250, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
