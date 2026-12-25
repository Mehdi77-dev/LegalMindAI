"""Apply the Phase 6G.5 structural publication policy to archived 6G.4 traces.

Writes derived files only. The imported experiment archive is never edited.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generation.citation_attribution import audit_document_attribution
from src.generation.citation_validation_v2_experimental import resolve_source_citations
from src.generation.guardrails_v2_experimental import ExperimentalGuardrailsV2
from src.generation.publication_contract import decide_publication
import yaml

SOURCE = ROOT / "artifacts/colab/imported_phase06g4/b12ae682945aff4ff4ea78ceffc7c602d8cb7b4fc7ef57c39a90425d30dd7a1e/phase06g4_results.jsonl"
IMPORT_MANIFEST = SOURCE.parent / "import_manifest.json"
QUESTIONS = ROOT / "data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl"
OUT = ROOT / "reports/generation/phase06g5"


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Archived 6G.4 result file not found: {SOURCE}")
    provenance = json.loads(IMPORT_MANIFEST.read_text(encoding="utf-8"))
    if provenance.get("output_bundle_sha256") != SOURCE.parent.name or provenance.get("result_records") != 40:
        raise ValueError("Imported 6G.4 provenance does not match the expected 40-record archive")
    candidates = {r["question_id"]: r for r in (json.loads(s) for s in QUESTIONS.read_text(encoding="utf-8").splitlines() if s.strip())}
    aliases = yaml.safe_load((ROOT / "configs/document_attribution_aliases.yaml").read_text(encoding="utf-8"))
    guard = ExperimentalGuardrailsV2()
    derived = []
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid = row["question_id"]
        if qid not in candidates or "TEST" in qid.upper():
            raise ValueError(f"Unexpected/non-dev question in archive: {qid}")
        raw = row.get("raw_response", row.get("raw_answer"))
        passages = row.get("retrieved_passages") or row.get("passages") or []
        # Scope precheck receives the question text and retrieved evidence, never labels.
        pre = guard.precheck(candidates[qid]["question"], passages)
        attempted = bool(row.get("generation_attempted", raw is not None))
        generation_status = row.get("generation_status", row.get("status", "generated" if raw else ("not_attempted" if not attempted else "generation_error")))
        finish = row.get("finish_reason")
        truncated = bool(row.get("truncated", finish == "length"))
        attribution = None
        post = None
        if attempted and isinstance(raw, str):
            audit = resolve_source_citations(raw, passages, allow_deterministic_repair=False)
            attribution = audit_document_attribution(raw, passages, aliases, citation_audit=audit)
            post = guard.postcheck(raw, audit, truncated=truncated, passages=passages)
        applied_guard = pre if pre.get("status") != "ready" else post
        publication = decide_publication(generation_attempted=attempted, generation_status=generation_status,
              raw_response=raw, finish_reason=finish, truncated=truncated, attribution=attribution,
              guardrail_decision=applied_guard)
        derived.append({"question_id": qid, "condition": row.get("condition", row.get("variant_id")), "source_archive": str(SOURCE.relative_to(ROOT)),
              "retrospective_policy_version": publication["policy_version"], "original_record": row,
              "retrospective_precheck": pre, "retrospective_attribution": attribution,
              "retrospective_postcheck": post, "retrospective_publication": publication,
              "answerable_label_used_for_decision": False})
    if len(derived) != 40 or len({(r["question_id"], r["condition"]) for r in derived}) != 40:
        raise ValueError("Expected 40 unique archived Phase 6G.4 traces")
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl = OUT / "phase06g4_retrospective_publication.jsonl"
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in derived), encoding="utf-8")
    csv_path = OUT / "phase06g4_retrospective_publication.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question_id", "condition", "generation_attempted", "original_decision", "retrospective_decision", "publication_allowed", "reason_codes", "attribution_status", "raw_response_preserved"])
        writer.writeheader()
        for d in derived:
            pub = d["retrospective_publication"]
            writer.writerow({"question_id": d["question_id"], "condition": d["condition"], "generation_attempted": pub["generation_attempted"],
                "original_decision": d["original_record"].get("publication", {}).get("decision") or (d["original_record"].get("guardrail_decision") or {}).get("status"), "retrospective_decision": pub["decision"],
                "publication_allowed": pub["publication_allowed"], "reason_codes": ";".join(pub["reason_codes"]),
                "attribution_status": (d["retrospective_attribution"] or {}).get("status"), "raw_response_preserved": pub["raw_preserved_when_blocked"]})
    print(json.dumps({"derived_records": len(derived), "source_unchanged": True, "jsonl": str(jsonl), "csv": str(csv_path)}))


if __name__ == "__main__":
    main()
