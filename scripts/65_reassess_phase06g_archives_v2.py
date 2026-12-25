"""Retrospectively apply the opt-in Phase 6G.6 policy to immutable 6G.4/6G.5 archives."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml

from src.generation.phase06g6_evaluation import evaluate_record
from src.generation.publication_contract_v2_experimental import POLICY_VERSION

SOURCES = {
    "6G4": ROOT / "artifacts/colab/imported_phase06g4/b12ae682945aff4ff4ea78ceffc7c602d8cb7b4fc7ef57c39a90425d30dd7a1e/phase06g4_results.jsonl",
    "6G5": ROOT / "artifacts/colab/imported_phase06g5/39587a7f7974ca506da38abf833ac55a0faef091c6fa830dfbe2022e00251dcb/phase06g5_results.jsonl",
}
MANIFESTS = {key: path.parent / "import_manifest.json" for key, path in SOURCES.items()}
QUESTIONS = ROOT / "data/evaluation/candidates/phase06g3_dev_questions_candidate.jsonl"
SCOPE_PATH = ROOT / "configs/corpus_scope_phase06g6.yaml"
ALIASES_PATH = ROOT / "configs/document_attribution_aliases.yaml"
OUT = ROOT / "reports/generation/phase06g6"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _old_6g4_decisions() -> dict[tuple[str, str], str]:
    path = ROOT / "reports/generation/phase06g5/phase06g4_retrospective_publication.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(r["question_id"], r["condition"]): r["retrospective_decision"] for r in csv.DictReader(stream)}


def _validate_source(name: str, path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    manifest = json.loads(MANIFESTS[name].read_text(encoding="utf-8"))
    expected = manifest.get("output_bundle_sha256", manifest.get("output_sha256"))
    if expected and expected != path.parent.name:
        raise ValueError(f"{name}: imported directory does not match manifest output SHA")
    expected_rows = manifest.get("result_records", manifest.get("record_count"))
    if expected_rows is not None and int(expected_rows) != len(rows):
        raise ValueError(f"{name}: result count differs from import manifest")
    if any("TEST" in str(r.get("question_id", "")).upper() for r in rows):
        raise ValueError(f"{name}: test question found in archive")
    key = "variant_id" if name == "6G4" else "condition"
    pairs = [(str(r.get("question_id", "")), str(r.get(key, ""))) for r in rows]
    if len(set(pairs)) != len(rows):
        raise ValueError(f"{name}: duplicate question/condition pair")
    return {"path": str(path.relative_to(ROOT)), "file_sha256": _sha(path), "import_manifest": manifest,
            "record_count": len(rows), "unique_pairs": len(set(pairs)), "test_records": 0}


def main() -> None:
    scope = yaml.safe_load(SCOPE_PATH.read_text(encoding="utf-8"))
    aliases = yaml.safe_load(ALIASES_PATH.read_text(encoding="utf-8"))
    questions = {r["question_id"]: r["question"] for r in _jsonl(QUESTIONS)}
    old_6g4 = _old_6g4_decisions()
    OUT.mkdir(parents=True, exist_ok=True)
    all_changed: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"policy_version": POLICY_VERSION, "archive_results": {},
                               "labels_used_for_policy_decision": False, "test_records": 0,
                               "semantic_support_assessed": False, "source_archives_unchanged": True}
    for name, source in SOURCES.items():
        rows = _jsonl(source)
        provenance = _validate_source(name, source, rows)
        derived = []
        for row in rows:
            qid = str(row["question_id"])
            if qid not in questions:
                raise ValueError(f"Question text not found in candidate dev file: {qid}")
            condition = str(row.get("variant_id") if name == "6G4" else row.get("condition"))
            raw = row.get("raw_answer") if name == "6G4" else row.get("raw_response")
            attempted = bool(row.get("generation_attempted", raw is not None))
            status = row.get("status", "generated" if attempted and raw else "not_attempted") if name == "6G4" else row.get("generation_status", "generated" if attempted and raw else "not_attempted")
            finish = row.get("finish_reason")
            truncated = bool(row.get("truncated", finish == "length"))
            passages = row.get("retrieved_passages") or row.get("passages") or []
            evaluation = evaluate_record(questions[qid], passages, generation_attempted=attempted,
                generation_status=str(status), raw_response=raw, finish_reason=finish, truncated=truncated,
                scope_config=scope, alias_config=aliases)
            publication = evaluation["publication"]
            if name == "6G5":
                old = str((row.get("publication") or {}).get("decision", "not_recorded"))
            else:
                old = old_6g4.get((qid, condition), "not_recorded")
            current = str(publication["decision"])
            item = {"archive": name, "question_id": qid, "condition": condition,
                    "old_decision": old, "new_decision": current, "decision_changed": old != current,
                    "old_publication_allowed": ((row.get("publication") or {}).get("publication_allowed") if name == "6G5" else None),
                    "new_publication_allowed": publication["publication_allowed"],
                    "new_legal_answer_allowed": publication["legal_answer_allowed"],
                    "reason_codes": publication["reason_codes"],
                    "response_excerpt": str(raw or "")[:320],
                    "raw_response": raw, "publication": publication,
                    "precheck": evaluation["precheck"], "guardrail_decision": evaluation["guardrail_decision"],
                    "citation_audit": evaluation["citation_audit"], "citation_mentions": evaluation["citation_mentions"],
                    "attribution": evaluation["attribution"],
                    "annotations_used_for_inference": False, "annotation_status": "pending_review_only"}
            derived.append(item)
            if old != current:
                all_changed.append({"archive": name, "question_id": qid, "condition": condition,
                    "old_decision": old, "new_decision": current, "reason": ";".join(publication["reason_codes"]),
                    "response_example": str(raw or "")[:240]})
        if name == "6G4" and len(rows) != 40:
            raise ValueError(f"Expected 40 6G.4 records, got {len(rows)}")
        if name == "6G5" and len(rows) != 32:
            raise ValueError(f"Expected 32 6G.5 records, got {len(rows)}")
        out_json = OUT / f"archive_{name.lower()}_decisions.jsonl"
        out_json.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in derived), encoding="utf-8")
        out_csv = OUT / f"archive_{name.lower()}_decisions.csv"
        fields = ["question_id", "condition", "old_decision", "new_decision", "decision_changed",
                  "old_publication_allowed", "new_publication_allowed", "new_legal_answer_allowed",
                  "reason_codes", "response_excerpt", "annotation_status"]
        with out_csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for item in derived:
                writer.writerow({
    field: (
        ";".join(item["reason_codes"])
        if field == "reason_codes"
        else item[field]
    )
    for field in writer.fieldnames
})
        statuses: dict[str, int] = {}
        for item in derived:
            statuses[item["new_decision"]] = statuses.get(item["new_decision"], 0) + 1
        summary["archive_results"][name] = {**provenance, "new_decision_counts": statuses,
            "changed_decision_count": sum(1 for x in derived if x["decision_changed"]),
            "attempted_generations": sum(bool(x["publication"]["generation_attempted"]) for x in derived),
            "displayable_messages": sum(bool(x["publication"]["publication_allowed"]) for x in derived),
            "published_legal_answers": sum(bool(x["publication"]["legal_answer_allowed"]) for x in derived),
            "jsonl": str(out_json.relative_to(ROOT)), "csv": str(out_csv.relative_to(ROOT))}
    changed_path = OUT / "decisions_before_after.csv"
    with changed_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["archive", "question_id", "condition", "old_decision", "new_decision", "reason", "response_example"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_changed)
    summary["changed_decisions_csv"] = str(changed_path.relative_to(ROOT))
    summary["changed_decision_count"] = len(all_changed)
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str((OUT / 'summary.json').relative_to(ROOT)),
                      "changed_decision_count": len(all_changed),
                      "archives": {k: v["record_count"] for k, v in summary["archive_results"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
