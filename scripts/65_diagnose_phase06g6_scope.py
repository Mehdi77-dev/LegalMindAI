"""Print a live-module trace for the exact negated-domain regression fixture."""
from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generation.guardrails_v3_experimental import ExperimentalGuardrailsV3, diagnose_scope_mentions


def main() -> None:
    fixture_path = ROOT / "tests/test_phase06g6_policy_correction.py"
    fixture = runpy.run_path(str(fixture_path))
    question = "Je ne demande pas le droit de la consommation; quelles obligations de l'employeur s'appliquent, sauf en cas de force majeure ?"
    scope = fixture["SCOPE"]  # YAML object loaded by the test fixture itself.
    passage = fixture["passage"]()
    guard = ExperimentalGuardrailsV3(scope)
    result = {
        "fixture_path": str(fixture_path),
        "scope_config_path": str(ROOT / "configs/corpus_scope_phase06g6.yaml"),
        "question": question,
        "loaded_scope_config": scope,
        "occurrences_and_negation": diagnose_scope_mentions(question, scope),
        "final_precheck": guard.precheck(question, [passage]),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
