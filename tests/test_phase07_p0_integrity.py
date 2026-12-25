from pathlib import Path
import hashlib
import runpy

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
validate_p0_integrity = runpy.run_path(str(ROOT / "scripts/67_prepare_phase07_bundle.py"))["validate_p0_integrity"]
validate_integrity_references = runpy.run_path(str(ROOT / "scripts/67_prepare_phase07_bundle.py"))["validate_integrity_references"]


def test_candidate_p0_text_matches_canonical_and_raw_yaml_sha():
    candidate = yaml.safe_load((ROOT / "configs/phase06g6_delivery_candidate.yaml").read_text(encoding="utf-8-sig"))
    prompts_path = ROOT / "configs/legal_prompts.yaml"
    prompts = yaml.safe_load(prompts_path.read_text(encoding="utf-8-sig"))
    generator = candidate["generator"]
    protocol = yaml.safe_load((ROOT / "configs/phase07_frozen_protocol.yaml").read_text(encoding="utf-8-sig"))
    assert generator["system"].strip() == prompts["variants"]["P0"]["system"].strip()
    assert generator["prompt_sha256"] == hashlib.sha256(prompts_path.read_bytes()).hexdigest()
    assert protocol["generation"]["prompt_sha256"] == generator["prompt_sha256"]
    validate_p0_integrity(generator, prompts["variants"]["P0"]["system"], prompts_path,
                          protocol_sha256=protocol["generation"]["prompt_sha256"])


def test_candidate_p0_integrity_rejects_a_real_prompt_change():
    candidate = yaml.safe_load((ROOT / "configs/phase06g6_delivery_candidate.yaml").read_text(encoding="utf-8-sig"))
    prompts_path = ROOT / "configs/legal_prompts.yaml"
    prompts = yaml.safe_load(prompts_path.read_text(encoding="utf-8-sig"))
    changed = dict(candidate["generator"])
    changed["system"] += " Ajout modifiant le prompt."
    try:
        validate_p0_integrity(changed, prompts["variants"]["P0"]["system"], prompts_path)
    except ValueError as exc:
        assert "differs from canonical" in str(exc)
    else:
        raise AssertionError("Changed P0 text was accepted")


def test_integrity_inventory_reports_all_malformed_and_mismatched_references(tmp_path):
    (tmp_path / "guardrails.yaml").write_bytes(b"expected policy source")
    (tmp_path / "service.py").write_bytes(b"changed protected source")
    references = [
        {"path": "guardrails.yaml", "sha256": "a" * 65, "source": "candidate guardrails"},
        {"path": "service.py", "sha256": "0" * 64, "source": "candidate service"},
    ]
    with pytest.raises(ValueError) as error:
        validate_integrity_references(tmp_path, references)
    message = str(error.value)
    assert "candidate guardrails" in message and "length=65" in message
    assert "candidate service" in message and "expected=" in message and "calculated=" in message


def test_integrity_inventory_rejects_a_changed_protected_file(tmp_path):
    source = ROOT / "configs/guardrails.yaml"
    protected = tmp_path / "guardrails.yaml"
    protected.write_bytes(source.read_bytes())
    expected = hashlib.sha256(protected.read_bytes()).hexdigest()
    reference = [{"path": "guardrails.yaml", "sha256": expected, "source": "manifest"}]
    validate_integrity_references(tmp_path, reference)
    protected.write_bytes(protected.read_bytes() + b"\nchanged\n")
    with pytest.raises(ValueError, match="manifest .* expected=.*calculated="):
        validate_integrity_references(tmp_path, reference)

