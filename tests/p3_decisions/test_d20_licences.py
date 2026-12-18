"""P3-01: decision D20 (decisions/p3_licences.json) against the C16 decision schema."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
D20 = REPO / "decisions" / "p3_licences.json"

from c16_standin import C16_STANDIN, CONTRACT_SCHEMA  # noqa: E402


@pytest.fixture(scope="module")
def d20():
    return json.loads(D20.read_text(encoding="utf-8"))


def test_valid_against_c16_schema(d20):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(CONTRACT_SCHEMA.read_text()) if CONTRACT_SCHEMA.exists() else C16_STANDIN
    jsonschema.validate(d20, schema, format_checker=jsonschema.FormatChecker())


def test_guide_field_optional_but_reviewer_required(d20):
    jsonschema = pytest.importorskip("jsonschema")
    from p4_eval.gate import decision_record_errors

    data = {k: v for k, v in d20.items() if k != "guide_ack"}
    for path in ("contracts/decision.schema.json", "contracts/schemas/c16_decision.schema.json"):
        schema = json.loads((REPO / path).read_text(encoding="utf-8"))
        jsonschema.validate(data, schema)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**data, "guide_ack": "false"}, schema)
    probe = dict(data, locked=True, locked_at="2026-12-18", git_sha="a" * 40, reviewed_by="p4")
    assert not decision_record_errors("D20", D20.name, probe, REPO)[1]
    probe["reviewed_by"] = ""
    assert any("no reviewer" in error for error in decision_record_errors("D20", D20.name, probe, REPO)[1])


def test_d20_fields(d20):
    assert d20["decision_id"] == "D20" and d20["owner"] == "p3"
    assert d20["data_used"] == ["none"]
    assert set(d20["value"]) == {"dfine", "pytorch_grad_cam", "rtdetrv2"}
    assert {k: v["licence"] for k, v in d20["value"].items()} == {
        "dfine": "Apache-2.0", "pytorch_grad_cam": "MIT", "rtdetrv2": "Apache-2.0"}
    dfine = d20["value"]["dfine"]
    assert dfine["pretrained_weights"]["artifact"].endswith("/dfine_s_coco.pth")
    assert dfine["dataset_terms"]["ta17_decision"] == "decisions/p1_licences.json"


def test_lock_fields_consistent(d20):
    if d20["locked"]:
        assert d20["locked_at"] and d20["git_sha"]
        assert d20["locked_at"] >= d20["preregistered_at"]
    else:
        assert d20["locked_at"] is None and d20["git_sha"] is None


def test_d20_reviewed_lock_matches_training_and_dataset_records(d20):
    from p4_eval.gate import decision_record_errors

    assert d20["locked"] and d20["reviewed_by"] == "p4"
    assert not decision_record_errors("D20", D20.name, d20, REPO)[1]
    assert all(component["accepted"] for component in d20["value"].values())
    dfine = d20["value"]["dfine"]
    terms = dfine["dataset_terms"]
    d05 = json.loads((REPO / terms["ta17_decision"]).read_text(encoding="utf-8"))
    assert d05["locked"] and "CC BY-NC-SA 2.0" in d05["value"]["tbx11k_licence"]
    assert "CC BY-NC-SA 2.0" in terms["tbx11k"]
    stage = "artifacts/p3/det/stage2_handoff.json"
    assert stage in d20["evidence"]
    runs = json.loads((REPO / stage).read_text(encoding="utf-8"))
    for size in ("512", "640"):
        assert runs[size]["initial_weights_sha256"] == dfine["pretrained_weights"]["sha256"]
        assert runs[size]["r7_approval_ref"][:7] in terms["project_scope"]


def test_dfine_pin_matches_makefile(d20):
    mk = (REPO / "mk" / "p3.mk").read_text()
    pinned = re.search(r"P3_DFINE_COMMIT := (\w+)", mk).group(1)
    assert d20["value"]["dfine"]["commit"] == pinned


def test_dfine_licence_hash_matches_checkout(d20):
    lic = REPO / "third_party" / "D-FINE" / "LICENSE"
    if not lic.exists():
        pytest.skip("D-FINE submodule not checked out")
    # Git may materialize the pinned LF blob as CRLF on Windows.
    licence_bytes = lic.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(licence_bytes).hexdigest() == d20["value"]["dfine"]["licence_sha256"]
    assert "Apache License" in lic.read_text() and "Version 2.0" in lic.read_text()


def test_d20_offline_evidence(d20):
    for name in d20["evidence"]:
        assert (REPO / name).is_file() and (REPO / name).stat().st_size, name
    for key, stem in (("dfine", "dfine"), ("pytorch_grad_cam", "pytorch_grad_cam"), ("rtdetrv2", "rt_detr")):
        licence, = [REPO / name for name in d20["evidence"] if Path(name).name.startswith(stem + "_LICENSE_")]
        raw = licence.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == d20["value"][key]["licence_sha256"]
