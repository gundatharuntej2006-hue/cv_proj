"""P1 documentation records: the D05 draft is schema-valid, unlocked and cites files that exist."""

import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parent.parent
D05_DRAFT = ROOT / "docs/p1_d05_licences_DRAFT.json"


def test_d05_draft_matches_the_c16_schema_and_is_not_locked():
    schema = json.loads((ROOT / "contracts/schemas/c16_decision.schema.json").read_text(encoding="utf-8"))
    record = json.loads(D05_DRAFT.read_text(encoding="utf-8"))
    jsonschema.validate(record, schema)
    assert record["decision_id"] == "D05" and record["owner"] == "p1"
    assert record["locked"] is False and record["locked_at"] is None and record["git_sha"] is None
    assert record["guide_ack"] is False and record["reviewed_by"] == ""
    assert record["value"]["status"].startswith("DRAFT")


def test_d05_draft_evidence_files_exist():
    record = json.loads(D05_DRAFT.read_text(encoding="utf-8"))
    for rel in record["evidence"]:
        assert (ROOT / rel).is_file(), rel


def test_p1_02_documents_exist():
    for rel in ("docs/p1_datasets.md", "docs/p1_storage_budget.md",
                "docs/p1_licence_evidence_2026-12-03.md"):
        assert (ROOT / rel).is_file(), rel
