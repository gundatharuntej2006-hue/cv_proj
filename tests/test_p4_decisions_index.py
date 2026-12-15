"""decisions/README.md status table is generated from the JSON files and cannot drift."""

import json
from pathlib import Path

import pytest

import p4_decisions_index as idx

ROOT = Path(__file__).resolve().parent.parent


def test_readme_table_matches_the_decision_json_files():
    assert idx.main(["--check"]) == 0, "run: py -3 scripts/p4_decisions_index.py"


def test_table_reflects_lock_state_and_placeholders(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({
        "decision_id": "D02", "owner": "p1", "title": "T | x", "data_used": [], "locked": True,
        "git_sha": "c0ffee1", "reviewed_by": ""}), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({
        "decision_id": "D01", "owner": "p4", "title": "U", "data_used": ["none"], "locked": False,
        "git_sha": "a" * 40, "reviewed_by": "someone"}), encoding="utf-8")
    lines = idx.render_table(tmp_path).splitlines()
    assert lines[2].startswith("| **D01** | `b.json` | P4 | U | none | unlocked | `aaaaaaaaaaaa` | someone |")
    assert lines[3] == "| **D02** | `a.json` | P1 | T \\| x | (empty) | LOCKED | `c0ffee1` (placeholder) | pending |"


def test_check_mode_detects_drift(tmp_path):
    dec = tmp_path / "decisions"
    dec.mkdir()
    (dec / "a.json").write_text(json.dumps({"decision_id": "D01", "locked": False}), encoding="utf-8")
    (dec / "README.md").write_text(f"x\n{idx.BEGIN}\nstale\n{idx.END}\ny\n", encoding="utf-8")
    assert idx.main(["--decisions", str(dec), "--check"]) == 1
    assert idx.main(["--decisions", str(dec)]) == 0
    assert idx.main(["--decisions", str(dec), "--check"]) == 0
    text = (dec / "README.md").read_text(encoding="utf-8")
    assert text.startswith("x\n") and text.endswith("y\n") and "stale" not in text
    with pytest.raises(ValueError, match="markers"):
        idx.updated_readme("no markers", "t")
