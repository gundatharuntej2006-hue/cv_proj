"""Test helper: write a P4 gate token together with its audit line, as p4_eval.gate.issue_token does.

The guard (tbcore.guard.check_split_access) only accepts a token whose token_id, split and
recorded hashes appear on a line of gate_audit.jsonl in the same folder. Tests that need a
granted token use this instead of writing token JSON by hand. Synthetic values only.
"""
import json
from pathlib import Path
from typing import Optional

from tbcore.guard import AUDIT_FIELDS, AUDIT_NAME


def write_gate_token(token_dir, split: str = "internal_test", *, file_split: Optional[str] = None,
                     audit_overrides: Optional[dict] = None, **fields) -> Path:
    """Write ``token_<file_split or split>.json`` and append its matching audit line.

    ``fields`` override token fields (e.g. ``git_sha``); ``audit_overrides`` change only the
    audit line, to build a token whose audit record does not match. Returns the token path."""
    token_dir = Path(token_dir)
    token_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "token_id": f"tok_{split}_synthetic",
        "split": split,
        "issued_at": "2026-01-01T00:00:00+00:00",
        "consumed": False,
        "consumed_at": None,
        "git_sha": "a" * 40,
        "c01_sha256": "c" * 64,
        "exclusions_sha256": "e" * 64,
        "eligible_denominator": 4,
        "decisions_hash": "sha256:" + "d" * 64,
    }
    data.update(fields)
    audit = {k: data.get(k) for k in AUDIT_FIELDS}
    audit.update(audit_overrides or {})
    with open(token_dir / AUDIT_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(audit, sort_keys=True) + "\n")
    path = token_dir / f"token_{file_split or split}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
