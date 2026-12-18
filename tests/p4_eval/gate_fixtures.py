"""Synthetic fixtures for the P4 gate: decision records D01-D24, a C01 file and an exclusions record.

Everything here is made up for tests. No real IDs, scores, hashes or reviewers.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

from p4_eval.gate import ALLOWED_DATA_USED, DECISION_IDS

SYN_HEX64 = "ab" * 32
SYN_COMMIT = "a" * 40


def d24_value():
    return {
        "evidence_split": "development",
        "view": "lung", "margin": 0.10, "clahe": False,
        "approved_arms": [
            {"view": "full", "margin": None, "clahe": False},
            {"view": "lung", "margin": 0.10, "clahe": False},
        ],
        "protocol_commit": "b" * 40,
        "p1_release": "synthetic-release",
        "input_digests": {"c01": SYN_HEX64, "c04_pixel_digest": "cd" * 32},
        "d21_settings": {"bootstrap_replicates": 2000, "master_seed": 42,
                         "analysis_id": "synthetic_analysis"},
        "comparison_artifacts": ["cmp.json"],
        "runtime_interface_evidence": ["runtime.json"],
    }


def record(d_id):
    rec = {
        "decision_id": d_id, "owner": "p4", "title": "synthetic",
        "criterion_preregistered": "synthetic", "preregistered_at": "2026-10-05",
        "candidates": [], "value": {}, "evidence": ["evidence.txt"],
        "data_used": [ALLOWED_DATA_USED[d_id][0]], "reviewed_by": "synthetic-reviewer",
        "guide_ack": False, "locked": True, "locked_at": "2026-10-05", "git_sha": SYN_COMMIT,
    }
    if d_id == "D14":
        rec["value"] = {"model_a": SYN_HEX64}
    if d_id == "D21":
        rec["value"] = {"bootstrap_replicates": 2000, "seed": 42,
                        "bootstrap_analysis_id": "synthetic_analysis"}
    if d_id == "D24":
        rec.update(owner="p3", data_used=["train", "development"], value=d24_value(),
                   evidence=["evidence.txt", "cmp.json", "runtime.json"])
    return rec


def write_decisions(root: Path, overrides=None) -> Path:
    """Write a complete, passing D01-D24 set under root/decisions; overrides: id -> dict|None."""
    overrides = overrides or {}
    dec = root / "decisions"
    dec.mkdir(parents=True, exist_ok=True)
    for name in ("evidence.txt", "cmp.json", "runtime.json"):
        (root / name).write_text("synthetic evidence", encoding="utf-8")
    for d_id in DECISION_IDS:
        rec = overrides.get(d_id, record(d_id))
        if rec is not None:
            (dec / f"{d_id.lower()}.json").write_text(json.dumps(rec), encoding="utf-8")
    return dec


def write_c01(path: Path) -> Path:
    rows = []
    for split, n in (("internal_test", 6), ("calibration", 3), ("development", 3)):
        for k in range(n):
            rows.append({"image_id": f"syn_{split[:3]}_{k}", "rel_path": f"x/{split}_{k}.png",
                         "official_split": "val", "split": split, "category": "healthy",
                         "tb_label": k % 2, "active_tb_label": 0, "has_boxes": False,
                         "n_boxes": 0, "dup_of": "", "split_version": "v1", "seed": 1})
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    return path


def exclusions_record(c01_path: Path, **changes):
    rec = {
        "record_type": "p4_sealed_exclusions", "format_version": 1, "split": "internal_test",
        "c01_version": "v1",
        "c01_sha256": hashlib.sha256(Path(c01_path).read_bytes()).hexdigest(),
        "frozen_at": "2026-12-01T00:00:00Z",
        "viewer_exclusions": [{"image_id": "syn_int_0", "reason": "synthetic viewer exposure"}],
        "duplicate_exclusions": [{"image_id": "syn_int_1", "duplicate_of": "syn_cal_0",
                                  "reason": "synthetic confirmed duplicate"}],
        "n_split_rows": 6, "n_excluded": 2, "eligible_denominator": 4,
    }
    rec.update(changes)
    return rec


def write_exclusions(path: Path, rec: dict) -> str:
    path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_prereqs(root: Path, **changes):
    """C01 + exclusions record under root; returns (c01_path, exclusions_path, sha256)."""
    c01 = write_c01(root / "c01_v1.csv")
    excl = root / "exclusions_internal_test.json"
    sha = write_exclusions(excl, exclusions_record(c01, **changes))
    return c01, excl, sha
