"""P1-07 conservative exclusion: synthetic ledgers through the real C01 v1 builder."""
import importlib.util
from pathlib import Path

import pandas as pd

from p1_data.c01_v1 import EXCLUDED, apply_review
from p1_data.splits import C01_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p1_conservative_ledgers", ROOT / "scripts" / "p1_conservative_ledgers.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

PAIRS = [("C1", "train", "internal_test", "PENDING"), ("C2", "development", "calibration", "PENDING"),
         ("C3", "train", "train", "PENDING"), ("C4", "train", "development", "NOT_DUPLICATE")]


def _ledger():
    return pd.DataFrame([{"candidate_id": c, "image_id_a": f"{c}a", "split_a": sa, "image_id_b": f"{c}b",
                          "split_b": sb, "visual_review_status": "NOT_STARTED", "duplicate_verdict": v,
                          "comments": ""} for c, sa, sb, v in PAIRS])


def _v0():
    rows = [{"image_id": f"{c}{s}", "rel_path": f"{c}{s}.png", "official_split": "train", "split": sp,
             "category": "healthy", "tb_label": 0, "active_tb_label": 0, "has_boxes": False, "n_boxes": 0,
             "dup_of": None, "split_version": "v0", "seed": 1}
            for c, sa, sb, _ in PAIRS for s, sp in (("a", sa), ("b", sb))]
    v0 = pd.DataFrame(rows)[C01_COLUMNS]
    v0["active_tb_label"] = v0["active_tb_label"].astype("Int8")
    return v0


def test_unreviewed_cross_split_pairs_are_excluded_and_labelled_honestly():
    out, excluded, deferred = M.conservative(_ledger())
    assert (excluded, deferred) == (2, 1)
    verdict = dict(zip(out.candidate_id, out.duplicate_verdict))
    assert verdict == {"C1": "DUPLICATE", "C2": "DUPLICATE", "C3": "PENDING", "C4": "NOT_DUPLICATE"}
    assert set(out.visual_review_status) == {"NOT_STARTED"}           # never claims a review
    assert all(M.NOTE in c for c in out.comments[out.candidate_id.isin(["C1", "C2"])])

    result = apply_review(_v0(), out, inventory=_ledger(), allow_pending_train_only=True)
    split = dict(zip(result.manifest.image_id, result.manifest.split))
    assert split["C1b"] == EXCLUDED and split["C2b"] == EXCLUDED     # later-split images out
    assert split["C1a"] == "train" and split["C2a"] == "development"
    assert split["C3a"] == split["C3b"] == "train" and split["C4b"] == "development"


def test_cli_writes_copies_and_never_touches_the_input(tmp_path, capsys):
    led = tmp_path / "p107_review_ledger_v0.csv"
    _ledger().to_csv(led, index=False)
    before = led.read_bytes()
    assert M.main(["--ledger", str(led), "--out-dir", str(tmp_path / "out")]) == 0
    assert led.read_bytes() == before
    printed = capsys.readouterr().out
    assert "C1a" not in printed and "2 set DUPLICATE" in printed
    assert (tmp_path / "out" / "p107_review_ledger_v0.conservative.csv").is_file()
