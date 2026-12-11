# -*- coding: utf-8 -*-
"""P1-07 conservative exclusion (team decision 2026-12-11): ledger copies for C01 v1 without visual review.

Every PENDING pair that is not train-only gets ``duplicate_verdict = DUPLICATE``, so p1_data.c01_v1 excludes
its later-split image and nothing can leak into development, calibration or internal_test. The pairs are
NOT marked as reviewed: ``visual_review_status`` stays as it is and ``comments`` says why. Train-only pairs
stay PENDING (C01 v1.1, with --allow-pending-train-only). Recorded verdicts are never changed.
The input ledgers are never modified. Prints counts only, never an image or pair ID.

    py -3 scripts/p1_conservative_ledgers.py --ledger artifacts\\p1\\p107_review_ledger_v0.csv \\
        --ledger artifacts\\p1\\p107_within_split_ledger_v0.csv --out-dir <out>\\conservative
"""
import argparse
from pathlib import Path

import pandas as pd

NOTE = "conservative exclusion without visual review (team decision 2026-12-11)"


def conservative(ledger: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    out = ledger.copy()
    pending = out.duplicate_verdict.str.strip() == "PENDING"
    train_only = (out.split_a.str.strip() == "train") & (out.split_b.str.strip() == "train")
    hit = pending & ~train_only
    out.loc[hit, "duplicate_verdict"] = "DUPLICATE"
    if "comments" in out.columns:
        old = out.loc[hit, "comments"].fillna("").str.strip()
        out.loc[hit, "comments"] = [f"{c}; {NOTE}" if c else NOTE for c in old]
    return out, int(hit.sum()), int((pending & train_only).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", action="append", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for path in a.ledger:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        out, excluded, deferred = conservative(frame)
        target = a.out_dir / f"{path.stem}.conservative.csv"
        if target.exists():
            raise SystemExit(f"refusing to overwrite {target}")
        out.to_csv(target, index=False, lineterminator="\n")
        print(f"{path.name}: {len(frame)} pairs; {excluded} set DUPLICATE (conservative), "
              f"{deferred} train-only left PENDING -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
