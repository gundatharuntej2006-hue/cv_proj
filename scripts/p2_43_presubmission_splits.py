# -*- coding: utf-8 -*-
"""Split file for the pre-submission duplicate check (TA-07): C01 rows plus the official TBX11K
test images as `challenge_test`, so p2_04_dedup.py can list C01 <-> test near-duplicates.

This only builds the file; it does not run the search. Running the check needs team approval
(TA-07), and the 2,800 vs 3,302 test-image question (TA-07a) is reported, not resolved, here.
Rows with split `excluded_duplicate` (C01 v1) are dropped: they are not in the evaluation.

    py -3 scripts/p2_43_presubmission_splits.py --c01 data/splits/tbx11k_splits_v1.csv --c01-sha256 <sha> \
        --emb artifacts/p2/emb/radino_tbx11k_full_clahe0_v1.npz --out <private dir>/presubmission_splits.csv

Then, once approved:
    py -3 scripts/p2_04_dedup.py --emb <same npz> --splits <private dir>/presubmission_splits.csv \
        --restrict-to-c01 --out <private dir>/presubmission_pairs.csv

p2_04 labels its sidecar "C17" and records the hash of the file passed as --splits. That output is
NOT C17: keep it out of artifacts/p2/dedup, and take the C01 hash from <out>.json written here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TEST_PREFIX = "unknown_"        # TBX11K ships its official test images renamed unknown_*.png


def build(c01, emb_ids):
    """c01: DataFrame with image_id, split. Returns (image_id, split) with test rows appended."""
    c01 = c01[["image_id", "split"]].astype({"image_id": str})
    c01 = c01[c01.split != "excluded_duplicate"]
    if (c01.split == "challenge_test").any():
        raise SystemExit("C01 already has challenge_test rows; nothing to add")
    test_ids = sorted(i for i in map(str, emb_ids) if i.startswith(TEST_PREFIX))
    clash = set(test_ids) & set(c01.image_id)
    if clash:
        raise SystemExit("%d test image IDs are already in C01, first: %s" % (len(clash), sorted(clash)[:3]))
    if not test_ids:
        raise SystemExit("no %s* images in the embedding file" % TEST_PREFIX)
    test = pd.DataFrame({"image_id": test_ids, "split": "challenge_test"})
    return pd.concat([c01, test], ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c01", required=True)
    ap.add_argument("--c01-sha256", default=None, help="stop if the C01 file hash differs")
    ap.add_argument("--emb", required=True, help="C07 npz, full-image variant")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    out = Path(a.out)
    side = out.with_name(out.name + ".json")
    if out.exists() or side.exists():
        raise SystemExit("refusing to overwrite %s" % out)
    c01_sha = hashlib.sha256(Path(a.c01).read_bytes()).hexdigest()
    if a.c01_sha256 and c01_sha != a.c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (c01_sha, a.c01_sha256))
    emb_ids = np.load(a.emb, allow_pickle=False)["image_id"]
    df = build(pd.read_csv(a.c01, dtype={"image_id": str}), emb_ids)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    n_test = int((df.split == "challenge_test").sum())
    record = {"purpose": "pre-submission duplicate check (TA-07); NOT C17",
              "c01_file": Path(a.c01).as_posix(), "c01_sha256": c01_sha,
              "emb_file": Path(a.emb).as_posix(), "n_c01_rows_kept": len(df) - n_test,
              "n_challenge_test_rows": n_test, "official_test_count": 2800,
              "splits_file_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    side.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("C01 %s sha256 %s" % (a.c01, c01_sha))
    print("wrote %s: %d C01 rows + %d challenge_test rows (official count is 2,800; see TA-07a)"
          % (out, record["n_c01_rows_kept"], n_test))
    print("wrote %s" % side)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
