# -*- coding: utf-8 -*-
"""C08 scores for the v2 regional bundle, computed from cached regional features (no images read).

Score = mean over the five seeds of the max over 144 regions of the region logit, exactly as the
bundle builder (p2_37) and serving compute it. p_tb_raw is the sigmoid of that logit: a ranking
score, not a calibrated probability (calibration is P4's D22).

    py -3 scripts/p2_44_export_c08_v2.py --bundle <bundle dir> --splits <C01 csv> --c01-sha256 <sha> \
        --out <dir>/c08_development.parquet

Only `development` by default. `calibration` needs --allow-calibration and cached features for every
calibration image; internal_test and challenge_test are always refused.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
REG_CACHE = ROOT / "artifacts/p2/regional/regional_tbx11k_lungs_g12_v1.npz"
SEALED = ("internal_test", "challenge_test", "excluded_duplicate")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_cache(paths):
    ids, feats = [], []
    for p in paths:
        with np.load(p) as z:
            ids += z["image_id"].astype(str).tolist()
            feats.append(z["reg"])
    return {i: k for k, i in enumerate(ids)}, np.concatenate(feats)


def bundle_logits(X, W, b):
    """Same path as the bundle builder (p2_37): repool to 12x12 (re-normalised), max-region score per
    seed, mean over seeds. X [n,144,768], W [s,1,768], b [s,1] -> [n]."""
    import p2_32_mil_sweep as S
    Xr = S.repool(X, 12, 12)
    return np.mean([S.score(Xr, W[i], b[i], "max") for i in range(len(W))], axis=0)


def export(bundle, splits, split, out, caches, allow_calibration=False, c01_sha256=None):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from p2_cls import contracts as K

    if split in SEALED:
        raise SystemExit("refusing to score %s" % split)
    if split == "calibration" and not allow_calibration:
        raise SystemExit("calibration scores need --allow-calibration (team decision; every C01 v0 calibration "
                         "image was already seen by a P2 model, see docs/p2_c01_v0_exposure.md)")
    s_sha = sha(splits)
    if c01_sha256 and s_sha != c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (s_sha, c01_sha256))
    meta = json.loads((Path(bundle) / "bundle.json").read_text(encoding="utf-8"))
    head_sha = sha(Path(bundle) / "head.npz")
    if head_sha != meta["model"]["weight_sha256"]:
        raise SystemExit("head.npz does not match bundle.json weight_sha256")
    with np.load(Path(bundle) / "head.npz") as z:
        W, b = z["W"].astype(np.float32), z["b"].astype(np.float32)

    c01 = pd.read_csv(splits, dtype={"image_id": str})
    if "tb_label" in c01:                          # same rows as the bundle builder (p2_37)
        c01 = c01[~c01.tb_label.astype(str).isin(["-1", "-1.0"])]
    if "category" in c01:
        c01 = c01[c01.category != "uncertain_tb"]
    rows = c01[c01.split == split]
    if len(rows) == 0:
        raise SystemExit("no %s rows in %s" % (split, splits))
    idx, X = load_cache(caches)
    missing = sorted(set(rows.image_id) - set(idx))
    if missing:
        raise SystemExit("%d %s images have no cached regional features (first: %s); embed them first"
                         % (len(missing), split, missing[:3]))
    logit = bundle_logits(X[[idx[i] for i in rows.image_id]], W, b)
    p = 1.0 / (1.0 + np.exp(-logit))
    recs = [{"image_id": i, "dataset": "tbx11k", "split": split, "model_id": meta["model"]["model_id"],
             "head": "binary", "variant": "regional_g12_lungs", "clahe": False, "margin": None,
             "logit_tb": float(l), "logits_3c": None, "p_tb_raw": float(q),
             "p3_healthy": None, "p3_sick_non_tb": None, "p3_tb": None, "is_primary": False,
             "model_sha": head_sha, "seed": int(meta["model"]["seeds"][0])}
            for i, l, q in zip(rows.image_id, logit, p)]
    bad = K.check_c08_invariants(pd.DataFrame(recs))
    if bad:
        raise SystemExit("C08 invariants violated: %s" % bad)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(recs, schema=K.C08_SCHEMA), out)
    side = {"contract": "C08", "split": split, "rows": len(recs), "model_id": meta["model"]["model_id"],
            "head_sha256": head_sha, "splits_file": Path(splits).name, "splits_sha256": s_sha,
            "score": "seed-mean of per-seed max region logit; p_tb_raw = sigmoid(logit_tb), not calibrated",
            "model_status": "provisional; outside D14 until registered",
            "model_id_note": "radino_regional_g12_max_bin is the served v2 head; it is not yet an entry in "
                             "decisions/p2_model_registry.json (D14), which still lists the global head",
            "model_sha_convention": "full SHA-256 of the bundle's head.npz (all five seeds); seed = first seed",
            "parquet_sha256": sha(out)}
    Path(str(out) + ".json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    return side


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--c01-sha256", default=None)
    ap.add_argument("--split", default="development")
    ap.add_argument("--allow-calibration", action="store_true")
    ap.add_argument("--cache", action="append", default=None,
                    help="regional feature npz (repeatable); default: the TBX11K train+development cache")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    side = export(a.bundle, a.splits, a.split, a.out, a.cache or [REG_CACHE], a.allow_calibration, a.c01_sha256)
    print("wrote %s (%d rows, parquet sha256 %s)" % (a.out, side["rows"], side["parquet_sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
