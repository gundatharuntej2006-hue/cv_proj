# -*- coding: utf-8 -*-
"""C08 scores for the v2 regional bundle, computed from cached regional features (no images read).

Score = mean over the five seeds of the max over 144 regions of the region logit, exactly as the
bundle builder (p2_37) and serving compute it. p_tb_raw is the sigmoid of that logit: a ranking
score, not a calibrated probability (calibration is P4's D22).

    py -3 scripts/p2_44_export_c08_v2.py --bundle <bundle dir> --splits <C01 csv> --c01-sha256 <sha> \
        --out <dir>/c08_development.parquet

Only `development` by default. `calibration` needs --allow-calibration and cached features for every
calibration image; internal_test and challenge_test are always refused.

C08 carries no label. P4's D22 fit (src/p4_stats/fit_triage.py) needs `tb_label` next to the logit, so
--labels-out also writes a label join file for the same rows (image_id, split, tb_label from the C01
row), to be joined on image_id:

    scores = pd.read_parquet(c08).merge(pd.read_parquet(labels), on=["image_id", "split"], validate="1:1")

The bundle must have been built on the same C01 file (bundle.json splits_sha256): a head trained on
another split version can hold these development images in its training set. A bundle that records no
splits_sha256 (built before p2_37 recorded it) is accepted only with the provisional C01 it was built on.

The bundle may have been built on a P1 handoff extract (train + development rows cut from the full C01).
To score calibration rows from the full C01, pass the extract as --bundle-splits: its SHA-256 must be the
bundle's splits_sha256, its header must match, and its rows must be exactly the full C01's rows of the
splits it keeps. The other splits' rows are then outside the head's training data.

Errors report counts, never image IDs.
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
TB = ("active_tb", "latent_tb", "active_latent_tb")
# the provisional C01 the pre-record bundles were built on (CRLF checkout, and LF), as in p2_39
PROVISIONAL_SHA256 = ("b228f85cb10093076e04bc082063800b2b306eb0d1f080ace6a95bd7d7026ca1",
                      "9b0ad02fb8afc9ba6e4df6964d9217a974017b76e5e29b2dc68499c37957e8fe")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_cache(paths):
    """One or more regional caches (as p2_37): an image may appear in only one of them."""
    ids, feats = [], []
    for p in paths:
        with np.load(p) as z:
            ids += z["image_id"].astype(str).tolist()
            feats.append(z["reg"])
    if len(set(ids)) != len(ids):
        raise SystemExit("%d image IDs appear in more than one cache" % (len(ids) - len(set(ids))))
    return {i: k for k, i in enumerate(ids)}, np.concatenate(feats)


def bundle_logits(X, W, b):
    """Same path as the bundle builder (p2_37): repool to 12x12 (re-normalised), max-region score per
    seed, mean over seeds. X [n,144,768], W [s,1,768], b [s,1] -> [n]."""
    import p2_32_mil_sweep as S
    Xr = S.repool(X, 12, 12)
    return np.mean([S.score(Xr, W[i], b[i], "max") for i in range(len(W))], axis=0)


def check_cut_from(full, cut, cut_sha256):
    """The bundle's C01 `cut` must be the full C01 restricted to the splits `cut` keeps, row for row."""
    import csv
    if sha(cut) != cut_sha256:
        raise SystemExit("--bundle-splits is not the C01 the bundle was built on (sha256 %s, bundle records %s)"
                         % (sha(cut), cut_sha256))

    def rows(path):
        with open(path, newline="", encoding="utf-8") as f:
            r = list(csv.reader(f))
        return r[0], [tuple(x) for x in r[1:] if x]

    full_head, full_rows = rows(full)
    cut_head, cut_rows = rows(cut)
    if full_head != cut_head or "split" not in cut_head:
        raise SystemExit("--bundle-splits header differs from %s" % Path(full).name)
    k = cut_head.index("split")
    kept = {x[k] for x in cut_rows}
    want = sorted(x for x in full_rows if x[k] in kept)
    if len(set(cut_rows)) != len(cut_rows) or sorted(cut_rows) != want:
        raise SystemExit("--bundle-splits is not %s cut to %s: %d rows there, %d matching rows here"
                         % (Path(full).name, "/".join(sorted(kept)), len(cut_rows), len(want)))
    return sorted(kept)


def export(bundle, splits, split, out, caches, allow_calibration=False, c01_sha256=None, labels_out=None,
           bundle_splits=None):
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
    built_on = meta.get("splits_sha256")
    if built_on is None and s_sha not in PROVISIONAL_SHA256:
        raise SystemExit("the bundle records no splits_sha256, so it was built on the provisional C01; %s "
                         "(sha256 %s) is a different split and its %s rows can be the head's training "
                         "images. Build a bundle on this C01 first (p2_37 --splits)" % (Path(splits).name, s_sha, split))
    cut_from = None
    if built_on is not None and built_on != s_sha:
        if bundle_splits is None:
            raise SystemExit("the bundle was built on C01 %s, not on %s (sha256 %s); its %s rows can be the "
                             "head's training images. If the bundle's C01 is a handoff extract cut from this "
                             "file, pass it as --bundle-splits" % (built_on, Path(splits).name, s_sha, split))
        kept = check_cut_from(splits, bundle_splits, built_on)
        if split in kept:
            raise SystemExit("score %s from the bundle's own C01, not the full file" % split)
        cut_from = {"bundle_splits_sha256": built_on, "bundle_splits_kept": kept}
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
        raise SystemExit("%d %s images have no cached regional features; embed them first "
                         "(scripts/p2_31b_embed_regional_missing.py)" % (len(missing), split))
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
    if cut_from:
        side.update(cut_from)
    if labels_out:
        side["labels"] = write_labels(rows, split, labels_out)
    Path(str(out) + ".json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    return side


def write_labels(rows, split, path):
    """Label join file for P4 (D22): one row per exported C08 row. tb_label is the C01 column when
    present, otherwise derived from the category exactly as the head was trained (TB categories = 1)."""
    import pandas as pd
    y = (rows.tb_label.astype(float).astype(int) if "tb_label" in rows
         else rows.category.isin(TB).astype(int))
    df = pd.DataFrame({"image_id": rows.image_id.astype(str).to_numpy(), "split": split,
                       "tb_label": y.to_numpy().astype("int64")})
    if not set(df.tb_label) <= {0, 1}:
        raise SystemExit("label join: tb_label must be 0/1 for every exported row")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return {"path": path.name, "rows": len(df), "positives": int(df.tb_label.sum()), "sha256": sha(path),
            "join": "on image_id and split, one-to-one with the C08 rows"}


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
    ap.add_argument("--labels-out", default=None, help="also write the label join file for P4's D22 fit")
    ap.add_argument("--bundle-splits", default=None,
                    help="the handoff extract C01 the bundle was built on, when --splits is the full C01 it was cut from")
    a = ap.parse_args(argv)
    side = export(a.bundle, a.splits, a.split, a.out, a.cache or [REG_CACHE], a.allow_calibration, a.c01_sha256,
                  labels_out=a.labels_out, bundle_splits=a.bundle_splits)
    print("wrote %s (%d rows, parquet sha256 %s)" % (a.out, side["rows"], side["parquet_sha256"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
