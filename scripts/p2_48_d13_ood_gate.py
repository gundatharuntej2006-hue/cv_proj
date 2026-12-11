# -*- coding: utf-8 -*-
"""D13 (OOD gate, decisions/p2_ood_gate.json): draft values refit on a given C01 version.

D13's note says the gate must be refit on C01 v1 before it can be locked: bank from train,
threshold on development, for the embedding the gate uses. This computes, on that C01:

  k                      the kNN size (default 5, as preregistered)
  original threshold     conformal, 95% development pass (alpha = 0.05; p2_gate.ood.fit_threshold)
  amended threshold      the largest threshold that still rejects 100% of every alien pool
                         (just below the lowest alien score), less --margin (> 0), floored
                         to 4 decimals so it never rounds up to or above an alien score
  per-class false flags  development, at both thresholds, with Wilson intervals
  alien detection        per pool, at both thresholds
  evidence_sha256        C01, the embedding file and every alien pool

and writes a DRAFT record to --out (an artifacts path). It never writes into decisions/, never
sets or carries any lock or reviewer field, and never edits the decision file: a reviewer copies
the values across by hand.

    py -3 scripts/p2_48_d13_ood_gate.py --c01 <C01 csv> --c01-sha256 <sha> \\
        --emb artifacts/p2/emb/radino_tbx11k_full_clahe0_c04_v1.npz \\
        --alien non_medical=artifacts/p2/emb/radino_ood_nonmedical_v1.npz \\
        --alien laterals=artifacts/p2/emb/radino_ood_lateral_v1.npz \\
        --out <run dir>/d13_ood_gate_draft.json

Only C01 train (bank) and development (threshold, false flags) rows are used; calibration,
internal_test and challenge_test vectors in the embedding file are never scored. Alien pools are
OOD test inputs (non-medical images, lateral views), never TBX11K or screening data. Errors report
counts, never image IDs.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p2_cls import selection as SEL                                 # noqa: E402
from p2_gate import ood as O                                        # noqa: E402

DECISIONS = ROOT / "decisions"
DEFAULT_MARGIN = 0.04       # the provisional measurement put the knee at ~0.74 and proposed 0.70


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _check_margin(margin):
    if not (isinstance(margin, (int, float)) and math.isfinite(margin) and margin > 0):
        raise SystemExit("--margin must be a finite number > 0 (got %r): with no margin the rounded "
                         "threshold can reach the lowest alien score and let it pass" % (margin,))


def amended_threshold(lowest, margin):
    """lowest - margin, floored to 4 decimals. is_ood uses '>', so the threshold must stay strictly
    below the lowest alien score; refuses if it would not."""
    _check_margin(margin)
    t = float(Decimal(repr(float(lowest) - margin)).quantize(Decimal("0.0001"), rounding=ROUND_FLOOR))
    if not t < lowest:
        raise SystemExit("the amended threshold %r is not below the lowest alien score" % t)
    return t


def _rates(scores, thr, n_label="n"):
    flagged = int((np.asarray(scores) > thr).sum()) if thr is not None else 0
    n = int(len(scores))
    lo, hi = SEL.wilson_ci(flagged, n) if n else (0.0, 0.0)
    return {n_label: n, "flagged": flagged, "rate": round(flagged / n, 4) if n else None,
            "ci95": [round(lo, 4), round(hi, 4)]}


def draft(c01_path, c01_sha256, emb_path, aliens, k=O.DEFAULT_K, alpha=O.DEFAULT_ALPHA,
          margin=DEFAULT_MARGIN):
    import pandas as pd
    _check_margin(margin)
    s = sha(c01_path)
    if s != c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (s, c01_sha256))
    c01 = pd.read_csv(c01_path, dtype={"image_id": str})
    c01 = c01[c01.split.isin(["train", "development"])]
    with np.load(emb_path) as z:
        ids = z["image_id"].astype(str).tolist()
        idx = {i: n for n, i in enumerate(ids)}
        missing = int((~c01.image_id.isin(idx)).sum())
        if missing:
            raise SystemExit("%d train/development images have no embedding in %s" % (missing, Path(emb_path).name))
        emb = z["emb"]
        tr = c01[c01.split == "train"]
        dv = c01[c01.split == "development"]
        Xtr = emb[[idx[i] for i in tr.image_id]].astype(np.float32)
        Xdv = emb[[idx[i] for i in dv.image_id]].astype(np.float32)
    # a NaN vector scores NaN (never above a threshold, so it would pass as in-distribution) or
    # poisons the bank's neighbours: refuse, with counts
    for split, X in (("train", Xtr), ("development", Xdv)):
        bad = int((~np.isfinite(X).all(axis=1)).sum())
        if bad:
            raise SystemExit("%d %s embeddings in %s are not finite" % (bad, split, Path(emb_path).name))
    bank = O.OodBank(Xtr, k=k)
    s_dev = bank.score(Xdv)
    t_orig = O.fit_threshold(s_dev, alpha)

    pools = {}
    for name, p in aliens.items():
        with np.load(p) as z:
            X = z["emb"].astype(np.float32)
        if len(X) == 0:
            raise SystemExit("alien pool %s is empty" % name)
        bad = int((~np.isfinite(X).all(axis=1)).sum())
        if bad:
            raise SystemExit("alien pool %s: %d embeddings are not finite" % (name, bad))
        pools[name] = bank.score(X)
    if pools:
        lowest = float(min(v.min() for v in pools.values()))
        t_amend = amended_threshold(lowest, margin)
    else:
        lowest, t_amend = None, None

    cats = sorted(set(dv.category))
    cat = dv.category.to_numpy()

    def at(thr):
        if thr is None:
            return None
        return {"false_flags_development": {c: _rates(s_dev[cat == c], thr) for c in cats},
                "false_flags_development_all": _rates(s_dev, thr),
                "alien_detection": {n: _rates(v, thr) for n, v in pools.items()}}

    evidence = {Path(c01_path).name: s, Path(emb_path).name: sha(emb_path),
                **{Path(p).name: sha(p) for p in aliens.values()}}
    return {
        "decision_id": "D13",
        "record_type": "DRAFT generated by scripts/p2_48_d13_ood_gate.py; not a decision record",
        "status": "DRAFT; computed, not reviewed. Copy values into decisions/p2_ood_gate.json only "
                  "after review; this file is never locked.",
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "c01_file": Path(c01_path).name, "c01_sha256": s,
        "embedding_file": Path(emb_path).name,
        "value": {
            "k": int(k), "alpha": alpha, "bank": {"split": "train", "n": int(len(Xtr))},
            "threshold_split": {"split": "development", "n": int(len(Xdv))},
            "original_rule": {"rule": "conformal threshold at %d%% development pass" % round(100 * (1 - alpha)),
                              "ood_threshold": None if t_orig is None else round(float(t_orig), 4),
                              "abstained": t_orig is None, **(at(t_orig) or {})},
            "amended_rule": {"rule": "largest threshold that rejects 100% of every alien pool, less a margin",
                             "lowest_alien_score": None if lowest is None else round(lowest, 4),
                             "margin": margin, "ood_threshold": t_amend,
                             **(at(t_amend) or {"reason": "no alien pool supplied"})},
            "development_score_quantiles": {q: round(float(np.quantile(s_dev, float(q))), 4)
                                            for q in ("0.5", "0.9", "0.95", "0.99")},
        },
        "evidence_sha256": evidence,
        "data_used": ["train", "development"],
        "note": "Bank = every C01 train image, threshold = C01 development; calibration, internal_test and "
                "challenge_test are not read. A score above the threshold is OOD (p2_gate.ood.is_ood).",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c01", required=True)
    ap.add_argument("--c01-sha256", required=True)
    ap.add_argument("--emb", required=True, help="global C07 embedding npz (the gate's embedding)")
    ap.add_argument("--alien", action="append", default=[], metavar="NAME=NPZ", help="alien pool (repeatable)")
    ap.add_argument("--k", type=int, default=O.DEFAULT_K)
    ap.add_argument("--alpha", type=float, default=O.DEFAULT_ALPHA)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--out", required=True, help="draft JSON to write (never under decisions/)")
    a = ap.parse_args(argv)
    _check_margin(a.margin)
    out = Path(a.out).resolve()
    if out.is_relative_to(DECISIONS.resolve()):
        raise SystemExit("refusing to write under decisions/: this is a draft, not a decision record")
    if out.exists():
        raise SystemExit("refusing to overwrite %s" % out)
    aliens = {}
    for spec in a.alien:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit("--alien takes NAME=PATH")
        aliens[name] = path
    rec = draft(a.c01, a.c01_sha256, a.emb, aliens, a.k, a.alpha, a.margin)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    v = rec["value"]
    print("D13 draft: k=%d, bank %d, development %d | original threshold %s | amended threshold %s"
          % (v["k"], v["bank"]["n"], v["threshold_split"]["n"], v["original_rule"]["ood_threshold"],
             v["amended_rule"]["ood_threshold"]))
    print("wrote %s (DRAFT; decisions/p2_ood_gate.json not touched)" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
