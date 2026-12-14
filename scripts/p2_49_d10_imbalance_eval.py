# -*- coding: utf-8 -*-
"""D10 (decisions/p2_training_recipe.json): weighted sampler vs logit-adjusted loss, by development AUC.

Runs the pre-registered comparison on the served classifier's own set-up: the v2 regional head
(12x12 grid, max aggregator) trained exactly as scripts/p2_37_build_bundle_v2.py trains it (same C01
rows, same five seeds, same early stopping on development), once per imbalance method. The score per
method is the development AUC of the seed-mean logit, as p2_37 reports it.

    py -3 scripts/p2_49_d10_imbalance_eval.py --splits <C01 v1 csv> --c01-sha256 <sha> \\
        --cache D:/tb-triage/artifacts/p2/regional/regional_tbx11k_lungs_g12_v1.npz \\
        --out artifacts/p2/cls/imbalance_eval.csv

Only train and development rows are used. Writes the per-seed table (CSV) and a summary next to it
(.json). Counts only, never image IDs.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p2_32_mil_sweep as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("p2_37", ROOT / "scripts/p2_37_build_bundle_v2.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

METHODS = ("logit_adjusted", "weighted_sampler")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--c01-sha256", required=True)
    ap.add_argument("--cache", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if sha(a.splits) != a.c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch")
    t0 = time.perf_counter()
    tid, TX = B.load_caches([Path(c) for c in a.cache])
    ti = {i: k for k, i in enumerate(tid)}
    c01 = pd.read_csv(a.splits, dtype={"image_id": str})
    if set(c01[c01.split.isin(["internal_test", "challenge_test"])].image_id) & set(tid):
        raise SystemExit("refusing: the cache holds sealed images")
    if "tb_label" in c01:                          # same rows as p2_37
        c01 = c01[~c01.tb_label.astype(str).isin(["-1", "-1.0"])]
    c01 = c01[c01.category != "uncertain_tb"]
    missing = len(set(c01[c01.split.isin(["train", "development"])].image_id) - set(ti))
    if missing:
        raise SystemExit("%d train/development images have no cached features" % missing)
    tr = c01[(c01.split == "train") & c01.category.isin(B.TB + ("healthy",))]
    dv = c01[c01.split == "development"]
    Xtr = S.repool(TX[[ti[i] for i in tr.image_id]], 12, 12)
    Xdv = S.repool(TX[[ti[i] for i in dv.image_id]], 12, 12)
    ytr = np.array([1 if c in B.TB else 0 for c in tr.category])
    ydv = np.array([1 if c in B.TB else 0 for c in dv.category])

    rows, summary = [], {}
    for m in METHODS:
        scores = []
        for sd in B.SEEDS:
            W, b, best = S.train(Xtr, ytr, Xdv, ydv, "max", sd, imbalance=m)
            scores.append(S.score(Xdv, W, b, "max"))
            rows.append({"method": m, "seed": sd, "dev_auc_best_epoch": round(float(best), 5)})
            print("%-16s seed %2d dev AUC %.4f" % (m, sd, best))
        summary[m] = round(float(B.SEL.auc(ydv, np.mean(scores, 0))), 5)
        print("%-16s seed-mean dev AUC %.4f" % (m, summary[m]))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, lineterminator="\n")
    winner = max(summary, key=summary.get)
    side = {"decision": "D10", "c01_sha256": sha(a.splits),
            "caches_sha256": {Path(c).name: sha(c) for c in a.cache},
            "model": "v2 regional head (12x12, max), trained as p2_37 (seeds %s)" % list(B.SEEDS),
            "train": {"n": int(len(ytr)), "tb": int(ytr.sum()), "rows": "train, TB categories + healthy"},
            "development": {"n": int(len(ydv)), "tb": int(ydv.sum())},
            "seed_mean_dev_auc": summary, "higher": winner,
            "difference": round(abs(summary[METHODS[0]] - summary[METHODS[1]]), 5),
            "training_length": "max 120 epochs, early stopping on development AUC, patience 15 (p2_32 train)",
            "csv_sha256": sha(out), "elapsed_min": round((time.perf_counter() - t0) / 60, 1)}
    Path(str(out) + ".json").write_bytes((json.dumps(side, indent=1) + "\n").encode())
    print(json.dumps(side["seed_mean_dev_auc"]), "higher:", winner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
