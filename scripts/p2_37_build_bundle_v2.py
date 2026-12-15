# -*- coding: utf-8 -*-
"""Build the v2 inference bundle: the regional 12x12 max head, plus optional clinical fusion.

The served bundle in artifacts/p2/bundle/ is the 2026-10-14 global head
(radino_full_clahe0_bin, dev AUROC 0.9949, Vietnam full-cohort 0.6744). Every result since
2026-10-20 is about the regional head (TBX11K dev 0.9368, Vietnam REPORT 0.7242). This
writes that head as a separate bundle so the serving layer can run the model the research
is actually about. The v1 bundle is left untouched.

    py -3 scripts/p2_37_build_bundle_v2.py --splits <C01 csv> --c01-sha256 <sha> --out <new dir> \
        --fusion-from artifacts/p2/bundle_v2_regional/fusion.json [--cache <regional npz> ...]

--splits and --out are required: there is no silent provisional split and no default write into the
served bundle (artifacts/p2/bundle_v2_regional/ is refused; promote with p2_45_rerun_on_c01.py promote).

Contents:
  head.npz        W [5,1,768], b [5,1]  - the five production seeds; score = mean over seeds
                  of max over regions of (x . W_s + b_s)
  bundle.json     provenance, thresholds (TBX11K development only), fusion block
  fusion.json     copied byte for byte from --fusion-from and hash-checked (the clinical fusion
                  was fitted once on Vietnam TUNE and does not depend on C01, so it is not refit);
                  EXPLORATORY, optional at inference. --no-fusion writes a bundle without it.

Nothing here reads Vietnam data or TBX11K internal_test; a C01 whose internal_test or
challenge_test overlaps the feature cache is refused. Errors report counts, never image IDs.
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import p2_32_mil_sweep as S                                         # noqa: E402
from p2_cls import selection as SEL                                 # noqa: E402

SERVED = ROOT / "artifacts/p2/bundle_v2_regional"       # the served bundle: never a build target
REG_CACHE = ROOT / "artifacts/p2/regional/regional_tbx11k_lungs_g12_v1.npz"
C01 = ROOT / "artifacts/p2/dryrun/provisional_c01.csv"   # only to label a provisional-split build
SEEDS = (17, 29, 43, 61, 79)
TB = ("active_tb", "latent_tb", "active_latent_tb")


def sha(p):
    h = hashlib.sha256()                           # streamed: the regional cache is ~1.5 GB
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_caches(paths):
    """One or more regional caches (the original TBX11K train cache plus any file written by
    p2_31b_embed_regional_missing.py). An image may appear in only one of them."""
    ids, feats = [], []
    for p in paths:
        with np.load(p) as z:
            ids += z["image_id"].astype(str).tolist()
            feats.append(z["reg"])
    if len(set(ids)) != len(ids):
        raise SystemExit("%d image IDs appear in more than one cache" % (len(ids) - len(set(ids))))
    return ids, (feats[0] if len(feats) == 1 else np.concatenate(feats))


def copy_fusion(src, out, expected_sha=None):
    """Copy fusion.json byte for byte and prove the copy is identical. Returns its SHA-256."""
    src = Path(src)
    if src.is_dir():
        src = src / "fusion.json"
    if not src.is_file():
        raise SystemExit("--fusion-from: no fusion.json at %s" % src)
    s = sha(src)
    if expected_sha and s != expected_sha.strip().lower():
        raise SystemExit("fusion.json SHA-256 mismatch: file is %s, expected %s" % (s, expected_sha))
    json.loads(src.read_text(encoding="utf-8"))["features_order"]      # must be a fusion block
    shutil.copyfile(src, out / "fusion.json")
    if sha(out / "fusion.json") != s:
        raise SystemExit("fusion.json copy does not match its source")
    return s, src


def main(argv=None):
    import argparse
    import pandas as pd
    ap = argparse.ArgumentParser(description="Build the v2 regional bundle from the cached regional features.")
    ap.add_argument("--splits", required=True, help="C01 split file (no default: name the version)")
    ap.add_argument("--c01-sha256", default=None, help="stop if the split file hash differs")
    ap.add_argument("--out", required=True, help="new bundle directory to write (not the served bundle)")
    ap.add_argument("--cache", action="append", default=None,
                    help="regional feature npz (repeatable); default: the TBX11K train+development cache")
    fu = ap.add_mutually_exclusive_group(required=True)
    fu.add_argument("--fusion-from", help="fusion.json (or a bundle dir) to copy into the new bundle")
    fu.add_argument("--no-fusion", action="store_true", help="write the bundle without a fusion block")
    ap.add_argument("--fusion-sha256", default=None, help="stop if --fusion-from's hash differs")
    ap.add_argument("--imbalance", choices=("logit_adjusted", "weighted_sampler"), default="logit_adjusted",
                    help="class-imbalance method passed to p2_32 train (D10); default: %(default)s")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.resolve() == SERVED.resolve():
        raise SystemExit("refusing to build into the served bundle %s; build elsewhere and promote with "
                         "scripts/p2_45_rerun_on_c01.py promote" % SERVED)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("refusing to write into a non-empty directory: %s" % out)
    splits_sha = sha(args.splits)
    if args.c01_sha256 and splits_sha != args.c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (splits_sha, args.c01_sha256))
    t0 = time.perf_counter()
    caches = [Path(p) for p in (args.cache or [REG_CACHE])]
    tid, TX = load_caches(caches)
    ti = {i: k for k, i in enumerate(tid)}
    c01 = pd.read_csv(args.splits, dtype={"image_id": str})
    cached = set(tid)
    leaked = {s: len(set(c01[c01.split == s].image_id) & cached) for s in ("internal_test", "challenge_test")}
    if any(leaked.values()):                       # an explicit stop: a bare assert vanishes under -O
        raise SystemExit("refusing: %s images have cached regional features; the cache must not hold "
                         "sealed images" % ", ".join("%d %s" % (n, s) for s, n in leaked.items() if n))
    if "tb_label" in c01:                          # rows without a binary label take no part
        c01 = c01[~c01.tb_label.astype(str).isin(["-1", "-1.0"])]
    c01 = c01[c01.category != "uncertain_tb"]
    need = c01[c01.split.isin(["train", "development"])].image_id
    missing = len(set(need) - set(ti))
    if missing:
        raise SystemExit("%d train/development images have no cached regional features; embed them first "
                         "(scripts/p2_31b_embed_regional_missing.py)" % missing)
    c01 = c01[c01.image_id.isin(ti)]
    tr = c01[(c01.split == "train") & c01.category.isin(TB + ("healthy",))]
    dv = c01[c01.split == "development"]
    for name, part in (("train", tr), ("development", dv)):
        raw = TX[[ti[i] for i in part.image_id]]
        bad = int((~np.isfinite(raw.reshape(len(raw), -1)).all(axis=1)).sum())
        if bad:
            raise SystemExit("%d %s images have regional features that are not finite" % (bad, name))
    Xtr = S.repool(TX[[ti[i] for i in tr.image_id]], 12, 12)
    Xdv = S.repool(TX[[ti[i] for i in dv.image_id]], 12, 12)
    ytr = np.array([1 if c in TB else 0 for c in tr.category])
    ydv = np.array([1 if c in TB else 0 for c in dv.category])

    Ws, bs, devs = [], [], []
    for sd in SEEDS:
        W, b, best = S.train(Xtr, ytr, Xdv, ydv, "max", sd, imbalance=args.imbalance)
        Ws.append(W); bs.append(b); devs.append(best)
        print("  seed %2d dev AUC %.4f" % (sd, best))
    W = np.stack(Ws).astype(np.float32)          # [5,1,768]
    b = np.stack(bs).astype(np.float32)          # [5,1]
    # A balanced sampler trains as if half the images were TB. Add back the train log prior odds
    # (Saerens et al. 2002) so the logits keep the training prior; uses train counts only, and
    # leaves every ranking metric (AUC, sensitivity at a threshold quantile) unchanged.
    prior_shift = float(np.log(ytr.mean() / (1 - ytr.mean()))) if args.imbalance == "weighted_sampler" else 0.0
    b = (b + prior_shift).astype(np.float32)
    p_dev = np.mean([S.score(Xdv, W[i], b[i], "max") for i in range(len(SEEDS))], 0)
    dev_auc = float(SEL.auc(ydv, p_dev))
    thr70 = float(np.quantile(p_dev[ydv == 0], 0.70))
    thr90 = float(np.quantile(p_dev[ydv == 0], 0.90))
    print("dev AUC (seed mean) %.4f | thresholds: 0.70-spec %.4f, 0.90-spec %.4f" % (dev_auc, thr70, thr90))

    # fusion: copied from the existing artifact and hash-checked; nothing about it depends on C01
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "head.npz", W=W, b=b, seeds=np.array(SEEDS))
    fusion = None
    if args.fusion_from:
        f_sha, f_src = copy_fusion(args.fusion_from, out, args.fusion_sha256)
        fusion = {"fusion": "fusion.json (optional; EXPLORATORY; copied, not refit)",
                  "fusion_sha256": f_sha,
                  "fusion_copied_from": (f_src.resolve().relative_to(ROOT).as_posix()
                                         if f_src.resolve().is_relative_to(ROOT) else f_src.name),
                  "fusion_note": "fitted once on Vietnam TUNE image scores from an earlier run (fusion.json "
                                 "source_run); its score_mean/score_sd standardisation was not refit for this head"}
    meta = {
        "created": time.strftime("%Y-%m-%d"), "bundle_version": 2,
        "model": {"model_id": "radino_regional_g12_max_bin", "head_type": "regional_max",
                  "grid": 12, "aggregator": "max", "seeds": list(SEEDS),
                  "trainable_parameters": int(W.size + b.size),
                  "weight_path": "head.npz", "weight_sha256": sha(out / "head.npz")},
        "backbone": "microsoft/rad-dino@110cbc18d5133582e320b43d53bf5c44e410c936",
        "features": "512px lungs-masked -> 518 -> 37x37 patches -> 12x12 adaptive-avg regions, L2 per region",
        "training_rows": {"split": "train", "n": int(len(ytr)), "positives": int(ytr.sum()),
                          "categories": list(TB) + ["healthy"], "sick_non_tb_excluded": True},
        "training_recipe": {"imbalance_method": args.imbalance, "max_epochs": 120,
                            "early_stopping": "development AUC", "patience": 15,
                            "prior_shift_added_to_bias": round(prior_shift, 6)},
        "dev_auc": round(dev_auc, 4), "dev_auc_per_seed": [round(x, 4) for x in devs],
        "thresholds": {"logit_at_spec_0.70": round(thr70, 4), "logit_at_spec_0.90": round(thr90, 4),
                       "fitted_on": "TBX11K development (%d) - never Vietnam, never calibration" % len(ydv)},
        "known_external": ({"vietnam_report_auroc": 0.7242, "vietnam_tune_auroc": 0.7237,
                            "shenzhen_auroc": 0.969, "montgomery_auroc": 0.969,
                            "note": "from mil_final.json and p2/audit/cross_dataset_metrics.csv. All four are previously seen, not blind external tests: Shenzhen and Montgomery informed the configuration (lung masking, healthy-only negatives) and Vietnam TUNE/REPORT were scored during development."}
                           if Path(args.splits).resolve() == C01.resolve() else
                           {"note": "not measured for this head. The external figures in the provisional-split bundle "
                                    "belong to that head, not to this one."}),
        **(fusion or {"fusion": None}),
        "caches": {p.name: sha(p) for p in caches},
        "attribution": ("image logit = mean over the five seeds of each seed's max region logit. Each seed's "
                        "arg-max region is exactly that seed's decision region; when the seeds' arg-max regions "
                        "differ, the ensemble score draws on several regions, so no single region explains it "
                        "exactly"),
        "provisional": True,
        "splits_sha256": splits_sha,
        "note": (("v2 bundle. Split is the provisional C01; " if Path(args.splits).resolve() == C01.resolve()
                  else "v2 bundle. Split file %s (sha256 %s); " % (Path(args.splits).name, splits_sha))
                 + "internal_test never read; Vietnam REPORT never read for any threshold or "
                   "coefficient. Not clinically validated."),
    }
    (out / "bundle.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote %s (head %s) in %.1f s" % (out, meta["model"]["weight_sha256"][:16], time.perf_counter() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
