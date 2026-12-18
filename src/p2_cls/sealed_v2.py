# -*- coding: utf-8 -*-
"""P2-14 for the served model: C08 and C09 rows, one image at a time, for a combined sealed pass.

R4 `run_case` stops at a gate rejection, so it cannot give the C08 score of every eligible image.
This module scores each image the way C08/C09 need it: the served regional classifier always, and
the gate (quality, then OOD at k=5 and k=1 when quality passes), independently of each other.

It reads no split file and holds no token: the caller (the combined sealed pass, P4-12) opens the
P4 token scope once per split, loads each image, and calls `score_image`. `write_tables` checks the
C08 invariants and refuses to overwrite.

    rec08, rec09 = score_image(img512, image_id, "tbx11k", "internal_test")
    write_tables(c08_rows, c09_rows, out_dir, "tbx11k", "internal_test")
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from p2_cls import api_v2
from p2_cls import pipeline_v2 as P

VARIANT = "regional_g12_lungs"
SEALED = ("internal_test", "challenge_test", "external_test", "ood_eval")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gate():
    """The real gate, from the same three variables R4 reads, hash-checked; never the stub."""
    import os
    from p2_gate import api as G
    d = os.environ.get("TB_P2_GATE_BUNDLE")
    sha = {"bundle.json": os.environ.get("TB_P2_GATE_BUNDLE_SHA256"),
           "bank.npz": os.environ.get("TB_P2_GATE_BANK_SHA256")}
    if not (d and all(sha.values())):
        raise RuntimeError("set TB_P2_GATE_BUNDLE, TB_P2_GATE_BUNDLE_SHA256 and TB_P2_GATE_BANK_SHA256; "
                           "sealed scoring never uses the stub gate")
    b = G._bundle(d, sha)          # raises ValueError on a hash mismatch
    if b is None:
        raise RuntimeError("no gate bundle at TB_P2_GATE_BUNDLE")
    return G, b


def score_image(img512, image_id, dataset, split, bundle_dir=None):
    """One image -> (C08 row, C09 row). The classifier runs whatever the gate says."""
    bnd = api_v2.load(bundle_dir)
    meta = bnd["meta"]
    img = api_v2._grey(img512)
    masked, _ = P.lungs_only(img, bnd)
    logit, _, _ = P.head(P.regional_features(masked, bnd), bnd)
    c08 = {"image_id": str(image_id), "dataset": dataset, "split": split,
           "model_id": meta["model"]["model_id"], "head": "binary", "variant": VARIANT, "clahe": False,
           "margin": None, "logit_tb": float(logit), "logits_3c": None,
           "p_tb_raw": float(1.0 / (1.0 + np.exp(-logit))), "p3_healthy": None, "p3_sick_non_tb": None,
           "p3_tb": None, "is_primary": True, "model_sha": meta["model"]["weight_sha256"],
           "seed": int(meta["model"]["seeds"][0])}

    G, (bank, thr) = _gate()
    from p2_gate import quality as Q
    qr = Q.assess(img)
    k5 = k1 = float("nan")
    if qr.passed:
        emb = G._embedder().embed([img]).astype(np.float32)
        k5 = float(bank.score(emb, k=5)[0])
        k1 = float(bank.score(emb, k=1)[0])
    ood_pass = bool(qr.passed and (thr is None or k5 <= thr))
    c09 = {"image_id": str(image_id), "dataset": dataset, "split_or_role": split,
           "quality_pass": bool(qr.passed), "quality_reasons": ";".join(G._clean(list(qr.reasons))),
           "ood_score_k5": k5, "ood_score_k1": k1,
           "ood_threshold_k5": float("nan") if thr is None else float(thr),
           "ood_pass": ood_pass, "gate_pass": bool(qr.passed and ood_pass)}
    return c08, c09


def write_tables(c08_rows, c09_rows, out_dir, dataset, split):
    """Write C08 and C09 parquet files plus a side JSON; refuses to overwrite. Errors give counts only."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from p2_cls import contracts as K

    ids08 = [r["image_id"] for r in c08_rows]
    if len(set(ids08)) != len(ids08) or set(ids08) != {r["image_id"] for r in c09_rows}:
        raise ValueError("C08 and C09 must cover the same images exactly once (%d / %d rows)"
                         % (len(c08_rows), len(c09_rows)))
    bad = K.check_c08_invariants(pd.DataFrame(c08_rows))
    if bad:
        raise ValueError("C08 invariants violated: %s" % bad)
    out = Path(out_dir)
    p08 = out / ("scores_%s_%s_v1.parquet" % (dataset, split))
    p09 = out / ("gate_%s_%s_v1.parquet" % (dataset, split))
    for p in (p08, p09):
        if p.exists():
            raise FileExistsError("%s exists; sealed outputs are never overwritten" % p.name)
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(c08_rows, schema=K.C08_SCHEMA), p08)
    pq.write_table(pa.Table.from_pylist(c09_rows, schema=K.C09_SCHEMA), p09)
    side = {"dataset": dataset, "split": split, "rows": len(c08_rows),
            "model_id": c08_rows[0]["model_id"] if c08_rows else None,
            "head_sha256": c08_rows[0]["model_sha"] if c08_rows else None,
            "c08_sha256": _sha(p08), "c09_sha256": _sha(p09),
            "gate_pass": int(sum(r["gate_pass"] for r in c09_rows)),
            "score": "seed-mean of per-seed max region logit; p_tb_raw = sigmoid(logit_tb), not calibrated"}
    (out / ("p2_sealed_%s_%s.json" % (dataset, split))).write_text(json.dumps(side, indent=1) + "\n",
                                                                     encoding="utf-8")
    return side
