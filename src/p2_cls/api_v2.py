# -*- coding: utf-8 -*-
"""R2, classification half, for the v2 regional bundle: the model that C08 (p2_44) and D22 describe.

    from p2_cls import api_v2
    r = api_v2.classify(img_for_analysis)          # ClsResult, is_stub=False

R4 takes this module as its classifier (`Orchestrator(r2_cls_module=p2_cls.api_v2)`), so an E6
factory can time the regional model rather than the v1 global head that `p2_cls.api` serves. The
v1 path (`p2_cls.api.classify`, artifacts/p2/bundle) is unchanged.

Bundle: TB_P2_BUNDLE_V2 if set, else artifacts/p2/bundle_v2_regional. It is loaded once per path,
and refused (ValueError) unless head.npz hashes to bundle.json's weight_sha256 and, when the bundle
records one, fusion.json to its fusion_sha256. A fusion.json that bundle.json does not record is
never served (the bundle's "fusion" is None). There is no stub fallback: no bundle, no result.

Score, exactly as p2_44 and p2_37 compute it: lungs-only mask -> RAD-DINO 12x12 regions -> mean over
seeds of each seed's max region logit. p_tb_raw = sigmoid(logit), a ranking score, not calibrated
(R4 applies D22). `logits` is [0, logit], so softmax(logits)[1] == p_tb_raw, the binary convention
of `p2_cls.api`.
"""
import os
from pathlib import Path

import numpy as np

from p2_cls import pipeline_v2 as P
from p2_cls.api import ClsResult

_BUNDLES = {}


def bundle_dir():
    return Path(os.environ.get("TB_P2_BUNDLE_V2") or P.BUNDLE_V2)


def load(path=None):
    """The v2 bundle at `path` (default: bundle_dir()), hash-checked and cached."""
    d = Path(path) if path is not None else bundle_dir()
    key = str(d.resolve())
    if key not in _BUNDLES:
        if not (d / "bundle.json").is_file() or not (d / "head.npz").is_file():
            raise FileNotFoundError("no v2 bundle at %s" % d)
        _BUNDLES[key] = P.load_bundle_v2(d)        # hash checks live there, shared with serve_v2
    return _BUNDLES[key]


def _grey(img):
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2).round()
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a


def classify(img_for_analysis, bundle_dir=None):
    """R2 for the v2 regional head. One standardised image -> ClsResult (is_stub=False)."""
    b = load(bundle_dir)
    masked, _ = P.lungs_only(_grey(img_for_analysis), b)
    score, _, _ = P.head(P.regional_features(masked, b), b)
    p = float(1.0 / (1.0 + np.exp(-score)))
    return ClsResult(model_id=b["meta"]["model"]["model_id"], head="binary", logits=[0.0, float(score)],
                     p_tb_raw=p, three_class=None, is_stub=False)
