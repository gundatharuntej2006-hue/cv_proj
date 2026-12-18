# -*- coding: utf-8 -*-
"""R2 adapter for the v2 regional bundle (p2_cls.api_v2) on a random-weight fixture bundle: the
score is the one p2_44 exports, is_stub is False, and a bundle whose hashes disagree is refused.

    py -3 -m pytest tests/p2_cls/test_api_v2.py -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from p2_cls import api_v2
from p2_cls import pipeline_v2 as P

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_44_api_v2", ROOT / "scripts/p2_44_export_c08_v2.py")
E44 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E44)
DIM = 16


def _bundle(d, rng, fusion=True):
    d.mkdir()
    np.savez(d / "head.npz", W=rng.normal(size=(5, 1, DIM)).astype(np.float32),
             b=rng.normal(size=(5, 1)).astype(np.float32), seeds=np.arange(5))
    meta = {"bundle_version": 2, "model": {"model_id": "radino_regional_g12_max_bin", "seeds": [17],
                                           "weight_sha256": hashlib.sha256((d / "head.npz").read_bytes()).hexdigest()},
            "thresholds": {"logit_at_spec_0.70": 0.0, "logit_at_spec_0.90": 1.0, "fitted_on": "fixture"}}
    if fusion:
        (d / "fusion.json").write_text(json.dumps({"features_order": ["image_score_std"]}))
        meta["fusion_sha256"] = hashlib.sha256((d / "fusion.json").read_bytes()).hexdigest()
    (d / "bundle.json").write_text(json.dumps(meta))
    return d


class FixedEmbedder:
    def __init__(self, X):
        self.X = X

    def embed(self, images):
        return self.X[None].astype(np.float16)


def test_classify_matches_the_exported_c08_score(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    d = _bundle(tmp_path / "b", rng)
    X = rng.normal(size=(144, DIM)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    monkeypatch.setattr(P, "lungs_only", lambda img, b: (img, {"masked": True, "lung_fraction": 0.4}))
    api_v2.load(d)["_embedder"] = FixedEmbedder(X)
    r = api_v2.classify(np.full((64, 64, 3), 90, np.uint8), bundle_dir=d)
    with np.load(d / "head.npz") as z:
        want = float(E44.bundle_logits(X[None].astype(np.float16), z["W"], z["b"])[0])
    assert r.is_stub is False and r.model_id == "radino_regional_g12_max_bin" and r.head == "binary"
    assert r.logits[1] == pytest.approx(want, abs=1e-4)
    assert r.p_tb_raw == pytest.approx(1 / (1 + np.exp(-want)), abs=1e-6)
    p_soft = np.exp(r.logits) / np.exp(r.logits).sum()
    assert p_soft[1] == pytest.approx(r.p_tb_raw, abs=1e-6)


def test_tampered_or_missing_bundle_is_refused(tmp_path, monkeypatch):
    rng = np.random.default_rng(6)
    d = _bundle(tmp_path / "t", rng)
    meta = json.loads((d / "bundle.json").read_text())
    meta["model"]["weight_sha256"] = "0" * 64
    (d / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="weight_sha256"):
        api_v2.load(d)
    f = _bundle(tmp_path / "f", rng)
    (f / "fusion.json").write_text("{}")
    with pytest.raises(ValueError, match="fusion_sha256"):
        api_v2.load(f)
    with pytest.raises(FileNotFoundError):
        api_v2.load(tmp_path / "nothing")
    monkeypatch.setenv("TB_P2_BUNDLE_V2", str(tmp_path / "nothing"))
    with pytest.raises(FileNotFoundError):
        api_v2.classify(np.zeros((8, 8), np.uint8))


def test_v1_entry_point_is_untouched(monkeypatch):
    from p2_cls import api
    monkeypatch.delenv("TB_P2_BUNDLE_V2", raising=False)
    assert api.BUNDLE_DIR == ROOT / "artifacts/p2/bundle" and callable(api.classify)
    assert api_v2.bundle_dir() == P.BUNDLE_V2 == ROOT / "artifacts/p2/bundle_v2_regional"


def test_regional_logit_matches_the_served_head(tmp_path):
    """The torch head behind classifier_module() gives the numpy score classify() serves."""
    import torch
    rng = np.random.default_rng(7)
    d = _bundle(tmp_path / "h", rng, fusion=False)
    b = api_v2.load(d)
    g = 37
    tok = rng.normal(size=(1, 1 + g * g, DIM)).astype(np.float32)
    want, _, _ = P.head(_np_regions(tok, g), b)
    got = api_v2.regional_logit(torch.from_numpy(tok), torch.from_numpy(b["W"]), torch.from_numpy(b["b"]), g)
    assert float(got[0]) == pytest.approx(want, abs=1e-4)


def _np_regions(tok, g):
    """Reference: the served embedder's pooling (adaptive 12x12, L2) on given tokens."""
    import torch
    import torch.nn.functional as F
    pat = torch.from_numpy(tok[:, tok.shape[1] - g * g:, :])
    grid = pat.reshape(1, g, g, -1).permute(0, 3, 1, 2)
    reg = F.adaptive_avg_pool2d(grid, 12).permute(0, 2, 3, 1).reshape(1, 144, -1)
    reg = reg / reg.norm(dim=2, keepdim=True).clamp_min(1e-12)
    return reg[0].numpy()


REAL_BUNDLE = ROOT / "artifacts/p2/bundle_v2_regional"


@pytest.mark.skipif(not (REAL_BUNDLE / "head.npz").is_file(), reason="served v2 bundle not on this machine")
def test_classifier_module_explains_the_served_score():
    import torch
    if not torch.cuda.is_available():   # P3's explain() runs it on the GPU; CPU backward here can segfault on Windows
        pytest.skip("no CUDA GPU")
    """On the real bundle: the module's TB output equals classify() and the last block gets gradient."""
    pub = ROOT.parent / "tb-redesign/v4/app/public/xray/cxr1.jpg"
    if not pub.is_file():
        pytest.skip("public demo X-ray not on this machine")
    from p1_data.ingest import standardise
    img = standardise(pub).img512
    m = api_v2.classifier_module(REAL_BUNDLE).to("cuda")
    assert m.is_stub is False and m.tb_index == 1 and m.model_id == "radino_regional_g12_max_bin"
    x = m.preprocess(img).to("cuda").requires_grad_(True)
    acts = {}
    h = m.target_layer.register_forward_hook(lambda _m, _i, o: acts.setdefault("a", o[0] if isinstance(o, tuple) else o))
    out = m(x)
    h.remove()
    acts["a"].retain_grad()
    out[0, m.tb_index].backward()
    served = api_v2.classify(img, bundle_dir=REAL_BUNDLE).logits[1]
    assert float(out[0, 1]) == pytest.approx(served, abs=2e-2)
    grad = acts["a"].grad
    assert grad is not None and float(grad[:, -m.grid * m.grid:, :].abs().sum()) > 0
    assert m.reshape_transform(acts["a"]).shape[-2:] == (m.grid, m.grid)
