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

REQUIRES_FULL_FRAME = True  # lungs_only performs the regional masking itself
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


def regional_logit(tokens, W, b, grid):
    """Torch twin of P.regional_features + P.head, differentiable: last-layer tokens [B, T, C] ->
    image logit [B] (mean over seeds of the max region logit). Prefix tokens (CLS, registers) are
    dropped by count, patch tokens are average-pooled to 12x12 and L2-normalised per region."""
    return regional_scores(tokens, W, b, grid).max(dim=2).values.mean(dim=1)


def regional_scores(tokens, W, b, grid):
    """Per-seed region logits before reduction, shared with the D19 parity audit."""
    import torch
    import torch.nn.functional as F
    bsz, t, c = tokens.shape
    pat = tokens[:, t - grid * grid:, :].float()
    reg = F.adaptive_avg_pool2d(pat.reshape(bsz, grid, grid, c).permute(0, 3, 1, 2), 12)
    reg = reg.permute(0, 2, 3, 1).reshape(bsz, 144, c)
    reg = reg / reg.norm(dim=2, keepdim=True).clamp_min(1e-12)
    logits = torch.einsum("brc,sc->bsr", reg, W[:, 0, :]) + b[:, 0][None, :, None]   # [B, S, 144]
    return logits


def classifier_module(bundle_dir=None):
    """R2 for Grad-CAM (P3-09) on the served regional model: the same lungs-only mask, RAD-DINO
    backbone, 12x12 regions and max head as `classify`, as a torch module with gradients.

    `preprocess(img)` applies the lungs-only mask and RAD-DINO's processor; `forward` returns
    [B, 2] = [0, image logit], the `classify` convention, so `tb_index` is 1. The backbone runs in
    float32 here (the served path is float16 on a GPU), so logits agree to about 1e-2.
    `target_layer` is the last transformer block; its patch tokens reach the head directly through
    the region pooling, so they carry gradient. `reshape_transform` drops the prefix tokens by count.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel
    bnd = load(bundle_dir)
    backbone = bnd["meta"].get("backbone", "microsoft/rad-dino@110cbc18d5133582e320b43d53bf5c44e410c936")
    model_id, revision = backbone.split("@")
    proc = AutoImageProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision).float().eval()
    for q in model.parameters():
        q.requires_grad_(False)

    class R2RegionalClassifier(torch.nn.Module):
        is_stub = False
        head = "binary"
        tb_index = 1

        def __init__(self):
            super().__init__()
            self.backbone = model
            self.register_buffer("W", torch.from_numpy(bnd["W"]))
            self.register_buffer("b", torch.from_numpy(bnd["b"]))
            cfg = model.config
            self.grid = int(cfg.image_size) // int(cfg.patch_size)
            self.target_layer = model.encoder.layer[-1]
            self.target_layer.register_forward_hook(self._keep_grad)

        @staticmethod
        def _keep_grad(_module, _inputs, output):
            act = output[0] if isinstance(output, tuple) else output
            if not act.requires_grad:          # frozen backbone: make it a differentiable leaf
                act.requires_grad_(True)
            return output

        def reshape_transform(self, tensor):
            """[B, T, C] -> [B, C, G, G], dropping however many prefix tokens there are."""
            bsz, t, c = tensor.shape
            if t < self.grid * self.grid:
                raise ValueError("unexpected token count %d for grid %d" % (t, self.grid))
            return tensor[:, t - self.grid * self.grid:, :].reshape(bsz, self.grid, self.grid, c).permute(0, 3, 1, 2)

        def preprocess(self, img_for_analysis):
            masked, _ = P.lungs_only(_grey(img_for_analysis), bnd)
            return proc(images=[np.stack([masked] * 3, axis=-1)], return_tensors="pt")["pixel_values"].float()

        def forward(self, pixel_values):
            tok = self.backbone(pixel_values=pixel_values).last_hidden_state
            s = regional_logit(tok, self.W, self.b, self.grid)
            return torch.stack([torch.zeros_like(s), s], dim=1)

    R2RegionalClassifier.model_id = bnd["meta"]["model"]["model_id"]
    return R2RegionalClassifier()
