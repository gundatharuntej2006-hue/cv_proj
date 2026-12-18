"""Offline V2 integration using a tiny transformer and P2's real regional provider."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from p2_cls import api_v2
from p3_xai import api, gradcam, sanity, regional


class Block(nn.Linear):
    def forward(self, tokens):
        return (super().forward(tokens),)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_size=12, patch_size=1)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([Block(3, 4)])

    def forward(self, pixel_values):
        tokens = pixel_values.flatten(2).transpose(1, 2)
        tokens = torch.cat([tokens[:, :1], tokens], dim=1)
        return SimpleNamespace(last_hidden_state=self.encoder.layer[-1](tokens)[0])


def test_served_provider_full_frame_and_buffer_randomisation(monkeypatch):
    torch.manual_seed(4)
    bundle = {"meta": {"model": {"model_id": "fixture"}},
              "W": np.ones((5, 1, 4), np.float32), "b": np.zeros((5, 1), np.float32)}
    monkeypatch.setattr(api_v2, "load", lambda path: bundle)
    seen = []

    def mask(img, b):
        seen.append(img.shape)
        return img, None

    def process(images, return_tensors):
        x = torch.from_numpy(images[0][:12, :12]).permute(2, 0, 1).float()
        return {"pixel_values": x[None] / 255}

    monkeypatch.setattr(api_v2.P, "lungs_only", mask)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModel=SimpleNamespace(from_pretrained=lambda *a, **kw: Tiny()),
        AutoImageProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: process)))
    model = api._p2_classifier()
    cam = gradcam.GradCamExplainer(model)
    assert cam.layer is model.backbone.encoder.layer[-1]
    assert cam.spec.tb_index == 1
    frame = np.random.default_rng(4).integers(256, size=(512, 512), dtype=np.uint8)
    hooks = len(cam.layer._forward_hooks)
    result = cam(frame, [0, 0, 512, 512])
    assert len(cam.layer._forward_hooks) == hooks
    assert result.shape == frame.shape and result.dtype == np.float16
    assert np.isfinite(result).all() and result.min() == 0 and result.max() == 1
    assert seen == [(512, 512)] * 2
    served = regional.ServedExplainer.__new__(regional.ServedExplainer)
    served.module, served.cam, served.bundle_path = model, cam, "fixture"
    with torch.no_grad():
        x = model.preprocess(frame)
        tokens = model.backbone(pixel_values=x).last_hidden_state[0, 1:]
        features = torch.nn.functional.normalize(tokens, dim=1).numpy()
    monkeypatch.setattr(api_v2.P, "regional_features", lambda img, b: features)
    peaks = np.repeat(features.sum(1).max(), 5)
    monkeypatch.setattr(api_v2.P, "head", lambda f, b: (peaks.mean(), f.sum(1), peaks))
    report = served.score_parity(frame)
    assert report["absolute_error"] < 1e-5 and report["seed_argmax_matches"]
    with pytest.raises(ValueError, match="full"):
        cam(frame, [1, 0, 512, 512])
    head = gradcam.randomised_copy(model)
    both = gradcam.randomised_copy(model, "head+last_block")
    assert torch.equal(model.target_layer.weight, head.target_layer.weight)
    assert not torch.equal(model.target_layer.weight, both.target_layer.weight)
    for name in ("W", "b"):
        assert not torch.equal(getattr(model, name), getattr(head, name))
        assert torch.equal(getattr(head, name), getattr(both, name))
    assert np.all(bundle["W"] == 1) and np.all(bundle["b"] == 0)
    with pytest.raises(sanity.dec.Refused, match="Legacy"):
        sanity.write_d19({}, model, None)
