import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from p3_xai import regional
from p3_xai.regional import RegionalClassifier


def test_regional_parity_hashes_match_d14_and_promoted_bundle():
    root = Path(__file__).resolve().parents[2]
    bundle = root / "artifacts/p2/bundle_v2_regional"
    registry = json.loads((root / "decisions/p2_model_registry.json").read_text(encoding="utf-8"))
    expected = json.loads((root / "docs/evidence/p3_d19_c01_hashes.json").read_text(encoding="utf-8"))
    assert expected["head.npz"] == registry["value"]["radino_regional_g12_max_bin"]
    assert expected == {name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
                        for name in regional.PARITY_BUNDLE_FILES}


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(image_size=12, patch_size=1)
        self.tokens = nn.Parameter(torch.randn(1, 145, 3))

    def forward(self, pixel_values):
        return SimpleNamespace(last_hidden_state=self.tokens.expand(len(pixel_values), -1, -1))


def test_regional_score_matches_p2_mean_of_seed_maxima_and_has_gradients():
    torch.manual_seed(3)
    backbone = Backbone()
    w = np.array([[[1, 0, 0]], [[-1, 0, 0]]], np.float32)
    b = np.array([[0.2], [-0.1]], np.float32)
    model = RegionalClassifier(backbone, None, w, b)
    score = model(torch.zeros(1, 3, 12, 12))
    x = backbone.tokens.detach().numpy()[0, -144:].copy()
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    x = x.astype(np.float16).astype(np.float32)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    x = x.astype(np.float16).astype(np.float32)
    logits = np.stack([x @ w[s, 0] + b[s, 0] for s in range(2)])
    assert np.isclose(score.item(), logits.max(axis=1).mean(), atol=1e-6)
    assert not np.isclose(score.item(), logits.mean(axis=0).max())
    score.sum().backward()
    assert backbone.tokens.grad.abs().sum() > 0


def test_score_parity_and_cam_share_the_served_full_frame_mask():
    explainer = regional.RegionalExplainer.__new__(regional.RegionalExplainer)
    image = np.zeros((512, 512), np.uint8)
    masked = np.full_like(image, 1)
    explainer.bundle = {"W": np.array([[[3., 0.]], [[1., 3.]]]), "b": np.zeros((2, 1))}
    seen = []
    explainer.pipeline = SimpleNamespace(
        lungs_only=lambda image, bundle: (masked, {}),
        regional_features=lambda image, bundle: np.eye(2),
        head=lambda features, bundle: (3.0, np.array([2.0, 1.5]), np.array([3.0, 3.0])),
    )
    explainer.cam = lambda image, crop: seen.append((image, crop))
    explainer.cam.device = "cpu"
    explainer.spec = SimpleNamespace(preprocess=lambda image: torch.from_numpy(image.copy()))
    explainer.module = SimpleNamespace(seed_region_logits=lambda x: torch.tensor([[[3., 0.], [1., 3.]]]))
    assert explainer.score_parity(image) == {
        "served_logit": 3.0, "target_logit": 3.0, "absolute_error": 0.0,
        "served_seed_argmax_regions": [0, 1], "seed_argmax_regions": [0, 1], "seed_argmax_matches": True,
        "max_seed_peak_absolute_error": 0.0, "displayed_argmax_region": 0, "seed_argmax_disagreement": True,
    }
    explainer.module.seed_region_logits = lambda x: torch.tensor([[[0., 3.], [3., 1.]]])
    mismatch = explainer.score_parity(image)
    assert mismatch["absolute_error"] == 0 and not mismatch["seed_argmax_matches"]
    explainer(image)
    assert seen[0][0] is masked and seen[0][1] == regional.FULL_CROP
    with pytest.raises(ValueError, match="uint8"):
        explainer(image.astype(float))


def test_approved_loader_requires_exact_bundle_and_review(tmp_path, monkeypatch):
    from p3_det import decisions

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    digests = {}
    for name in ("bundle.json", "head.npz"):
        raw = name.encode()
        (bundle / name).write_bytes(raw)
        digests[name] = hashlib.sha256(raw).hexdigest()
    decision = tmp_path / "d19.json"
    value = {"target": regional.TARGET, "input_mode": regional.INPUT, "model_id": "v2",
             "target_layer": "last.norm1", "bundle_sha256": digests}
    record = {"decision_id": "D19", "value": value, "guide_ack": True, "locked": False,
              "git_sha": "a" * 40, "reviewed_by": "P4", "locked_at": "2026-12-02", "evidence": ["synthetic"]}
    decision.write_text(json.dumps(record))
    with pytest.raises(PermissionError, match="approved value"):
        regional.load_approved(bundle, "v2", decision_path=decision)

    record["locked"] = True
    decision.write_text(json.dumps(record))
    monkeypatch.setattr(decisions, "verify_order", lambda path: (True, "checked"))
    fake_p2 = SimpleNamespace(load_bundle_v2=lambda path: path)
    monkeypatch.setitem(sys.modules, "p2_cls.pipeline_v2", fake_p2)
    mock = SimpleNamespace(module=SimpleNamespace(model_id="v2"), spec=SimpleNamespace(target_layer_name="last.norm1"))
    monkeypatch.setattr(regional, "RegionalExplainer", lambda path: mock)
    assert regional.load_approved(bundle, "v2", decision_path=decision).approval["bundle_sha256"] == digests

    (bundle / "head.npz").write_bytes(b"changed")
    with pytest.raises(PermissionError, match="checksums differ"):
        regional.load_approved(bundle, "v2", decision_path=decision)


def test_development_audit_reads_only_unmodified_full_frame_development_images(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from p3_det.data.config import DataPaths

    paths = DataPaths(tmp_path)
    paths.splits.parent.mkdir(parents=True)
    paths.splits.write_text("image_id,split\ndev,development\nsealed,internal_test\n")
    paths.manifest.parent.mkdir(parents=True)
    manifest = pa.Table.from_pylist([
        {"image_id": "dev", "dataset": "tbx11k", "decode_status": "ok", "path_img512": "dev.png"},
        {"image_id": "sealed", "dataset": "tbx11k", "decode_status": "ok", "path_img512": "sealed.png"},
    ])
    with paths.manifest.open("wb") as stream:
        pq.write_table(manifest, stream)
    Image.new("L", (512, 512), color=6).save(tmp_path / "dev.png")
    monkeypatch.setitem(sys.modules, "p2_cls.pipeline_v2", SimpleNamespace(load_bundle_v2=lambda path: path))
    row = {"absolute_error": 0.1, "seed_argmax_matches": False, "seed_argmax_disagreement": True,
           "max_seed_peak_absolute_error": 0.2}
    monkeypatch.setattr(regional, "RegionalExplainer", lambda bundle: SimpleNamespace(
        module=SimpleNamespace(model_id="v2"),
        score_parity=lambda image: {**row, "served_logit": float(image[0, 0])},
    ))
    hashes = {}
    for name in regional.PARITY_BUNDLE_FILES:
        (tmp_path / name).write_bytes(name.encode())
        hashes[name] = hashlib.sha256(name.encode()).hexdigest()
    report = regional.development_parity(tmp_path, paths=paths, limit=1,
                                         expected_hashes={name: digest.upper() for name, digest in hashes.items()})
    assert report["split"] == "development" and report["status"] == "provisional"
    assert report["images"] == [{"image_id": "dev", **row, "served_logit": 6.0}]
    assert report["n_seed_argmax_mismatches"] == report["n_seed_disagreement_images"] == 1
    assert report["bundle_sha256"] == hashes and report["bundle_hashes_verified_against_handoff"]
    (tmp_path / "fusion.json").write_text("changed")
    with pytest.raises(ValueError, match="handoff SHA-256"):
        regional.development_parity(tmp_path, paths=paths, limit=1, expected_hashes=hashes)


def test_regional_export_writes_reportable_summary_with_locked_d21(tmp_path, monkeypatch):
    from PIL import Image
    from p3_det.metrics import stats
    from p3_xai import export_c11

    decision = tmp_path / "d21.json"
    record = {"decision_id": "D21", "locked": True, "guide_ack": True, "reviewed_by": "p4",
              "locked_at": "2026-12-03", "git_sha": "c0ffee1", "evidence": ["plan.md"],
              "value": {"bootstrap_replicates": 30, "seed": 42}}
    decision.write_text(json.dumps(record), encoding="utf-8")
    read_settings = stats.approved_bootstrap_settings

    def settings():
        return read_settings(decision)
    monkeypatch.setattr(stats, "approved_bootstrap_settings", settings)
    monkeypatch.setattr(export_c11, "approved_bootstrap_settings", settings)
    with pytest.raises(RuntimeError, match="invalid git_sha"):
        regional.export_development(tmp_path, "v2", None, tmp_path / "c11")
    record["git_sha"] = "a" * 40
    decision.write_text(json.dumps(record), encoding="utf-8")
    image = tmp_path / "dev.png"
    Image.new("L", (512, 512)).save(image)
    monkeypatch.setattr(export_c11, "development_items", lambda paths, *, full_frame: [
        {"image_id": "dev", "path": image, "boxes": np.array([[0, 0, 20, 20]]), "tb_subtype": "active"},
    ])
    heatmap = np.zeros((512, 512), dtype=np.float16)
    heatmap[5, 5] = 1

    class Explainer:
        approval = {"decision_id": "D19"}

        def __call__(self, frame):
            return heatmap

    monkeypatch.setattr(regional, "load_approved", lambda bundle, model_id: Explainer())
    table = regional.export_development(tmp_path, "v2", None, tmp_path / "c11")
    summary = json.loads(table.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["approval"] == Explainer.approval
    assert summary["bootstrap"] == {"B": 30, "seed": 42, "source": "D21"}
    assert summary["c11_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert summary["models"]["v2"]["pointing_accuracy"]["value"] == 1


def test_head_check_requires_verified_bundle(tmp_path):
    rng = np.random.default_rng(2)
    seeds = [17, 29, 43, 61, 79]
    np.savez(tmp_path / "head.npz", seeds=seeds, W=rng.normal(size=(5, 1, 768)), b=np.zeros((5, 1)))
    digest = hashlib.sha256((tmp_path / "head.npz").read_bytes()).hexdigest()
    model = dict(model_id="radino_regional_g12_max_bin", grid=12, aggregator="max",
                 weight_sha256=digest, seeds=seeds)
    (tmp_path / "bundle.json").write_text(json.dumps({"model": model}))
    (tmp_path / "fusion.json").write_text("{}")
    hashes = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
              for name in regional.PARITY_BUNDLE_FILES}
    assert regional.check_head(tmp_path, hashes)["finite_nonzero_gradients"]
    (tmp_path / "head.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        regional.check_head(tmp_path, hashes)
