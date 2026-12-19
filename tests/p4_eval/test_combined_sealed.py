import hashlib
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from p3_det.data.config import DataPaths, ReleaseIndex
from p3_det.result import DetResult
from p3_ops import sealed_run
from p3_xai import export_c11, regional
from p4_eval import combined_sealed
from tbcore.guard import SealedSplitAccessError, check_split_access
from p1_data.store import COLUMNS
from tests.gate_tokens import write_gate_token


@pytest.mark.parametrize("missing_eligible", [False, True])
def test_combined_run_uses_one_claim_per_split(monkeypatch, tmp_path, missing_eligible):
    """The internal_test C06 boxes are built in the run from synthetic val annotations, after the claim."""
    root = tmp_path / "synthetic_repo"
    root.mkdir()
    gate = tmp_path / "tokens"
    sha, head, bank, decisions_hash = "a" * 40, "b" * 64, "c" * 64, "sha256:" + "d" * 64
    monkeypatch.setattr(sealed_run, "ROOT", root)
    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.delenv("TB_DET_ALLOW_UNLOCKED", raising=False)
    monkeypatch.setenv("TB_P2_GATE_BANK_SHA256", bank)
    monkeypatch.setattr(sealed_run.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(sealed_run.subprocess, "check_output",
                        lambda args, **kw: sha if "rev-parse" in args else "")
    monkeypatch.setattr(sealed_run.shared, "validate_gate", lambda: {
        "D13": SimpleNamespace(value={"ood_threshold": 0.7}),
        "D14": SimpleNamespace(value={"synthetic_model": head, "gate_c01_v1_bank": bank}),
        "D22": SimpleNamespace(value={"temperature": 0.8231}),
        "D23": SimpleNamespace(value={"t_lower": 0.2, "t_upper": 0.8, "link_rule_enabled": True}),
    })
    monkeypatch.setattr(combined_sealed, "compute_decisions_hash", lambda _: decisions_hash)
    monkeypatch.setattr(combined_sealed.api_v2, "load", lambda _: {
        "meta": {"model": {"model_id": "synthetic_model", "weight_sha256": head}},
    })
    monkeypatch.setattr(combined_sealed.sealed_v2, "_gate", lambda: (None, (None, 0.7)))
    monkeypatch.setattr(export_c11, "check_registry", lambda _: "D14")
    monkeypatch.setattr(sealed_run, "resolve_preprocessing", lambda: (None, False, False))
    monkeypatch.setattr(sealed_run.detector, "detector_info", lambda: {
        "model_id": "synthetic_detector", "input_size": 512, "conf_threshold": 0.5,
        "locked": True, "mock": False,
    })
    detected, classified, explained = [], [], []

    def detect(image, crop):
        detected.append(int(image[0, 0]))
        return DetResult(np.array([[10, 20, 40, 50]], np.float32), np.array([0.8], np.float32), 1)

    class Explainer:
        module = SimpleNamespace(model_id="synthetic_model")
        spec = SimpleNamespace(as_record=lambda: {"fixture": "synthetic"})
        approval = {"decision_id": "D19"}

        def __call__(self, image):
            explained.append(int(image[0, 0]))
            return np.ones((512, 512), np.float16)

    def classify(image, iid, dataset, split, bundle):
        value = int(image[0, 0])
        classified.append(value)
        return (
            {"image_id": iid, "dataset": dataset, "split": split, "model_id": "synthetic_model",
             "head": "binary", "variant": "regional_g12_lungs", "clahe": False, "margin": None,
             "logit_tb": float(value - 1), "logits_3c": None, "p_tb_raw": 0.1 * value,
             "p3_healthy": None, "p3_sick_non_tb": None, "p3_tb": None, "is_primary": True,
             "model_sha": head, "seed": 42},
            {"image_id": iid, "dataset": dataset, "split_or_role": split, "quality_pass": True,
             "quality_reasons": "", "ood_score_k5": 0.1, "ood_score_k1": 0.1, "ood_threshold_k5": 0.7,
             "ood_pass": True, "gate_pass": True},
        )

    monkeypatch.setattr(sealed_run.detector, "detect", detect)
    monkeypatch.setattr(regional, "load_approved", lambda *args: Explainer())
    monkeypatch.setattr(combined_sealed.sealed_v2, "score_image", classify)
    rows = [
        ("001", "internal_test", "healthy", 0, 0),
        ("002", "internal_test", "active_tb", 1, 1),
        ("viewed", "internal_test", "healthy", 0, 0),
        ("duplicate", "internal_test", "healthy", 0, 0),
        ("003", "challenge_test", "unknown", -1, None),
    ]
    manifest = root / "c01.csv"
    manifest.write_text("image_id,rel_path,official_split,split,category,tb_label,active_tb_label,"
                        "has_boxes,n_boxes,dup_of,split_version,seed\n" + "".join(
        f"{iid},unused,{'val' if split == 'internal_test' else 'test'},{split},{category},"
        f"{tb if tb is not None else ''},{active if active is not None else ''},"
        f"{'true,1' if iid == '002' else 'false,0'},,v1,42\n"
        for iid, split, category, tb, active in rows), encoding="utf-8")
    c04 = root / "c04.parquet"
    inputs = []
    for value, iid in enumerate(("001", "002", "003", "viewed", "duplicate"), start=1):
        image_path = root / f"{iid}.png"
        Image.new("L", (512, 512), color=value).save(image_path)
        row = {c: "" for c in COLUMNS}
        row.update(image_id=iid, dataset="tbx11k", split="challenge_test" if iid == "003" else "internal_test",
                   src_format="png", orig_h=512, orig_w=512, decode_status="ok", phi_tags_removed=0,
                   path_img512=image_path.name, store_version="v1")
        inputs.append(row)
    pd.DataFrame(inputs).astype({"orig_h": "int32", "orig_w": "int32", "phi_tags_removed": "int32"}).to_parquet(c04)
    # Synthetic official val annotations: the in-run build reads them only after the claim.
    raw = root / "raw"
    val = raw / "annotations/json/TBX11K_val.json"
    val.parent.mkdir(parents=True)
    val.write_text(json.dumps({
        "images": [{"id": n, "file_name": f"{iid}.png", "width": 512, "height": 512}
                   for n, iid in enumerate(("001", "002", "viewed", "duplicate"), start=1)],
        "annotations": [{"id": 1, "image_id": 2, "category_id": 1, "bbox": [10, 20, 30, 30]}]}))
    val_reads = []
    real_read_text = pathlib.Path.read_text

    def read_text(self, *args, **kwargs):
        if self.name == val.name:
            val_reads.append((gate / "token_internal_test.json.consumed").is_file())
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    if missing_eligible:  # an eligible image the detector cannot read: the cohort check must stop the run
        split_images = sealed_run.split_images
        monkeypatch.setattr(sealed_run, "split_images", lambda *a, **kw: (
            lambda out: ([x for x in out[0] if x[0] != "001"], out[1] + 1))(split_images(*a, **kw)))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    c01_sha = digest(manifest)
    paths = DataPaths(root, release=ReleaseIndex(root / "release.json", "", {
        key: {"path": path.name, "sha256": digest(path)}
        for key, path in {"c01": manifest, "c04": c04}.items()
    }))
    read_c01 = combined_sealed._read_c01
    reads = []

    def read_after_claim(path, expected):
        split = "internal_test" if not reads else "challenge_test"
        assert path == manifest
        assert (gate / f"token_{split}.json.consumed").is_file()
        reads.append(split)
        return read_c01(path, expected)

    monkeypatch.setattr(combined_sealed, "_read_c01", read_after_claim)
    for split, n, excluded in (("internal_test", 2, 2), ("challenge_test", 1, 0)):
        exclusions = root / f"{split}.json"
        exclusions.write_text(json.dumps({
            "record_type": "p4_sealed_exclusions", "format_version": 1, "split": split,
            "c01_version": "v1", "c01_sha256": c01_sha, "frozen_at": "2026-01-01T00:00:00Z",
            "n_split_rows": n + excluded, "n_excluded": excluded, "eligible_denominator": n,
            "viewer_exclusions": [{"image_id": "viewed", "reason": "synthetic"}] if excluded else [],
            "duplicate_exclusions": [{"image_id": "duplicate", "duplicate_of": "viewed",
                                      "reason": "synthetic"}] if excluded else [],
        }))
        exclusions_sha = digest(exclusions)
        options = dict(model_id="synthetic_model", paths=paths, token_dir=gate, regional_bundle=root,
                       exclusions=exclusions, exclusions_sha256=exclusions_sha,
                       raw_root=raw if split == "internal_test" else None)
        if split == "internal_test":
            write_gate_token(gate, split, git_sha=sha, decisions_hash=decisions_hash, c01_sha256=c01_sha,
                             exclusions_sha256=exclusions_sha, eligible_denominator=n + 1)
            with pytest.raises(SealedSplitAccessError, match="eligible_denominator"):
                sealed_run.run(split, **options)
            assert reads == [] and val_reads == []
            assert not list(gate.glob("*.consumed"))
        token = write_gate_token(gate, split, git_sha=sha, decisions_hash=decisions_hash,
                                 c01_sha256=c01_sha, exclusions_sha256=exclusions_sha, eligible_denominator=n)
        if missing_eligible:
            with pytest.raises(ValueError, match="frozen eligible cohort"):
                sealed_run.run(split, **options)
            audit = root / "runs/p4-sealed-combined/internal_test/sealed/internal_test.json"
            assert json.loads(audit.read_text())["status"] == "failed"
            assert json.loads(token.read_text())["consumed"]
            assert detected == classified == explained == []
            assert val_reads == [True] and audit_record(audit)["check_c06"] == "pass"
            with pytest.raises(SealedSplitAccessError):
                check_split_access(split, token_dir=gate)
            return
        audit_path = sealed_run.run(split, **options)
        audit = json.loads(audit_path.read_text())
        assert json.loads(token.read_text())["consumed"]
        assert audit["status"] == "complete"
        assert audit["n_images"] == audit["eligible_denominator"] == n
        with pytest.raises(SealedSplitAccessError):
            check_split_access(split, token_dir=gate)
        with pytest.raises(FileExistsError):
            sealed_run.run(split, **options)
        out = audit_path.parent.parent
        assert all(digest(out / name) == value for name, value in audit["artifact_sha256"].items())
        if split == "internal_test":
            assert val_reads == [True], "the val annotations were opened before the claim or more than once"
            assert audit["c06_internal_test_full"] == {**audit["c06_internal_test_full"], "built_in_run": True,
                                                        "check_c06": "pass", "n_images": 4, "n_boxes": 1}
            assert pd.read_csv(out / "p4/eligible_scores.csv", dtype={"image_id": str})["image_id"].tolist() == [
                "001", "002"]
            assert len(list((out / "p4").glob("t12_*.csv"))) == 3
        else:
            submission = json.loads((out / "p4/submission_tbx11k_v1.json").read_text())
            assert [row["image_id"] for row in submission["classification"]] == ["003"]
            assert not audit["localisation_evaluable"]
    assert detected == classified == explained == [1, 2, 3]
    assert reads == ["internal_test", "challenge_test"]
    assert val_reads == [True]  # challenge_test never opens the val annotations
    assert sorted(p.name for p in gate.glob("*.consumed")) == [
        "token_challenge_test.json.consumed", "token_internal_test.json.consumed"]


def audit_record(path):
    return json.loads(path.read_text())["c06_internal_test_full"]
