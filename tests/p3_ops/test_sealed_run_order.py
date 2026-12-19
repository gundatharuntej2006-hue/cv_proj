"""Run order of the internal_test sealed run, on synthetic files only (no real token, no real boxes).

The single P4 token is claimed first; the official val annotations are opened, and the full-image
C06 boxes built and checked, only after that claim. A failed build stops the run and the token
stays spent."""
import builtins
import io
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from p1_data import make_boxes
from p1_data.boxes import C06Invalid
from p1_data.store import COLUMNS, conform
from p3_det.data.config import DataPaths
from p3_det.result import DetResult
from p3_ops import _tbcore_adapter as ad
from p3_ops import sealed_run as runner
from tests.gate_tokens import write_gate_token

VAL = "TBX11K_val.json"


def _c01_rows(tb_boxes=1):
    return [
        {"image_id": "tb0001", "split": "internal_test", "category": "active_tb", "tb_label": 1,
         "active_tb_label": 1, "official_split": "val", "n_boxes": tb_boxes, "has_boxes": tb_boxes > 0},
        {"image_id": "h0001", "split": "internal_test", "category": "healthy", "tb_label": 0,
         "active_tb_label": "", "official_split": "val", "n_boxes": 0, "has_boxes": False},
    ]


def _c04_row(image_id):
    row = {c: "" for c in COLUMNS}
    row.update(image_id=image_id, dataset="tbx11k", split="internal_test", src_rel_path=f"imgs/{image_id}.png",
               src_sha256="0" * 64, src_format="png", orig_h=1024, orig_w=1024, decode_status="ok",
               phi_tags_removed=0, path_img512=f"data/processed/v1/tbx11k/img512/{image_id}.png",
               sha256_img512="1" * 64, store_version="v1")
    return row


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A synthetic tree, a stubbed model stack and a spy on every read of the val annotations."""
    root = tmp_path
    paths = DataPaths(root)
    paths.splits.parent.mkdir(parents=True)
    pd.DataFrame(_c01_rows()).to_csv(paths.splits, index=False)
    paths.manifest.parent.mkdir(parents=True)
    conform(pd.DataFrame([_c04_row("tb0001"), _c04_row("h0001")])).to_parquet(paths.manifest, index=False)
    raw = root / "raw"
    (raw / "annotations/json").mkdir(parents=True)
    (raw / "annotations/json" / VAL).write_text(json.dumps({
        "images": [{"id": 7, "file_name": "tb0001.png", "width": 1024, "height": 1024},
                   {"id": 8, "file_name": "h0001.png", "width": 1024, "height": 1024}],
        "annotations": [{"id": 1, "image_id": 7, "category_id": 1, "bbox": [200, 400, 100, 100]}]}))
    gate = root / "gate"
    token_path = write_gate_token(gate, "internal_test", git_sha="abc")
    claim = token_path.with_name(token_path.name + ".consumed")

    events = []

    def note(path):
        if pathlib.Path(str(path)).name == VAL:
            events.append(("read_val", claim.exists()))

    real_open, real_read_text, real_read_bytes, real_path_open = (
        builtins.open, pathlib.Path.read_text, pathlib.Path.read_bytes, pathlib.Path.open)

    def spy_open(file, *a, **kw):
        if isinstance(file, (str, pathlib.PurePath)):
            note(file)
        return real_open(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(pathlib.Path, "read_text", lambda self, *a, **kw: (note(self), real_read_text(self, *a, **kw))[1])
    monkeypatch.setattr(pathlib.Path, "read_bytes", lambda self: (note(self), real_read_bytes(self))[1])
    monkeypatch.setattr(pathlib.Path, "open", lambda self, *a, **kw: (note(self), real_path_open(self, *a, **kw))[1])

    real_check = make_boxes.check_c06

    def spy_check(doc, **kw):
        events.append(("check_c06", claim.exists(), kw.get("split")))
        return real_check(doc, **kw)

    monkeypatch.setattr(make_boxes, "check_c06", spy_check)

    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.delenv("TB_DET_ALLOW_UNLOCKED", raising=False)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    monkeypatch.setattr(runner.subprocess, "check_output",
                        lambda args, **kw: "abc" if "rev-parse" in args else "")
    from p3_xai import export_c11
    monkeypatch.setattr(ad, "validate_gate", lambda: None)
    monkeypatch.setattr(export_c11, "check_registry", lambda models: "D14")
    monkeypatch.setattr(runner, "resolve_preprocessing", lambda: (0.1, False, False))
    monkeypatch.setattr(runner.detector, "detector_info", lambda: {
        "model_id": "test_detector", "conf_threshold": 0.5, "input_size": 512, "locked": True, "mock": False})

    def detect(*args):
        events.append(("detect", claim.exists()))
        return DetResult(np.array([[10, 20, 40, 50]], np.float32), np.array([0.8], np.float32), 1)

    monkeypatch.setattr(runner.detector, "detect", detect)
    monkeypatch.setattr(runner.xai, "explainer", lambda: SimpleNamespace(
        module=SimpleNamespace(model_id="test_classifier"), spec=SimpleNamespace(as_record=lambda: {"f": 1})))
    heatmap = np.zeros((512, 512), np.float16)
    heatmap[200:260, 100:160] = 1
    monkeypatch.setattr(runner.xai, "explain", lambda *args: heatmap)
    monkeypatch.setattr("p3_xai.classifier_preprocessing.classifier_preprocessing", lambda: (None, False))
    image = root / "image.png"
    Image.new("L", (512, 512), color=2).save(image)
    monkeypatch.setattr(runner, "split_images", lambda *args, **kw: (
        [("h0001", image, [0, 0, 512, 512]), ("tb0001", image, [0, 0, 512, 512])], 0))

    def go():
        return runner.run("internal_test", model_id="test_classifier", paths=paths, out_root=root / "out",
                          token_dir=gate, raw_root=raw)

    return SimpleNamespace(go=go, events=events, claim=claim, token=token_path, paths=paths, gate=gate,
                           raw=raw, audit=root / "out/sealed/internal_test.json")


def test_boxes_are_read_built_and_checked_only_after_the_claim(setup):
    audit = json.loads(setup.go().read_text())
    assert audit["status"] == "complete"
    reads = [e for e in setup.events if e[0] == "read_val"]
    assert reads and all(claimed for _, claimed in reads), "val annotations opened before the token claim"
    checks = [e for e in setup.events if e[0] == "check_c06"]
    assert checks == [("check_c06", True, "internal_test")]
    # Boxes are built and checked before any scoring.
    kinds = [e[0] for e in setup.events]
    assert kinds.index("check_c06") < kinds.index("detect")
    record = audit["c06_internal_test_full"]
    assert record["built_in_run"] and record["check_c06"] == "pass"
    assert (record["n_images"], record["n_boxes"]) == (2, 1)
    import pyarrow.parquet as pq
    table = pq.read_table(audit["localisation"])
    assert table.column("image_id").to_pylist() == ["tb0001"]
    assert table.column("tb_subtype").to_pylist() == ["active"]
    # No box file is written anywhere by the run.
    assert not list(pathlib.Path(setup.audit).parents[1].rglob("coco_*.json"))


def test_bad_boxes_stop_the_run_and_the_token_stays_spent(setup):
    # C01 says tb0001 has two boxes; the annotations hold one, so check_c06 fails.
    pd.DataFrame(_c01_rows(tb_boxes=2)).to_csv(setup.paths.splits, index=False)
    with pytest.raises(C06Invalid):
        setup.go()
    audit = json.loads(setup.audit.read_text())
    assert audit["status"] == "failed" and audit["error"] == "C06Invalid"
    assert "c06_internal_test_full" not in audit
    assert not [e for e in setup.events if e[0] == "detect"], "scoring ran after a failed box check"
    assert setup.claim.is_file() and json.loads(setup.token.read_text())["consumed"] is True
    # No second attempt: the record exists and the token is spent.
    with pytest.raises(FileExistsError):
        setup.go()
    setup.audit.unlink()
    with pytest.raises(PermissionError):
        setup.go()


def test_refused_claim_opens_no_annotations(setup):
    setup.claim.write_text("spent")
    with pytest.raises(PermissionError):
        setup.go()
    assert not [e for e in setup.events if e[0] == "read_val"]
    assert not setup.audit.exists()


def test_missing_raw_root_refused_before_the_claim(setup):
    with pytest.raises(ValueError, match="raw-root"):
        runner.run("internal_test", model_id="test_classifier", paths=setup.paths, out_root=setup.audit.parents[1],
                   token_dir=setup.gate)
    assert not setup.claim.exists()
    assert not setup.events


@pytest.mark.parametrize("claimed", [False, True])
def test_sealed_entry_refuses_without_a_claimed_token(setup, claimed):
    c01 = pd.read_csv(setup.paths.splits, dtype={"image_id": str}, keep_default_na=False)
    c04 = pd.read_parquet(setup.paths.manifest)
    token = json.loads(setup.token.read_text())
    if claimed:  # claimed, but the caller presents a different token
        from tbcore.guard import check_split_access
        check_split_access("internal_test", token_dir=setup.gate)
        token = {**json.loads(setup.token.read_text()), "token_id": "someone_else"}
    with pytest.raises(PermissionError):
        make_boxes.sealed_full_document("internal_test", raw_root=setup.raw, c01=c01, c04=c04,
                                        token_dir=setup.gate, token=token)
    assert not [e for e in setup.events if e[0] == "read_val"]


def test_sealed_entry_needs_the_live_scope_and_refuses_after_it_exits(setup):
    c01 = pd.read_csv(setup.paths.splits, dtype={"image_id": str}, keep_default_na=False)
    c04 = pd.read_parquet(setup.paths.manifest)
    with ad.sealed_scope("tbx11k", "internal_test", setup.gate, "abc") as token:
        doc = make_boxes.sealed_full_document("internal_test", raw_root=setup.raw, c01=c01, c04=c04,
                                              token_dir=setup.gate, token=token)
    assert len(doc["annotations"]) == 1
    reads = len([e for e in setup.events if e[0] == "read_val"])
    # The claim is still on disk and the token matches, but the scope has exited.
    assert setup.claim.is_file() and json.loads(setup.token.read_text())["consumed"] is True
    with pytest.raises(PermissionError, match="live sealed-run scope"):
        make_boxes.sealed_full_document("internal_test", raw_root=setup.raw, c01=c01, c04=c04,
                                        token_dir=setup.gate, token=token)
    assert len([e for e in setup.events if e[0] == "read_val"]) == reads, "val annotations opened outside the scope"


@pytest.mark.parametrize("split", ["calibration", "challenge_test", "train"])
def test_sealed_entry_is_internal_test_only(setup, split):
    with pytest.raises(make_boxes.BoxBuildError, match="refusing split"):
        make_boxes.sealed_full_document(split, raw_root=setup.raw, c01=pd.DataFrame(), c04=pd.DataFrame(),
                                        token_dir=setup.gate, token={})
    assert not setup.events
