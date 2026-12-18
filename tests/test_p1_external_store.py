"""P1-11 external C04 store: gated by the P4 external_test token (synthetic files only)."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from p1_data import external, external_store
from tbcore.guard import SealedSplitAccessError
from tests.gate_tokens import write_gate_token


def _png(path, h, w, value=120):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((h, w), value, dtype=np.uint8)).save(path)


@pytest.fixture()
def raw(tmp_path):
    root = tmp_path / "raw"
    _png(root / "shenzhen/CXR_png/CHNCXR_0001_0.png", 50, 40)
    _png(root / "shenzhen/CXR_png/CHNCXR_0002_1.png", 60, 45, 90)
    _png(root / "montgomery/CXR_png/MCUCXR_0104_1.png", 70, 80, 200)
    _png(root / "montgomery/ManualMask/leftMask/MCUCXR_0104_1.png", 70, 80)
    return root


@pytest.fixture()
def c02(raw):
    return external.scan_external(raw)


def test_nothing_is_read_or_written_without_the_token(raw, c02, tmp_path):
    project = tmp_path / "proj"
    with pytest.raises(SealedSplitAccessError):
        external_store.build_external_store(c02, raw_root=raw, project_root=project, token_dir=tmp_path / "gate")
    assert not project.exists()


def test_builds_512_pngs_per_source_and_leaves_the_token_for_the_scorer(raw, c02, tmp_path):
    gate, project = tmp_path / "gate", tmp_path / "proj"
    token = write_gate_token(gate, "external_test")
    manifest = external_store.build_external_store(c02, raw_root=raw, project_root=project, token_dir=gate)
    assert json.loads(token.read_text(encoding="utf-8"))["consumed"] is False
    assert sorted(manifest.dataset) == ["montgomery", "shenzhen", "shenzhen"]
    assert set(manifest.split) == {"external_test"} and set(manifest.decode_status) == {"ok"}
    for rel in manifest.path_img512:
        assert rel.startswith("data/processed/v1/") and "/img512/" in rel
        with Image.open(project / rel) as im:
            assert im.size == (512, 512) and im.mode == "L"
    check = external_store.validate_store(manifest, c02, raw_root=raw, project_root=project, version="v1")
    assert check["all_pass"], [c for c in check["checks"] if not c["pass"]]


def test_main_writes_manifest_and_an_id_free_report_then_refuses_a_second_build(raw, c02, tmp_path, monkeypatch):
    gate, project = tmp_path / "gate", tmp_path / "proj"
    write_gate_token(gate, "external_test")
    c02_path = tmp_path / "external_v1.csv"
    c02_path.write_bytes(external.to_csv_bytes(c02))
    args = ["--c02", str(c02_path), "--raw-root", str(raw), "--project-root", str(project), "--token-dir", str(gate)]
    assert external_store.main(args) == 0
    out = external_store.manifest_path(project)
    assert len(pd.read_parquet(out)) == 3
    report = (out.with_name("external_manifest_validation.json")).read_text(encoding="utf-8")
    assert json.loads(report)["all_pass"] is True
    assert json.loads(report)["rows_by_dataset"] == {"montgomery": 1, "shenzhen": 2}
    assert not any(i in report for i in c02.image_id)
    with pytest.raises(FileExistsError):
        external_store.main(args)


def test_wrong_c02_hash_reads_nothing(raw, c02, tmp_path):
    gate, project = tmp_path / "gate", tmp_path / "proj"
    write_gate_token(gate, "external_test")
    c02_path = tmp_path / "external_v1.csv"
    c02_path.write_bytes(external.to_csv_bytes(c02))
    assert external_store.main(["--c02", str(c02_path), "--raw-root", str(raw), "--project-root", str(project),
                                "--token-dir", str(gate), "--expect-c02-sha256", "0" * 64]) == 1
    assert not project.exists()


def test_a_spent_token_is_refused(raw, c02, tmp_path):
    gate = tmp_path / "gate"
    write_gate_token(gate, "external_test")
    external.ExternalReader(raw, token_dir=gate)  # the scorer spends the token
    with pytest.raises(SealedSplitAccessError):
        external_store.build_external_store(c02, raw_root=raw, project_root=tmp_path / "proj", token_dir=gate)
