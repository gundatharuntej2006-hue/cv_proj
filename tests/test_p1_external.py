"""C02 external manifest builder and the guarded external reader (synthetic files only)."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from p1_data import external
from p1_data.artifacts import ArtifactConflict
from tbcore.guard import SealedSplitAccessError
from tbcore.validators import validate_c02_external


def _png(path, h=40, w=30):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((h, w), 120, dtype=np.uint8)).save(path)


@pytest.fixture()
def raw(tmp_path):
    root = tmp_path / "raw"
    _png(root / "shenzhen/CXR_png/CHNCXR_0001_0.png", 50, 40)
    _png(root / "shenzhen/CXR_png/CHNCXR_0002_1.png", 60, 45)
    _png(root / "montgomery/CXR_png/MCUCXR_0104_1.png", 70, 80)
    # Masks share CXR file names and must never become manifest rows.
    _png(root / "montgomery/ManualMask/leftMask/MCUCXR_0104_1.png")
    _png(root / "montgomery/ManualMask/rightMask/MCUCXR_0104_1.png")
    (root / "shenzhen/ClinicalReadings").mkdir(parents=True)
    (root / "shenzhen/ClinicalReadings/CHNCXR_0001_0.txt").write_text("normal", encoding="utf-8")
    return root


def test_scan_builds_sorted_rows_with_labels_from_the_file_name(raw):
    frame = external.scan_external(raw)
    assert list(frame.columns) == external.C02_COLUMNS
    assert frame["image_id"].tolist() == ["montgomery_0104", "shenzhen_0001", "shenzhen_0002"]
    assert frame["tb_label"].tolist() == [1, 0, 1]
    assert set(frame["split"]) == {"external_test"}
    assert frame["rel_path"].tolist() == ["montgomery/CXR_png/MCUCXR_0104_1.png",
                                          "shenzhen/CXR_png/CHNCXR_0001_0.png",
                                          "shenzhen/CXR_png/CHNCXR_0002_1.png"]
    assert frame[["orig_h", "orig_w"]].values.tolist() == [[70, 80], [50, 40], [60, 45]]
    assert external.validate_external(frame) == []


def test_label_digit_is_not_part_of_the_image_id(raw):
    frame = external.scan_external(raw)
    assert not frame["image_id"].str.contains(r"_[01]$").any()


@pytest.mark.parametrize("bad", ["shenzhen/CXR_png/chncxr_0003_0.png",
                                 "shenzhen/CXR_png/CHNCXR_0003_2.png",
                                 "shenzhen/CXR_png/MCUCXR_0003_0.png"])
def test_unexpected_png_names_fail_the_scan(raw, bad):
    _png(raw / bad)
    with pytest.raises(external.ExternalManifestError):
        external.scan_external(raw)


def test_missing_source_folder_fails(tmp_path):
    _png(tmp_path / "shenzhen/CXR_png/CHNCXR_0001_0.png")
    with pytest.raises(external.ExternalManifestError, match="montgomery"):
        external.scan_external(tmp_path)


def test_same_number_with_two_labels_is_a_duplicate_id(raw):
    _png(raw / "shenzhen/other/CHNCXR_0001_1.png")
    frame = external.scan_external(raw)
    assert any("duplicate image_id" in e for e in external.validate_external(frame))


def test_main_publishes_a_valid_manifest_and_report_then_refuses_to_overwrite(raw, tmp_path):
    out, report = tmp_path / "out/external_v1.csv", tmp_path / "out/c02.json"
    argv = ["--raw-root", str(raw), "--out", str(out), "--report", str(report)]
    assert external.main(argv) == 0
    validate_c02_external(out)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["all_pass"] is True and data["n_rows"] == 3 and data["publish"] == "created"
    assert data["counts"]["shenzhen"] == {"total": 2, "tb_label_0": 1, "tb_label_1": 1}
    assert external.main(argv) == 0  # identical content: left untouched
    assert json.loads(report.read_text(encoding="utf-8"))["publish"] == "unchanged"

    _png(raw / "shenzhen/CXR_png/CHNCXR_0003_0.png")
    with pytest.raises(ArtifactConflict):
        external.main(argv)
    assert external.main([*argv, "--force"]) == 0
    assert len(pd.read_csv(out)) == 4


def test_failed_build_writes_only_the_failed_report(raw, tmp_path):
    _png(raw / "shenzhen/CXR_png/bad_name.png")
    out, report = tmp_path / "out/external_v1.csv", tmp_path / "out/c02.json"
    assert external.main(["--raw-root", str(raw), "--out", str(out), "--report", str(report)]) == 1
    assert not out.exists() and not report.exists()
    failed = json.loads((tmp_path / "out/c02.FAILED.json").read_text(encoding="utf-8"))
    assert failed["all_pass"] is False and failed["publish"] == "not published"


def test_external_reader_requires_the_gate_token(raw, tmp_path):
    with pytest.raises(SealedSplitAccessError):
        external.ExternalReader(raw, token_dir=tmp_path)


def test_external_reader_consumes_the_token_once_and_reads_pixels(raw, tmp_path):
    token = tmp_path / "token_external_test.json"
    token.write_text(json.dumps({"token_id": "t1", "split": "external_test", "consumed": False}),
                     encoding="utf-8")
    reader = external.ExternalReader(raw, token_dir=tmp_path)
    assert json.loads(token.read_text(encoding="utf-8"))["consumed"] is True
    frame = external.scan_external(raw)
    images = dict(reader.iter_manifest(frame))
    assert set(images) == set(frame["image_id"])
    assert all(img.status == "OK" and img.img512.shape == (512, 512) for img in images.values())
    with pytest.raises(SealedSplitAccessError):
        external.ExternalReader(raw, token_dir=tmp_path)
    with pytest.raises(ValueError):
        reader.load("../outside.png")
