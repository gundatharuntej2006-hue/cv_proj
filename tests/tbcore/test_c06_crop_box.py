"""tbcore.validate_c06_coco: the TA-22 crop_box checks a C06 file can show on its own
(CCR-001; P4 decision 2026-12-04). The C05 match stays in P1's publish validator."""

import copy
import json

import pytest

from tbcore.paths import get_repo_root
from tbcore.validators import ContractValidationError, validate_c06_coco

BOXES = get_repo_root() / "mock" / "data" / "boxes" / "v1"


def _load(name: str) -> dict:
    return json.loads((BOXES / name).read_text(encoding="utf-8"))


def _write(tmp_path, name: str, doc: dict):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_every_committed_mock_c06_file_passes():
    files = sorted(BOXES.glob("coco_*.json"))
    assert files
    for path in files:
        validate_c06_coco(path)


@pytest.mark.parametrize("crop_box", [
    [0, 0, 100],              # three values
    [0, 0, 100, 100, 1],      # five values
    [0.0, 0, 100, 100],       # float
    [True, 0, 100, 100],      # bool
    ["0", 0, 100, 100],       # string
    None,                     # missing
])
def test_crop_box_must_be_four_integers(tmp_path, crop_box):
    doc = _load("coco_train_m0.10.json")
    doc["images"][0]["crop_box"] = crop_box
    with pytest.raises(ContractValidationError, match="four integers"):
        validate_c06_coco(_write(tmp_path, "coco_train_m0.10.json", doc))


@pytest.mark.parametrize("crop_box", [
    [10, 10, 10, 50],         # x0 == x1
    [10, 60, 50, 60],         # y0 == y1
    [-1, 0, 100, 100],        # negative
    [0, 0, 513, 100],         # beyond 512
])
def test_crop_box_must_be_half_open_within_the_frame(tmp_path, crop_box):
    doc = _load("coco_train_m0.10.json")
    doc["images"][0]["crop_box"] = crop_box
    with pytest.raises(ContractValidationError, match="not half-open"):
        validate_c06_coco(_write(tmp_path, "coco_train_m0.10.json", doc))


def test_width_and_height_must_match_the_crop(tmp_path):
    doc = _load("coco_train_m0.10.json")
    doc["images"][0]["width"] += 1
    with pytest.raises(ContractValidationError, match="width/height"):
        validate_c06_coco(_write(tmp_path, "coco_train_m0.10.json", doc))


def test_a_full_image_file_must_use_the_whole_frame(tmp_path):
    doc = _load("coco_train_full.json")
    image = doc["images"][0]
    image.update(crop_box=[0, 0, 500, 512], width=500)
    with pytest.raises(ContractValidationError, match=r"full-image file must have crop_box"):
        validate_c06_coco(_write(tmp_path, "coco_train_full.json", doc))
    # The same crop is fine in a cropped file: the C05 match is P1's check, not tbcore's.
    validate_c06_coco(_write(tmp_path, "coco_train_m0.10.json", doc))


def test_all_errors_are_reported_together(tmp_path):
    doc = _load("coco_train_m0.10.json")
    bad = copy.deepcopy(doc["images"][0])
    doc["images"][0]["crop_box"] = [0, 0, 100]
    doc["images"].append(dict(bad, id=999, file_name="extra", width=bad["width"] + 3))
    with pytest.raises(ContractValidationError) as info:
        validate_c06_coco(_write(tmp_path, "coco_train_m0.10.json", doc))
    assert "four integers" in str(info.value) and "width/height" in str(info.value)
