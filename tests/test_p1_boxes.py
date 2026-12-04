"""C06 validator (CCR-001 section 4): the committed mocks pass, and each rule catches its error."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from p1_data import boxes, mocks

ROOT = Path(__file__).resolve().parent.parent
MOCK = ROOT / "mock"


def _c01() -> pd.DataFrame:
    return mocks.c01_frame()


def _full(split: str = "train") -> dict:
    return copy.deepcopy(mocks.c06_full_documents()[mocks.c06_full_path(split)])


def _cropped(split: str = "development", margin: float = 0.10) -> dict:
    return copy.deepcopy(mocks.c06_documents()[mocks.c06_path(split, margin)])


def _errors(doc: dict, **kwargs) -> list[str]:
    kwargs.setdefault("split", "train")
    kwargs.setdefault("c01", _c01())
    return boxes.validate_c06(doc, **kwargs).errors


def _boxed_annotation(doc: dict) -> dict:
    return doc["annotations"][0]


# The committed mock tree --------------------------------------------------------------------

def test_every_committed_mock_c06_file_is_valid():
    reports = boxes.validate_tree(MOCK)
    assert len(reports) == len(mocks.OPEN_SPLITS) * (1 + len(mocks.MARGINS))
    assert all(r.ok for r in reports), [e for r in reports for e in r.errors]


def test_the_report_counts_images_boxes_subtypes_and_fallbacks():
    reports = {(r.split, r.margin): r for r in boxes.validate_tree(MOCK)}
    full = reports[("development", None)]
    assert full.n_images == 4 and full.n_annotations == sum(full.boxes_by_subtype.values())
    assert full.n_fallback == 0
    # The mock fallback image is in development: every cropped development file reports it.
    assert all(reports[("development", m)].n_fallback == 1 for m in mocks.MARGINS)
    assert all(reports[("train", m)].n_fallback == 0 for m in mocks.MARGINS)


def test_the_cli_exits_zero_on_the_mock_tree(capsys):
    assert boxes.main([str(MOCK)]) == 0
    assert "n_errors" in capsys.readouterr().out


# Full-image file rules ----------------------------------------------------------------------

def test_file_name_must_be_a_c01_image_of_that_split():
    doc = _full()
    doc["images"][0]["file_name"] = "mock_sealed1"
    errors = _errors(doc)
    assert any("not a C01 image of split 'train'" in e for e in errors)
    assert any("missing from the file" in e for e in errors)


def test_a_missing_or_duplicated_image_is_reported():
    doc = _full()
    doc["images"].append(dict(doc["images"][0], id=99))
    assert any("listed twice" in e for e in _errors(doc))


def test_box_counts_must_match_c01_n_boxes():
    doc = _full()
    doc["annotations"].pop()
    assert any("!= C01 n_boxes" in e for e in _errors(doc))


def test_orig_bbox_512_must_equal_bbox_in_the_full_file():
    doc = _full()
    _boxed_annotation(doc)["orig_bbox_512"][0] += 1
    assert any("orig_bbox_512 must equal bbox" in e for e in _errors(doc))


def test_a_box_must_stay_inside_the_frame_with_positive_size():
    doc = _full()
    ann = _boxed_annotation(doc)
    ann["bbox"] = ann["orig_bbox_512"] = [500.0, 10.0, 20.0, 5.0]
    ann["area"] = 100.0
    assert any("leaves the 512 x 512 frame" in e for e in _errors(doc))
    ann["bbox"] = ann["orig_bbox_512"] = [10.0, 10.0, 0.0, 5.0]
    ann["area"] = 0.0
    assert any("no positive area" in e for e in _errors(doc))


def test_area_must_equal_w_times_h():
    doc = _full()
    _boxed_annotation(doc)["area"] += 1
    assert any("area must equal" in e for e in _errors(doc))


@pytest.mark.parametrize("subtype", ["uncertain", None, "Active"])
def test_tb_subtype_must_be_active_or_latent(subtype):
    doc = _full()
    _boxed_annotation(doc)["tb_subtype"] = subtype
    assert any("tb_subtype" in e for e in _errors(doc))


def test_a_latent_tb_image_cannot_carry_an_active_box():
    c01 = _c01()
    doc = _full()
    latent_ids = set(c01.loc[c01.category == "latent_tb", "image_id"])
    coco = {img["id"]: img["file_name"] for img in doc["images"]}
    ann = next(a for a in doc["annotations"] if coco[a["image_id"]] in latent_ids)
    ann["tb_subtype"] = "active"
    assert any("latent_tb image has an 'active' box" in e for e in _errors(doc, c01=c01))


def test_categories_and_full_frame_crop_box_are_fixed():
    doc = _full()
    doc["categories"] = [{"id": 1, "name": "lesion"}]
    doc["images"][0]["crop_box"] = [0, 0, 511, 512]
    errors = _errors(doc)
    assert any("categories must be" in e for e in errors)
    assert any("full-image file must have crop_box" in e for e in errors)


def test_check_c06_raises_with_every_error_listed():
    doc = _full()
    doc["annotations"].pop()
    doc["categories"] = []
    with pytest.raises(boxes.C06Invalid) as info:
        boxes.check_c06(doc, split="train", c01=_c01())
    assert "n_boxes" in str(info.value) and "categories" in str(info.value)


# Cropped file rules -------------------------------------------------------------------------

def _crop_errors(doc: dict, **kwargs) -> list[str]:
    kwargs.setdefault("split", "development")
    kwargs.setdefault("margin", 0.10)
    kwargs.setdefault("c05", mocks.c05_frame())
    kwargs.setdefault("full", _full(kwargs["split"]))
    return _errors(doc, **kwargs)


def test_a_cropped_file_needs_c05_and_the_full_file():
    with pytest.raises(ValueError, match="needs C05"):
        boxes.validate_c06(_cropped(), split="development", c01=_c01(), margin=0.10,
                           full=_full("development"))
    with pytest.raises(ValueError, match="needs the full-image file"):
        boxes.validate_c06(_cropped(), split="development", c01=_c01(), margin=0.10,
                           c05=mocks.c05_frame())


def _two_box_annotations(doc: dict) -> tuple[dict, dict]:
    """The two kept annotations of one image (the mock active_tb images have two boxes)."""
    by_image: dict[int, list[dict]] = {}
    for ann in doc["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    pair = next(anns for anns in by_image.values() if len(anns) == 2)
    return pair[0], pair[1]


def test_an_omitted_box_replaced_by_a_duplicate_is_caught():
    """Regression (P3 review of 63e9df1): drop one original and repeat another under a new
    annotation id. The per-image count still matches C01, but the originals do not."""
    doc = _cropped("development", 0.10)
    first, second = _two_box_annotations(doc)
    second.update({k: copy.deepcopy(v) for k, v in first.items() if k != "id"})
    errors = _crop_errors(doc)
    assert not any("!= C01 n_boxes" in e for e in errors)
    assert any("do not match the full-image originals" in e and "1 original box(es) missing"
               in e and "1 unmatched or repeated" in e for e in errors), errors


def test_a_changed_subtype_in_a_cropped_file_is_caught():
    doc = _cropped("train", 0.05)
    first, _ = _two_box_annotations(doc)  # an active_tb image, so 'latent' passes the C01 rule
    first["tb_subtype"] = "latent"
    assert any("do not match the full-image originals" in e for e in
               _crop_errors(doc, split="train", margin=0.05)), "subtype change not caught"


def test_a_cropped_file_without_its_full_file_is_an_error_in_the_tree(tmp_path):
    for rel in (mocks.C01_PATH, mocks.C05_PATH):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((MOCK / rel).read_bytes())
    box_dir = tmp_path / "data/boxes/v1"
    box_dir.mkdir(parents=True)
    (box_dir / "coco_train_m0.10.json").write_text(json.dumps(_cropped("train", 0.10)),
                                                    encoding="utf-8")
    [report] = boxes.validate_tree(tmp_path)
    assert not report.ok and "no coco_train_full.json" in report.errors[0]


def test_a_valid_cropped_mock_passes():
    assert _crop_errors(_cropped()) == []


def test_crop_box_must_equal_c05_and_set_width_and_height():
    doc = _cropped()
    image = next(i for i in doc["images"] if i["crop_box"] != [0, 0, 512, 512])
    image["crop_box"] = [image["crop_box"][0] + 1] + image["crop_box"][1:]
    errors = _crop_errors(doc)
    assert any("differs from C05" in e for e in errors)
    assert any("width/height must equal" in e for e in errors)


@pytest.mark.parametrize("crop_box", [
    [10, 10, 10, 50],          # x0 == x1: not half-open
    [0, 0, 513, 512],          # leaves the frame
    [-1, 0, 100, 100],         # negative start
    [0, 0, 100],               # three values
    [0, 0, 100, 100, 5],       # five values
    [0.0, 0, 100, 100],        # float, not integer
    [True, 0, 100, 100],       # bool is not an integer here
    ["0", 0, 100, 100],        # string
    None,                      # missing
    "0,0,100,100",             # not a list
])
def test_a_malformed_crop_box_is_reported_not_raised(crop_box):
    """Regression (P4 review of 63e9df1): a bad crop_box is an error, never an exception,
    in both file families, even though the image still has boxes."""
    for doc, kwargs in ((_cropped(), {}), (_full(), {"split": "train"})):
        target = next(i for i in doc["images"]
                      if any(a["image_id"] == i["id"] for a in doc["annotations"]))
        target["crop_box"] = crop_box
        errors = (_crop_errors(doc) if not kwargs
                  else _errors(doc, **kwargs))
        assert any("crop_box" in e and "must be four integers" in e for e in errors), errors


@pytest.mark.parametrize("orig", [
    [10.0, 10.0, 0.0, 20.0],    # zero width
    [10.0, 10.0, 20.0, 0.0],    # zero height
    [10.0, 10.0, -5.0, 20.0],   # negative width
    [600.0, 10.0, 20.0, 20.0],  # outside the frame
])
def test_a_zero_area_or_out_of_frame_original_box_is_reported_not_raised(orig):
    """Regression (P4 review of 63e9df1): a zero-area orig_bbox_512 in a cropped file used to
    divide by zero in the visible_frac check."""
    doc = _cropped()
    _boxed_annotation(doc)["orig_bbox_512"] = orig
    errors = _crop_errors(doc)
    assert any("orig_bbox_512" in e and "not a positive box" in e for e in errors), errors
    doc = _full()
    ann = _boxed_annotation(doc)
    ann["orig_bbox_512"] = orig
    assert any("not a positive box" in e for e in _errors(doc)), _errors(doc)


def test_non_object_entries_are_reported_not_raised():
    doc = _full()
    doc["images"].append("not an image")
    doc["annotations"].append(42)
    errors = _errors(doc)
    assert any("image entry" in e for e in errors) and any("annotation entry" in e for e in errors)
    doc = _full()
    doc["images"] = {}
    assert _errors(doc) == ["images and annotations must be lists"]


def test_bbox_must_be_the_clipped_and_shifted_original():
    doc = _cropped()
    _boxed_annotation(doc)["bbox"][0] += 2
    assert any("clipped to crop_box and shifted" in e for e in _crop_errors(doc))


def test_visible_frac_must_be_the_clipped_share():
    doc = _cropped()
    _boxed_annotation(doc)["visible_frac"] = 0.5 * _boxed_annotation(doc)["visible_frac"]
    assert any("visible_frac" in e for e in _crop_errors(doc))


# Outside-crop boxes, on a hand-built one-image fixture ----------------------------------------

def _outside_full(inside, outside_box) -> dict:
    return {"categories": copy.deepcopy(boxes.CATEGORIES),
            "images": [{"id": 1, "file_name": "img1", "width": 512, "height": 512,
                        "crop_box": [0, 0, 512, 512]}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, "bbox": inside,
                 "area": inside[2] * inside[3], "orig_bbox_512": inside, "tb_subtype": "active"},
                {"id": 2, "image_id": 1, "category_id": 1, "iscrowd": 0, "bbox": outside_box,
                 "area": outside_box[2] * outside_box[3], "orig_bbox_512": outside_box,
                 "tb_subtype": "latent"}]}


FULL_FIXTURE = _outside_full([10.0, 10.0, 20.0, 20.0], [200.0, 200.0, 10.0, 10.0])


def _outside_fixture():
    c01 = pd.DataFrame([{"image_id": "img1", "split": "development", "category": "active_tb",
                         "tb_label": 1, "has_boxes": True, "n_boxes": 2}])
    c05 = pd.DataFrame([{"image_id": "img1", "margin": 0.10, "crop_x0": 0, "crop_y0": 0,
                         "crop_x1": 100, "crop_y1": 100, "fallback_full": False}])
    inside = [10.0, 10.0, 20.0, 20.0]
    doc = {"categories": copy.deepcopy(boxes.CATEGORIES),
           "images": [{"id": 1, "file_name": "img1", "width": 100, "height": 100,
                       "crop_box": [0, 0, 100, 100]}],
           "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
                            "bbox": inside, "area": 400.0, "orig_bbox_512": inside,
                            "tb_subtype": "active", "visible_frac": 1.0}]}
    outside = pd.DataFrame([{"image_id": "img1", "split": "development", "margin": 0.10,
                             "orig_x": 200.0, "orig_y": 200.0, "orig_w": 10.0, "orig_h": 10.0,
                             "tb_subtype": "latent"}])
    return c01, c05, doc, outside


def test_kept_plus_outside_boxes_must_equal_c01_n_boxes():
    c01, c05, doc, outside = _outside_fixture()
    kwargs = dict(split="development", c01=c01, margin=0.10, c05=c05, full=FULL_FIXTURE)
    report = boxes.validate_c06(doc, outside=outside, **kwargs)
    assert report.ok and report.n_outside == 1
    assert any("1 kept + 0 outside boxes != C01 n_boxes 2" in e
               for e in boxes.validate_c06(doc, outside=None, **kwargs).errors)


def test_an_outside_box_that_overlaps_the_crop_is_rejected():
    c01, c05, doc, outside = _outside_fixture()
    outside.loc[0, ["orig_x", "orig_y"]] = [95.0, 95.0]
    errors = boxes.validate_c06(doc, split="development", c01=c01, margin=0.10, c05=c05,
                                outside=outside, full=FULL_FIXTURE).errors
    assert any("overlaps the crop" in e for e in errors)


@pytest.mark.parametrize("change, message", [
    ({"orig_w": 0.0}, "not a positive box"),
    ({"orig_h": -3.0}, "not a positive box"),
    ({"orig_x": 600.0}, "not a positive box"),
    ({"orig_x": float("nan")}, "not a positive box"),
    ({"orig_x": "abc"}, "not a positive box"),
    ({"tb_subtype": "uncertain"}, "tb_subtype"),
    ({"image_id": "img_other"}, "is not an image of split"),
    ({"orig_x": 95.0, "orig_y": 95.0}, "overlaps the crop"),
])
def test_an_invalid_outside_row_is_rejected_and_not_counted(change, message):
    """Regression (P4 review of 63e9df1): invalid outside rows are rejected before they count
    toward the C01 totals, so they cannot make a short annotation list look complete."""
    c01, c05, doc, outside = _outside_fixture()
    outside = outside.astype(object)
    for column, value in change.items():
        outside.loc[0, column] = value
    report = boxes.validate_c06(doc, split="development", c01=c01, margin=0.10, c05=c05,
                                outside=outside, full=FULL_FIXTURE)
    assert any(message in e and "row not counted" in e for e in report.errors), report.errors
    assert report.n_outside == 0
    assert any("1 kept + 0 outside boxes != C01 n_boxes 2" in e for e in report.errors)


def test_an_outside_row_without_a_c05_crop_is_not_counted():
    c01, c05, doc, outside = _outside_fixture()
    report = boxes.validate_c06(doc, split="development", c01=c01, margin=0.10,
                                c05=c05.assign(margin=0.05), outside=outside, full=FULL_FIXTURE)
    assert any("no C05 crop" in e and "row not counted" in e for e in report.errors)
    assert report.n_outside == 0


def test_an_outside_row_with_moved_coordinates_does_not_match_the_original():
    """Regression (P3 review): an outside row must be one of the full-image originals."""
    c01, c05, doc, outside = _outside_fixture()
    outside.loc[0, ["orig_x", "orig_y"]] = [300.0, 300.0]  # still outside the crop, but moved
    errors = boxes.validate_c06(doc, split="development", c01=c01, margin=0.10, c05=c05,
                                outside=outside, full=FULL_FIXTURE).errors
    assert any("do not match the full-image originals" in e for e in errors), errors


def test_outside_rows_of_other_splits_or_margins_are_ignored():
    c01, c05, doc, outside = _outside_fixture()
    other = outside.assign(margin=0.05)
    errors = boxes.validate_c06(doc, split="development", c01=c01, margin=0.10, c05=c05,
                                outside=pd.concat([outside, other]), full=FULL_FIXTURE).errors
    assert errors == []


def test_validate_tree_rejects_an_unexpected_file_name(tmp_path):
    for rel in (mocks.C01_PATH, mocks.C05_PATH):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((MOCK / rel).read_bytes())
    box_dir = tmp_path / "data/boxes/v1"
    box_dir.mkdir(parents=True)
    (box_dir / "coco_train_m10.json").write_text(json.dumps(_full()), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected C06 file name"):
        boxes.validate_tree(tmp_path)
