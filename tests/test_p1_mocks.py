"""P1-03 mocks: committed files equal a fresh generation and pass the contract validators."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from p1_data import mocks
from tbcore.paths import resolve_path
from tbcore.validators import (validate_c01_splits, validate_c02_external, validate_c05_lung_roi,
                               validate_c06_coco)

ROOT = Path(__file__).resolve().parent.parent
MOCK = ROOT / "mock"


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    out = tmp_path_factory.mktemp("mocks")
    return out, mocks.generate(out)


def test_committed_mocks_equal_a_fresh_generation(fresh):
    out, written = fresh
    for rel in written:
        committed, regenerated = MOCK / rel, out / rel
        assert committed.is_file(), f"missing committed mock {rel}; run python -m p1_data.mocks"
        if rel.endswith(".parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(committed), pd.read_parquet(regenerated))
        elif rel.endswith(".png"):
            assert np.array_equal(np.asarray(Image.open(committed)), np.asarray(Image.open(regenerated)))
        else:
            assert committed.read_bytes().replace(b"\r\n", b"\n") == regenerated.read_bytes(), rel


def test_no_extra_files_under_mock_data(fresh):
    _out, written = fresh
    on_disk = {p.relative_to(MOCK).as_posix() for p in (MOCK / "data").rglob("*") if p.is_file()}
    assert on_disk == set(written)


def test_mocks_pass_the_tbcore_validators():
    validate_c01_splits(MOCK / mocks.C01_PATH)
    validate_c02_external(MOCK / mocks.C02_PATH)
    validate_c05_lung_roi(MOCK / mocks.C05_PATH)
    for split in mocks.OPEN_SPLITS:
        for margin in mocks.MARGINS:
            validate_c06_coco(MOCK / mocks.c06_path(split, margin))


def test_c01_mock_rows_match_the_c01_json_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "contracts/schemas/c01_splits.schema.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(MOCK / mocks.C01_PATH, keep_default_na=False)
    for row in frame.to_dict("records"):
        row["active_tb_label"] = None if row["active_tb_label"] == "" else int(row["active_tb_label"])
        row["dup_of"] = row["dup_of"] or None
        row["has_boxes"] = row["has_boxes"] in (True, "True")
        jsonschema.validate(row, schema)
    assert set(frame["split"]) == {*mocks.OPEN_SPLITS, *mocks.SEALED_SPLITS, "excluded_duplicate"}


def test_every_mock_id_is_synthetic():
    ids = pd.concat([pd.read_csv(MOCK / mocks.C01_PATH)["image_id"],
                     pd.read_csv(MOCK / mocks.C02_PATH)["image_id"],
                     pd.read_parquet(MOCK / mocks.C05_PATH)["image_id"]])
    assert ids.str.startswith("mock_").all()


def test_c05_crops_are_half_open_and_fallback_rows_use_the_full_frame():
    roi = pd.read_parquet(MOCK / mocks.C05_PATH)
    assert set(roi["margin"]) == set(mocks.MARGINS)
    assert ((0 <= roi.crop_x0) & (roi.crop_x0 < roi.crop_x1) & (roi.crop_x1 <= 512)).all()
    assert ((0 <= roi.crop_y0) & (roi.crop_y0 < roi.crop_y1) & (roi.crop_y1 <= 512)).all()
    fallback = roi[roi.fallback_full]
    assert len(fallback) == len(mocks.MARGINS) and not fallback.sanity_pass.any()
    assert (fallback[["crop_x0", "crop_y0", "crop_x1", "crop_y1"]].values == [0, 0, 512, 512]).all()
    for path in roi["mask_path"].unique():
        assert (MOCK / path).is_file()


def test_c06_boxes_lie_inside_their_crop():
    for split in mocks.OPEN_SPLITS:
        for margin in mocks.MARGINS:
            doc = json.loads((MOCK / mocks.c06_path(split, margin)).read_text(encoding="utf-8"))
            sizes = {img["id"]: (img["width"], img["height"]) for img in doc["images"]}
            assert doc["categories"] == [{"id": 1, "name": "tb_lesion"}]
            for ann in doc["annotations"]:
                x, y, w, h = ann["bbox"]
                width, height = sizes[ann["image_id"]]
                assert ann["category_id"] == 1 and w > 0 and h > 0
                assert 0 <= x and 0 <= y and x + w <= width and y + h <= height


def test_tb_mock_redirects_contract_paths_to_the_mocks(monkeypatch):
    monkeypatch.setenv("TB_MOCK", "1")
    assert resolve_path(mocks.C01_PATH) == MOCK / mocks.C01_PATH
    monkeypatch.setenv("TB_MOCK", "0")
    assert resolve_path(mocks.C01_PATH) == ROOT / mocks.C01_PATH
