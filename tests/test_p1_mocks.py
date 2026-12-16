"""P1-03 mocks: committed files equal a fresh generation and pass the contract validators."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from p1_data import mocks, store
from tbcore.paths import resolve_path
from tbcore.validators import (validate_c01_splits, validate_c02_external, validate_c05_lung_roi,
                               validate_c06_coco)

ROOT = Path(__file__).resolve().parent.parent
MOCK = ROOT / "mock"


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    out = tmp_path_factory.mktemp("mocks")
    return out, mocks.generate(out)


def _without_file_hashes(index: dict) -> dict:
    """The index minus values that depend on PNG/Parquet encoder versions."""
    index = json.loads(json.dumps(index))
    for item in index["entries"]:
        item.pop("sha256")
        for source in item["built_from"]:
            source.pop("sha256")
        if item["contract"] == "C04":
            item.pop("content_sha256")  # covers sha256_img512, i.e. PNG bytes
    return index


def test_committed_mocks_equal_a_fresh_generation(fresh):
    out, written = fresh
    for rel in written:
        committed, regenerated = MOCK / rel, out / rel
        assert committed.is_file(), f"missing committed mock {rel}; run python -m p1_data.mocks"
        if rel == mocks.C04_PATH:  # PNG hashes depend on the zlib build; checked separately
            drop = ["src_sha256", "sha256_img512"]
            pd.testing.assert_frame_equal(pd.read_parquet(committed).drop(columns=drop),
                                          pd.read_parquet(regenerated).drop(columns=drop))
        elif rel == mocks.RELEASE_PATH:
            assert _without_file_hashes(json.loads(committed.read_text(encoding="utf-8"))) == \
                _without_file_hashes(json.loads(regenerated.read_text(encoding="utf-8")))
        elif rel.endswith(".parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(committed), pd.read_parquet(regenerated))
        elif rel.endswith(".png"):
            assert np.array_equal(np.asarray(Image.open(committed)), np.asarray(Image.open(regenerated)))
        else:
            assert committed.read_bytes().replace(b"\r\n", b"\n") == regenerated.read_bytes(), rel


def test_no_extra_files_under_mock_data(fresh):
    _out, written = fresh
    on_disk = {p.relative_to(MOCK).as_posix() for p in (MOCK / "data").rglob("*") if p.is_file()}
    on_disk.discard("data/splits/ood_heldout_v1.csv")   # P2's C03 mock (scripts/p2_02_make_mocks.py)
    assert on_disk == set(written)


def test_mocks_pass_the_tbcore_validators():
    validate_c01_splits(MOCK / mocks.C01_PATH)
    validate_c02_external(MOCK / mocks.C02_PATH)
    validate_c05_lung_roi(MOCK / mocks.C05_PATH)
    for split in mocks.OPEN_SPLITS:
        validate_c06_coco(MOCK / mocks.c06_full_path(split))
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
                     pd.read_parquet(MOCK / mocks.C04_PATH)["image_id"],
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _c01() -> pd.DataFrame:
    return pd.read_csv(MOCK / mocks.C01_PATH, keep_default_na=False)


def test_c04_mock_follows_the_draft_schema_and_its_hashes_match_the_pngs():
    manifest = pd.read_parquet(MOCK / mocks.C04_PATH)
    assert list(manifest.columns) == store.COLUMNS
    store.conform(manifest)
    c01 = _c01()
    held = c01[c01["split"] != "excluded_duplicate"].set_index("image_id")
    assert sorted(manifest["image_id"]) == sorted(held.index)
    for row in manifest.itertuples(index=False):
        assert row.split == held.loc[row.image_id, "split"]
        assert row.src_rel_path == held.loc[row.image_id, "rel_path"]
        png = MOCK / row.path_img512
        assert row.sha256_img512 == _sha256(png)
        assert store.png_chunk_types(png.read_bytes()) == [b"IHDR", b"IDAT", b"IEND"]
        image = Image.open(png)
        assert image.mode == "L" and image.size == (512, 512)


def test_full_image_c06_keeps_every_box_in_the_512_frame():
    c01 = _c01()
    for split in mocks.OPEN_SPLITS:
        doc = json.loads((MOCK / mocks.c06_full_path(split)).read_text(encoding="utf-8"))
        rows = c01[(c01["split"] == split) & (c01["tb_label"].astype(int) >= 0)]
        assert sorted(img["file_name"] for img in doc["images"]) == sorted(rows["image_id"])
        assert all(img["crop_box"] == [0, 0, 512, 512] for img in doc["images"])
        names = {img["id"]: img["file_name"] for img in doc["images"]}
        counts = dict.fromkeys(names.values(), 0)
        for ann in doc["annotations"]:
            x, y, w, h = ann["bbox"]
            assert ann["orig_bbox_512"] == ann["bbox"] and ann["area"] == w * h
            assert 0 <= x and 0 <= y and w > 0 and h > 0 and x + w <= 512 and y + h <= 512
            assert ann["tb_subtype"] in ("active", "latent")
            counts[names[ann["image_id"]]] += 1
        assert counts == dict(zip(rows["image_id"], rows["n_boxes"].astype(int)))


def test_cropped_c06_visible_frac_is_the_clipped_share_of_the_original_box():
    for split in mocks.OPEN_SPLITS:
        for margin in mocks.MARGINS:
            doc = json.loads((MOCK / mocks.c06_path(split, margin)).read_text(encoding="utf-8"))
            for ann in doc["annotations"]:
                _x, _y, ow, oh = ann["orig_bbox_512"]
                assert 0 < ann["visible_frac"] <= 1
                assert ann["visible_frac"] == pytest.approx(ann["area"] / (ow * oh))


def test_release_index_describes_the_committed_files():
    release_id = (MOCK / mocks.CURRENT_PATH).read_text(encoding="ascii").strip()
    index = json.loads((MOCK / f"{mocks.RELEASE_DIR}/{release_id}.json").read_text(encoding="utf-8"))
    assert index["release_id"] == release_id and index["mock"] is True
    assert index["status"] == "provisional" and index["approved_by"] == []
    by_path = {item["path"]: item for item in index["entries"]}
    assert len(by_path) == len(index["entries"])
    for path, item in by_path.items():
        assert not Path(path).is_absolute() and ".." not in Path(path).parts
        assert item["sha256"] == _sha256(MOCK / path), path
    sha = {item["contract"]: item["sha256"] for item in index["entries"] if item["contract"] != "C06"}
    for item in index["entries"]:
        for source in item["built_from"]:
            assert source["sha256"] == sha[source["contract"]]
    images = {row.image_id: np.asarray(Image.open(MOCK / row.path_img512))
              for row in pd.read_parquet(MOCK / mocks.C04_PATH).itertuples(index=False)}
    digest = store.pixel_digest({i: store.pixel_sha256(a) for i, a in images.items()})
    c04 = next(item for item in index["entries"] if item["contract"] == "C04")
    assert c04["pixel_digest"] == {"value": digest}
    assert c04["content_sha256"] == store.manifest_content_sha256(pd.read_parquet(MOCK / mocks.C04_PATH))


def test_release_index_lookup_by_contract_split_and_margin_is_unique():
    index = json.loads((MOCK / mocks.RELEASE_PATH).read_text(encoding="utf-8"))
    keys = [(item["contract"], item["split"], item["margin"]) for item in index["entries"]]
    assert len(keys) == len(set(keys))
    assert ("C06", "development", "full") in keys and ("C06", "development", 0.1) in keys
    for contract in ("C01", "C04", "C05"):
        assert (contract, None, None) in keys
