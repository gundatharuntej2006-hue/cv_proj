"""p1_data.handoff on a synthetic release (generated images, stub segmenter): the train+development
extract each Kaggle part uploads, with the P1 index, the detector index and the folder hash manifest."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

from p1_data import handoff, make_masks, release
from p1_data.store import file_sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_synthetic_tree import IMAGES, build_release  # noqa: E402

DETECTOR_KEYS = {"c01", "c04", "c04.clahe", "c05", "c06.train.full", "c06.development.full", "c06.train.m0.10",
                 "c06.development.m0.10"}


def leaked(text: str) -> set[str]:
    return {i for i in IMAGES if re.search(rf"(?<![A-Za-z0-9_-]){i}(?![A-Za-z0-9_-])", text)}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("handoff") / "proj"
    build_release(root)
    return root


def _extract(root: Path, out: Path, *extra: str) -> int:
    return handoff.main(["--index", str(root / "data/releases/tbx11k-r1.json"), "--data-root", str(root),
                         "--out", str(out), *extra])


def test_extract_passes_p1_handoff_verify_and_the_p3_data_gate(built, tmp_path, capsys):
    out = tmp_path / "extract"
    assert _extract(built, out) == 0
    printed = capsys.readouterr()
    index_path = out / "data/releases/tbx11k-r1-handoff.json"
    assert release.main(["verify", "--index", str(index_path), "--data-root", str(out), "--handoff", "--deep"]) == 0
    printed_verify = capsys.readouterr()
    assert not leaked(printed.out + printed.err + printed_verify.out + printed_verify.err)

    index = json.loads(index_path.read_text(encoding="utf-8"))
    detector = json.loads((out / release.DETECTOR_INDEX).read_text(encoding="utf-8"))
    assert detector["format"] == "tbx11k_release_v1" and set(detector["files"]) == DETECTOR_KEYS
    for key, item in detector["files"].items():
        assert item["sha256"] == file_sha256(out / item["path"]) == index["files"][key]["sha256"], key
    c04 = next(e for e in index["entries"] if e["contract"] == "C04" and "variant" not in e)
    assert detector["files"]["c04"]["pixel_digest"] == {"value": c04["pixel_digest"]["value"]}
    assert index["detector_index"]["sha256"] == file_sha256(out / release.DETECTOR_INDEX)

    # only train/development rows, and the CLAHE columns P2/P3 read
    c01 = pd.read_csv(out / index["files"]["c01"]["path"], dtype=str)
    assert set(c01.split) == {"train", "development"}
    manifest = pd.read_parquet(out / index["files"]["c04"]["path"])
    assert set(manifest.image_id) == set(c01.image_id)
    assert manifest.sha256_img512_clahe.map(lambda d: bool(re.fullmatch(r"[0-9a-f]{64}", d))).all()
    names = {p.stem for p in out.rglob("*.png")}
    full = pd.read_csv(built / "data/splits/tbx11k_splits_v1.csv", dtype=str)
    outside = set(full.image_id[~full.split.isin(["train", "development"])])
    assert len(outside) == 5 and names == set(c01.image_id) and not names & outside
    report = json.loads((out / index["entries"][0]["validation_report"]["path"]).read_text(encoding="utf-8"))
    assert report["all_pass"] and report["source"]["c01_sha256"] == file_sha256(built / "data/splits/tbx11k_splits_v1.csv")

    # folder manifest covers every other file, and its SHA is the one printed
    folder = json.loads((out / handoff.FOLDER_MANIFEST).read_text(encoding="utf-8"))
    files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {handoff.FOLDER_MANIFEST}
    assert set(folder["files"]) == files
    assert file_sha256(out / handoff.FOLDER_MANIFEST) in printed.out
    assert file_sha256(out / release.DETECTOR_INDEX) in printed.out

    pytest.importorskip("pyarrow")
    from p3_det.data.config import DataPaths, ReleaseIndex
    from p3_det.data.extract_gate import verify_extract
    paths = DataPaths(out, release=ReleaseIndex.load(out / release.DETECTOR_INDEX))
    for clahe in (False, True):
        gate = verify_extract(paths, clahe=clahe)
        assert gate["pixel_digest_matches_index"] is True and gate["counts"]["c01_train_development"] == len(c01)


def test_rebuild_is_byte_identical_and_out_must_be_new(built, tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    assert _extract(built, a) == 0 and _extract(built, b) == 0
    assert file_sha256(a / handoff.FOLDER_MANIFEST) == file_sha256(b / handoff.FOLDER_MANIFEST)
    assert _extract(built, a) == 2                      # never written over an existing extract
    assert not list(tmp_path.glob(".a.staging-*"))


def test_verify_catches_an_edited_detector_index(built, tmp_path):
    out = tmp_path / "extract"
    assert _extract(built, out) == 0
    path = out / release.DETECTOR_INDEX
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["files"]["c04"]["pixel_digest"] = {"value": "0" * 64}
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = release.verify_index(json.loads((out / "data/releases/tbx11k-r1-handoff.json").read_text("utf-8")), out)
    failed = {c["check"] for c in result["checks"] if not c["pass"]}
    assert failed == {"detector index SHA-256 matches",
                      "detector index (tbx11k_release_v1) is derived from this index's files"}


def test_include_calibration_is_not_a_detector_handoff(built, tmp_path):
    out = tmp_path / "extract"
    assert _extract(built, out, "--include-calibration") == 0
    index_path = out / "data/releases/tbx11k-r1-handoff.json"
    assert not (out / release.DETECTOR_INDEX).exists() and "detector_index" not in json.loads(index_path.read_text())
    c01 = pd.read_csv(out / "data/splits/tbx11k_splits_v1.csv", dtype=str)
    assert set(c01.split) == {"train", "development", "calibration"}
    assert release.main(["verify", "--index", str(index_path), "--data-root", str(out)]) == 0
    assert release.main(["verify", "--index", str(index_path), "--data-root", str(out), "--handoff"]) == 1


def test_refuses_a_release_that_does_not_verify(built, tmp_path):
    work = tmp_path / "copy"
    shutil.copytree(built, work)
    crop = work / "data/boxes/v1/coco_train_full.json"
    crop.write_bytes(crop.read_bytes() + b" ")
    assert _extract(work, tmp_path / "extract") == 1
    assert not (tmp_path / "extract").exists()


def test_a_missing_source_png_is_counted_and_never_named(built, tmp_path, capsys):
    work = tmp_path / "copy"
    shutil.copytree(built, work)
    c04 = pd.read_parquet(work / "data/processed/v1/manifest.parquet")
    row = c04[(c04.split == "train") & (c04.decode_status == "ok")].iloc[0]
    (work / row.path_img512).unlink()
    assert _extract(work, tmp_path / "extract") == 1
    printed = capsys.readouterr()
    assert "1 C04 image files are missing or unreadable" in printed.err
    assert not leaked(printed.out + printed.err) and ".png" not in printed.err
    assert not (tmp_path / "extract").exists()


def test_an_os_error_prints_only_its_type(built, tmp_path, capsys, monkeypatch):
    def fail(*args, **kwargs):
        raise PermissionError(13, "denied", str(built / "data/processed/v1/tbx11k/img512/h1.png"))

    monkeypatch.setattr(handoff, "build_extract", fail)
    assert _extract(built, tmp_path / "extract") == 1
    printed = capsys.readouterr()
    assert printed.err.strip() == "not written: PermissionError" and not leaked(printed.err)


def _link_dir(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target.resolve(), target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            pytest.skip("this account cannot create symlinks")
        import _winapi

        _winapi.CreateJunction(str(target.resolve()), str(link))


def test_folder_manifest_refuses_a_symlink_or_junction(tmp_path):
    folder, outside = tmp_path / "folder", tmp_path / "outside"
    (folder / "data").mkdir(parents=True)
    outside.mkdir()
    (outside / "x.png").write_bytes(b"x")
    (folder / "data/a.txt").write_text("a")
    assert set(json.loads(handoff.folder_manifest(folder, {}))["files"]) == {"data/a.txt"}
    _link_dir(folder / "data/linked", outside)
    with pytest.raises(handoff.HandoffError, match="1 symlinks or junctions"):
        handoff.folder_manifest(folder, {})


def test_verify_checks_an_attached_folder_file_by_file(built, tmp_path, capsys):
    out = tmp_path / "extract"
    assert _extract(built, out) == 0
    capsys.readouterr()
    sha = file_sha256(out / handoff.FOLDER_MANIFEST)
    n_files = len(json.loads((out / handoff.FOLDER_MANIFEST).read_text(encoding="utf-8"))["files"])
    assert handoff.main(["verify", str(out)]) == 0
    printed = capsys.readouterr().out
    assert sha in printed and f"{n_files} files match" in printed

    png = next(out.rglob("*.png"))
    png.write_bytes(png.read_bytes() + b"\0")                          # changed
    (png.parent / "extra.png").write_bytes(b"x")                       # not listed
    next(p for p in out.rglob("*.png") if p not in (png, png.parent / "extra.png")).unlink()   # missing
    assert handoff.main(["verify", str(out)]) == 1
    printed = capsys.readouterr()
    text = printed.out + printed.err
    assert "1 changed" in text and "1 missing" in text and "1 not listed" in text
    assert not leaked(text) and ".png" not in text and sha in text

    (png.parent / "extra.png").unlink()
    _link_dir(out / "data/linked", tmp_path)
    assert handoff.main(["verify", str(out)]) == 1
    assert "symlinks or junctions" in capsys.readouterr().err


def test_make_masks_version_writes_beside_its_store(built):
    assert (built / "data/processed/v1/lung_masks.parquet").is_file()
    assert not (built / "data/processed/v0").exists()
    rows = pd.read_parquet(built / "data/processed/v1/lung_masks.parquet")
    assert rows.mask_path.str.startswith("data/processed/v1/tbx11k/masks/").all()
    assert make_masks.mask_rel_path("tbx11k", "x") == "data/processed/v0/tbx11k/masks/x.png"   # default unchanged
    report = json.loads((built / "artifacts/p1/c05_masks_v1_validation.json").read_text(encoding="utf-8"))
    assert report["all_pass"] and report["mask_manifest_file"] == "data/processed/v1/lung_masks.parquet"
    with pytest.raises(SystemExit):                    # another version must name its C01
        make_masks.main(["--project-root", str(built), "--version", "v1", "--c04-pixel-digest", "0" * 64])


@pytest.mark.parametrize("body", ["[]", "null", '"text"', "{not json"])
def test_verify_refuses_a_malformed_folder_manifest_without_a_traceback(tmp_path, capsys, body):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/a.txt").write_text("a")
    (tmp_path / handoff.FOLDER_MANIFEST).write_text(body, encoding="utf-8")
    assert handoff.main(["verify", str(tmp_path)]) == 1
    assert capsys.readouterr().err.startswith("not verified: ")


@pytest.mark.parametrize("tamper", ["extra", "changed", "missing"])
def test_verify_fails_on_each_single_folder_difference(built, tmp_path, capsys, tamper):
    out = tmp_path / "extract"
    assert _extract(built, out) == 0
    png = next(out.rglob("*.png"))
    if tamper == "extra":
        (png.parent / "extra.png").write_bytes(png.read_bytes())       # a copy of a listed file
    elif tamper == "changed":
        png.write_bytes(png.read_bytes()[:-1] + bytes([png.read_bytes()[-1] ^ 1]))   # same size
    else:
        png.unlink()
    capsys.readouterr()
    assert handoff.main(["verify", str(out)]) == 1
    printed = capsys.readouterr()
    assert "does NOT match" in printed.err and not leaked(printed.out + printed.err)


def test_verify_refuses_a_manifest_that_lists_no_files(tmp_path, capsys):
    (tmp_path / handoff.FOLDER_MANIFEST).write_text(
        json.dumps({"format": handoff.FOLDER_MANIFEST_FORMAT, "files": {}}), encoding="utf-8")
    assert handoff.main(["verify", str(tmp_path)]) == 1
    assert capsys.readouterr().err.startswith("not verified: ")


def test_a_changed_source_png_is_counted_and_nothing_is_published(built, tmp_path, capsys):
    work = tmp_path / "copy"
    shutil.copytree(built, work)
    c04 = pd.read_parquet(work / "data/processed/v1/manifest.parquet")
    row = c04[(c04.split == "development") & (c04.decode_status == "ok")].iloc[0]
    png = work / row.path_img512
    data = png.read_bytes()
    png.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))                  # same size, other bytes
    assert _extract(work, tmp_path / "extract") == 1
    printed = capsys.readouterr()
    assert "1 C04 image files differ from their sha256_img512" in printed.err
    assert not leaked(printed.out + printed.err) and ".png" not in printed.err
    assert not (tmp_path / "extract").exists() and not list(tmp_path.glob(".extract.staging-*"))


@pytest.mark.parametrize("rel", [r"data\processed\v1\h1.png", "../h1.png", "C:/h1.png"])
def test_copy_images_counts_a_bad_png_path_without_naming_it(tmp_path, rel):
    rows = pd.DataFrame({"decode_status": ["ok"], "path_img512": [rel], "sha256_img512": ["0" * 64]})
    with pytest.raises(handoff.HandoffError) as caught:
        handoff._copy_images(rows, tmp_path / "root", tmp_path / "out")
    assert "1 C04 image files are missing or unreadable" in str(caught.value)
    assert not leaked(str(caught.value))


def test_make_masks_c04_image_errors_do_not_name_the_file(tmp_path):
    png = tmp_path / "img512" / "secret-id-1.png"
    png.parent.mkdir()
    png.write_bytes(b"not the stored bytes")
    with pytest.raises(ValueError) as caught:
        make_masks.read_c04_image(tmp_path, "img512/secret-id-1.png", "0" * 64)
    assert "secret-id-1" not in str(caught.value)
    from PIL import Image
    Image.new("L", (8, 8)).save(png)
    with pytest.raises(ValueError) as caught:
        make_masks.read_c04_image(tmp_path, "img512/secret-id-1.png", file_sha256(png))
    assert "uint8[512,512]" in str(caught.value) and "secret-id-1" not in str(caught.value)


def _documented(pattern: str) -> list[str]:
    """The tokens of the one documented command matching ``pattern`` (docs/p1_c01_v1_build.md)."""
    doc = (Path(__file__).resolve().parents[1] / "docs/p1_c01_v1_build.md").read_text(encoding="utf-8")
    commands = [" ".join(part.strip().rstrip("\\").strip() for part in block.splitlines())
                for block in re.findall(r"```\n(.*?)```", doc, flags=re.S)]
    found = [c for c in commands if re.search(pattern, c)]
    assert len(found) == 1, found
    return found[0].split()


def test_documented_recipient_verify_runs_from_another_folder(built, tmp_path, monkeypatch, capsys):
    out = tmp_path / "my extract"                                 # a space, as on many Windows paths
    assert _extract(built, out) == 0
    tokens = _documented(r"release verify .*-handoff\.json")
    assert tokens[:3] == ["python", "-m", "p1_data.release"]
    argv = [t.replace("<extract>", str(out)).replace("<id>", "tbx11k-r1") for t in tokens[3:]]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    capsys.readouterr()
    assert release.main(argv) == 0
    assert "ALL PASS" in capsys.readouterr().out

    # the old documented form (index path relative to --data-root) is refused with a clear message
    old = ["verify", "--index", "data/releases/tbx11k-r1-handoff.json", "--data-root", str(out)]
    assert release.main(old) == 1
    assert "--index is a path from the current folder" in capsys.readouterr().err


def test_documented_release_verify_commands_name_the_index_under_the_data_root():
    for pattern in (r"release verify .*--report", r"release verify .*--expect C01="):
        command = " ".join(_documented(pattern))
        assert "--index <data root>/data/releases/<id>.json --data-root <data root>" in command, command


def test_calibration_and_sealed_rows_in_the_source_never_reach_the_extract(built, tmp_path, capsys):
    """A release whose C05 has calibration rows, with a calibration C06 file and a sealed image inside
    the train C06 file: the extract drops all of them (and the extract's own scope check passes)."""
    work = tmp_path / "copy"
    shutil.copytree(built, work)
    source = json.loads((work / "data/releases/tbx11k-r1.json").read_text(encoding="utf-8"))
    c05_path = work / "data/processed/v1/lung_roi.parquet"
    c05 = pd.read_parquet(c05_path)
    c05 = pd.concat([c05, c05.iloc[[0]].assign(image_id="h4")], ignore_index=True)
    c05.to_parquet(c05_path, index=False)
    train = json.loads((work / "data/boxes/v1/coco_train_full.json").read_text(encoding="utf-8"))
    sealed_image = {**train["images"][0], "id": 99, "file_name": "tb6"}            # internal_test
    sealed_box = {**train["annotations"][0], "id": 99, "image_id": 99}
    (work / "data/boxes/v1/coco_train_full.json").write_text(json.dumps(
        {**train, "images": [*train["images"], sealed_image], "annotations": [*train["annotations"], sealed_box]}),
        encoding="utf-8")
    (work / "data/boxes/v1/coco_calibration_full.json").write_text(json.dumps(
        {**train, "images": [{**sealed_image, "file_name": "tb5"}], "annotations": [sealed_box]}), encoding="utf-8")

    entries = []
    for e in source["entries"]:
        item = {k: e[k] for k in ("contract", "path", "version", "split", "margin", "variant", "decisions")
                if e.get(k) is not None}
        item["built_from"] = handoff._built_from(e)
        if e["contract"] == "C04":
            item["pixel_digest"] = "compute"
        if e.get("validation_report"):
            item["validation_report"] = e["validation_report"]["path"]
        entries.append(item)
    entries.append({"contract": "C06", "path": "data/boxes/v1/coco_calibration_full.json", "version": "v1",
                    "split": "calibration", "margin": "full", "built_from": ["C01", "C04"]})
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({"release_id": "tbx11k-r2", "limitations": source.get("limitations", []),
                                     "entries": entries}), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(work)]) == 0

    out = tmp_path / "extract"
    assert handoff.main(["--index", str(work / "data/releases/tbx11k-r2.json"), "--data-root", str(work),
                         "--out", str(out)]) == 0
    sealed = {"h4", "tb5", "h5", "tb6"}                       # calibration and internal_test
    for path in out.rglob("*"):
        if path.is_file() and path.suffix != ".png":
            text = path.read_bytes().decode("utf-8", errors="replace")
            assert not leaked(text) & sealed, path.name
    assert not (out / "data/boxes/v1/coco_calibration_full.json").exists()
    assert not {p.stem for p in out.rglob("*.png")} & sealed
    kept_train = json.loads((out / "data/boxes/v1/coco_train_full.json").read_text(encoding="utf-8"))
    assert len(kept_train["images"]) == len(train["images"])
    assert len(kept_train["annotations"]) == len(train["annotations"])
    assert set(pd.read_parquet(out / "data/processed/v1/lung_roi.parquet").image_id) == set(
        pd.read_parquet(built / "data/processed/v1/lung_roi.parquet").image_id)
    printed = capsys.readouterr()
    assert not leaked(printed.out + printed.err) & sealed


def test_the_extract_is_scope_checked_before_it_is_published(built, tmp_path, monkeypatch):
    calls = []

    def failing_scope(index, root):
        calls.append(index["release_id"])
        return [("handoff: stand-in scope failure", False, {})]

    monkeypatch.setattr(release, "handoff_scope", failing_scope)
    with pytest.raises(handoff.HandoffError, match="does not verify"):
        handoff.build_extract(built / "data/releases/tbx11k-r1.json", built, tmp_path / "extract")
    assert calls == ["tbx11k-r1-handoff"]
    assert not (tmp_path / "extract").exists() and not list(tmp_path.glob(".extract.staging-*"))


def test_folder_manifest_refuses_a_junction_without_os_path_isjunction(tmp_path, monkeypatch):
    """Python 3.11 has no os.path.isjunction; the manifest must still refuse a junction."""
    if sys.platform != "win32":
        pytest.skip("junctions are Windows only")
    import _winapi

    folder, outside = tmp_path / "folder", tmp_path / "outside"
    (folder / "data").mkdir(parents=True)
    outside.mkdir()
    (outside / "x.png").write_bytes(b"x")
    _winapi.CreateJunction(str(outside.resolve()), str(folder / "data/linked"))
    monkeypatch.delattr(os.path, "isjunction", raising=False)
    with pytest.raises(handoff.HandoffError, match="1 symlinks or junctions"):
        handoff.folder_manifest(folder, {})
