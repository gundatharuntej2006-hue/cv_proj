"""P1-06a tests: C04 v0 image store writer and validator (draft schema, img512 only)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, PngImagePlugin

from p1_data import make_store
from p1_data.store import (C04_DRAFT_SCHEMA, COLUMNS, build_store, conform, manifest_content_sha256,
                           png_chunk_types, validate_store, write_manifest)
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_p1_ingest import ALL_IDENTIFIERS, write_dicom  # noqa: E402  (reuse DICOM+PHI fixture)


def _check(report: dict, name: str) -> bool:
    return next(c["pass"] for c in report["checks"] if c["check"].startswith(name))


@pytest.fixture()
def fixture(tmp_path: Path):
    raw, project = tmp_path / "raw", tmp_path / "proj"
    (raw / "imgs").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i, split in enumerate(["train", "train", "development", "calibration", "internal_test"]):
        rel = f"imgs/h{i:04d}.png"
        mode = "RGB" if i == 1 else "L"  # one colour source must still yield grayscale
        shape = (300 + i, 280, 3) if mode == "RGB" else (300 + i, 280)
        Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8), mode).save(raw / rel)
        rows.append({"image_id": f"h{i:04d}", "rel_path": rel, "split": split})
    c01 = pd.DataFrame(rows)
    return raw, project, c01


def test_schema_is_draft_and_omits_clahe():
    from p1_data import store
    assert "DRAFT" in store.SCHEMA_STATUS and "PENDING" in store.SCHEMA_STATUS
    assert "path_img512_clahe" not in C04_DRAFT_SCHEMA
    assert {"split", "src_rel_path", "src_sha256"} <= set(C04_DRAFT_SCHEMA)
    assert all(spec[1] for spec in C04_DRAFT_SCHEMA.values())


def test_shared_contract_files_untouched():
    """The draft must not be published as a shared contract without all-team approval."""
    root = Path(__file__).resolve().parents[1]
    assert not any("c04" in p.name.lower() or "image_store" in p.name.lower()
                   for p in (root / "contracts").iterdir())
    assert "C04" not in (root / "src/tbcore/schemas.py").read_text(encoding="utf-8")


def test_build_and_validate_happy_path(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    assert list(manifest.columns) == COLUMNS and len(manifest) == len(c01)
    assert manifest.split.tolist() == c01.split.tolist()
    assert manifest.path_img512.iloc[0] == "data/processed/v0/tbx11k/img512/h0000.png"
    assert not manifest.path_img512.str.contains("/v1/").any()
    report = validate_store(manifest, c01, raw_root=raw, project_root=project, rerun=True)
    assert report["all_pass"], [c for c in report["checks"] if not c["pass"]]
    for path in manifest.path_img512:
        with Image.open(project / path) as image:
            assert image.mode == "L" and image.size == (512, 512)
            assert np.asarray(image).dtype == np.uint8


def test_rebuild_is_byte_identical(fixture):
    raw, project, c01 = fixture
    first = build_store(c01, raw_root=raw, project_root=project)
    second = build_store(c01, raw_root=raw, project_root=project)
    assert manifest_content_sha256(first) == manifest_content_sha256(second)
    pd.testing.assert_frame_equal(first, second)


def test_parquet_roundtrip_preserves_schema(fixture, tmp_path):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    write_manifest(manifest, tmp_path / "m.parquet")
    back = pd.read_parquet(tmp_path / "m.parquet")
    assert _check(validate_store(conform(back), c01, raw_root=raw, project_root=project), "dtypes match")
    assert manifest_content_sha256(back) == manifest_content_sha256(manifest)


def test_missing_and_extra_rows_detected(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    assert not _check(validate_store(manifest.iloc[1:], c01, raw_root=raw, project_root=project),
                      "exactly one manifest row")
    doubled = pd.concat([manifest, manifest.iloc[:1]], ignore_index=True)
    report = validate_store(doubled, c01, raw_root=raw, project_root=project)
    assert not _check(report, "image_id unique") and not _check(report, "exactly one manifest row")


def test_split_mismatch_detected(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    manifest.loc[0, "split"] = "internal_test"
    assert not _check(validate_store(manifest, c01, raw_root=raw, project_root=project), "split equals C01")


def test_store_version_must_be_consistent_and_allowed(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    assert manifest.store_version.eq("v0").all()
    manifest.loc[0, "store_version"] = "v1"
    report = validate_store(manifest, c01, raw_root=raw, project_root=project)
    assert not _check(report, "store_version identical") and not _check(report, "enumerations valid")


def test_tampered_output_and_source_detected(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    Image.fromarray(np.zeros((512, 512), np.uint8)).save(project / manifest.path_img512[0])
    (raw / c01.rel_path[1]).write_bytes((raw / c01.rel_path[1]).read_bytes() + b"x")
    report = validate_store(manifest, c01, raw_root=raw, project_root=project)
    assert not _check(report, "outputs exist, hash matches")
    assert not _check(report, "source files present")


def test_png_metadata_chunk_detected(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    target = project / manifest.path_img512[0]
    info = PngImagePlugin.PngInfo()
    info.add_text("PatientName", "DOE^JOHN")
    Image.open(target).save(target, pnginfo=info)
    from p1_data.store import file_sha256
    manifest.loc[0, "sha256_img512"] = file_sha256(target)
    assert b"tEXt" in png_chunk_types(target.read_bytes())
    report = validate_store(manifest, c01, raw_root=raw, project_root=project)
    assert not _check(report, "PNG outputs carry no metadata")


def test_orphan_png_detected(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    Image.fromarray(np.zeros((512, 512), np.uint8)).save(
        project / "data/processed/v0/tbx11k/img512/stale.png")
    assert not _check(validate_store(manifest, c01, raw_root=raw, project_root=project), "no orphan PNGs")


def test_unreadable_source_recorded_not_fabricated(fixture):
    raw, project, c01 = fixture
    (raw / c01.rel_path[2]).write_bytes(b"not an image")
    manifest = build_store(c01, raw_root=raw, project_root=project)
    row = manifest.iloc[2]
    assert row.decode_status == "unreadable" and row.path_img512 == "" and row.sha256_img512 == ""
    assert row.orig_h == 0 and row.error_msg
    assert not (project / "data/processed/v0/tbx11k/img512/h0002.png").exists()
    report = validate_store(manifest, c01, raw_root=raw, project_root=project)
    assert not _check(report, "all images decoded")
    assert _check(report, "unreadable rows")


def test_dicom_phi_not_retained(tmp_path):
    raw, project = tmp_path / "raw", tmp_path / "proj"
    raw.mkdir()
    write_dicom(raw / "d1.dcm")
    c01 = pd.DataFrame([{"image_id": "d1", "rel_path": "d1.dcm", "split": "train"}])
    manifest = build_store(c01, raw_root=raw, project_root=project)
    assert manifest.src_format[0] == "dicom" and manifest.phi_tags_removed[0] > 0
    data = (project / manifest.path_img512[0]).read_bytes()
    assert set(png_chunk_types(data)) <= {b"IHDR", b"IDAT", b"IEND"}
    text = manifest.to_csv(index=False)
    for identifier in ALL_IDENTIFIERS:
        assert identifier.encode() not in data and identifier not in text
    assert validate_store(manifest, c01, raw_root=raw, project_root=project)["all_pass"]


def test_path_traversal_rejected(fixture):
    raw, project, c01 = fixture
    c01.loc[0, "rel_path"] = "../outside.png"
    with pytest.raises(ValueError):
        build_store(c01, raw_root=raw, project_root=project)
    c01.loc[0, ["rel_path", "image_id"]] = ["imgs/h0000.png", "../evil"]
    with pytest.raises(ValueError):
        build_store(c01, raw_root=raw, project_root=project)


def test_cli_writes_manifest_and_report(fixture, tmp_path):
    raw, project, c01 = fixture
    c01_path = tmp_path / "c01.csv"
    c01.to_csv(c01_path, index=False)
    report = tmp_path / "report.json"
    code = make_store.main(["--raw-root", str(raw), "--c01", str(c01_path), "--project-root", str(project),
                            "--report", str(report), "--rerun-check"])
    assert code == 0 and (project / "data/processed/v0/manifest.parquet").is_file()
    assert '"schema_status": "DRAFT / PENDING ALL-TEAM APPROVAL"' in report.read_text(encoding="utf-8")


def test_processed_store_is_git_ignored():
    root = Path(__file__).resolve().parents[1]
    for path in ("data/processed/v0/manifest.parquet", "data/processed/v0/tbx11k/img512/h0.png"):
        result = subprocess.run(["git", "check-ignore", "-q", path], cwd=root)
        assert result.returncode == 0, path


# --------------------------------------------------------------------------- M4: raw-pixel hashes


def test_pixel_hashes_recorded_and_checked(fixture):
    from p1_data.store import pixel_digest, pixel_sha256, store_pixel_hashes
    raw, project, c01 = fixture
    hashes: dict[str, str] = {}
    manifest = build_store(c01, raw_root=raw, project_root=project, pixel_hashes=hashes)
    assert set(hashes) == set(manifest.image_id) and all(len(h) == 64 for h in hashes.values())
    assert list(manifest.columns) == COLUMNS  # draft schema unchanged: no pixel column added
    assert store_pixel_hashes(manifest, project) == hashes
    report = validate_store(manifest, c01, raw_root=raw, project_root=project,
                            expected_pixel_digest=pixel_digest(hashes))
    assert report["all_pass"] and report["pixel_digest"] == pixel_digest(hashes)
    with pytest.raises(ValueError):
        pixel_sha256(np.zeros((10, 10), np.uint8))


def test_pixel_digest_independent_of_png_encoding(fixture):
    from p1_data.store import pixel_digest, store_pixel_hashes
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    before = pixel_digest(store_pixel_hashes(manifest, project))
    target = project / manifest.path_img512[0]
    old_bytes = target.read_bytes()
    Image.open(target).save(target, format="PNG", optimize=True, compress_level=9)  # same pixels
    assert target.read_bytes() != old_bytes
    assert pixel_digest(store_pixel_hashes(manifest, project)) == before


def test_pixel_digest_mismatch_detected(fixture):
    from p1_data.store import file_sha256, pixel_digest
    raw, project, c01 = fixture
    hashes: dict[str, str] = {}
    manifest = build_store(c01, raw_root=raw, project_root=project, pixel_hashes=hashes)
    target = project / manifest.path_img512[0]
    Image.fromarray(np.full((512, 512), 7, np.uint8)).save(target, format="PNG")
    manifest.loc[0, "sha256_img512"] = file_sha256(target)  # file hash consistent, pixels wrong
    report = validate_store(manifest, c01, raw_root=raw, project_root=project,
                            expected_pixel_digest=pixel_digest(hashes))
    assert not _check(report, "decoded PNG pixels match")


def test_validate_without_pixel_digest_is_backward_compatible(fixture):
    raw, project, c01 = fixture
    manifest = build_store(c01, raw_root=raw, project_root=project)
    # Same check set as before M4: 17 checks, 18 with the rerun check (as in the committed report).
    report = validate_store(manifest, c01, raw_root=raw, project_root=project)
    assert "pixel_digest" not in report and len(report["checks"]) == 17
    report = validate_store(manifest, c01, raw_root=raw, project_root=project, rerun=True)
    assert "pixel_digest" not in report and len(report["checks"]) == 18


# --------------------------------------------------------------------------- M5: atomic CLI


def _cli(raw, project, c01, tmp_path, *extra):
    c01_path = tmp_path / "c01.csv"
    c01.to_csv(c01_path, index=False)
    report = tmp_path / "reports" / "c04.json"
    code = make_store.main(["--raw-root", str(raw), "--c01", str(c01_path), "--project-root", str(project),
                            "--report", str(report), *extra])
    return code, report


def _no_staging(project):
    processed = project / "data" / "processed"
    return not processed.exists() or not [p for p in processed.iterdir() if p.name.startswith(".")]


def test_cli_created_then_unchanged_with_reproducibility(fixture, tmp_path):
    raw, project, c01 = fixture
    code, report = _cli(raw, project, c01, tmp_path, "--rerun-check")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert code == 0 and data["publish"] == "created" and data["all_pass"]
    assert data["pixel_digest"] and data["reproducibility"]["packages"]["pillow"]
    assert "zlib_pillow" in data["reproducibility"]
    assert _check(data, "persisted manifest re-reads") and _check(data, "decoded PNG pixels match")
    png = project / "data/processed/v0/tbx11k/img512/h0000.png"
    stamp = png.stat().st_mtime_ns
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 0 and json.loads(report.read_text(encoding="utf-8"))["publish"] == "unchanged"
    assert png.stat().st_mtime_ns == stamp and _no_staging(project)


def test_cli_validation_failure_touches_nothing(fixture, tmp_path):
    raw, project, c01 = fixture
    (raw / c01.rel_path[2]).write_bytes(b"not an image")
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 1 and not report.exists()
    assert not (project / "data/processed/v0").exists() and _no_staging(project)
    failed = json.loads((report.parent / "c04.FAILED.json").read_text(encoding="utf-8"))
    assert not failed["all_pass"] and failed["publish"].startswith("not published")


def test_cli_validation_failure_keeps_existing_store(fixture, tmp_path):
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    store_dir = project / "data/processed/v0"
    snapshot = {p.relative_to(store_dir): p.read_bytes() for p in store_dir.rglob("*") if p.is_file()}
    report_bytes = (tmp_path / "reports" / "c04.json").read_bytes()
    (raw / c01.rel_path[2]).write_bytes(b"not an image")
    assert _cli(raw, project, c01, tmp_path)[0] == 1
    assert {p.relative_to(store_dir): p.read_bytes() for p in store_dir.rglob("*") if p.is_file()} == snapshot
    assert (tmp_path / "reports" / "c04.json").read_bytes() == report_bytes and _no_staging(project)


def test_cli_refuses_different_store_without_force(fixture, tmp_path):
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    png = project / "data/processed/v0/tbx11k/img512/h0000.png"
    original = png.read_bytes()
    Image.fromarray(np.full((300, 280), 9, np.uint8)).save(raw / c01.rel_path[0])  # source changed
    assert _cli(raw, project, c01, tmp_path)[0] == 2
    assert png.read_bytes() == original and _no_staging(project)
    code, report = _cli(raw, project, c01, tmp_path, "--force")
    assert code == 0 and json.loads(report.read_text(encoding="utf-8"))["publish"] == "replaced"
    assert png.read_bytes() != original and _no_staging(project)
    assert not list((project / "data/processed").glob(".replaced-*"))


def test_cli_rejects_manifest_outside_store(fixture, tmp_path):
    raw, project, c01 = fixture
    with pytest.raises(SystemExit):
        _cli(raw, project, c01, tmp_path, "--manifest", "elsewhere/manifest.parquet")


def test_cli_rejects_manifest_path_escaping_store(fixture, tmp_path):
    raw, project, c01 = fixture
    with pytest.raises(SystemExit):
        _cli(raw, project, c01, tmp_path, "--manifest", "data/processed/v0/../../escape.parquet")


def test_force_replace_rolls_back_if_swap_fails(fixture, tmp_path, monkeypatch):
    """If moving the new store into place fails, the previous store is restored intact."""
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    store_dir = project / "data/processed/v0"
    snapshot = {p.relative_to(store_dir): p.read_bytes() for p in store_dir.rglob("*") if p.is_file()}
    Image.fromarray(np.full((300, 280), 9, np.uint8)).save(raw / c01.rel_path[0])

    real_replace, calls = make_store.os.replace, []

    def flaky_replace(src, dst):
        calls.append((src, dst))
        if len(calls) == 2:  # 1st: old store -> backup; 2nd: staged -> final (fails)
            raise OSError("simulated failure during swap")
        return real_replace(src, dst)

    monkeypatch.setattr(make_store.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated"):
        _cli(raw, project, c01, tmp_path, "--force")
    monkeypatch.setattr(make_store.os, "replace", real_replace)
    assert {p.relative_to(store_dir): p.read_bytes() for p in store_dir.rglob("*") if p.is_file()} == snapshot
    assert _no_staging(project)


def test_replace_path_retries_transient_windows_sharing_violation(tmp_path, monkeypatch):
    """Windows briefly locks a just-renamed tree (scanner/indexer): WinError 5 is retried, not fatal."""
    from p1_data import artifacts
    src, dst = tmp_path / "a", tmp_path / "b"
    src.mkdir()
    real_replace, calls = artifacts.os.replace, []

    def locked_once(a, b):
        calls.append(a)
        if len(calls) == 1:
            raise PermissionError(13, "Access is denied")
        return real_replace(a, b)

    monkeypatch.setattr(artifacts.os, "name", "nt")
    monkeypatch.setattr(artifacts.os, "replace", locked_once)
    artifacts.replace_path(src, dst, delay=0)
    assert dst.is_dir() and not src.exists() and len(calls) == 2


def test_replace_path_does_not_retry_other_errors(tmp_path, monkeypatch):
    from p1_data import artifacts
    calls = []

    def broken(a, b):
        calls.append(a)
        raise OSError("disk gone")

    monkeypatch.setattr(artifacts.os, "replace", broken)
    with pytest.raises(OSError, match="disk gone"):
        artifacts.replace_path(tmp_path / "a", tmp_path / "b", delay=0)
    assert len(calls) == 1


# --------------------------------------------------------------------------- C04 v1 refresh and CLAHE store


def _v1_c01(c01):
    """C01 v1: one image moved to development, one excluded as a duplicate (no C04 image)."""
    v1 = c01.copy()
    v1.loc[1, "split"] = "development"
    v1.loc[3, "split"] = "excluded_duplicate"
    return v1


def test_v1_store_with_c01_sha_previous_check_and_excluded_rows(fixture, tmp_path):
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0  # the v0 store, as today
    v1 = _v1_c01(c01)
    v1_path = tmp_path / "c01_v1.csv"
    v1.to_csv(v1_path, index=False)
    from p1_data.store import file_sha256
    report = tmp_path / "reports" / "c04_v1.json"
    code = make_store.main(["--raw-root", str(raw), "--version", "v1", "--c01", str(v1_path),
                            "--c01-sha256", file_sha256(v1_path), "--project-root", str(project),
                            "--previous-manifest", "data/processed/v0/manifest.parquet", "--report", str(report)])
    assert code == 0
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["all_pass"] and doc["store_version"] == "v1" and doc["n_rows"] == 4
    assert doc["refresh"]["n_split_changed"] == 1 and doc["refresh"]["n_dropped"] == 1
    assert _check(doc, "refresh: source and pixels identical")
    manifest = pd.read_parquet(project / "data/processed/v1/manifest.parquet")
    assert manifest.store_version.eq("v1").all() and "h0003" not in set(manifest.image_id)
    assert manifest.path_img512.str.startswith("data/processed/v1/tbx11k/img512/").all()
    v0 = pd.read_parquet(project / "data/processed/v0/manifest.parquet")
    assert len(v0) == 5 and v0.store_version.eq("v0").all()  # v0 untouched


def test_v1_store_refuses_wrong_c01_sha(fixture, tmp_path):
    raw, project, c01 = fixture
    v1_path = tmp_path / "c01_v1.csv"
    _v1_c01(c01).to_csv(v1_path, index=False)
    code = make_store.main(["--raw-root", str(raw), "--version", "v1", "--c01", str(v1_path),
                            "--c01-sha256", "0" * 64, "--project-root", str(project),
                            "--report", str(tmp_path / "r.json")])
    assert code == 3 and not (project / "data/processed/v1").exists()


def test_refresh_check_fails_when_pixels_changed(fixture, tmp_path):
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    Image.fromarray(np.full((300, 280), 9, np.uint8)).save(raw / c01.rel_path[0])  # source changed
    v1_path = tmp_path / "c01_v1.csv"
    _v1_c01(c01).to_csv(v1_path, index=False)
    report = tmp_path / "reports" / "c04_v1.json"
    code = make_store.main(["--raw-root", str(raw), "--version", "v1", "--c01", str(v1_path),
                            "--project-root", str(project), "--previous-manifest",
                            "data/processed/v0/manifest.parquet", "--report", str(report)])
    failed = json.loads((tmp_path / "reports" / "c04_v1.FAILED.json").read_text(encoding="utf-8"))
    assert code == 1 and not report.exists() and not (project / "data/processed/v1").exists()
    assert not _check(failed, "refresh: source and pixels identical")


def test_clahe_store_is_separate_with_own_digest_and_parameters(fixture, tmp_path):
    from p1_data.ingest import apply_clahe, standardise
    from p1_data.store import CLAHE_PARAMS, pixel_digest, pixel_sha256
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    report = tmp_path / "reports" / "clahe.json"
    code = make_store.main(["--raw-root", str(raw), "--c01", str(tmp_path / "c01.csv"), "--clahe",
                            "--project-root", str(project), "--report", str(report), "--rerun-check"])
    assert code == 0
    doc = json.loads(report.read_text(encoding="utf-8"))
    std = json.loads((tmp_path / "reports" / "c04.json").read_text(encoding="utf-8"))
    assert doc["all_pass"] and doc["store_version"] == "v0-clahe"
    assert doc["clahe"]["clip_limit"] == 2.0 and doc["clahe"]["tile_grid_size"] == [8, 8]
    assert doc["clahe"] == {**CLAHE_PARAMS, "status": doc["clahe"]["status"]} and "D08" in doc["clahe"]["status"]
    assert doc["pixel_digest"] != std["pixel_digest"]
    expected = {i: pixel_sha256(apply_clahe(standardise(raw / r).img512)) for i, r in zip(c01.image_id, c01.rel_path)}
    assert doc["pixel_digest"] == pixel_digest(expected)
    clahe_manifest = pd.read_parquet(project / "data/processed/v0-clahe/manifest.parquet")
    assert list(clahe_manifest.columns) == COLUMNS and clahe_manifest.store_version.eq("v0-clahe").all()
    assert "path_img512_clahe" not in clahe_manifest.columns
    # the standard store is untouched
    assert pd.read_parquet(project / "data/processed/v0/manifest.parquet").store_version.eq("v0").all()


def test_apply_clahe_uses_recorded_parameters():
    import cv2
    from p1_data.ingest import apply_clahe
    from p1_data.store import CLAHE_PARAMS
    img = np.random.default_rng(1).integers(0, 256, (512, 512), dtype=np.uint8)
    want = cv2.createCLAHE(clipLimit=CLAHE_PARAMS["clip_limit"],
                           tileGridSize=tuple(CLAHE_PARAMS["tile_grid_size"])).apply(img)
    assert np.array_equal(apply_clahe(img), want)


def test_store_version_argument_is_checked():
    from p1_data.store import store_label
    assert store_label() == "v0" and store_label("v1", True) == "v1-clahe" and store_label("v1.1") == "v1.1"
    for bad in ("1", "v1/../x", "v1-clahe", ""):
        with pytest.raises(ValueError):
            store_label(bad)


def test_rerun_ignores_and_force_protects_later_outputs_in_the_store_dir(fixture, tmp_path):
    """Masks and C05 files written beside the store do not make a rerun 'different', and --force
    refuses rather than deleting them with the old store."""
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    store_dir = project / "data/processed/v0"
    (store_dir / "lung_roi.parquet").write_bytes(b"c05 stand-in")
    (store_dir / "tbx11k/masks").mkdir()
    (store_dir / "tbx11k/masks/h0000.png").write_bytes(b"mask stand-in")
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 0 and json.loads(report.read_text(encoding="utf-8"))["publish"] == "unchanged"
    Image.fromarray(np.full((300, 280), 9, np.uint8)).save(raw / c01.rel_path[0])
    assert _cli(raw, project, c01, tmp_path, "--force")[0] == 2
    assert (store_dir / "lung_roi.parquet").read_bytes() == b"c05 stand-in" and _no_staging(project)
    (store_dir / "tbx11k/img512/zz_orphan.png").write_bytes(b"x")  # img512 files are always the store's
    from p1_data.make_store import _foreign_files
    staged = tmp_path / "staged"
    (staged / "tbx11k/img512").mkdir(parents=True)
    assert "tbx11k/img512/zz_orphan.png" not in _foreign_files(staged, store_dir)


def test_default_c01_and_report_are_under_the_project_root_not_the_cwd(fixture, tmp_path, monkeypatch):
    raw, project, c01 = fixture
    (project / "data/splits").mkdir(parents=True, exist_ok=True)
    c01.to_csv(project / "data/splits/tbx11k_splits_v0.csv", index=False)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert make_store.main(["--raw-root", str(raw), "--project-root", str(project)]) == 0
    report = project / "artifacts/p1/c04_v0_validation.json"
    assert report.is_file() and not list(elsewhere.rglob("*"))
    doc = json.loads(report.read_text(encoding="utf-8"))
    assert doc["c01_file"] == "data/splits/tbx11k_splits_v0.csv" and doc["all_pass"]


def test_rerun_after_kill_between_swap_renames_restores_the_old_store(fixture, tmp_path):
    """Killed after 'store -> backup' but before 'staged -> store': the backup is the old store."""
    raw, project, c01 = fixture
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 0
    store_dir = project / "data/processed/v0"
    snapshot = {p.relative_to(store_dir): p.read_bytes() for p in store_dir.rglob("*") if p.is_file()}
    store_dir.rename(store_dir.with_name(".replaced-v0-0badc0de"))  # the state a kill leaves
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 0 and json.loads(report.read_text(encoding="utf-8"))["publish"] == "unchanged"
    assert {p.relative_to(store_dir): p.read_bytes() for p in store_dir.rglob("*") if p.is_file()} == snapshot
    assert _no_staging(project)


def test_rerun_after_kill_after_swap_removes_the_stale_backup(fixture, tmp_path):
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    stale = project / "data/processed/.replaced-v0-0badc0de"
    stale.mkdir()
    (stale / "manifest.parquet").write_bytes(b"old store")
    other = project / "data/processed/.replaced-v1-0badc0de"  # another store's backup: not ours to touch
    other.mkdir()
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 0 and json.loads(report.read_text(encoding="utf-8"))["publish"] == "unchanged"
    assert not stale.exists() and other.exists()


def test_missing_store_with_several_backups_is_refused(fixture, tmp_path):
    raw, project, c01 = fixture
    processed = project / "data/processed"
    for tag in ("0badc0de", "0badf00d"):
        (processed / f".replaced-v0-{tag}").mkdir(parents=True)
    code, report = _cli(raw, project, c01, tmp_path)
    assert code == 2 and not report.exists() and not (processed / "v0").exists()
    assert len(list(processed.glob(".replaced-v0-*"))) == 2


def test_force_replace_killed_before_the_report_cannot_feed_a_release(fixture, tmp_path, monkeypatch):
    """Kill after the store swap, before the report write: the old report no longer matches the store."""
    from p1_data import release, release_v1
    raw, project, c01 = fixture
    assert _cli(raw, project, c01, tmp_path)[0] == 0
    report_rel = "reports/c04.json"
    report_path = tmp_path / report_rel
    assert release_v1.c04_pixel_digest(tmp_path, report_rel, project / "data/processed/v0/manifest.parquet")
    Image.fromarray(np.full((300, 280), 9, np.uint8)).save(raw / c01.rel_path[0])

    def killed(path, text):
        if Path(path) == report_path:
            raise KeyboardInterrupt("killed before the report write")
        return real_write(path, text)

    real_write = make_store.atomic_write_text
    monkeypatch.setattr(make_store, "atomic_write_text", killed)
    with pytest.raises(KeyboardInterrupt):
        _cli(raw, project, c01, tmp_path, "--force")
    monkeypatch.setattr(make_store, "atomic_write_text", real_write)
    with pytest.raises(release.ReleaseError, match="does not match"):
        release_v1.c04_pixel_digest(tmp_path, report_rel, project / "data/processed/v0/manifest.parquet")
    code, _ = _cli(raw, project, c01, tmp_path)  # the rerun rewrites the report for the new store
    assert code == 0
    assert release_v1.c04_pixel_digest(tmp_path, report_rel, project / "data/processed/v0/manifest.parquet")
