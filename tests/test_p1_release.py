"""P1 release index build/verify/notes (p1_data.release). Synthetic mocks and manifests only."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from p1_data import c01_v1, mocks, release, store
from p1_data.release import ReleaseError, build_index, notice_text, release_notes, verify_index
from p1_data.splits import C01_COLUMNS, write_manifest

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "mock"


def failed(result):
    return [c["check"] for c in result["checks"] if not c["pass"]]


REPORT = "artifacts/p1/c01_v1_report.json"


def write_c01_report(root, **override):
    """A synthetic stand-in for the p1_data.c01_v1 build report of the mock C01 (test data only)."""
    path = root / mocks.C01_PATH
    doc = {"synthetic": "test fixture, not a real build report", "all_pass": True,
           "sha256": store.file_sha256(path),
           "frozen_rows_sha256": c01_v1.frozen_rows_sha256(c01_v1.read_c01(path)), **override}
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    (root / REPORT).write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "root"
    shutil.copytree(MOCK / "data", root / "data")
    write_c01_report(root)
    return root


def spec(**extra):
    entries = [
        {"contract": "C01", "path": mocks.C01_PATH, "version": "v1", "validation_report": REPORT},
        {"contract": "C04", "path": mocks.C04_PATH, "version": "v1", "built_from": ["C01"],
         "pixel_digest": "compute"},
        {"contract": "C05", "path": mocks.C05_PATH, "version": "v1", "built_from": ["C04"]},
        {"contract": "C06", "path": mocks.c06_full_path("train"), "version": "v1", "split": "train",
         "margin": "full", "built_from": ["C01"]},
        {"contract": "C06", "path": mocks.c06_path("train", 0.05), "version": "v1", "split": "train",
         "margin": 0.05, "built_from": ["C01", "C05"]},
    ]
    return {"release_id": "tbx11k-r1", "limitations": ["synthetic test"], "entries": entries, **extra}


# --------------------------------------------------------------------------- verify the committed mock


def test_committed_mock_index_verifies():
    index = json.loads((MOCK / mocks.RELEASE_PATH).read_text(encoding="utf-8"))
    result = verify_index(index, MOCK)
    assert result["all_pass"], failed(result)


# --------------------------------------------------------------------------- build


def test_build_then_verify_passes_and_matches_mock_digests(data_root):
    index, notice = build_index(spec(), data_root)
    result = verify_index(index, data_root, notice=notice)
    assert result["all_pass"], failed(result)
    assert index["status"] == "provisional" and index["approved_by"] == []
    mock = json.loads((MOCK / mocks.RELEASE_PATH).read_text(encoding="utf-8"))
    mock_c04 = next(e for e in mock["entries"] if e["contract"] == "C04")
    c04 = next(e for e in index["entries"] if e["contract"] == "C04")
    assert c04["pixel_digest"] == mock_c04["pixel_digest"]  # recomputed from the PNGs
    assert c04["content_sha256"] == mock_c04["content_sha256"]
    c01 = next(e for e in index["entries"] if e["contract"] == "C01")
    assert sum(c01["rows_by_split"].values()) == c01["rows"]
    assert len(c01["frozen_rows_sha256"]) == 64
    cropped = next(e for e in index["entries"] if e["margin"] == 0.05)
    assert [b["contract"] for b in cropped["built_from"]] == ["C01", "C05"]
    assert cropped["pixel_digest"]["built_from_c04"] == c04["pixel_digest"]["value"]


def test_notice_has_attribution_and_no_ids(data_root):
    index, notice = build_index(spec(), data_root)
    assert release.notice_problems(notice) == []
    assert "C02" not in notice and "Shenzhen" not in notice
    assert "Shenzhen" in notice_text("x", ["C01", "C02"])
    ids = set(pd.read_csv(data_root / mocks.C01_PATH).image_id)
    assert not any(i in notice for i in ids)


@pytest.mark.parametrize("bad, message", [
    ({"release_id": "R1 bad"}, "release_id"),
    ({"entries": []}, "no entries"),
])
def test_bad_spec_top_level(data_root, bad, message):
    with pytest.raises(ReleaseError, match=message):
        build_index(spec(**bad), data_root)


def test_spec_rejects_escapes_unknown_refs_and_duplicates(data_root):
    s = spec()
    s["entries"][0]["path"] = "../outside.csv"
    with pytest.raises(ReleaseError, match="relative POSIX"):
        build_index(s, data_root)
    s = spec()
    s["entries"][3]["built_from"] = ["C02"]
    with pytest.raises(ReleaseError, match="not in this release"):
        build_index(s, data_root)
    s = spec()
    s["entries"].append(dict(s["entries"][0]))
    with pytest.raises(ReleaseError, match="duplicate entry"):
        build_index(s, data_root)
    s = spec()
    s["entries"][1]["pixel_digest"] = "nope"
    with pytest.raises(ReleaseError, match="pixel_digest"):
        build_index(s, data_root)


def test_pixel_digest_unavailable_needs_reason(data_root):
    s = spec()
    s["entries"][1]["pixel_digest"] = {"value": "unavailable", "reason": "C04 v0 report predates it"}
    index, notice = build_index(s, data_root)
    assert verify_index(index, data_root, notice=notice)["all_pass"]
    s["entries"][1]["pixel_digest"] = {"value": "unavailable"}
    with pytest.raises(ReleaseError):
        build_index(s, data_root)


def test_external_built_from_is_hashed(data_root):
    (data_root / "artifacts").mkdir(exist_ok=True)
    (data_root / "artifacts" / "c17.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    s = spec()
    s["entries"][0]["built_from"] = [{"contract": "C17", "path": "artifacts/c17.csv"}]
    index, notice = build_index(s, data_root)
    assert verify_index(index, data_root, notice=notice)["all_pass"]
    (data_root / "artifacts" / "c17.csv").write_text("a,b\n1,3\n", encoding="utf-8")
    assert "C01 data/splits/tbx11k_splits_v1.csv: built_from C17 file matches" in \
        failed(verify_index(index, data_root, notice=notice))


# --------------------------------------------------------------------------- verify catches problems


def test_verify_detects_changed_file(data_root):
    index, notice = build_index(spec(), data_root)
    path = data_root / mocks.c06_full_path("train")
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["annotations"] = doc["annotations"][:-1]
    path.write_text(json.dumps(doc), encoding="utf-8")
    bad = failed(verify_index(index, data_root, notice=notice))
    assert any("SHA-256 matches" in c for c in bad) and any("boxes match" in c for c in bad)


def test_verify_detects_missing_file_and_broken_link(data_root):
    index, notice = build_index(spec(), data_root)
    index["entries"][3]["built_from"][0]["sha256"] = "0" * 64
    (data_root / mocks.C05_PATH).unlink()
    bad = failed(verify_index(index, data_root, notice=notice))
    assert any("file exists" in c for c in bad)
    assert any("built_from C01 is this release's file" in c for c in bad)


def test_verify_expect_from_handoff(data_root):
    index, notice = build_index(spec(), data_root)
    c01 = next(e for e in index["entries"] if e["contract"] == "C01")
    assert verify_index(index, data_root, notice=notice, expect={"C01": c01["sha256"]})["all_pass"]
    assert not verify_index(index, data_root, notice=notice, expect={"C01": "f" * 64})["all_pass"]
    assert not verify_index(index, data_root, notice=notice, expect={"C02": c01["sha256"]})["all_pass"]


def test_verify_detects_notice_problems_and_id_leaks(data_root):
    index, notice = build_index(spec(), data_root)
    trimmed = notice.replace("NonCommercial", "commercial")
    bad = failed(verify_index(index, data_root, notice=trimmed))
    assert "notice SHA-256 matches" in bad
    assert "notice carries the TBX11K attribution and licence statements" in bad
    image = pd.read_csv(data_root / mocks.C01_PATH).image_id.iloc[0]
    index["limitations"].append(image)
    assert "no image ID in the index or the notice" in failed(verify_index(index, data_root, notice=notice))


def test_verify_rejects_approved_without_approvers(data_root):
    index, notice = build_index(spec(), data_root)
    index["status"] = "approved"
    assert not verify_index(index, data_root, notice=notice)["all_pass"]
    index["approved_by"] = ["P1", "P4"]
    assert verify_index(index, data_root, notice=notice)["all_pass"]


def test_deep_recomputes_pixel_digest(data_root):
    index, notice = build_index(spec(), data_root)
    assert verify_index(index, data_root, notice=notice, deep=True)["all_pass"]
    next(e for e in index["entries"] if e["contract"] == "C04")["pixel_digest"]["value"] = "a" * 64
    for e in index["entries"]:
        if e["contract"] in ("C05", "C06"):
            e["pixel_digest"]["built_from_c04"] = "a" * 64
    bad = failed(verify_index(index, data_root, notice=notice, deep=True))
    assert any("recomputed from the PNGs" in c for c in bad)


# --------------------------------------------------------------------------- CLI: immutability, CURRENT


def test_cli_build_is_immutable_and_sets_current(data_root, tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec()), encoding="utf-8")
    args = ["build", "--spec", str(spec_path), "--data-root", str(data_root), "--set-current"]
    assert release.main(args) == 0
    index_path = data_root / "data/releases/tbx11k-r1.json"
    assert (data_root / "data/releases/CURRENT").read_text(encoding="ascii") == "tbx11k-r1\n"
    assert (data_root / "data/releases/tbx11k-r1.NOTICE.md").is_file()
    first = index_path.read_bytes()
    assert release.main(args) == 0  # same files: left unchanged
    assert index_path.read_bytes() == first
    path = data_root / mocks.c06_full_path("train")
    path.write_bytes(path.read_bytes() + b"\n")
    assert release.main(args) == 2  # same release_id, different files: refused
    assert index_path.read_bytes() == first
    assert release.main(["verify", "--index", str(index_path), "--data-root", str(data_root)]) == 1


def test_cli_verify_writes_report(data_root, tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec()), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(data_root)]) == 0
    out = tmp_path / "verify.json"
    index_path = data_root / "data/releases/tbx11k-r1.json"
    assert release.main(["verify", "--index", str(index_path), "--data-root", str(data_root),
                         "--report", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["all_pass"] and len(report["index_sha256"]) == 64


def test_cli_build_fails_closed_on_bad_spec(data_root, tmp_path):
    s = spec()
    s["entries"][0]["path"] = "data/splits/missing.csv"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(s), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(data_root)]) == 1
    assert not (data_root / "data/releases/tbx11k-r1.json").exists()


# --------------------------------------------------------------------------- C01 v1 report and notes

IMAGES = {"tr1": ("train", "train", 0), "tr2": ("train", "train", 1), "dv1": ("train", "development", 0),
          "ca1": ("val", "calibration", 0), "ca2": ("val", "calibration", 1),
          "it1": ("val", "internal_test", 0), "it2": ("val", "internal_test", 0),
          "it3": ("val", "internal_test", 1)}


@pytest.fixture
def c01_release(tmp_path):
    """A synthetic C01 v1 built with p1_data.c01_v1, its report, and v0."""
    root = tmp_path / "c01root"
    rows = [{"image_id": i, "rel_path": f"imgs/{i}.png", "official_split": o, "split": s,
             "category": "active_tb" if tb else "healthy", "tb_label": tb, "active_tb_label": tb,
             "has_boxes": bool(tb), "n_boxes": tb, "dup_of": None, "split_version": "v0", "seed": 7}
            for i, (o, s, tb) in IMAGES.items()]
    frame = pd.DataFrame(rows)[C01_COLUMNS]
    frame["active_tb_label"] = frame["active_tb_label"].astype("Int8")
    v0 = root / "data/splits/tbx11k_splits_v0.csv"
    write_manifest(frame, v0)
    pairs = [("C000", "it1", "it2", "DUPLICATE"), ("C001", "ca1", "it3", "INCONCLUSIVE")]
    ledger = pd.DataFrame([{"candidate_id": c, "image_id_a": a, "split_a": IMAGES[a][1], "image_id_b": b,
                            "split_b": IMAGES[b][1], "cosine_similarity": "0.99", "duplicate_verdict": v}
                           for c, a, b, v in pairs])
    ledger_path = root / "artifacts/ledger.csv"
    ledger_path.parent.mkdir(parents=True)
    ledger.to_csv(ledger_path, index=False)
    inventory = root / "artifacts/inventory.csv"
    ledger.assign(duplicate_verdict="PENDING").to_csv(inventory, index=False)
    out, changes, report = (root / "data/splits/tbx11k_splits_v1.csv", root / "artifacts/changes.csv",
                            root / "artifacts/c01_v1_report.json")
    assert c01_v1.main(["--v0", str(v0), "--ledger", str(ledger_path), "--inventory", str(inventory),
                        "--out", str(out), "--changes", str(changes), "--report", str(report)]) == 0
    return root, v0, report


def c01_spec():
    return {"release_id": "tbx11k-r1", "entries": [
        {"contract": "C01", "path": "data/splits/tbx11k_splits_v1.csv", "version": "v1",
         "validation_report": "artifacts/c01_v1_report.json",
         "decisions": [{"id": "D06", "locked": False, "git_sha": None}]}]}


def test_c01_report_is_checked(c01_release):
    root, _v0, report_path = c01_release
    index, notice = build_index(c01_spec(), root)
    assert verify_index(index, root, notice=notice)["all_pass"]
    doc = json.loads(report_path.read_text(encoding="utf-8"))
    doc["all_pass"] = False
    report_path.write_text(json.dumps(doc), encoding="utf-8")
    index, notice = build_index(c01_spec(), root)  # rehash the edited report
    assert "C01 data/splits/tbx11k_splits_v1.csv: C01 build report passed and names this file" in \
        failed(verify_index(index, root, notice=notice))


def test_release_notes_render_facts(c01_release):
    root, v0, report_path = c01_release
    index, _notice = build_index(c01_spec(), root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    v0_sizes = {k: int(x) for k, x in c01_v1.read_c01(v0).split.value_counts().items()}
    text = release_notes(index, report, report_sha256="b" * 64, v0_sizes=v0_sizes)
    assert report["sha256"] in text and report["frozen_rows_sha256"] in text
    assert "| Confirmed duplicates excluded | 1 |" in text
    assert "| Images moved (unresolved groups, R-6 clause 5) | 1 |" in text
    assert "| excluded_duplicate | — | 1 |" in text
    assert "| internal_test | 3 | 1 |" in text
    assert not any(f"`{i}`" in text or f" {i} " in text for i in IMAGES)
    report["sha256"] = "0" * 64
    with pytest.raises(ReleaseError):
        release_notes(index, report, report_sha256="b" * 64)


def test_cli_notes(c01_release, tmp_path):
    root, v0, report_path = c01_release
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(c01_spec()), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(root)]) == 0
    out = tmp_path / "notes.md"
    assert release.main(["notes", "--index", str(root / "data/releases/tbx11k-r1.json"),
                         "--c01-report", str(report_path), "--v0", str(v0), "--out", str(out)]) == 0
    assert "## 2. Outcomes" in out.read_text(encoding="utf-8")


def test_c01_report_must_be_a_build_report_and_json(c01_release):
    root, _v0, report_path = c01_release
    report_path.write_text("not json", encoding="utf-8")
    index, notice = build_index(c01_spec(), root)
    assert "C01 data/splits/tbx11k_splits_v1.csv: validation report is JSON" in \
        failed(verify_index(index, root, notice=notice))
    report_path.write_text(json.dumps({"all_pass": True}), encoding="utf-8")
    index, notice = build_index(c01_spec(), root)
    assert not verify_index(index, root, notice=notice)["all_pass"]


def test_cli_rebuild_after_new_commit_is_unchanged_and_can_set_current(data_root, tmp_path, monkeypatch):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec()), encoding="utf-8")
    args = ["build", "--spec", str(spec_path), "--data-root", str(data_root)]
    assert release.main(args) == 0
    first = (data_root / "data/releases/tbx11k-r1.json").read_bytes()
    monkeypatch.setattr(release, "_git", lambda *a: "f" * 40)  # code moved on, files did not
    assert release.main([*args, "--set-current"]) == 0
    assert (data_root / "data/releases/tbx11k-r1.json").read_bytes() == first
    assert (data_root / "data/releases/CURRENT").read_text(encoding="ascii") == "tbx11k-r1\n"


# --------------------------------------------------------------------------- P4 review of PR #13 (55dd7b5)


def test_non_mock_release_requires_the_c01_build_report(data_root, tmp_path):
    """Finding 1: an omitted C01 build report must fail, even with the expected C01 SHA-256 supplied."""
    s = spec()
    del s["entries"][0]["validation_report"]
    with pytest.raises(ReleaseError, match="validation_report"):
        build_index(s, data_root)

    index, notice = build_index(spec(), data_root)
    c01 = next(e for e in index["entries"] if e["contract"] == "C01")
    c01["validation_report"] = None  # hand-edited index: report dropped
    label = f"C01 {mocks.C01_PATH}: C01 build report is named (required for a non-mock release)"
    assert label in failed(verify_index(index, data_root, notice=notice, expect={"C01": c01["sha256"]}))

    # The same through the CLI (the reproduction in the review): exit 1, not ALL PASS.
    release_dir = data_root / "data/releases"
    (release_dir / "tbx11k-r1.NOTICE.md").write_text(notice, encoding="utf-8")
    index_path = release_dir / "tbx11k-r1.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    assert release.main(["verify", "--index", str(index_path), "--data-root", str(data_root),
                         "--expect", f"C01={c01['sha256']}"]) == 1

    # A mock flag does not exempt a real release ID.
    index, notice = build_index(spec(), data_root)
    index["mock"] = True
    assert "mock: true only on a mock- release" in failed(verify_index(index, data_root, notice=notice))


def test_c01_report_must_match_the_files_frozen_rows(data_root):
    write_c01_report(data_root, frozen_rows_sha256="0" * 64)
    index, notice = build_index(spec(), data_root)
    assert f"C01 {mocks.C01_PATH}: C01 build report passed and names this file" in \
        failed(verify_index(index, data_root, notice=notice))


def in_scope_spec(root):
    """C01, a train+development C04 manifest, and the train and development C06 files."""
    manifest = pd.read_parquet(root / mocks.C04_PATH)
    manifest = manifest[manifest.split.isin(["train", "development"])].reset_index(drop=True)
    c04_path = mocks.C04_PATH.replace("manifest", "manifest_handoff")
    manifest.to_parquet(root / c04_path, index=False)
    return {"release_id": "tbx11k-r1", "entries": [
        {"contract": "C01", "path": mocks.C01_PATH, "version": "v1", "validation_report": REPORT},
        {"contract": "C04", "path": c04_path, "version": "v1", "built_from": ["C01"], "pixel_digest": "compute"},
        *({"contract": "C06", "path": mocks.c06_full_path(split), "version": "v1", "split": split,
           "margin": "full", "built_from": ["C01"]} for split in ("train", "development"))]}


def no_pixels(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("a PNG was read")
    monkeypatch.setattr(release.store, "store_pixel_hashes", refuse)


def test_handoff_accepts_core_train_and_development(data_root):
    index, notice = build_index(in_scope_spec(data_root), data_root)
    result = verify_index(index, data_root, notice=notice, deep=True, handoff=True)
    assert result["all_pass"], failed(result)
    assert any(c["check"].startswith("handoff: C04") for c in result["checks"])


def test_handoff_rejects_out_of_scope_c04_before_reading_pixels(data_root, monkeypatch):
    """Finding 2: calibration and sealed-test C04 rows fail the handoff, and --deep reads no PNG."""
    index, notice = build_index(spec(), data_root)  # the mock C04 holds every split
    no_pixels(monkeypatch)
    result = verify_index(index, data_root, notice=notice, deep=True, handoff=True)
    bad = failed(result)
    label = f"C04 {mocks.C04_PATH}"
    assert f"handoff: {label} rows are TBX11K train or development" in bad
    assert f"handoff: {label} images are core TBX11K train or development in C01" in bad
    assert f"{label}: --deep skipped, handoff scope failed (no PNG read)" in bad
    detail = next(c["detail"] for c in result["checks"] if c["check"] == f"handoff: {label} rows are "
                  "TBX11K train or development")
    assert detail["out_of_scope_rows"] == {"tbx11k/calibration": 4, "tbx11k/challenge_test": 1,
                                           "tbx11k/internal_test": 1}
    ids = set(pd.read_csv(data_root / mocks.C01_PATH).image_id)
    assert not any(i in json.dumps(result) for i in ids)  # counts only, no image IDs


def test_handoff_rejects_out_of_scope_c06(data_root, monkeypatch):
    s = in_scope_spec(data_root)
    s["entries"].append({"contract": "C06", "path": mocks.c06_full_path("calibration"), "version": "v1",
                         "split": "calibration", "margin": "full", "built_from": ["C01"]})
    with_calibration = build_index(s, data_root)

    # A train file that smuggles in a sealed-test image is caught by the C01 lookup.
    sealed = pd.read_csv(data_root / mocks.C01_PATH).query("split == 'challenge_test'").image_id.iloc[0]
    path = data_root / mocks.c06_full_path("train")
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["images"].append({**doc["images"][0], "id": 999, "file_name": sealed})
    path.write_text(json.dumps(doc), encoding="utf-8")
    smuggled = build_index(in_scope_spec(data_root), data_root)

    no_pixels(monkeypatch)  # the builds above may decode; the recipient checks below must not
    calib, train = f"C06 {mocks.c06_full_path('calibration')}", f"C06 {mocks.c06_full_path('train')}"
    index, notice = with_calibration
    bad = failed(verify_index(index, data_root, notice=notice, deep=True, handoff=True))
    assert f"handoff: {calib} is a train or development file" in bad
    assert f"handoff: {calib} images are core TBX11K train or development in C01" in bad
    index, notice = smuggled
    bad = failed(verify_index(index, data_root, notice=notice, deep=True, handoff=True))
    assert f"handoff: {train} images are core TBX11K train or development in C01" in bad
    assert f"handoff: {train} is a train or development file" not in bad


def test_cli_verify_handoff(data_root, tmp_path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec()), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(data_root)]) == 0
    index_path = data_root / "data/releases/tbx11k-r1.json"
    args = ["verify", "--index", str(index_path), "--data-root", str(data_root)]
    assert release.main(args) == 0  # P1's own check of the full store
    assert release.main([*args, "--handoff"]) == 1  # not a train/development-only handoff


# --------------------------------------------------------------------------- detector keys, CLAHE store, notes


def full_spec(root):
    """Every key the detector reads, plus a CLAHE store entry (a copy of the mock store, test data only)."""
    clahe_path = "data/processed/v1-clahe/manifest.parquet"
    (root / clahe_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(root / mocks.C04_PATH, root / clahe_path)
    s = spec()
    s["entries"] = [e for e in s["entries"] if e["contract"] != "C06"]
    s["entries"].append({"contract": "C04", "variant": "clahe", "path": clahe_path, "version": "v1",
                         "built_from": ["C01"], "pixel_digest": "compute"})
    for split in ("train", "development"):
        s["entries"].append({"contract": "C06", "path": mocks.c06_full_path(split), "version": "v1",
                             "split": split, "margin": "full", "built_from": ["C01"]})
        s["entries"].append({"contract": "C06", "path": mocks.c06_path(split, 0.10), "version": "v1",
                             "split": split, "margin": 0.10, "built_from": ["C01", "C05"]})
    return s


def test_index_files_map_has_detector_keys_with_delivered_sha(data_root):
    index, notice = build_index(full_spec(data_root), data_root)
    assert verify_index(index, data_root, notice=notice, deep=True)["all_pass"]
    files = index["files"]
    assert set(files) == {"c01", "c04", "c04.clahe", "c05", "c06.train.full", "c06.development.full",
                          "c06.train.m0.10", "c06.development.m0.10"}
    for key, item in files.items():
        assert item["sha256"] == store.file_sha256(data_root / item["path"]), key
    clahe = next(e for e in index["entries"] if e.get("variant") == "clahe")
    assert clahe["pixel_digest"]["value"] and len(clahe["pixel_digest"]["value"]) == 64
    # the other contracts link to the standard store, not the CLAHE one
    c05 = next(e for e in index["entries"] if e["contract"] == "C05")
    assert c05["built_from"] == [{"contract": "C04", "sha256": files["c04"]["sha256"]}]


def test_verify_checks_files_map(data_root):
    index, notice = build_index(full_spec(data_root), data_root)
    name = "files map lists every entry's path and SHA-256 (the detector's release keys)"
    tampered = json.loads(json.dumps(index))
    tampered["files"]["c06.train.m0.10"]["sha256"] = "0" * 64
    assert name in failed(verify_index(tampered, data_root, notice=notice))
    tampered = json.loads(json.dumps(index))
    del tampered["files"]["c05"]
    assert name in failed(verify_index(tampered, data_root, notice=notice))
    tampered = json.loads(json.dumps(index))
    del tampered["files"]
    assert name in failed(verify_index(tampered, data_root, notice=notice))
    # a changed delivered file fails through its entry, so the map cannot point at other bytes
    path = data_root / index["files"]["c06.development.full"]["path"]
    path.write_bytes(path.read_bytes() + b" ")
    assert any("SHA-256 matches" in c for c in failed(verify_index(index, data_root, notice=notice)))


def test_variant_rules(data_root):
    s = full_spec(data_root)
    s["entries"][-1]["variant"] = "clahe"  # only C04 has variants
    with pytest.raises(ReleaseError, match="variant"):
        build_index(s, data_root)
    s = full_spec(data_root)
    s["entries"].append(dict(next(e for e in s["entries"] if e.get("variant") == "clahe")))
    with pytest.raises(ReleaseError, match="duplicate"):
        build_index(s, data_root)


def _changes_path(root):
    return root / "artifacts/changes.csv"


def test_release_notes_render_change_list_and_exposure_without_ids(c01_release):
    root, v0, report_path = c01_release
    index, _notice = build_index(c01_spec(), root)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    c01 = c01_v1.read_c01(root / "data/splits/tbx11k_splits_v1.csv")
    exposure = pd.DataFrame([("P2", "ca1", "scored_with_labels"), ("P2", "it3", "scored_with_labels"),
                             ("P2", "it3", "scored_with_labels"), ("P3", "tr1", "viewed"),
                             ("P3", "it3", "viewed"), ("P3", "zz9", "viewed")],
                            columns=["member", "image_id", "kind"])
    text = release_notes(index, report, report_sha256="b" * 64,
                         changes_bytes=_changes_path(root).read_bytes(), exposure=exposure, c01_frame=c01)
    assert "## 3. Change list" in text and "## 4. Exposure" in text
    assert "| confirmed P1-07 duplicate | internal_test | excluded_duplicate | 1 |" in text
    assert "| unresolved P1-07 group, kept together | internal_test | calibration | 1 |" in text
    # it3 moved to calibration in v1; P2 declared it twice, counted once
    assert "| P2 | scored_with_labels | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 2 |" in text
    assert "| P3 | viewed | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 3 |" in text
    assert "| All members (distinct images) | any | 1 | 0 | 2 | 0 | 0 | 0 | 1 | 4 |" in text
    assert not any(f"`{i}`" in text or f" {i} " in text for i in [*IMAGES, "zz9"])
    with pytest.raises(ReleaseError, match="changes_sha256"):
        release_notes(index, report, report_sha256="b" * 64, changes_bytes=b"image_id\n")
    with pytest.raises(ReleaseError, match="columns"):
        release_notes(index, report, report_sha256="b" * 64, exposure=exposure[["member"]], c01_frame=c01)


def test_cli_notes_with_changes_and_exposure(c01_release, tmp_path):
    root, v0, report_path = c01_release
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(c01_spec()), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(root)]) == 0
    exposure = tmp_path / "exposure.csv"
    pd.DataFrame({"member": ["P4"], "image_id": ["dv1"]}).to_csv(exposure, index=False)
    out = tmp_path / "notes.md"
    assert release.main(["notes", "--index", str(root / "data/releases/tbx11k-r1.json"),
                         "--c01-report", str(report_path), "--v0", str(v0), "--changes", str(_changes_path(root)),
                         "--exposure", str(exposure), "--data-root", str(root), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| P4 | declared | 0 | 1 |" in text and "dv1" not in text
    bad = tmp_path / "changes.csv"
    bad.write_text("image_id,reason\n", encoding="utf-8")
    assert release.main(["notes", "--index", str(root / "data/releases/tbx11k-r1.json"),
                         "--c01-report", str(report_path), "--changes", str(bad)]) == 1


# --------------------------------------------------------------------------- deep verify: PNG files


def _ok_png(root):
    manifest = pd.read_parquet(root / mocks.C04_PATH)
    row = manifest[manifest.decode_status == "ok"].iloc[0]
    return root / row.path_img512, str(row.image_id)


def _ids_in(text, root):
    ids = set(pd.read_csv(root / mocks.C01_PATH, dtype=str).image_id)
    return {i for i in ids if i in text}


def test_cli_deep_verify_counts_a_missing_png_without_naming_it(data_root, tmp_path, capsys):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec()), encoding="utf-8")
    assert release.main(["build", "--spec", str(spec_path), "--data-root", str(data_root)]) == 0
    png, _ = _ok_png(data_root)
    png.unlink()
    capsys.readouterr()
    report = tmp_path / "verify.json"
    code = release.main(["verify", "--index", str(data_root / "data/releases/tbx11k-r1.json"),
                         "--data-root", str(data_root), "--deep", "--report", str(report)])
    printed = capsys.readouterr()
    assert code == 1  # a failed check, not a crash
    assert not _ids_in(printed.out + printed.err + report.read_text(encoding="utf-8"), data_root)
    assert any("PNG files" in c for c in failed(json.loads(report.read_text(encoding="utf-8"))))


def test_deep_verify_refuses_a_png_whose_bytes_changed_but_pixels_did_not(data_root):
    from PIL import Image, PngImagePlugin

    index, notice = build_index(spec(), data_root)
    assert verify_index(index, data_root, notice=notice, deep=True)["all_pass"]
    png, _ = _ok_png(data_root)
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "added after the build")      # a metadata chunk; pixels unchanged
    with Image.open(png) as image:
        image.load()
        image.save(png, format="PNG", pnginfo=info)
    bad = failed(verify_index(index, data_root, notice=notice, deep=True))
    assert any("PNG files" in c for c in bad)
    assert not any("recomputed from the PNGs" in c for c in bad)   # the pixel digest still agrees
    assert verify_index(index, data_root, notice=notice)["all_pass"]  # without --deep no PNG is read


def test_handoff_scope_refuses_a_non_core_image_even_in_the_train_split(tmp_path):
    """An official-test (non-core) image placed in C01 train is outside the TA-17 scope."""
    (tmp_path / "c01.csv").write_text("image_id,official_split,split\nimg-a,train,train\nimg-b,test,train\n",
                                      encoding="utf-8")
    pd.DataFrame({"image_id": ["img-a", "img-b"]}).to_parquet(tmp_path / "c05.parquet", index=False)
    index = {"entries": [{"contract": "C01", "path": "c01.csv"}, {"contract": "C05", "path": "c05.parquet"}]}
    results = release.handoff_scope(index, tmp_path)
    bad = [(name, detail) for name, ok, detail in results if not ok]
    assert len(bad) == 1 and "core TBX11K" in bad[0][0]
    assert "img-" not in json.dumps(bad[0][1])
    pd.DataFrame({"image_id": ["img-a"]}).to_parquet(tmp_path / "c05.parquet", index=False)
    assert all(ok for _, ok, _ in release.handoff_scope(index, tmp_path))
