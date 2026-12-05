"""P1-04 tests: C01 v0 split generation, leakage, coverage and stratification.

Synthetic metadata mirrors the real local TBX11K composition:
train 3000 healthy / 3000 sick / 473 active / 103 latent / 23 active+latent + 1 unboxed TB;
val 800 / 800 / 157 / 36 / 7.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from p1_data.make_splits import main as make_splits_main
from p1_data.splits import (C01_COLUMNS, UNBOXED_TB_POLICIES, SplitPolicyRequired,
                            apply_unboxed_tb_policy, build_split_manifest, largest_remainder_counts,
                            load_tbx11k_metadata, validate_split_manifest)

SEED = 20260921  # proposed seed under test only; not a locked decision
TRAIN = {"healthy": 3000, "sick_non_tb": 3000, "active_tb": 473, "latent_tb": 103, "active_latent_tb": 23}
VAL = {"healthy": 800, "sick_non_tb": 800, "active_tb": 157, "latent_tb": 36, "active_latent_tb": 7}
PREFIX = {"healthy": "h", "sick_non_tb": "s", "active_tb": "tb", "latent_tb": "tb", "active_latent_tb": "tb"}


def synthetic_metadata(with_test: int = 0) -> pd.DataFrame:
    rows, counter = [], {"h": 0, "s": 0, "tb": 0}
    for official, counts in (("train", TRAIN), ("val", VAL)):
        for category, n in counts.items():
            for _ in range(n):
                p = PREFIX[category]
                counter[p] += 1
                rows.append({"image_id": f"{p}{counter[p]:05d}", "rel_path": f"imgs/x/{p}{counter[p]:05d}.png",
                             "official_split": official, "category": category,
                             "has_boxes": p == "tb", "n_boxes": 1 if p == "tb" else 0})
    rows.append({"image_id": "tb99999", "rel_path": "imgs/tb/tb99999.png", "official_split": "train",
                 "category": None, "has_boxes": False, "n_boxes": 0})
    for i in range(with_test):
        rows.append({"image_id": f"test{i:05d}", "rel_path": f"imgs/test/test{i:05d}.png",
                     "official_split": "test", "category": "unknown", "has_boxes": False, "n_boxes": 0})
    return pd.DataFrame(rows)


def build(policy: str = "uncertain_withheld", seed: int = SEED, with_test: int = 0):
    meta = synthetic_metadata(with_test)
    resolved, excluded = apply_unboxed_tb_policy(meta, policy)
    manifest = build_split_manifest(resolved, seed=seed)
    return meta, manifest, excluded


# --------------------------------------------------------------------------- policy gate


def test_unboxed_tb_requires_explicit_policy():
    meta = synthetic_metadata()
    with pytest.raises(SplitPolicyRequired, match="tb99999"):
        apply_unboxed_tb_policy(meta, None)
    with pytest.raises(SplitPolicyRequired):
        build_split_manifest(meta, seed=SEED)
    with pytest.raises(ValueError, match="unknown unboxed_tb_policy"):
        apply_unboxed_tb_policy(meta, "guess")


def test_cli_requires_policy_and_seed(tmp_path):
    with pytest.raises(SystemExit):
        make_splits_main(["--raw-root", str(tmp_path), "--seed", "1"])
    with pytest.raises(SystemExit):
        make_splits_main(["--raw-root", str(tmp_path), "--unboxed-tb-policy", "exclude"])


@pytest.mark.parametrize("policy, category, tb, present", [
    ("uncertain_withheld", "uncertain_tb", -1, True),
    ("tb_subtype_unknown", "uncertain_tb", 1, True),
    ("exclude", None, None, False),
])
def test_unboxed_policy_outcomes(policy, category, tb, present):
    meta, manifest, excluded = build(policy)
    row = manifest[manifest.image_id.eq("tb99999")]
    assert (len(row) == 1) is present
    if present:
        assert row.category.item() == category and row.tb_label.item() == tb
        assert pd.isna(row.active_tb_label.item())
        assert excluded == []
    else:
        assert excluded == ["tb99999"]
    report = validate_split_manifest(manifest, meta, excluded_ids=excluded)
    assert report["all_pass"], [c for c in report["checks"] if not c["pass"]]


# --------------------------------------------------------------------------- acceptance criteria


@pytest.mark.parametrize("policy", sorted(UNBOXED_TB_POLICIES))
def test_acceptance_counts(policy):
    _, manifest, _ = build(policy)
    n = manifest.split.value_counts()
    tb = manifest[manifest.tb_label.eq(1)].split.value_counts()
    assert abs(n["development"] - 660) <= 1 and tb["development"] == 60
    assert abs(n["calibration"] - 900) <= 1 and abs(n["internal_test"] - 900) <= 1
    assert abs(tb["calibration"] - 100) <= 5 and abs(tb["internal_test"] - 100) <= 5


def test_per_category_within_one_of_exact():
    _, manifest, _ = build()
    for official, frac, split in (("train", 0.10, "development"), ("val", 0.5, "calibration"),
                                  ("val", 0.5, "internal_test")):
        pool = manifest[manifest.official_split.eq(official)]
        for category, size in pool.category.value_counts().items():
            actual = (pool.split.eq(split) & pool.category.eq(category)).sum()
            assert abs(actual - size * frac) <= 1, (split, category, actual, size * frac)


def test_every_image_in_exactly_one_split():
    meta, manifest, excluded = build(with_test=50)
    assert manifest.image_id.is_unique
    assert set(manifest.image_id) | set(excluded) == set(meta.image_id)
    assert manifest.split.notna().all() and manifest.split.ne("").all()


def test_no_leakage_across_official_splits():
    _, manifest, _ = build(with_test=50)
    by_official = manifest.groupby("official_split").split.agg(set).to_dict()
    assert by_official["train"] == {"train", "development"}
    assert by_official["val"] == {"calibration", "internal_test"}
    assert by_official["test"] == {"challenge_test"}


def test_challenge_test_labels_withheld():
    _, manifest, _ = build(with_test=50)
    sealed = manifest[manifest.split.eq("challenge_test")]
    assert len(sealed) == 50
    assert sealed.tb_label.eq(-1).all() and sealed.active_tb_label.isna().all()
    assert sealed.category.eq("unknown").all()


def test_labels_follow_categories():
    _, manifest, _ = build()
    expect = {"healthy": (0, 0), "sick_non_tb": (0, 0), "active_tb": (1, 1),
              "active_latent_tb": (1, 1), "latent_tb": (1, None)}
    for category, (tb, active) in expect.items():
        rows = manifest[manifest.category.eq(category)]
        assert rows.tb_label.eq(tb).all()
        if active is None:
            assert rows.active_tb_label.isna().all()
        else:
            assert rows.active_tb_label.eq(active).all()


def test_c01_columns_and_dtypes():
    _, manifest, _ = build()
    assert list(manifest.columns) == C01_COLUMNS
    assert str(manifest.tb_label.dtype) == "int8"
    assert str(manifest.active_tb_label.dtype) == "Int8"
    assert str(manifest.n_boxes.dtype) == "int16"
    assert str(manifest.seed.dtype) == "int32"
    assert manifest.split_version.eq("v0").all() and manifest.dup_of.isna().all()
    assert manifest.seed.eq(SEED).all()


# --------------------------------------------------------------------------- determinism


def test_reproducible_for_same_seed_and_input_order():
    meta = synthetic_metadata()
    resolved, _ = apply_unboxed_tb_policy(meta, "uncertain_withheld")
    first = build_split_manifest(resolved, seed=SEED)
    shuffled = build_split_manifest(resolved.sample(frac=1, random_state=3), seed=SEED)
    pd.testing.assert_frame_equal(first, shuffled)


def test_different_seed_changes_assignment_not_counts():
    _, a, _ = build(seed=SEED)
    _, b, _ = build(seed=SEED + 1)
    assert not a.split.equals(b.split)
    assert a.split.value_counts().to_dict() == b.split.value_counts().to_dict()


def test_largest_remainder_hits_target():
    counts = largest_remainder_counts({"a": 157, "b": 36, "c": 7, "d": 800, "e": 800}, 0.5)
    assert sum(counts.values()) == 900
    assert all(abs(counts[k] - v * 0.5) <= 1 for k, v in {"a": 157, "b": 36, "c": 7}.items())


def test_validator_detects_leak_and_duplicates():
    meta, manifest, excluded = build()
    leaked = manifest.copy()
    leaked.loc[leaked.official_split.eq("val").idxmax(), "split"] = "train"
    duped = pd.concat([manifest, manifest.head(1)], ignore_index=True)
    missing = manifest.iloc[1:]
    for broken in (leaked, duped, missing):
        assert not validate_split_manifest(broken, meta, excluded_ids=excluded)["all_pass"]


# --------------------------------------------------------------------------- loader + CLI


def _fake_tbx11k(root: Path) -> None:
    files = {"train": ["health/h0001.png", "sick/s0001.png", "tb/tb0001.png", "tb/tb0002.png", "tb/tb0003.png"],
             "val": ["health/h0002.png", "tb/tb0004.png"]}
    boxes = {"tb/tb0001.png": [1], "tb/tb0002.png": [2, 2], "tb/tb0004.png": [1, 2]}  # tb0003 unboxed
    (root / "lists").mkdir(parents=True)
    (root / "annotations" / "json").mkdir(parents=True)
    for split, names in files.items():
        (root / "lists" / f"TBX11K_{split}.txt").write_text("\n".join(names) + "\n")
        images = [{"id": i + 1, "file_name": n} for i, n in enumerate(names)]
        anns, k = [], 0
        for img in images:
            for cat in boxes.get(img["file_name"], []):
                k += 1
                anns.append({"id": k, "image_id": img["id"], "category_id": cat, "bbox": [0, 0, 1, 1]})
        (root / "annotations" / "json" / f"TBX11K_{split}.json").write_text(
            json.dumps({"images": images, "annotations": anns, "categories": []}))


def test_loader_derives_categories_from_boxes(tmp_path):
    _fake_tbx11k(tmp_path)
    meta = load_tbx11k_metadata(tmp_path).set_index("image_id")
    assert meta.loc["h0001", "category"] == "healthy"
    assert meta.loc["s0001", "category"] == "sick_non_tb"
    assert meta.loc["tb0001", "category"] == "active_tb"
    assert meta.loc["tb0002", "category"] == "latent_tb" and meta.loc["tb0002", "n_boxes"] == 2
    assert meta.loc["tb0004", "category"] == "active_latent_tb"
    assert pd.isna(meta.loc["tb0003", "category"]) and not meta.loc["tb0003", "has_boxes"]
    assert meta.loc["tb0004", "official_split"] == "val"
    assert meta.loc["h0001", "rel_path"] == "imgs/health/h0001.png"


def test_cli_writes_manifest_and_report(tmp_path):
    root = tmp_path / "TBX11K"
    _fake_tbx11k(root)
    out, report = tmp_path / "c01.csv", tmp_path / "report.json"
    code = make_splits_main(["--raw-root", str(root), "--seed", "7", "--unboxed-tb-policy", "exclude",
                             "--out", str(out), "--report", str(report)])
    assert code == 1  # tiny fixture cannot meet the 660/900 count criteria
    # M5 (validation-first): a failing manifest is never published, and the report path is
    # left alone; the failing report goes to <report>.FAILED.json instead.
    assert not out.exists() and not report.exists()
    data = json.loads((tmp_path / "report.FAILED.json").read_text())
    assert data["sha256"] and "proposed" in data["seed_status"] and not data["all_pass"]
    assert data["excluded_ids"] == ["tb0003"]
    assert data["unboxed_tb_images"] == ["tb0003"]
    assert data["publish"].startswith("not published")
    assert not list(tmp_path.glob(".*.tmp"))


# --------------------------------------------------------------------------- M3: active_tb_label


def test_validator_checks_active_tb_label_consistency():
    meta, manifest, excluded = build()

    def passes(frame):
        report = validate_split_manifest(frame, meta, excluded_ids=excluded)
        return next(c["pass"] for c in report["checks"] if c["check"].startswith("active_tb_label"))

    assert passes(manifest)
    for category, value in (("latent_tb", 1), ("latent_tb", 0), ("healthy", 1), ("sick_non_tb", None),
                            ("active_tb", 0), ("active_latent_tb", None), ("uncertain_tb", 0)):
        broken = manifest.copy()
        broken.loc[broken.index[broken.category.eq(category)][0], "active_tb_label"] = value
        assert not passes(broken), (category, value)
        assert not validate_split_manifest(broken, meta, excluded_ids=excluded)["all_pass"]


def test_c01_v0_labels_are_preserved_by_new_check():
    """tb1199-style withheld row and latent rows keep NA; nothing is relabelled."""
    meta, manifest, _ = build()
    assert manifest.loc[manifest.image_id.eq("tb99999"), "active_tb_label"].isna().all()
    assert manifest.loc[manifest.category.eq("latent_tb"), "active_tb_label"].isna().all()


# --------------------------------------------------------------------------- M4/M5: CLI publishing


@pytest.fixture()
def synthetic_cli(monkeypatch, tmp_path):
    """Run the real CLI against synthetic metadata that meets the acceptance counts."""
    import p1_data.make_splits as cli
    monkeypatch.setattr(cli, "load_tbx11k_metadata", lambda root: synthetic_metadata())
    out, report = tmp_path / "splits" / "c01.csv", tmp_path / "reports" / "c01.json"

    def run(*extra: str) -> int:
        return make_splits_main(["--raw-root", str(tmp_path), "--seed", str(SEED),
                                 "--unboxed-tb-policy", "uncertain_withheld",
                                 "--out", str(out), "--report", str(report), *extra])
    return run, out, report


def test_cli_publishes_after_validation_with_reproducibility(synthetic_cli):
    run, out, report = synthetic_cli
    assert run() == 0
    data = json.loads(report.read_text())
    assert data["all_pass"] and data["publish"] == "created"
    import hashlib
    assert hashlib.sha256(out.read_bytes()).hexdigest() == data["sha256"]
    repro = data["reproducibility"]
    assert repro["seed"] == SEED and "PCG64" in repro["rng"]
    assert repro["packages"]["numpy"] and repro["packages"]["pandas"] and repro["python"]
    assert not list(out.parent.glob(".*.tmp")) and not list(report.parent.glob(".*.tmp"))


def test_cli_identical_rerun_leaves_file_untouched(synthetic_cli):
    run, out, report = synthetic_cli
    assert run() == 0
    before = (out.read_bytes(), out.stat().st_mtime_ns)
    assert run() == 0
    assert (out.read_bytes(), out.stat().st_mtime_ns) == before
    assert json.loads(report.read_text())["publish"] == "unchanged"


def test_cli_refuses_to_overwrite_different_content_without_force(synthetic_cli):
    run, out, report = synthetic_cli
    assert run() == 0
    original, original_report = out.read_bytes(), report.read_bytes()
    out.write_bytes(original.replace(b",v0,", b",vX,", 1))  # simulate a different existing C01
    tampered = out.read_bytes()
    assert run() == 2
    assert out.read_bytes() == tampered and report.read_bytes() == original_report
    assert run("--force") == 0
    assert out.read_bytes() == original
    assert json.loads(report.read_text())["publish"] == "replaced"
