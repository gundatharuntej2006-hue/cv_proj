# -*- coding: utf-8 -*-
"""C08 export for the v2 bundle (p2_44) and the one-command C01 re-run (p2_45), on synthetic data.

    py -3 -m pytest tests/p2_cls/test_p2_44_45_rerun.py -q
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E = _load("p2_44", "p2_44_export_c08_v2.py")
R = _load("p2_45", "p2_45_rerun_on_c01.py")
sys.path.insert(0, str(ROOT / "scripts"))
import p2_32_mil_sweep as S  # noqa: E402

IDS = ["h1", "h2", "tb1", "tb2", "c1", "c2", "x1"]
SPLIT = ["development", "development", "development", "development", "calibration", "calibration", "internal_test"]


def _fixture(tmp_path, cache_ids=IDS):
    rng = np.random.default_rng(0)
    reg = rng.normal(size=(len(cache_ids), 144, 16)).astype(np.float16)
    cache = tmp_path / "reg.npz"
    np.savez(cache, image_id=np.array(cache_ids), reg=reg)
    W = rng.normal(size=(5, 1, 16)).astype(np.float32)
    b = rng.normal(size=(5, 1)).astype(np.float32)
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    np.savez(bdir / "head.npz", W=W, b=b, seeds=np.array([17, 29, 43, 61, 79]))
    h = hashlib.sha256((bdir / "head.npz").read_bytes()).hexdigest()
    splits = tmp_path / "c01.csv"
    pd.DataFrame({"image_id": IDS, "split": SPLIT, "category": ["healthy"] * 7}).to_csv(splits, index=False)
    (bdir / "bundle.json").write_text(json.dumps({"model": {"model_id": "radino_regional_g12_max_bin",
                                                           "seeds": [17, 29, 43, 61, 79], "weight_sha256": h},
                                                 "splits_sha256": hashlib.sha256(splits.read_bytes()).hexdigest()}))
    return cache, bdir, splits, reg, W, b


def test_development_scores_match_builder_path(tmp_path):
    cache, bdir, splits, reg, W, b = _fixture(tmp_path)
    side = E.export(bdir, splits, "development", tmp_path / "c08.parquet", [cache])
    df = pd.read_parquet(tmp_path / "c08.parquet")
    assert side["rows"] == 4 and list(df.image_id) == ["h1", "h2", "tb1", "tb2"]
    Xr = S.repool(reg[:4], 12, 12)
    expected = np.mean([S.score(Xr, W[i], b[i], "max") for i in range(5)], axis=0)
    assert np.allclose(df.logit_tb.to_numpy(), expected, atol=1e-5)
    assert np.allclose(df.p_tb_raw.to_numpy(), 1 / (1 + np.exp(-expected)), atol=1e-5)
    sys.path.insert(0, str(ROOT / "src"))
    from tbcore.validators import validate_c08_scores
    validate_c08_scores(tmp_path / "c08.parquet")
    sidecar = json.loads((tmp_path / "c08.parquet.json").read_text())
    assert sidecar["head_sha256"] == side["head_sha256"]
    assert sidecar["model_status"].startswith("provisional")


def test_sealed_and_calibration_guards(tmp_path):
    cache, bdir, splits, *_ = _fixture(tmp_path)
    for sp in ("internal_test", "challenge_test", "excluded_duplicate"):
        with pytest.raises(SystemExit):
            E.export(bdir, splits, sp, tmp_path / "o.parquet", [cache])
    with pytest.raises(SystemExit):
        E.export(bdir, splits, "calibration", tmp_path / "o.parquet", [cache])
    E.export(bdir, splits, "calibration", tmp_path / "cal.parquet", [cache], allow_calibration=True)
    assert len(pd.read_parquet(tmp_path / "cal.parquet")) == 2


def test_missing_cache_and_tampered_head_stop(tmp_path):
    cache, bdir, splits, *_ = _fixture(tmp_path, cache_ids=IDS[:3] + ["z1", "z2", "z3", "z4"])
    with pytest.raises(SystemExit):                          # tb2 is not cached
        E.export(bdir, splits, "development", tmp_path / "o.parquet", [cache])
    second = tmp_path / "second"
    second.mkdir()
    cache, bdir, splits, *_ = _fixture(second)
    meta = json.loads((bdir / "bundle.json").read_text())
    meta["model"]["weight_sha256"] = "0" * 64
    (bdir / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        E.export(bdir, splits, "development", tmp_path / "o2.parquet", [cache])


def test_rerun_checks_hash_and_refuses_existing_output(tmp_path, capsys):
    splits = tmp_path / "c01.csv"
    splits.write_text("image_id,split,split_version\nh1,train,v1\n")
    good = hashlib.sha256(splits.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        R.main(["--splits", str(splits), "--c01-sha256", "0" * 64, "--out-dir", str(tmp_path / "o")])
    assert R.main(["--splits", str(splits), "--c01-sha256", good, "--out-dir", str(tmp_path / "o"), "--dry-run",
                   "--skip-d13"]) == 0
    printed = capsys.readouterr().out
    assert "d08_d09_sweep" in printed and "bundle_v2" in printed and "c08_development" in printed
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("x")
    with pytest.raises(SystemExit):
        R.main(["--splits", str(splits), "--c01-sha256", good, "--out-dir", str(busy), "--skip-d13"])


def test_plan_paths_are_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                              # a relative --out-dir must not land in the repo
    splits = tmp_path / "c01.csv"
    splits.write_text("image_id,split,split_version\nh1,train,v1\n")
    out = Path("rel_out").resolve()
    (tmp_path / R.EMB_DIR).mkdir(parents=True)
    np.savez(tmp_path / R.EMB_DIR / R.C04_EMB, emb=np.zeros((1, 2)), preproc_version=np.array("v1"))
    for _, cmd in R.plan(str(splits.resolve()), "a" * 64, out, 10, False, cache_root=Path(".")):
        for flag in ("--splits", "--out", "--bundle"):
            if flag in cmd:
                assert Path(cmd[cmd.index(flag) + 1]).is_absolute()
                assert Path(cmd[cmd.index(flag) + 1]).resolve() != (ROOT / "artifacts/p2/bundle_v2_regional")


def test_failed_step_stops_without_manifest(tmp_path, monkeypatch):
    splits = tmp_path / "c01.csv"
    splits.write_text("image_id,split,split_version\nh1,train,v1\n")
    good = hashlib.sha256(splits.read_bytes()).hexdigest()

    class Done:
        returncode = 1
    monkeypatch.setattr(R, "inputs_of", lambda steps: [])     # reach the step runner without real caches
    monkeypatch.setattr(R.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(SystemExit):
        R.main(["--splits", str(splits), "--c01-sha256", good + "  ", "--out-dir", str(tmp_path / "o"),
                "--skip-d13"])
    assert not (tmp_path / "o" / "rerun_manifest.json").exists()


def test_overlapping_caches_are_refused_with_a_count(tmp_path, capsys):
    cache, bdir, splits, reg, W, b = _fixture(tmp_path)
    extra = tmp_path / "extra.npz"                            # repeats two IDs with other features
    np.savez(extra, image_id=np.array(IDS[:2]), reg=np.zeros((2, 144, 16), np.float16))
    with pytest.raises(SystemExit) as e:
        E.load_cache([cache, extra])
    assert "2 image IDs appear in more than one cache" in str(e.value.code)
    for i in IDS:
        assert i not in str(e.value.code)
    with pytest.raises(SystemExit):
        E.export(bdir, splits, "development", tmp_path / "c08.parquet", [cache, extra])
    assert not (tmp_path / "c08.parquet").exists()


def _cut_bundle(tmp_path):
    """Bundle built on a train+development extract; the full C01 adds calibration and sealed rows."""
    cache, bdir, full, *_ = _fixture(tmp_path)
    df = pd.read_csv(full)
    cut = tmp_path / "extract_c01.csv"
    df[df.split == "development"].to_csv(cut, index=False)
    meta = json.loads((bdir / "bundle.json").read_text())
    meta["splits_sha256"] = hashlib.sha256(cut.read_bytes()).hexdigest()
    (bdir / "bundle.json").write_text(json.dumps(meta))
    return cache, bdir, full, cut


def test_full_c01_needs_the_extract_it_was_cut_from(tmp_path):
    cache, bdir, full, cut = _cut_bundle(tmp_path)
    with pytest.raises(SystemExit):
        E.export(bdir, full, "calibration", tmp_path / "o.parquet", [cache], allow_calibration=True)
    side = E.export(bdir, full, "calibration", tmp_path / "cal.parquet", [cache], allow_calibration=True,
                    bundle_splits=cut)
    assert side["rows"] == 2 and side["bundle_splits_kept"] == ["development"]
    with pytest.raises(SystemExit):                          # kept splits come from the extract itself
        E.export(bdir, full, "development", tmp_path / "d.parquet", [cache], bundle_splits=cut)


def test_extract_that_does_not_match_the_full_c01_is_refused(tmp_path):
    cache, bdir, full, cut = _cut_bundle(tmp_path)
    df = pd.read_csv(full)
    df.loc[df.image_id == "c1", "split"] = "development"     # a calibration image moved into development
    other = tmp_path / "other_full.csv"
    df.to_csv(other, index=False)
    with pytest.raises(SystemExit):
        E.export(bdir, other, "calibration", tmp_path / "o.parquet", [cache], allow_calibration=True,
                 bundle_splits=cut)
    wrong = tmp_path / "wrong_extract.csv"
    pd.read_csv(cut).iloc[:3].to_csv(wrong, index=False)
    with pytest.raises(SystemExit):                          # not the file the bundle records
        E.export(bdir, full, "calibration", tmp_path / "o2.parquet", [cache], allow_calibration=True,
                 bundle_splits=wrong)
