# -*- coding: utf-8 -*-
"""The C01 v1 re-run path on synthetic fixtures: no image ID in any message, required arguments,
the fusion copy, the v3 refusal, the missing-image embedder, the p2_03 split filter, the one
command end to end and the hash-checked promote.

    py -3 -m pytest tests/p2_cls/test_p2_rerun_v1.py -q
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_rerun_world as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


SWEEP = _load("p2_08_09_sweep_rv1", "p2_08_09_sweep_variants.py")
B37 = _load("p2_37_rv1", "p2_37_build_bundle_v2.py")
B39 = _load("p2_39_rv1", "p2_39_build_bundle_v3.py")
E44 = _load("p2_44_rv1", "p2_44_export_c08_v2.py")
R45 = _load("p2_45_rv1", "p2_45_rerun_on_c01.py")
M31B = _load("p2_31b_rv1", "p2_31b_embed_regional_missing.py")
E03 = _load("p2_03_rv1", "p2_03_embed.py")


def _no_ids(text):
    assert W.PREFIX not in text, "an image ID reached the output"


def _exit_text(excinfo):
    return str(excinfo.value.code if excinfo.value.code is not None else "")


# ------------------------------------------------------------------ 1. counts, not IDs
def test_error_paths_report_counts_not_ids(tmp_path, capsys):
    w = W.build(tmp_path, regional_drop=3)
    bdir = tmp_path / "b"
    bdir.mkdir()
    np.savez(bdir / "head.npz", W=np.zeros((5, 1, W.DIM), np.float32), b=np.zeros((5, 1), np.float32),
             seeds=np.arange(5))
    (bdir / "bundle.json").write_text(json.dumps({"model": {"model_id": "m", "seeds": [1],
                                                            "weight_sha256": W.sha(bdir / "head.npz")},
                                                  "splits_sha256": w["c01_sha"]}))
    with pytest.raises(SystemExit) as e:                                         # p2_44 missing cache rows
        E44.export(bdir, w["c01"], "development", tmp_path / "o.parquet", [w["reg_cache"]])
    assert "3 development images" in _exit_text(e)
    _no_ids(_exit_text(e))
    with pytest.raises(SystemExit) as e:                                         # p2_37 missing cache rows
        B37.main(["--splits", str(w["c01"]), "--out", str(tmp_path / "nb"), "--cache", str(w["reg_cache"]),
                  "--no-fusion"])
    assert _exit_text(e).startswith("3 train/development")
    _no_ids(_exit_text(e))
    with pytest.raises(SystemExit) as e:                                         # sweep: variant short of rows
        SWEEP.load_variant("full_clahe0", want_ids=["%sxx%03d" % (W.PREFIX, k) for k in range(4)],
                           emb_dir=w["emb_dir"])
    _no_ids(_exit_text(e))
    bad = w["c01_frame"].copy()
    bad.loc[bad.split == "train", "tb_label"] = 1 - bad.loc[bad.split == "train", "tb_label"]
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit) as e:                                         # sweep: label mismatch
        SWEEP.splits_for(list(bad.image_id), str(tmp_path / "bad.csv"))
    _no_ids(_exit_text(e))
    _no_ids(capsys.readouterr().out)


def test_sweep_and_p2_37_have_no_silent_split_default(tmp_path):
    with pytest.raises(SystemExit):
        SWEEP.main(["--out", str(tmp_path / "x.json")])                          # --splits required
    w = W.build(tmp_path)
    with pytest.raises(SystemExit):
        SWEEP.main(["--splits", str(w["c01"])])                                  # --out required
    with pytest.raises(SystemExit):
        B37.main(["--out", str(tmp_path / "nb"), "--no-fusion"])                 # --splits required
    with pytest.raises(SystemExit):
        B37.main(["--splits", str(w["c01"]), "--no-fusion"])                     # --out required


# ------------------------------------------------------------------ 2. p2_37
def test_p2_37_copies_fusion_without_any_vietnam_read(tmp_path, monkeypatch):
    w = W.build(tmp_path)
    real_open, real_csv = open, pd.read_csv

    def no_vietnam(f):
        assert "vietnam" not in str(f).lower(), "p2_37 read a Vietnam file"
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: (no_vietnam(f), real_open(f, *a, **k))[1])
    monkeypatch.setattr(pd, "read_csv", lambda f, *a, **k: (no_vietnam(f), real_csv(f, *a, **k))[1])
    out = tmp_path / "bundle"
    assert B37.main(["--splits", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--out", str(out),
                     "--cache", str(w["reg_cache"]), "--fusion-from", str(w["fusion"])]) == 0
    meta = json.loads((out / "bundle.json").read_text())
    assert (out / "fusion.json").read_bytes() == w["fusion"].read_bytes()
    assert meta["fusion_sha256"] == W.sha(w["fusion"]) == W.sha(out / "fusion.json")
    assert meta["model"]["weight_sha256"] == W.sha(out / "head.npz")
    assert meta["splits_sha256"] == w["c01_sha"]
    assert meta["training_rows"]["n"] == int(((w["c01_frame"].split == "train")
                                              & (w["c01_frame"].category != "sick_non_tb")).sum())
    with pytest.raises(SystemExit):                                               # fusion hash pinned
        B37.main(["--splits", str(w["c01"]), "--out", str(tmp_path / "b2"), "--cache", str(w["reg_cache"]),
                  "--fusion-from", str(w["fusion"]), "--fusion-sha256", "0" * 64])
    with pytest.raises(SystemExit):                                               # non-empty out dir
        B37.main(["--splits", str(w["c01"]), "--out", str(out), "--cache", str(w["reg_cache"]), "--no-fusion"])


def test_p2_37_refuses_internal_test_in_cache_and_the_served_dir(tmp_path):
    w = W.build(tmp_path)
    c01 = w["c01_frame"]
    leak = tmp_path / "leak.npz"
    ids = c01[c01.split.isin(["train", "development", "internal_test"])].image_id
    np.savez(leak, image_id=ids.to_numpy().astype("<U48"),
             reg=np.zeros((len(ids), 144, W.DIM), np.float16))
    with pytest.raises(SystemExit) as e:
        B37.main(["--splits", str(w["c01"]), "--out", str(tmp_path / "nb"), "--cache", str(leak), "--no-fusion"])
    assert "refusing" in _exit_text(e) and "10 internal_test" in _exit_text(e)
    _no_ids(_exit_text(e))
    for extra, needle in ((["challenge_test"], "5 challenge_test"), (["internal_test", "challenge_test"],
                                                                     "10 internal_test, 5 challenge_test")):
        ids = c01[c01.split.isin(["train", "development"] + extra)].image_id
        np.savez(leak, image_id=ids.to_numpy().astype("<U48"), reg=np.zeros((len(ids), 144, W.DIM), np.float16))
        with pytest.raises(SystemExit) as e:
            B37.main(["--splits", str(w["c01"]), "--out", str(tmp_path / "nb"), "--cache", str(leak), "--no-fusion"])
        assert "refusing" in _exit_text(e) and needle in _exit_text(e)
        _no_ids(_exit_text(e))
        assert not (tmp_path / "nb").exists()
    with pytest.raises(SystemExit) as e:
        B37.main(["--splits", str(w["c01"]), "--out", str(B37.SERVED), "--no-fusion"])
    assert "served bundle" in _exit_text(e)


# ------------------------------------------------------------------ 3. p2_39
def test_p2_39_refuses_a_split_other_than_the_provisional(tmp_path):
    w = W.build(tmp_path)
    out = tmp_path / "v3"
    with pytest.raises(SystemExit) as e:
        B39.main(["--splits", str(w["c01"]), "--out", str(out)])
    assert "refusing" in _exit_text(e) and "trained on the provisional" in _exit_text(e)
    assert not out.exists()
    with pytest.raises(SystemExit):
        B39.main(["--splits", str(w["c01"])])                                     # --out required


# ------------------------------------------------------------------ 4. p2_31b
def test_p2_31b_embeds_only_missing_unsealed_images_into_a_new_file(tmp_path, capsys):
    w = W.build(tmp_path, regional_drop=3)
    out = tmp_path / "extra.npz"
    before = W.sha(w["reg_cache"])
    stub = W.StubEmbedder()
    seen = []

    def loader(i):
        seen.append(i)
        return W.stub_loader(i)
    assert M31B.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--cache", str(w["reg_cache"]),
                      "--out", str(out), "--batch", "2"], embedder=stub, loader=loader) == 0
    c01 = w["c01_frame"]
    with np.load(w["reg_cache"]) as z:
        cached = set(z["image_id"].tolist())
    expected = set(c01[c01.split.isin(["train", "development", "calibration"])].image_id) - cached
    assert set(seen) == expected and len(expected) == 3 + 10                    # 3 dropped dev + calibration
    with np.load(out) as z:
        assert set(z["image_id"].tolist()) == expected and z["reg"].shape == (13, 144, W.DIM)
    assert not set(seen) & set(c01[c01.split.isin(["internal_test", "challenge_test"])].image_id)
    assert W.sha(w["reg_cache"]) == before                                       # the old cache is untouched
    side = json.loads(Path(str(out) + ".json").read_text())
    assert side["rows"] == 13 and side["to_embed"] == {"calibration": 10, "development": 3}
    with pytest.raises(SystemExit):                                               # never overwrites
        M31B.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--cache", str(w["reg_cache"]),
                   "--out", str(out)], embedder=stub, loader=loader)
    for sealed in ("internal_test", "challenge_test"):
        with pytest.raises(SystemExit) as e:
            M31B.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--cache", str(w["reg_cache"]),
                       "--out", str(tmp_path / "s.npz"), "--splits", sealed], embedder=stub, loader=loader)
        assert "refusing" in _exit_text(e)
    captured = capsys.readouterr()
    _no_ids(captured.out + captured.err + json.dumps(side))


def test_p2_31b_dry_run_loads_no_model(tmp_path, capsys):
    w = W.build(tmp_path, regional_drop=2)

    class Boom:
        def embed(self, images):
            raise AssertionError("dry run must not embed")
    assert M31B.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--cache", str(w["reg_cache"]),
                      "--out", str(tmp_path / "x.npz"), "--dry-run"], embedder=Boom()) == 0
    assert not (tmp_path / "x.npz").exists()
    _no_ids(capsys.readouterr().out)


# ------------------------------------------------------------------ 6. p2_03
def test_p2_03_split_filter_drops_sealed_and_unknown_rows(tmp_path):
    w = W.build(tmp_path)
    man = pd.DataFrame({"image_id": list(w["c01_frame"].image_id) + ["%szz999" % W.PREFIX],
                        "src_path": "x", "crop_box": None})
    df, counts = E03.keep_unsealed(man, w["c01"], w["c01_sha"])
    sealed = set(w["c01_frame"][w["c01_frame"].split.isin(["internal_test", "challenge_test"])].image_id)
    assert not set(df.image_id) & sealed and len(df) == 110
    assert counts == {"kept": 110, "not_in_c01": 1, "dropped_internal_test": 10, "dropped_challenge_test": 5}
    with pytest.raises(SystemExit):
        E03.keep_unsealed(man, w["c01"], "0" * 64)
    with pytest.raises(SystemExit):                                               # manifest needs the split
        E03.main(["--manifest", "m.parquet", "--variant", "full_clahe0", "--out", str(tmp_path / "o.npz")])


# ------------------------------------------------------------------ 4+5. one command, then promote
def test_p2_45_end_to_end_on_fixtures_then_promote(tmp_path, capfd):
    w = W.build(tmp_path, regional_drop=2)
    extra = tmp_path / "extra.npz"
    M31B.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--cache", str(w["reg_cache"]),
               "--out", str(extra), "--splits", "train", "development"],
              embedder=W.StubEmbedder(), loader=W.stub_loader)
    run = tmp_path / "run"
    argv = ["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--out-dir", str(run),
            "--cache-root", str(w["root"]), "--extra-cache", str(extra), "--fusion-from", str(w["fusion"]),
            "--boot", "20", "--provisional", str(w["provisional"]), "--provisional-sha256", W.sha(w["provisional"]),
            "--seal", str(w["seal"]), "--seal-split", str(w["provisional"]), "--exposure-events", str(w["events"])]
    assert R45.main(argv) == 0
    m = json.loads((run / "rerun_manifest.json").read_text())
    assert m["steps"] == ["exposure", "d08_d09_sweep", "bundle_v2", "c08_development", "d13_draft"]
    assert m["split_version"] == "v1"
    assert "radino_tbx11k_full_clahe0_c04_v1.npz" in m["inputs"]
    for k, v in m["outputs"].items():
        assert W.sha(run / k) == v
    c08 = pd.read_parquet(run / "c08_development.parquet")
    labels = pd.read_parquet(run / "c08_development_labels.parquet")
    joined = c08.merge(labels, on=["image_id", "split"], validate="1:1")
    assert len(joined) == 40 and set(c08.split) == {"development"}
    assert np.isfinite(c08.logit_tb).all()
    c01 = w["c01_frame"].set_index("image_id")
    assert (joined.tb_label.to_numpy() == c01.loc[joined.image_id, "tb_label"].to_numpy()).all()
    d13 = json.loads((run / "d13_ood_gate_draft.json").read_text())
    assert d13["value"]["original_rule"]["ood_threshold"] is not None and "locked" not in d13
    exp = json.loads((run / "exposure_c01.json").read_text())
    assert exp["by_split"]["internal_test"]["sealed_rehearsal"] == 10
    sweep = json.loads((run / "d08_d09_sweep.json").read_text())
    assert sweep["n_dev"] == 40 and sweep["splits_sha256"] == w["c01_sha"]
    for r in sweep["variants"]:                                                  # embedding provenance
        assert r["emb_source"] in ("c04", "standin") and len(r["emb_sha256"]) == 64
    printed = capfd.readouterr()
    _no_ids(printed.out + printed.err)
    for p in run.rglob("*.json"):
        if p.name != "rerun_manifest.json":
            _no_ids(p.read_text())
    _no_ids((run / "exposure_c01.md").read_text())

    served = tmp_path / "served"
    served.mkdir()
    (served / "README.md").write_text("kept")
    (served / "fusion.json").write_text("{}")
    with pytest.raises(SystemExit):                                               # wrong C01
        R45.main(["promote", "--run-dir", str(run), "--c01-sha256", "0" * 64, "--to", str(served)])
    assert R45.main(["promote", "--run-dir", str(run), "--c01-sha256", w["c01_sha"], "--to", str(served)]) == 0
    for f in ("head.npz", "bundle.json", "fusion.json"):
        assert W.sha(served / f) == m["outputs"]["bundle_v2_regional/" + f]
    assert (served / "README.md").read_text() == "kept"
    rec = json.loads((served / "promotion.json").read_text())
    assert rec["manifest_sha256"] == W.sha(run / "rerun_manifest.json")

    head = run / "bundle_v2_regional/head.npz"                                    # tamper -> refused
    raw = bytearray(head.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    head.write_bytes(bytes(raw))
    with pytest.raises(SystemExit) as e:
        R45.promote(run, w["c01_sha"], tmp_path / "served2")
    assert "no longer match" in _exit_text(e) and not (tmp_path / "served2").exists()


def test_p2_45_reports_missing_caches_before_running(tmp_path, monkeypatch):
    w = W.build(tmp_path)
    monkeypatch.setattr(R45.subprocess, "run", lambda *a, **k: pytest.fail("a step ran"))
    with pytest.raises(SystemExit) as e:
        R45.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--out-dir", str(tmp_path / "o"),
                  "--cache-root", str(tmp_path / "nowhere"), "--skip-exposure", "--skip-d13"])
    assert "missing inputs" in _exit_text(e)
    with pytest.raises(SystemExit) as e:                    # with D13: the C04 embedding is named first
        R45.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--out-dir", str(tmp_path / "o"),
                  "--cache-root", str(tmp_path / "nowhere"), "--skip-exposure"])
    assert "C04 global embedding" in _exit_text(e)


def test_p2_45_dry_run_lists_every_step_with_cache_root(tmp_path, capsys):
    w = W.build(tmp_path)
    assert R45.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--out-dir", str(tmp_path / "o"),
                     "--cache-root", str(w["root"]), "--dry-run"]) == 0
    out = capsys.readouterr().out
    for step in ("exposure", "d08_d09_sweep", "bundle_v2", "c08_development", "d13_draft"):
        assert step in out
    assert str(w["root"].resolve()) in out and "--labels-out" in out
    assert str(R45.SERVED) + " " not in out                                    # never written by a run


# ------------------------------------------------------------------ C01 must be v1, D13 on C04 only
def test_p2_45_refuses_a_v0_c01_even_with_its_own_sha(tmp_path, monkeypatch, capsys):
    w = W.build(tmp_path)
    monkeypatch.setattr(R45.subprocess, "run", lambda *a, **k: pytest.fail("a step ran"))
    for version in ("v0", None):
        c01 = w["c01_frame"].copy()
        if version is None:
            c01 = c01.drop(columns=["split_version"])
        else:
            c01.loc[c01.index[:3], "split_version"] = version
        p = tmp_path / ("c01_%s.csv" % version)
        c01.to_csv(p, index=False)
        with pytest.raises(SystemExit) as e:
            R45.main(["--c01", str(p), "--c01-sha256", W.sha(p), "--out-dir", str(tmp_path / "o"),
                      "--cache-root", str(w["root"]), "--skip-exposure"])
        assert "split_version" in _exit_text(e)
        _no_ids(_exit_text(e))
    assert not (tmp_path / "o").exists()


def test_p2_45_promote_refuses_a_manifest_without_split_version_v1(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "bundle_v2_regional").mkdir(parents=True)
    for version in (None, "v0"):
        m = {"splits_sha256": "a" * 64, "steps": ["bundle_v2", "c08_development"], "outputs": {}}
        if version:
            m["split_version"] = version
        (run / "rerun_manifest.json").write_text(json.dumps(m))
        with pytest.raises(SystemExit) as e:
            R45.verify_run(run, "a" * 64)
        assert "split_version" in _exit_text(e)
        with pytest.raises(SystemExit):
            R45.promote(run, "a" * 64, tmp_path / "served")
    assert not (tmp_path / "served").exists()


def test_p2_45_d13_refuses_the_v0_stand_in_embedding(tmp_path):
    emb = tmp_path / "emb"
    emb.mkdir()
    (emb / "radino_tbx11k_full_clahe0_v1.npz").write_bytes(b"stand-in")
    with pytest.raises(SystemExit) as e:
        R45.global_emb(emb)
    assert "c04" in _exit_text(e).lower()
    c04 = emb / "radino_tbx11k_full_clahe0_c04_v1.npz"
    # the name is not enough: a stand-in (or unstamped) file saved under the C04 name is refused
    for stamp in ("v0-p2-standin", None):
        np.savez(c04, emb=np.zeros((1, 2)), **({"preproc_version": np.array(stamp)} if stamp else {}))
        with pytest.raises(SystemExit) as e:
            R45.global_emb(emb)
        assert "preproc_version" in _exit_text(e)
    np.savez(c04, emb=np.zeros((1, 2)), preproc_version=np.array("v1"))
    assert R45.global_emb(emb).name == "radino_tbx11k_full_clahe0_c04_v1.npz"
