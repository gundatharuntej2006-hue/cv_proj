# -*- coding: utf-8 -*-
"""Hardening of the C01 v1 re-run path: provenance of every embedding that feeds a v1 result,
bundle/split consistency, promote safety, and refusals on NaN or empty inputs. Synthetic world only
(tests/p2_cls/p2_rerun_world.py); every image ID starts with W.PREFIX and must never be printed.

    py -3 -m pytest tests/p2_cls/test_p2_hardening.py -q
"""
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


SWEEP = _load("p2_08_09_sweep_hd", "p2_08_09_sweep_variants.py")
R45 = _load("p2_45_hd", "p2_45_rerun_on_c01.py")


def _exit_text(excinfo):
    return str(excinfo.value.code if excinfo.value.code is not None else "")


def _no_ids(text):
    assert W.PREFIX not in text, "an image ID reached the output"


def _variant(w, name, preproc, shift=0.0):
    """A variant file shaped like the world's reference, stamped with `preproc` (None: unstamped)."""
    with np.load(w["emb_dir"] / "radino_tbx11k_full_clahe0_c04_v1.npz") as z:
        ids, emb = z["image_id"], z["emb"].astype(np.float32) + shift
    extra = {} if preproc is None else {"preproc_version": np.array(preproc)}
    np.savez(w["emb_dir"] / name, image_id=ids, emb=emb.astype(np.float16), **extra)


# ------------------------------------------------------------------ sweep provenance
def test_sweep_provenance_comes_from_the_stamp_not_the_file_name(tmp_path, capsys):
    """C04-built crop/CLAHE files are named *_v1.npz (as in the real cache): they are c04, not
    stand-ins; a *_v1.npz stamped v0-p2-standin is a stand-in."""
    w = W.build(tmp_path)
    _variant(w, "radino_tbx11k_crop_m0.10_clahe0_v1.npz", "v1", 0.01)
    _variant(w, "radino_tbx11k_full_clahe1_v1.npz", "v0-p2-standin", 0.02)
    out = tmp_path / "sweep.json"
    SWEEP.main(["--splits", str(w["c01"]), "--out", str(out), "--boot", "20", "--emb-dir", str(w["emb_dir"]),
                "--variants", "full_clahe0", "crop_m0.10_clahe0", "full_clahe1"])
    rec = {r["variant"]: r for r in json.loads(out.read_text())["variants"]}
    assert rec["full_clahe0"]["emb_source"] == "c04" and rec["full_clahe0"]["preproc_version"] == "v1"
    assert rec["crop_m0.10_clahe0"]["emb_source"] == "c04"
    assert rec["full_clahe1"]["emb_source"] == "standin"
    assert rec["full_clahe1"]["preproc_version"] == "v0-p2-standin"
    _no_ids(capsys.readouterr().out)


@pytest.mark.parametrize("preproc", ["v0-p2-standin", None])
def test_sweep_require_v1_refuses_any_stand_in_or_unstamped_variant(tmp_path, preproc):
    w = W.build(tmp_path)
    _variant(w, "radino_tbx11k_full_clahe1_v1.npz", preproc)
    out = tmp_path / "sweep.json"
    with pytest.raises(SystemExit) as e:
        SWEEP.main(["--splits", str(w["c01"]), "--out", str(out), "--boot", "20",
                    "--emb-dir", str(w["emb_dir"]), "--variants", "full_clahe0", "full_clahe1", "--require-v1"])
    assert "full_clahe1" in _exit_text(e) and "1 variant" in _exit_text(e)
    assert not out.exists()


def test_sweep_require_v1_refuses_a_stand_in_reference_even_under_the_c04_name(tmp_path):
    w = W.build(tmp_path)
    _variant(w, "radino_tbx11k_full_clahe0_c04_v1.npz", "v0-p2-standin")
    with pytest.raises(SystemExit) as e:
        SWEEP.main(["--splits", str(w["c01"]), "--out", str(tmp_path / "s.json"), "--boot", "20",
                    "--emb-dir", str(w["emb_dir"]), "--variants", "full_clahe0", "--require-v1"])
    assert "full_clahe0=v0-p2-standin" in _exit_text(e)


def test_p2_45_runs_the_sweep_with_require_v1(tmp_path):
    w = W.build(tmp_path)
    steps = dict(R45.plan(str(w["c01"]), w["c01_sha"], tmp_path / "o", 20, False, w["root"], d13=False))
    assert "--require-v1" in steps["d08_d09_sweep"]


# ------------------------------------------------------------------ p2_44: bundle and C01 must match
E44 = _load("p2_44_hd", "p2_44_export_c08_v2.py")
B37 = _load("p2_37_hd", "p2_37_build_bundle_v2.py")


def _bundle_on(w, splits, out):
    B37.main(["--splits", str(splits), "--out", str(out), "--cache", str(w["reg_cache"]), "--no-fusion"])
    return out


def test_p2_44_refuses_a_bundle_built_on_another_c01(tmp_path, capsys):
    """The provisional head trained on images that v1 puts in development (the world swaps 20):
    scoring v1 development with it would be scoring training images."""
    w = W.build(tmp_path)
    prov = w["c01_frame"].copy()                        # same rows, the world's provisional split
    swap = pd.read_csv(w["provisional"], dtype={"image_id": str}).set_index("image_id").split
    prov["split"] = prov.image_id.map(swap)
    prov_path = tmp_path / "prov_full.csv"
    prov.to_csv(prov_path, index=False)
    bundle = _bundle_on(w, prov_path, tmp_path / "b_prov")
    with pytest.raises(SystemExit) as e:
        E44.export(bundle, w["c01"], "development", tmp_path / "o.parquet", [w["reg_cache"]])
    assert "built on C01" in _exit_text(e) and not (tmp_path / "o.parquet").exists()
    _no_ids(_exit_text(e) + capsys.readouterr().out)
    meta = json.loads((bundle / "bundle.json").read_text())   # a pre-record bundle: no splits_sha256
    del meta["splits_sha256"]
    (bundle / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit) as e:
        E44.export(bundle, w["c01"], "development", tmp_path / "o.parquet", [w["reg_cache"]])
    assert "no splits_sha256" in _exit_text(e)
    good = _bundle_on(w, w["c01"], tmp_path / "b_v1")             # built on this C01: accepted
    assert E44.export(good, w["c01"], "development", tmp_path / "ok.parquet", [w["reg_cache"]])["rows"] == 40


# ------------------------------------------------------------------ p2_45 promote: no half-replaced bundle
def _bundle(d, tag, fusion=True):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "head.npz", W=np.full((5, 1, 4), tag, np.float32), b=np.zeros((5, 1), np.float32))
    meta = {"model": {"model_id": "m", "seeds": [1], "weight_sha256": W.sha(d / "head.npz")},
            "splits_sha256": "a" * 64}
    if fusion:
        (d / "fusion.json").write_text(json.dumps({"tag": tag}))
        meta["fusion_sha256"] = W.sha(d / "fusion.json")
    (d / "bundle.json").write_text(json.dumps(meta))


def _run(tmp_path, fusion=True):
    run = tmp_path / "run"
    _bundle(run / "bundle_v2_regional", 2.0, fusion)
    (run / "c08_development.parquet").write_bytes(b"c08")
    outs = {p.relative_to(run).as_posix(): W.sha(p) for p in run.rglob("*") if p.is_file()}
    (run / "rerun_manifest.json").write_text(json.dumps({
        "splits_sha256": "a" * 64, "split_version": "v1", "steps": ["bundle_v2", "c08_development"],
        "outputs": outs, "splits_file": "c01.csv"}))
    return run


def _consistent(d):
    meta = json.loads((d / "bundle.json").read_text())
    ok = W.sha(d / "head.npz") == meta["model"]["weight_sha256"]
    if meta.get("fusion_sha256"):
        ok = ok and (d / "fusion.json").is_file() and W.sha(d / "fusion.json") == meta["fusion_sha256"]
    return ok and ((d / "fusion.json").is_file() == bool(meta.get("fusion_sha256")))


def test_p2_45_promote_failing_mid_copy_leaves_the_served_bundle_untouched(tmp_path, monkeypatch):
    run, served = _run(tmp_path), tmp_path / "served"
    _bundle(served, 1.0)
    (served / "promotion.json").write_text("{}")
    before = {p.name: W.sha(p) for p in served.iterdir()}
    real, calls = R45.shutil.copyfile, []

    def flaky(a, b):
        calls.append(a)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(a, b)

    monkeypatch.setattr(R45.shutil, "copyfile", flaky)
    with pytest.raises(OSError):
        R45.promote(run, "a" * 64, served)
    assert {p.name: W.sha(p) for p in served.iterdir()} == before and _consistent(served)
    assert [p.name for p in tmp_path.iterdir() if "staging" in p.name] == []
    monkeypatch.setattr(R45.shutil, "copyfile", real)       # rerun after the failure completes the promote
    R45.promote(run, "a" * 64, served)
    assert _consistent(served) and W.sha(served / "head.npz") == W.sha(run / "bundle_v2_regional/head.npz")
    assert json.loads((served / "promotion.json").read_text())["splits_sha256"] == "a" * 64


def test_p2_45_promote_crash_between_replacements_is_refused_by_api_v2(tmp_path, monkeypatch):
    """bundle.json is replaced last and promotion.json is removed first, so a crash in between leaves a
    bundle api_v2 refuses (hash mismatch) and no promotion record, never a silently mixed one."""
    from p2_cls import api_v2
    run, served = _run(tmp_path, fusion=False), tmp_path / "served"
    _bundle(served, 1.0)                                      # old bundle has a fusion block, new one not
    (served / "promotion.json").write_text("{}")
    real = R45.os.replace

    def crash(a, b):
        if Path(b).name == "bundle.json":
            raise OSError("power cut")
        return real(a, b)

    monkeypatch.setattr(R45.os, "replace", crash)
    with pytest.raises(OSError):
        R45.promote(run, "a" * 64, served)
    assert not (served / "promotion.json").exists() and not (served / "fusion.json").exists()
    api_v2._BUNDLES.clear()
    with pytest.raises(ValueError):
        api_v2.load(served)
    monkeypatch.setattr(R45.os, "replace", real)
    R45.promote(run, "a" * 64, served)
    assert _consistent(served) and (served / "promotion.json").is_file()
    api_v2._BUNDLES.clear()
    assert api_v2.load(served)["fusion"] is None
    api_v2._BUNDLES.clear()


def test_p2_45_promote_crash_never_serves_an_unattested_fusion_block(tmp_path, monkeypatch):
    """Round-3 note 8: old bundle without fusion, byte-identical head, new run adds fusion. A crash
    before bundle.json lands leaves the new fusion.json beside the old bundle.json; api_v2 must
    serve the old bundle as it stands (no fusion), never the unchecked block."""
    from p2_cls import api_v2
    run, served = _run(tmp_path, fusion=True), tmp_path / "served"
    _bundle(served, 2.0, fusion=False)                        # same head bytes, no fusion block
    assert W.sha(served / "head.npz") == W.sha(run / "bundle_v2_regional/head.npz")
    real = R45.os.replace

    def crash(a, b):
        if Path(b).name == "bundle.json":
            raise OSError("power cut")
        return real(a, b)

    monkeypatch.setattr(R45.os, "replace", crash)
    with pytest.raises(OSError):
        R45.promote(run, "a" * 64, served)
    assert (served / "fusion.json").is_file() and "fusion_sha256" not in json.loads((served / "bundle.json").read_text())
    api_v2._BUNDLES.clear()
    try:
        b = api_v2.load(served)
        assert b["fusion"] is None and b["fusion_refused"]
    finally:
        api_v2._BUNDLES.clear()
    monkeypatch.setattr(R45.os, "replace", real)
    R45.promote(run, "a" * 64, served)                        # the rerun completes it: fusion now attested
    try:
        assert _consistent(served) and api_v2.load(served)["fusion"] == {"tag": 2.0}
    finally:
        api_v2._BUNDLES.clear()


def test_every_v2_loader_refuses_what_api_v2_refuses(tmp_path, monkeypatch):
    """The same crash-window state through pipeline_v2.load_bundle_v2 and serve_v2's loader (which
    p2_38 / p2_40 also use): the unattested fusion.json is never served, the head still is, and a
    head or recorded fusion that does not match bundle.json is refused outright."""
    from p2_cls import pipeline_v2 as P
    S = _load("serve_v2_hd", "serve_v2.py")
    run, served = _run(tmp_path, fusion=True), tmp_path / "served"
    _bundle(served, 2.0, fusion=False)
    real = R45.os.replace

    def crash(a, b):
        if Path(b).name == "bundle.json":
            raise OSError("power cut")
        return real(a, b)

    monkeypatch.setattr(R45.os, "replace", crash)
    with pytest.raises(OSError):
        R45.promote(run, "a" * 64, served)
    monkeypatch.setenv("P2_BUNDLE", str(served))
    for b in (P.load_bundle_v2(served), S._bundle()):
        assert b["fusion"] is None and b["fusion_refused"] and b["W"].shape == (5, 1, 4)
    S._V2["bundle"] = None

    bad_head, bad_fusion = tmp_path / "bad_head", tmp_path / "bad_fusion"
    _bundle(bad_head, 1.0)
    np.savez(bad_head / "head.npz", W=np.full((5, 1, 4), 9.0, np.float32), b=np.zeros((5, 1), np.float32))
    _bundle(bad_fusion, 1.0)
    (bad_fusion / "fusion.json").write_text(json.dumps({"tag": 9.0}))
    for d, why in ((bad_head, "weight_sha256"), (bad_fusion, "fusion_sha256")):
        with pytest.raises(ValueError, match=why):
            P.load_bundle_v2(d)
        monkeypatch.setenv("P2_BUNDLE", str(d))
        with pytest.raises(ValueError, match=why):
            S._bundle()
        S._V2["bundle"] = None


# ------------------------------------------------------------------ p2_48: non-finite or empty inputs
D48 = _load("p2_48_hd", "p2_48_d13_ood_gate.py")


def _aliens(w):
    return {n: str(w["emb_dir"] / f) for n, f in R45.ALIENS.items()}


@pytest.mark.parametrize("split", ["train", "development"])
def test_p2_48_refuses_non_finite_train_or_development_vectors(tmp_path, capsys, split):
    w = W.build(tmp_path)
    src = w["emb_dir"] / R45.C04_EMB
    with np.load(src) as z:
        d = {k: z[k] for k in z.files}
    rows = np.flatnonzero(w["c01_frame"].split.to_numpy() == split)[:2]
    d["emb"][rows, 3] = np.nan
    np.savez(src, **d)
    with pytest.raises(SystemExit) as e:
        D48.draft(w["c01"], w["c01_sha"], src, _aliens(w))
    assert "2 %s" % split in _exit_text(e) and "finite" in _exit_text(e)
    _no_ids(_exit_text(e) + capsys.readouterr().out)


def test_p2_48_refuses_a_non_finite_or_empty_alien_pool(tmp_path):
    w = W.build(tmp_path)
    emb = w["emb_dir"] / R45.C04_EMB
    assert D48.draft(w["c01"], w["c01_sha"], emb, _aliens(w))["value"]["amended_rule"]["ood_threshold"] is not None
    bad = tmp_path / "alien_nan.npz"
    e0 = np.zeros((4, W.DIM), np.float16)
    e0[1, 0] = np.nan
    np.savez(bad, emb=e0)
    with pytest.raises(SystemExit) as e:
        D48.draft(w["c01"], w["c01_sha"], emb, {**_aliens(w), "bad": str(bad)})
    assert "bad" in _exit_text(e) and "finite" in _exit_text(e)
    empty = tmp_path / "alien_empty.npz"
    np.savez(empty, emb=np.zeros((0, W.DIM), np.float16))
    with pytest.raises(SystemExit) as e:
        D48.draft(w["c01"], w["c01_sha"], emb, {**_aliens(w), "empty": str(empty)})
    assert "empty" in _exit_text(e)


# ------------------------------------------------------------------ p2_cls.embed: resume across runs
class _FakeEmbedder:
    def __init__(self, device=None, batch=16):
        from p2_cls import contracts as K
        self.dim = K.EMB_DIM

    def embed(self, images):
        e = np.zeros((len(images), self.dim), np.float16)
        e[:, 0] = 1
        return e


def _crash_after_shard_1(E, monkeypatch, df, out, preproc):
    real = E.write_shard

    def explode(o, idx, ids, emb):
        real(o, idx, ids, emb)
        if idx == 1:
            raise RuntimeError("crash")
    monkeypatch.setattr(E, "write_shard", explode)
    with pytest.raises(RuntimeError):
        E.run(df, E.parse_variant("full_clahe0"), out, preproc, log=lambda *_: None)
    monkeypatch.setattr(E, "write_shard", real)


def test_embed_resume_refuses_shards_from_another_preprocessing_or_image_set(tmp_path, monkeypatch, capsys):
    """A crashed stand-in run (or one over another C01 filter) must not be resumed into a file stamped v1."""
    from p2_cls import embed as E
    monkeypatch.setattr(E, "SHARD", 4)
    monkeypatch.setattr(E, "Embedder", _FakeEmbedder)
    monkeypatch.setattr(E, "read_image", lambda path, box: np.zeros((8, 8), np.uint8))
    ids = ["%s%03d" % (W.PREFIX, k) for k in range(12)]
    df = pd.DataFrame({"image_id": ids, "src_path": "x", "crop_box": None})
    v, quiet = E.parse_variant("full_clahe0"), (lambda *_: None)

    out = tmp_path / "a.npz"
    _crash_after_shard_1(E, monkeypatch, df, out, E.STANDIN_PREPROC)
    with pytest.raises(SystemExit) as e:
        E.run(df, v, out, E.REAL_PREPROC, log=quiet)
    assert "--no-resume" in _exit_text(e) and not out.exists()
    E.run(df, v, out, E.REAL_PREPROC, resume=False, log=quiet)
    with np.load(out) as z:
        assert str(z["preproc_version"]) == E.REAL_PREPROC and len(z["image_id"]) == 12

    out = tmp_path / "b.npz"                                   # same preprocessing, other images
    _crash_after_shard_1(E, monkeypatch, df, out, E.REAL_PREPROC)
    other = df.assign(image_id=["%sz%03d" % (W.PREFIX, k) for k in range(12)])
    with pytest.raises(SystemExit) as e:
        E.run(other, v, out, E.REAL_PREPROC, log=quiet)
    assert "--no-resume" in _exit_text(e) and not out.exists()
    _no_ids(_exit_text(e) + capsys.readouterr().out)
    E.run(df, v, out, E.REAL_PREPROC, log=quiet)               # the same run resumes as before
    with np.load(out) as z:
        assert list(z["image_id"]) == ids
    assert not Path(str(out) + ".partial").exists()


# ------------------------------------------------------------------ p2_31b: no NaN into a write-once cache
M31B = _load("p2_31b_hd", "p2_31b_embed_regional_missing.py")


def test_p2_31b_refuses_to_write_non_finite_regional_features(tmp_path, capsys):
    w = W.build(tmp_path, regional_drop=3)
    out = tmp_path / "extra.npz"

    class NanEmbedder(W.StubEmbedder):
        def embed(self, images):
            e = super().embed(images)
            e[0, 7, 1] = np.nan
            return e
    with pytest.raises(SystemExit) as e:
        M31B.main(["--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--cache", str(w["reg_cache"]),
                   "--out", str(out), "--batch", "4"], embedder=NanEmbedder(), loader=W.stub_loader)
    assert "not finite" in _exit_text(e) and not out.exists()
    assert not list(tmp_path.glob("extra.npz*"))
    _no_ids(_exit_text(e) + capsys.readouterr().out)


def test_p2_37_refuses_non_finite_regional_features(tmp_path, capsys):
    w = W.build(tmp_path)
    with np.load(w["reg_cache"]) as z:
        d = {k: z[k] for k in z.files}
    d["reg"][[0, 1], 5, 2] = np.nan                      # two train images
    np.savez(w["reg_cache"], **d)
    with pytest.raises(SystemExit) as e:
        B37.main(["--splits", str(w["c01"]), "--out", str(tmp_path / "b"), "--cache", str(w["reg_cache"]),
                  "--no-fusion"])
    assert "2 train" in _exit_text(e) and "finite" in _exit_text(e)
    assert not (tmp_path / "b" / "head.npz").exists()
    _no_ids(_exit_text(e) + capsys.readouterr().out)


def test_p2_08_09_sweep_refuses_non_finite_train_or_development_embeddings(tmp_path, capsys):
    w = W.build(tmp_path)
    p = w["emb_dir"] / "radino_tbx11k_full_clahe0_c04_v1.npz"
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    d["emb"][np.flatnonzero(w["c01_frame"].split.to_numpy() == "development")[:3], 0] = np.nan
    np.savez(p, **d)
    out = tmp_path / "s.json"
    with pytest.raises(SystemExit) as e:
        SWEEP.main(["--splits", str(w["c01"]), "--out", str(out), "--boot", "20",
                    "--emb-dir", str(w["emb_dir"]), "--variants", "full_clahe0"])
    assert "3 development" in _exit_text(e) and "finite" in _exit_text(e) and not out.exists()
    _no_ids(_exit_text(e) + capsys.readouterr().out)


def test_a_crashed_no_resume_run_never_lets_old_stand_in_shards_into_a_v1_file(tmp_path, monkeypatch):
    """--no-resume after a stand-in crash, then that run crashes too: the next resume must not
    merge the stand-in shards into a file stamped v1."""
    from p2_cls import embed as E
    monkeypatch.setattr(E, "SHARD", 4)
    monkeypatch.setattr(E, "read_image", lambda path, box: np.zeros((8, 8), np.uint8))
    ids = ["img%03d" % k for k in range(12)]
    df = pd.DataFrame({"image_id": ids, "src_path": "x", "crop_box": None})
    v = E.parse_variant("full_clahe0")
    out = tmp_path / "a.npz"

    class Standin(_FakeEmbedder):
        def embed(self, images):
            e = super().embed(images); e[:, 1] = 7; return e     # marker: stand-in vectors
    monkeypatch.setattr(E, "Embedder", Standin)
    _crash_after_shard_1(E, monkeypatch, df, out, E.STANDIN_PREPROC)   # shards 0,1 stand-in
    # user follows the advice: --no-resume with the v1 preprocessing, and that run crashes at shard 0
    monkeypatch.setattr(E, "Embedder", _FakeEmbedder)
    real = E.write_shard
    def crash0(o, idx, i, e):
        real(o, idx, i, e)
        if idx == 0: raise RuntimeError("crash")
    monkeypatch.setattr(E, "write_shard", crash0)
    with pytest.raises(RuntimeError):
        E.run(df, v, out, E.REAL_PREPROC, resume=False, log=lambda *_: None)
    monkeypatch.setattr(E, "write_shard", real)
    E.run(df, v, out, E.REAL_PREPROC, log=lambda *_: None)       # resume: accepted
    with np.load(out) as z:
        stamped = str(z["preproc_version"]); n_standin = int((z["emb"][:, 1] == 7).sum())
    assert n_standin == 0, "stand-in shard merged into a v1-stamped file"
