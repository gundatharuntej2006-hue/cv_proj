# -*- coding: utf-8 -*-
"""p2_48: the D13 OOD-gate draft on Gaussian banks. Bank from train, both thresholds on
development, per-class false flags, alien detection; a DRAFT file only, never decisions/.

    py -3 -m pytest tests/p2_gate/test_p2_48_d13_draft.py -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from p2_gate import ood as O

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_48", ROOT / "scripts/p2_48_d13_ood_gate.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)
DIM = 16


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cloud(rng, n, axis, spread=0.10):
    d = np.zeros(DIM)
    d[axis] = 1.0
    return d[None, :] + spread * rng.normal(size=(n, DIM))


@pytest.fixture
def world(tmp_path):
    rng = np.random.default_rng(0)
    cats = ["healthy", "sick_non_tb", "active_tb", "healthy"]
    rows = [("gx_tr%03d" % k, "train", cats[k % 4]) for k in range(200)]
    rows += [("gx_dv%03d" % k, "development", cats[k % 4]) for k in range(80)]
    rows += [("gx_it%03d" % k, "internal_test", "healthy") for k in range(10)]
    rows += [("gx_ca%03d" % k, "calibration", "healthy") for k in range(10)]
    c01 = pd.DataFrame(rows, columns=["image_id", "split", "category"])
    c01_path = tmp_path / "c01.csv"
    c01.to_csv(c01_path, index=False)
    emb = cloud(rng, len(c01), 0)
    emb[c01.split.isin(["internal_test", "calibration"]).to_numpy()] = np.nan     # must never be scored
    ep = tmp_path / "emb.npz"
    np.savez(ep, image_id=c01.image_id.to_numpy().astype("<U32"), emb=emb.astype(np.float16))
    aliens = {}
    for name, axis in (("non_medical", 3), ("laterals", 4)):
        aliens[name] = tmp_path / ("%s.npz" % name)
        np.savez(aliens[name], emb=cloud(rng, 40, axis).astype(np.float16))
    return {"c01": c01_path, "sha": sha(c01_path), "emb": ep, "aliens": aliens, "frame": c01}


def test_draft_values_follow_both_rules(world):
    rec = D.draft(world["c01"], world["sha"], world["emb"], world["aliens"], margin=0.05)
    v = rec["value"]
    assert v["k"] == 5 and v["bank"]["n"] == 200 and v["threshold_split"]["n"] == 80
    with np.load(world["emb"]) as z:
        e = z["emb"].astype(np.float32)
    f = world["frame"]
    bank = O.OodBank(e[(f.split == "train").to_numpy()])
    s_dev = bank.score(e[(f.split == "development").to_numpy()])
    assert v["original_rule"]["ood_threshold"] == round(O.fit_threshold(s_dev, 0.05), 4)
    lowest = min(float(bank.score(np.load(p)["emb"].astype(np.float32)).min()) for p in world["aliens"].values())
    t = v["amended_rule"]["ood_threshold"]
    assert lowest - 0.05 - 1e-4 < t <= lowest - 0.05                 # floored to 4 dp, never above
    for pool in ("non_medical", "laterals"):
        assert v["amended_rule"]["alien_detection"][pool]["rate"] == 1.0
    ff = v["original_rule"]["false_flags_development"]
    assert set(ff) == {"healthy", "sick_non_tb", "active_tb"} and sum(r["n"] for r in ff.values()) == 80
    assert v["original_rule"]["false_flags_development_all"]["rate"] <= 0.10
    assert set(rec["evidence_sha256"]) == {"c01.csv", "emb.npz", "non_medical.npz", "laterals.npz"}
    assert not {"locked", "locked_at", "reviewed_by", "guide_ack", "git_sha"} & set(rec)
    assert rec["status"].startswith("DRAFT")
    assert all(np.isfinite(x) for x in v["development_score_quantiles"].values())


def test_cli_writes_a_draft_and_never_touches_decisions(world, tmp_path, capsys):
    dec = ROOT / "decisions/p2_ood_gate.json"
    before = sha(dec)
    out = tmp_path / "d13.json"
    args = ["--c01", str(world["c01"]), "--c01-sha256", world["sha"], "--emb", str(world["emb"])]
    args += [x for n, p in world["aliens"].items() for x in ("--alien", "%s=%s" % (n, p))]
    assert D.main(args + ["--out", str(out)]) == 0
    assert json.loads(out.read_text())["decision_id"] == "D13"
    with pytest.raises(SystemExit):
        D.main(args + ["--out", str(ROOT / "decisions/p2_ood_gate_draft.json")])
    with pytest.raises(SystemExit):
        D.main(args + ["--out", str(out)])                                     # write-once
    assert sha(dec) == before and not (ROOT / "decisions/p2_ood_gate_draft.json").exists()
    assert "gx_" not in capsys.readouterr().out + out.read_text()


def test_missing_embeddings_stop_with_a_count(world, tmp_path):
    f = world["frame"]
    keep = f[f.image_id != "gx_dv007"]
    ep = tmp_path / "short.npz"
    np.savez(ep, image_id=keep.image_id.to_numpy().astype("<U32"), emb=np.ones((len(keep), DIM), np.float16))
    with pytest.raises(SystemExit) as e:
        D.draft(world["c01"], world["sha"], ep, {})
    assert str(e.value.code).startswith("1 train/development") and "gx_" not in str(e.value.code)


def test_without_alien_pools_the_amended_rule_is_left_open(world):
    rec = D.draft(world["c01"], world["sha"], world["emb"], {})
    assert rec["value"]["amended_rule"]["ood_threshold"] is None
    assert rec["value"]["amended_rule"]["reason"] == "no alien pool supplied"


def test_amended_threshold_is_floored_and_stays_below_every_alien():
    # Reviewer case: lowest alien 0.74567 with a near-zero margin used to round up to 0.7457.
    for lowest, margin in ((0.74567, 1e-5), (0.74567, 4e-5), (0.70001, 1e-6), (0.74, 0.04)):
        t = D.amended_threshold(lowest, margin)
        assert t < lowest and O.is_ood(lowest, t), (lowest, margin, t)
        assert t <= lowest - margin and round(t, 4) == t
    assert D.amended_threshold(0.74567, 1e-5) == 0.7456


@pytest.mark.parametrize("margin", [0.0, -0.01, float("nan")])
def test_non_positive_margin_is_refused(world, tmp_path, margin):
    with pytest.raises(SystemExit, match="margin"):
        D.draft(world["c01"], world["sha"], world["emb"], world["aliens"], margin=margin)
    with pytest.raises(SystemExit, match="margin"):
        D.main(["--c01", str(world["c01"]), "--c01-sha256", world["sha"], "--emb", str(world["emb"]),
                "--margin", str(margin), "--out", str(tmp_path / "d13.json")])
    assert not (tmp_path / "d13.json").exists()
