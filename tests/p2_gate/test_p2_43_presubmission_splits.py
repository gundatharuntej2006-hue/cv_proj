# -*- coding: utf-8 -*-
"""Pre-submission split builder, on dummy IDs, end to end through p2_04_dedup.py.

    py -3 -m pytest tests/p2_gate/test_p2_43_presubmission_splits.py -q
"""
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_43", ROOT / "scripts" / "p2_43_presubmission_splits.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def _c01():
    return pd.DataFrame({"image_id": ["h1", "h2", "tb1", "s1"],
                         "split": ["train", "development", "calibration", "internal_test"]})


def test_appends_only_test_images():
    df = P.build(_c01(), ["h1", "h2", "tb1", "s1", "unknown_0001", "unknown_0002", "CHNCXR_0001_0"])
    assert list(df.split).count("challenge_test") == 2
    assert set(df[df.split == "challenge_test"].image_id) == {"unknown_0001", "unknown_0002"}
    assert "CHNCXR_0001_0" not in set(df.image_id)          # NLM extras are not test images


def test_excluded_duplicates_dropped():
    c = _c01()
    c.loc[1, "split"] = "excluded_duplicate"
    df = P.build(c, ["unknown_0001"])
    assert "excluded_duplicate" not in set(df.split)
    assert "h2" not in set(df.image_id)


def test_no_test_images_is_an_error():
    with pytest.raises(SystemExit):
        P.build(_c01(), ["h1", "CHNCXR_0001_0"])


def test_c01_hash_mismatch_stops(tmp_path):
    c01 = tmp_path / "c01.csv"
    _c01().to_csv(c01, index=False)
    npz = tmp_path / "e.npz"
    np.savez(npz, image_id=np.array(["h1", "unknown_0001"]))
    with pytest.raises(SystemExit):
        P.main(["--c01", str(c01), "--c01-sha256", "0" * 64, "--emb", str(npz), "--out", str(tmp_path / "o.csv")])
    assert not (tmp_path / "o.csv").exists()


def test_rejects_clash_and_existing_challenge_rows():
    c = _c01()
    c.loc[0, "image_id"] = "unknown_0001"
    with pytest.raises(SystemExit):
        P.build(c, ["unknown_0001"])
    c = _c01()
    c.loc[0, "split"] = "challenge_test"
    with pytest.raises(SystemExit):
        P.build(c, ["unknown_0001"])


def test_end_to_end_with_dedup_tool(tmp_path):
    rng = np.random.default_rng(0)
    ids = ["h1", "h2", "tb1", "s1", "unknown_0001", "unknown_0002", "CHNCXR_0001_0"]
    e = rng.normal(size=(len(ids), 16)).astype(np.float32)
    e[4] = e[0]                                            # test image unknown_0001 duplicates h1 (train)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    npz = tmp_path / "c07.npz"
    np.savez(npz, image_id=np.array(ids), emb=e.astype(np.float16),
             l2_normalised=np.array(True), variant=np.array("full_clahe0"))
    c01 = tmp_path / "c01.csv"
    _c01().to_csv(c01, index=False)
    splits = tmp_path / "pre.csv"
    assert P.main(["--c01", str(c01), "--emb", str(npz), "--out", str(splits)]) == 0
    import json
    rec = json.loads((tmp_path / "pre.csv.json").read_text(encoding="utf-8"))
    assert rec["n_challenge_test_rows"] == 2 and rec["n_c01_rows_kept"] == 4 and "NOT C17" in rec["purpose"]
    out = tmp_path / "pairs.csv"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "p2_04_dedup.py"), "--emb", str(npz),
                        "--splits", str(splits), "--restrict-to-c01", "--tau", "0.95", "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    pairs = pd.read_csv(out)
    hit = pairs[(pairs.split_a == "train") & (pairs.split_b == "challenge_test")]
    assert set(zip(hit.image_id_a, hit.image_id_b)) == {("h1", "unknown_0001")}
