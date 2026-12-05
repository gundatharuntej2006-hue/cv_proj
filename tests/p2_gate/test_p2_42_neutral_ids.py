# -*- coding: utf-8 -*-
"""Neutral-ID mapping tool, on dummy IDs only.

    py -3 -m pytest tests/p2_gate/test_p2_42_neutral_ids.py -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_42_neutral_ids", ROOT / "scripts" / "p2_42_neutral_ids.py")
N = importlib.util.module_from_spec(spec)
spec.loader.exec_module(N)

PAIRS = [("dummy%02d" % i, "dummy%02d" % (i + 50)) for i in range(6)]


def _pairs_csv(tmp_path, pairs=PAIRS):
    p = tmp_path / "pairs.csv"
    p.write_text("image_id_a,image_id_b\n" + "".join("%s,%s\n" % ab for ab in pairs), encoding="utf-8")
    return p


def test_every_pair_kept_once_with_unique_ids():
    m = N.make_mapping(PAIRS, "B01")
    got = {frozenset((e["left"], e["right"])) for e in m["pairs"]}
    assert got == {frozenset(ab) for ab in PAIRS}
    assert len({e["neutral_id"] for e in m["pairs"]}) == len(PAIRS)
    assert all(e["neutral_id"].startswith("B01-") for e in m["pairs"])
    assert len(m["nonce"]) == 64


def test_swapped_flag_is_consistent():
    m = N.make_mapping(PAIRS, "B01")
    original = dict(PAIRS)
    for e in m["pairs"]:
        a, b = (e["right"], e["left"]) if e["swapped"] else (e["left"], e["right"])
        assert original[a] == b


def test_duplicate_input_pair_rejected():
    with pytest.raises(ValueError):
        N.make_mapping(PAIRS + [(PAIRS[0][1], PAIRS[0][0])], "B01")


def test_make_then_verify(tmp_path, capsys):
    out = tmp_path / "private" / "b01.json"
    assert N.main(["make", "--pairs", str(_pairs_csv(tmp_path)), "--batch", "B01", "--out", str(out)]) == 0
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    assert digest in capsys.readouterr().out
    assert N.main(["verify", "--mapping", str(out), "--sha256", digest]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["pairs"]) == len(PAIRS)


def test_tampering_detected(tmp_path):
    out = tmp_path / "b01.json"
    N.main(["make", "--pairs", str(_pairs_csv(tmp_path)), "--batch", "B01", "--out", str(out)])
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    m = json.loads(out.read_text(encoding="utf-8"))
    m["pairs"][0]["swapped"] = not m["pairs"][0]["swapped"]
    out.write_bytes(N.mapping_bytes(m))
    assert N.main(["verify", "--mapping", str(out), "--sha256", digest]) == 1


def test_both_swap_directions(monkeypatch):
    for coin, expected in ((0, False), (1, True)):
        monkeypatch.setattr(N.secrets, "randbelow", lambda n, c=coin: c)
        m = N.make_mapping(PAIRS[:1], "B01")
        assert m["pairs"][0]["swapped"] is expected
        assert (m["pairs"][0]["left"] == PAIRS[0][1]) is expected


def test_refuses_repo_onedrive_and_overwrite(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        N.private_path(ROOT / "artifacts" / "b01.json")
    other_repo = tmp_path / "other_checkout"
    (other_repo / ".git").mkdir(parents=True)                 # any git checkout, not only this one
    with pytest.raises(SystemExit):
        N.private_path(other_repo / "sub" / "b01.json")
    with pytest.raises(SystemExit):
        N.private_path(tmp_path / "OneDrive" / "b01.json")
    synced = tmp_path / "Synced"
    monkeypatch.setenv("OneDrive", str(synced))
    with pytest.raises(SystemExit):
        N.private_path(synced / "b01.json")
    existing = tmp_path / "b01.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        N.private_path(existing)
