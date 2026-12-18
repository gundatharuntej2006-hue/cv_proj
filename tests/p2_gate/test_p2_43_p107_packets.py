# -*- coding: utf-8 -*-
"""P1-07 viewing packets, on synthetic images and dummy IDs only."""
import csv
import hashlib
import importlib.util
from pathlib import Path

import pytest

Image = pytest.importorskip("PIL.Image")

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N, P = _load("p2_42_neutral_ids"), _load("p2_43_p107_packets")


def _setup(tmp_path, capsys):
    raw = tmp_path / "raw"
    (raw / "imgs").mkdir(parents=True)
    ids = ["dummy%02d" % i for i in range(6)]
    for k, i in enumerate(ids):
        Image.new("L", (20 + k, 16), 10 * k).save(raw / "imgs" / f"{i}.png")
    splits = tmp_path / "splits.csv"
    splits.write_text("image_id,rel_path\n" + "".join(f"{i},imgs/{i}.png\n" for i in ids), encoding="utf-8")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("candidate_id,image_id_a,image_id_b\nC1,dummy00,dummy01\nC2,dummy02,dummy03\n"
                     "C3,dummy04,dummy05\n", encoding="utf-8")
    mapping = tmp_path / "key" / "b01.csv"
    assert N.main(["make", "--pairs", str(pairs), "--batch", "B01", "--out", str(mapping)]) == 0
    capsys.readouterr()
    return raw, splits, mapping


def test_packets_are_blind_and_hashed(tmp_path, capsys):
    raw, splits, mapping = _setup(tmp_path, capsys)
    out = tmp_path / "packets"
    assert P.main(["--mapping", str(mapping), "--splits", str(splits), "--raw-root", str(raw), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "dummy" not in printed and "C1" not in printed

    with open(mapping, newline="", encoding="utf-8") as f:
        rows = {r["neutral_label"]: r for r in csv.DictReader(f)}
    pngs = sorted(out.glob("*.png"))
    assert [p.stem for p in pngs] == sorted(rows)
    for p in pngs:                                   # left image first, at native size
        left = Image.open(raw / "imgs" / f"{rows[p.stem]['left']}.png")
        right = Image.open(raw / "imgs" / f"{rows[p.stem]['right']}.png")
        sheet = Image.open(p)
        assert sheet.size == (left.width + P.GAP + right.width, max(left.height, right.height))
        assert sheet.crop((0, 0, left.width, left.height)).tobytes() == left.convert("L").tobytes()
    for p in out.iterdir():                          # no ID anywhere in the packet folder
        assert b"dummy" not in p.read_bytes() and b"C1," not in p.read_bytes()

    with open(out / "packet_hashes.csv", newline="", encoding="utf-8") as f:
        hashes = {r["neutral_label"]: r["packet_sha256"] for r in csv.DictReader(f)}
    assert hashes == {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in pngs}
    with open(out / "verdicts_B01.csv", newline="", encoding="utf-8") as f:
        sheet = list(csv.DictReader(f))
    assert list(sheet[0]) == list(P.VERDICT_COLUMNS) and [r["neutral_label"] for r in sheet] == sorted(rows)


def test_missing_image_is_refused(tmp_path, capsys):
    raw, splits, mapping = _setup(tmp_path, capsys)
    (raw / "imgs" / "dummy03.png").unlink()
    with pytest.raises(SystemExit):
        P.main(["--mapping", str(mapping), "--splits", str(splits), "--raw-root", str(raw),
                "--out", str(tmp_path / "packets")])
    assert not (tmp_path / "packets").exists()
