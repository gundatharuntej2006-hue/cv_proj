# -*- coding: utf-8 -*-
"""p2_49 case flags for P3's development C12: synthetic C09/C05 through the exporter, then through
p3_xai.development_c12.build exactly as P3 runs it.

    py -3 -m pytest tests/p2_cls/test_p2_49_case_flags.py -q
"""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyarrow")
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_49", ROOT / "scripts/p2_49_case_flags_c12.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
DEV = ["cfdev1", "cfdev2", "cfdev3"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def world(tmp_path):
    c01 = tmp_path / "c01.csv"
    pd.DataFrame({"image_id": DEV + ["cfsealed"], "split": ["development"] * 3 + ["internal_test"]}).to_csv(
        c01, index=False)
    c08 = tmp_path / "c08.parquet"
    pd.DataFrame([{"image_id": i, "dataset": "tbx11k", "split": "development", "model_id": "fixture-model",
                   "head": "binary", "p_tb_raw": p, "is_primary": True}
                  for i, p in zip(DEV, (0.1, 0.5, 0.9))]).to_parquet(c08)
    c09 = tmp_path / "c09.parquet"
    pd.DataFrame({"image_id": DEV + ["cfsealed"], "split_or_role": ["development"] * 3 + ["internal_test"],
                  "gate_pass": [True, False, True, True]}).to_parquet(c09)
    c05 = tmp_path / "c05.parquet"
    pd.DataFrame({"image_id": ["cfsealed"] + DEV, "sanity_pass": [False, True, True, False]}).to_parquet(c05)
    return {"c01": c01, "sha": sha(c01), "c08": c08, "c09": c09, "c05": c05}


def test_flags_feed_development_c12(world, tmp_path, monkeypatch, capsys):
    out = tmp_path / "flags.parquet"
    assert F.main(["--c01", str(world["c01"]), "--c01-sha256", world["sha"], "--c08", str(world["c08"]),
                   "--c09", str(world["c09"]), "--c05", str(world["c05"]), "--out", str(out)]) == 0
    flags = pd.read_parquet(out)
    assert list(flags.columns) == ["image_id", "split", "gate_pass", "sanity_pass"]
    assert flags.set_index("image_id").loc[DEV, "gate_pass"].tolist() == [True, False, True]
    assert flags.set_index("image_id").loc[DEV, "sanity_pass"].tolist() == [True, True, False]
    assert set(flags.split) == {"development"} and flags.gate_pass.dtype == bool
    side = json.loads(Path(str(out) + ".json").read_text())
    assert side["sha256"] == sha(out)
    printed = capsys.readouterr().out
    assert not any(i in printed for i in DEV + ["cfsealed"])

    from p3_det.c10 import document, entry
    from p3_xai import review
    from p3_xai.development_c12 import build
    labels = {i: {"tb_label": str(k % 2), "category": "active_tb" if k % 2 else "healthy"}
              for k, i in enumerate(DEV)}
    monkeypatch.setattr(review, "load_c01", lambda paths: labels)
    monkeypatch.setattr("p3_xai.development_c12.load_c01", lambda paths: labels)
    release = SimpleNamespace(sha256="b" * 64, entry=lambda root, key: (root / "c01", "c" * 64))
    paths = SimpleNamespace(root=tmp_path, release=release)
    c10 = tmp_path / "detections_tbx11k_development_v1.json"
    c10.write_text(json.dumps(document("det", 512, 0.5, [
        entry(i, (0, 0, 512, 512), np.array([[0, 0, 5, 5]]), np.array([0.9]), 0.5) for i in DEV])))
    record = {"locked": True, "reviewed_by": "fixture", "locked_at": "2026-12-04", "git_sha": "d" * 40,
              "evidence": ["fixture"]}                                    # test-only records in tmp_path
    d22, d23 = tmp_path / "d22.json", tmp_path / "d23.json"
    d22.write_text(json.dumps({**record, "decision_id": "D22", "value": {"temperature": 1.0}}))
    d23.write_text(json.dumps({**record, "decision_id": "D23",
                               "value": {"t_lower": 0.3, "t_upper": 0.7, "link_rule_enabled": False}}))
    c12 = tmp_path / "c12.parquet"
    report = build(paths, world["c08"], c10, d22, d23, c12, c08_sha256=sha(world["c08"]), c10_sha256=sha(c10),
                   model_id="fixture-model", source_commit="a" * 40, case_flags=out, case_flags_sha256=side["sha256"])
    table = pd.read_parquet(c12).set_index("image_id")
    assert table.loc[DEV, "gate_pass"].tolist() == [True, False, True]
    assert table.loc[DEV, "sanity_pass"].tolist() == [True, True, False]
    assert "case_flags" in json.loads(Path(report).read_text())["input_sha256"]


def test_non_development_or_incomplete_inputs_are_refused(world, tmp_path):
    def run(**over):
        a = {**world, **over}
        return F.build_flags(a["c01"], a["sha"], a["c08"], a["c09"], a["c05"], tmp_path / "x.parquet")
    bad08 = tmp_path / "bad08.parquet"
    pd.read_parquet(world["c08"]).assign(split="internal_test").to_parquet(bad08)
    with pytest.raises(SystemExit, match="development-only"):
        run(c08=bad08)
    other = tmp_path / "c01b.csv"
    pd.DataFrame({"image_id": DEV, "split": ["development", "development", "calibration"]}).to_csv(other, index=False)
    with pytest.raises(SystemExit) as e:
        run(c01=other, sha=sha(other))
    assert str(e.value.code) == "1 C08 cases are not in C01 development"
    short09 = tmp_path / "short09.parquet"
    pd.read_parquet(world["c09"]).iloc[1:].to_parquet(short09)
    with pytest.raises(SystemExit) as e:
        run(c09=short09)
    assert str(e.value.code) == "C09: 1 cases missing, 0 duplicated"
    role09 = tmp_path / "role09.parquet"
    pd.read_parquet(world["c09"]).assign(split_or_role="calibration").to_parquet(role09)
    with pytest.raises(SystemExit, match="not labelled development"):
        run(c09=role09)
    with pytest.raises(SystemExit, match="SHA-256"):
        run(sha="0" * 64)
