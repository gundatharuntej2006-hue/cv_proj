# -*- coding: utf-8 -*-
"""p2_47 exposure re-check: a 12-row synthetic C01 plus events, counts asserted, no ID in any output.

    py -3 -m pytest tests/p2_cls/test_p2_47_exposure.py -q
"""
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_47", ROOT / "scripts/p2_47_exposure_v1.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)

IDS = ["fxq%02d" % k for k in range(12)]
V1 = ["train"] * 4 + ["development"] * 3 + ["calibration"] * 2 + ["internal_test"] * 3
PROV = ["train", "train", "development", "calibration", "train", "train", "internal_test",
        "internal_test", "calibration", "internal_test", "calibration"]          # IDS[11] is not in it


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def world(tmp_path):
    c01 = tmp_path / "c01_v1.csv"
    pd.DataFrame({"image_id": IDS, "split": V1}).to_csv(c01, index=False)
    prov = tmp_path / "prov.csv"
    pd.DataFrame({"image_id": IDS[:11], "split": PROV}).to_csv(prov, index=False)
    sealed = tmp_path / "prov_as_sealed.csv"                     # same splits, another column: another hash
    pd.DataFrame({"image_id": IDS[:11], "split": PROV, "note": "old"}).to_csv(sealed, index=False)
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({"seal_id": "r1", "split_sha256": sha(sealed)}))
    events = tmp_path / "events.json"
    events.write_text(json.dumps([
        {"event": "fit", "model": "m", "source_split": "train", "kind": "trained_on", "evidence": "no/a"},
        {"event": "sel", "model": "m", "source_split": "development", "kind": "model_selection", "evidence": "no/b"},
        {"event": "cal", "model": "m", "source_split": "calibration", "kind": "scored_with_labels",
         "evidence": "artifacts/p2/sealed/seal_rehearsal1.json"},
        {"event": "R1", "model": "m", "source_split": "internal_test", "kind": "sealed_rehearsal",
         "evidence": "no/d"}]))
    human = tmp_path / "human.csv"
    pd.DataFrame({"image_id": [IDS[9], IDS[4]], "who": ["a", "b"], "what": ["viewed", "viewed"]}).to_csv(
        human, index=False)
    base = ["--c01", str(c01), "--c01-sha256", sha(c01), "--provisional", str(prov),
            "--provisional-sha256", sha(prov), "--seal", str(seal), "--exposure-events", str(events),
            "--out", str(tmp_path / "out/exposure.json")]
    return {"base": base, "sealed": sealed, "human": human, "out": tmp_path / "out/exposure.json"}


def _no_ids(text):
    for i in IDS:
        assert i not in text


def test_counts_per_split_and_kind(world, capsys):
    assert X.main(world["base"] + ["--seal-split", str(world["sealed"]),
                                   "--human-exposure", str(world["human"])]) == 0
    rec = json.loads(world["out"].read_text())
    t = rec["by_split"]
    assert t["train"] == {"images": 4, "trained_on": 2, "model_selection": 1, "scored_with_labels": 1,
                          "sealed_rehearsal": 0, "any_model_exposure": 4, "not_in_provisional": 0, "human": 0}
    assert t["development"] == {"images": 3, "trained_on": 2, "model_selection": 0, "scored_with_labels": 0,
                                "sealed_rehearsal": 1, "any_model_exposure": 3, "not_in_provisional": 0, "human": 1}
    assert t["calibration"] == {"images": 2, "trained_on": 0, "model_selection": 0, "scored_with_labels": 1,
                                "sealed_rehearsal": 1, "any_model_exposure": 2, "not_in_provisional": 0, "human": 0}
    assert t["internal_test"] == {"images": 3, "trained_on": 0, "model_selection": 0, "scored_with_labels": 1,
                                  "sealed_rehearsal": 1, "any_model_exposure": 2, "not_in_provisional": 1,
                                  "human": 1}
    s = rec["seal_check"]
    assert not s["provisional_matches_seal"] and s["scored_file"] == str(world["sealed"])
    assert s["images_whose_split_differs_from_provisional"] == 0
    assert rec["evidence_sha256"]["no/a"] == "missing"
    assert rec["evidence_sha256"]["artifacts/p2/sealed/seal_rehearsal1.json"] == sha(
        ROOT / "artifacts/p2/sealed/seal_rehearsal1.json")
    out = capsys.readouterr()
    _no_ids(out.out + out.err + world["out"].read_text() + world["out"].with_suffix(".md").read_text())


def test_unresolved_seal_refuses_the_sealed_rehearsal_events(world, capsys):
    with pytest.raises(SystemExit) as e:
        X.main(world["base"])
    assert "sealed_rehearsal" in str(e.value.code)
    wrong = world["sealed"].parent / "wrong.csv"
    wrong.write_text("image_id,split\n")
    with pytest.raises(SystemExit):
        X.main(world["base"] + ["--seal-split", str(wrong)])
    _no_ids(capsys.readouterr().out + str(e.value.code))


def test_fail_if_exits_after_writing_and_reports_counts(world, capsys):
    with pytest.raises(SystemExit) as e:
        X.main(world["base"] + ["--seal-split", str(world["sealed"]), "--fail-if", "internal_test"])
    assert "internal_test: 2" in str(e.value.code) and world["out"].exists()
    _no_ids(str(e.value.code) + capsys.readouterr().out)


def test_human_exposure_inside_the_repo_is_refused(world):
    with pytest.raises(SystemExit) as e:
        X.main(world["base"] + ["--seal-split", str(world["sealed"]),
                                "--human-exposure", str(ROOT / "human_exposure.csv")])
    assert "outside the repository" in str(e.value.code)


def test_bad_event_kind_and_hash_mismatch_stop(world, tmp_path):
    bad = tmp_path / "bad_events.json"
    bad.write_text(json.dumps([{"event": "x", "model": "m", "source_split": "train", "kind": "peeked",
                                "evidence": "e"}]))
    args = list(world["base"])
    args[args.index("--exposure-events") + 1] = str(bad)
    with pytest.raises(SystemExit):
        X.main(args)
    args = list(world["base"])
    args[args.index("--c01-sha256") + 1] = "0" * 64
    with pytest.raises(SystemExit):
        X.main(args)


def test_r1_seal_resolves_to_the_2026_10_14_provisional_file():
    """The R1 seal's split_sha256 is the CRLF checkout of the provisional C01 committed at f23f3f8.
    Hashes only; the file's rows are never printed."""
    try:
        cands = X.read_bytes(X_SEAL_SPLIT)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("git history not available")
    seal = json.loads((ROOT / "artifacts/p2/sealed/seal_rehearsal1.json").read_text())
    assert seal["split_sha256"] in {hashlib.sha256(c).hexdigest() for c in cands}


X_SEAL_SPLIT = "git:f23f3f8:artifacts/p2/dryrun/provisional_c01.csv"


def test_fail_if_refuses_a_split_that_is_not_in_c01(world, capsys):
    with pytest.raises(SystemExit) as e:
        X.main(world["base"] + ["--seal-split", str(world["sealed"]), "--fail-if", "internal-test"])  # typo
    assert "internal-test" in str(e.value.code) and "not a C01 split" in str(e.value.code)
    assert not world["out"].exists()
    _no_ids(str(e.value.code) + capsys.readouterr().out)


def test_fail_if_on_human_exposure_alone_names_the_human_count(world, tmp_path, capsys):
    events = tmp_path / "events_train_only.json"
    events.write_text(json.dumps([{"event": "fit", "model": "m", "source_split": "train",
                                   "kind": "trained_on", "evidence": "no/a"}]))
    human = tmp_path / "human_cal.csv"
    pd.DataFrame({"image_id": [IDS[8]], "who": ["a"], "what": ["viewed"]}).to_csv(human, index=False)
    argv = list(world["base"])
    argv[argv.index("--exposure-events") + 1] = str(events)
    with pytest.raises(SystemExit) as e:
        X.main(argv + ["--human-exposure", str(human), "--fail-if", "calibration"])
    msg = str(e.value.code)
    assert "calibration: 0 model-exposed, 1 human-exposed" in msg and world["out"].exists()
    _no_ids(msg + capsys.readouterr().out)


def test_membership_file_is_private_and_matches_counts(world, tmp_path, capsys):
    mout = tmp_path / "private/internal_test_membership.csv"
    assert X.main(world["base"] + ["--seal-split", str(world["sealed"]), "--membership-out", str(mout)]) == 0
    m = pd.read_csv(mout, dtype={"image_id": str})
    assert list(m.columns) == ["image_id", "split", *X.KINDS, "any_model_exposure"]
    assert sorted(m.image_id) == sorted(IDS[9:12]) and set(m.split) == {"internal_test"}
    assert m.set_index("image_id").loc[IDS[11], "any_model_exposure"] == 0      # not in provisional
    assert int(m.any_model_exposure.sum()) == 2
    rec = json.loads(world["out"].read_text())
    assert rec["membership"]["sha256"] == sha(mout) and rec["membership"]["rows"] == 3
    assert rec["membership"]["unexposed"] == {"internal_test": 1}
    _no_ids(world["out"].read_text() + world["out"].with_suffix(".md").read_text() + capsys.readouterr().out)


def test_membership_file_refused_inside_repo(world):
    with pytest.raises(SystemExit, match="outside the repository"):
        X.main(world["base"] + ["--membership-out", str(ROOT / "tmp_membership.csv")])
    assert not (ROOT / "tmp_membership.csv").exists()
