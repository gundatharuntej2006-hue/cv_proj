"""Build and validate frozen exclusions using synthetic manifests and disclosures."""

import hashlib
import json

import pandas as pd
import pytest

from p4_eval import gate
from tests.p4_eval.gate_fixtures import write_c01, write_decisions


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cli(*args, status=0):
    with pytest.raises(SystemExit) as result:
        gate.main([str(arg) for arg in args])
    assert result.value.code == status


@pytest.fixture
def inputs(tmp_path):
    c01 = write_c01(tmp_path / "c01.csv")
    # A C01 release can mark conservative exclusions with dup_of before visual review.
    # This link must never be used as confirmed exposure evidence.
    manifest = pd.read_csv(c01)
    manifest["dup_of"] = manifest["dup_of"].astype(object)
    manifest.loc[manifest["image_id"] == "syn_cal_2", ["split", "dup_of"]] = [
        "excluded_duplicate", "syn_int_5",
    ]
    manifest.to_csv(c01, index=False)
    exposure = tmp_path / "p1-exposure.csv"
    exposure.write_text("member,image_id,kind\nmock,syn_int_0,viewed\nmock,syn_cal_2,viewed\n"
                        "mock,syn_cal_0,viewed\n", encoding="utf-8")
    other = tmp_path / "p2-exposure.csv"
    other.write_text("image_id,who,what\nsyn_int_0,mock,seen\nsyn_int_2,mock,seen\n",
                     encoding="utf-8")
    duplicates = tmp_path / "confirmed.csv"
    duplicates.write_text("image_id,duplicate_of\nsyn_cal_0,syn_cal_1\nsyn_int_1,syn_cal_1\n"
                          "syn_int_2,syn_int_1\nsyn_cal_1,syn_cal_0\n", encoding="utf-8")
    return c01, exposure, other, duplicates, tmp_path / "private/exclusions.json"


def test_build_and_validate_frozen_record(inputs, capsys):
    c01, exposure, other, duplicates, out = inputs
    args = ("build-exclusions", "internal_test", "--c01", c01, "--c01-sha256", sha256(c01),
            "--exposure", exposure, "--exposure", other, "--confirmed-duplicates", duplicates,
            "--out", out)
    run_cli(*args)
    output = capsys.readouterr().out
    assert "3 of 6 eligible; 2 directly exposed; 1 confirmed duplicates excluded" in output
    assert "syn_" not in output
    digest = sha256(out)
    assert digest in output
    record = json.loads(out.read_text(encoding="utf-8"))
    assert [row["image_id"] for row in record["viewer_exclusions"]] == ["syn_int_0", "syn_int_2"]
    assert [(row["image_id"], row["duplicate_of"]) for row in record["duplicate_exclusions"]] == [
        ("syn_int_1", "syn_int_2"),
    ]
    assert record["source_sha256"] == {
        "exposure_csvs": sorted([sha256(exposure), sha256(other)]),
        "confirmed_duplicates_csv": sha256(duplicates),
    }
    run_cli("validate-exclusions", "internal_test", "--c01", c01, "--exclusions", out,
            "--exclusions-sha256", digest)
    output = capsys.readouterr().out
    assert "3 of 6 eligible" in output and "syn_" not in output
    summary = gate.verify_gate_prerequisites(
        "internal_test", c01, out, digest, dec_dir=write_decisions(c01.parent),
    )
    assert summary["eligible_denominator"] == 3
    assert not list(out.parent.glob(".exclusions-*"))
    run_cli(*args, status=1)
    assert "already exists" in capsys.readouterr().err
    assert sha256(out) == digest
    run_cli("validate-exclusions", "internal_test", "--c01", c01, "--exclusions", out,
            "--exclusions-sha256", sha256(c01), status=1)
    assert "SHA-256 does not match" in capsys.readouterr().err


def test_propagates_exposure_transitively_across_splits(inputs, capsys):
    c01, exposure, _, duplicates, out = inputs
    run_cli("build-exclusions", "internal_test", "--c01", c01, "--c01-sha256", sha256(c01),
            "--exposure", exposure, "--confirmed-duplicates", duplicates, "--out", out)
    record = json.loads(out.read_text(encoding="utf-8"))
    assert [(row["image_id"], row["duplicate_of"]) for row in record["duplicate_exclusions"]] == [
        ("syn_int_1", "syn_cal_0"), ("syn_int_2", "syn_cal_0"),
    ]
    assert "3 of 6 eligible" in capsys.readouterr().out


def test_records_zero_eligible_without_losing_csv_ids(inputs, capsys):
    c01, exposure, _, _, out = inputs
    manifest = pd.read_csv(c01).iloc[:2].copy()
    manifest["image_id"] = ["001", "NA"]
    manifest["split"] = "challenge_test"
    manifest.to_csv(c01, index=False)
    exposure.write_text("image_id,member\n001,mock\nNA,mock\n", encoding="utf-8")
    run_cli("build-exclusions", "challenge_test", "--c01", c01, "--c01-sha256", sha256(c01),
            "--exposure", exposure, "--out", out)
    assert "No eligible cases remain for scoring." in capsys.readouterr().out
    record = json.loads(out.read_text(encoding="utf-8"))
    assert [row["image_id"] for row in record["viewer_exclusions"]] == ["001", "NA"]
    run_cli("validate-exclusions", "challenge_test", "--c01", c01, "--exclusions", out,
            "--exclusions-sha256", sha256(out))
    assert "0 of 2 eligible" in capsys.readouterr().out


@pytest.mark.parametrize("problem, expected", [
    ("manifest digest", "split SHA check failed"),
    ("wrong version", "split_version is not 'v1'"),
    ("unknown exposure", "1 exposure image(s) are outside"),
    ("unknown duplicate", "1 confirmed duplicate image(s) are outside"),
    ("aggregate", "needs columns"),
    ("absent split", "has no challenge_test rows"),
])
def test_rejects_mismatched_inputs_without_writing(inputs, capsys, problem, expected):
    c01, exposure, _, duplicates, out = inputs
    if problem == "wrong version":
        c01.write_text(c01.read_text(encoding="utf-8").replace(",v1,", ",v0,"), encoding="utf-8")
    elif problem == "unknown exposure":
        exposure.write_text("image_id,member\nmock_private_id,mock\n", encoding="utf-8")
    elif problem == "unknown duplicate":
        duplicates.write_text("image_id,duplicate_of\nsyn_int_1,mock_private_id\n", encoding="utf-8")
    elif problem == "aggregate":
        exposure.write_text("split,count\ninternal_test,5\n", encoding="utf-8")
    digest = "0" * 64 if problem == "manifest digest" else sha256(c01)
    split = "challenge_test" if problem == "absent split" else "internal_test"
    run_cli("build-exclusions", split, "--c01", c01, "--c01-sha256", digest,
            "--exposure", exposure, "--confirmed-duplicates", duplicates, "--out", out, status=1)
    error = capsys.readouterr().err
    assert expected in error
    assert "mock_private_id" not in error
    assert not out.exists()
