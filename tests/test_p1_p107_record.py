"""P1-07 post-reveal recorder (p1_data.p107_record). Synthetic mapping, verdicts and ledgers only."""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from p1_data import p107_record as rec
from p1_data.c01_v1 import EXCLUDED, apply_review
from p1_data.p107_record import RecordRejected, apply_to_ledgers, final_verdicts, join_mapping
from p1_data.splits import C01_COLUMNS

LEDGER_COLUMNS = ["candidate_id", "image_id_a", "split_a", "image_id_b", "split_b", "cosine_similarity",
                  "visual_review_status", "duplicate_verdict", "evidence_reference", "proposed_action",
                  "reviewer", "reviewer_approval", "comments"]


def ledger(*candidates):
    return pd.DataFrame([{"candidate_id": c, "image_id_a": f"{c}a", "split_a": "train", "image_id_b": f"{c}b",
                          "split_b": "internal_test", "cosine_similarity": "0.99",
                          "visual_review_status": "NOT_STARTED", "duplicate_verdict": "PENDING",
                          "evidence_reference": "", "proposed_action": "", "reviewer": "",
                          "reviewer_approval": "", "comments": ""} for c in candidates])[LEDGER_COLUMNS]


def record(label, reviewer="NOT_DUPLICATE", approver="NOT_DUPLICATE", adjudication="", *,
           r_reasons="ANATOMY_MISALIGNED", a_reasons="ANATOMY_MISALIGNED", adj_reasons="", notes=""):
    return {"neutral_label": label, "reviewer_verdict": reviewer, "reviewer_reasons": r_reasons,
            "approver_verdict": approver, "approver_reasons": a_reasons, "adjudication_verdict": adjudication,
            "adjudication_reasons": adj_reasons, "notes": notes}


MAPPING = pd.DataFrame({"neutral_label": ["B01-P01", "B01-P02"], "candidate_id": ["C010", "C020"],
                        "swap": ["0", "1"], "nonce": ["ab" * 32, "ab" * 32]})


# --------------------------------------------------------------------------- R-6 checks


def test_agreeing_verdicts_need_no_adjudication():
    frame = final_verdicts(pd.DataFrame([record("B01-P01"), record("B01-P02", "DUPLICATE", "DUPLICATE",
                                                                   r_reasons="PIXEL_ALIGNED_NOISE_ONLY",
                                                                   a_reasons="CROP_OR_PAD_ONLY")]))
    assert frame.final_verdict.tolist() == ["NOT_DUPLICATE", "DUPLICATE"]
    assert not frame.needs_adjudication.any()


@pytest.mark.parametrize("reviewer, approver", [("DUPLICATE", "NOT_DUPLICATE"), ("INCONCLUSIVE", "INCONCLUSIVE"),
                                                ("NOT_DUPLICATE", "INCONCLUSIVE")])
def test_disagreement_or_inconclusive_requires_adjudication(reviewer, approver):
    with pytest.raises(RecordRejected, match="adjudication required"):
        final_verdicts(pd.DataFrame([record("B01-P01", reviewer, approver)]))
    frame = final_verdicts(pd.DataFrame([record("B01-P01", reviewer, approver, "INCONCLUSIVE",
                                                adj_reasons="INSUFFICIENT_EVIDENCE")]))
    assert frame.final_verdict.tolist() == ["INCONCLUSIVE"] and frame.needs_adjudication.all()


def test_adjudication_must_be_empty_when_both_agree():
    with pytest.raises(RecordRejected, match="although reviewer and approver agree"):
        final_verdicts(pd.DataFrame([record("B01-P01", adjudication="DUPLICATE", adj_reasons="OTHER",
                                            notes="x")]))


@pytest.mark.parametrize("change, message", [
    ({"reviewer_verdict": "SAME"}, "is not one of"),
    ({"approver_reasons": ""}, "no reason code"),
    ({"reviewer_reasons": "LOOKS_SIMILAR"}, "unknown reason codes"),
    ({"reviewer_reasons": "OTHER"}, "requires written text"),
])
def test_verdicts_and_reason_codes_are_checked(change, message):
    row = record("B01-P01")
    row.update(change)
    with pytest.raises(RecordRejected, match=message):
        final_verdicts(pd.DataFrame([row]))


def test_other_with_text_and_several_codes_is_accepted():
    frame = final_verdicts(pd.DataFrame([record("B01-P01", r_reasons="OTHER; ANATOMY_MISALIGNED",
                                                notes="rib projection differs")]))
    assert frame.final_verdict.tolist() == ["NOT_DUPLICATE"]


# --------------------------------------------------------------------------- mapping and ledgers


def test_batch_must_be_complete_against_the_mapping():
    records = final_verdicts(pd.DataFrame([record("B01-P01")]))
    with pytest.raises(RecordRejected, match="incomplete"):
        join_mapping(records, MAPPING, label_column="neutral_label", candidate_column="candidate_id")


def test_recorded_verdicts_are_never_overwritten():
    records = join_mapping(final_verdicts(pd.DataFrame([record("B01-P01"), record("B01-P02")])), MAPPING,
                           label_column="neutral_label", candidate_column="candidate_id")
    first = apply_to_ledgers({"x.csv": ledger("C010", "C020")}, records, batch="B01", reviewer="P3",
                             approver="P4")["x.csv"]
    assert first.duplicate_verdict.tolist() == ["NOT_DUPLICATE", "NOT_DUPLICATE"]
    assert first.visual_review_status.eq("COMPLETE").all() and first.reviewer.eq("P3").all()
    assert "B01 B01-P01" in first.comments.iloc[0]
    with pytest.raises(RecordRejected, match="never overwritten"):
        apply_to_ledgers({"x.csv": first}, records, batch="B01", reviewer="P3", approver="P4")


def test_candidates_are_found_across_ledgers_and_must_exist():
    records = join_mapping(final_verdicts(pd.DataFrame([record("B01-P01"), record("B01-P02")])), MAPPING,
                           label_column="neutral_label", candidate_column="candidate_id")
    out = apply_to_ledgers({"a.csv": ledger("C010"), "b.csv": ledger("C020")}, records, batch="B01",
                           reviewer="P3", approver="P4")
    assert out["a.csv"].duplicate_verdict.tolist() == out["b.csv"].duplicate_verdict.tolist() == ["NOT_DUPLICATE"]
    with pytest.raises(RecordRejected, match="in no ledger"):
        apply_to_ledgers({"a.csv": ledger("C010")}, records, batch="B01", reviewer="P3", approver="P4")


# --------------------------------------------------------------------------- CLI


@pytest.fixture
def files(tmp_path):
    mapping = tmp_path / "mapping.csv"
    MAPPING.to_csv(mapping, index=False)
    verdicts = tmp_path / "verdicts.csv"
    pd.DataFrame([record("B01-P01", "DUPLICATE", "INCONCLUSIVE", "DUPLICATE",
                         r_reasons="PIXEL_ALIGNED_NOISE_ONLY", a_reasons="INSUFFICIENT_EVIDENCE",
                         adj_reasons="PIXEL_ALIGNED_NOISE_ONLY"),
                  record("B01-P02")]).to_csv(verdicts, index=False)
    led = tmp_path / "ledger_v0.csv"
    ledger("C010", "C020", "C030").to_csv(led, index=False)
    sha = hashlib.sha256(mapping.read_bytes()).hexdigest()
    return tmp_path, mapping, verdicts, led, sha


def _args(tmp_path, mapping, verdicts, led, sha, *extra):
    return ["--batch", "B01", "--mapping", str(mapping), "--commitment", sha, "--verdicts", str(verdicts),
            "--ledger", str(led), "--out-dir", str(tmp_path / "out"), "--reviewer", "P3", "--approver", "P4",
            *extra]


def test_cli_records_the_batch_without_touching_the_input_ledger(files):
    tmp_path, mapping, verdicts, led, sha = files
    before = led.read_bytes()
    assert rec.main(_args(tmp_path, mapping, verdicts, led, sha)) == 0
    assert led.read_bytes() == before
    out = pd.read_csv(tmp_path / "out" / "ledger_v0.B01.csv", dtype=str, keep_default_na=False)
    assert out.duplicate_verdict.tolist() == ["DUPLICATE", "NOT_DUPLICATE", "PENDING"]
    records = pd.read_csv(tmp_path / "out" / "p107_B01_records.csv", dtype=str, keep_default_na=False)
    assert records[["neutral_label", "candidate_id"]].values.tolist() == [["B01-P01", "C010"], ["B01-P02", "C020"]]
    report = json.loads((tmp_path / "out" / "p107_B01_record_report.json").read_text(encoding="utf-8"))
    assert report["mapping_sha256"] == sha and report["adjudicated"] == 1
    assert rec.main(_args(tmp_path, mapping, verdicts, led, sha)) == 0  # identical rerun: unchanged


def test_cli_refuses_a_mapping_that_does_not_match_the_commitment(files):
    tmp_path, mapping, verdicts, led, _ = files
    assert rec.main(_args(tmp_path, mapping, verdicts, led, "0" * 64)) == 1
    out = tmp_path / "out"
    assert not (out / "ledger_v0.B01.csv").exists() and not (out / "p107_B01_records.csv").exists()
    failed = json.loads((out / "p107_B01_record_report.FAILED.json").read_text(encoding="utf-8"))
    assert "commitment" in failed["error"]


def test_cli_accepts_other_mapping_column_names(files):
    tmp_path, _, verdicts, led, _ = files
    mapping = tmp_path / "mapping_named.csv"
    MAPPING.rename(columns={"neutral_label": "label", "candidate_id": "cand"}).to_csv(mapping, index=False)
    sha = hashlib.sha256(mapping.read_bytes()).hexdigest()
    assert rec.main(_args(tmp_path, mapping, verdicts, led, sha,
                          "--label-column", "label", "--candidate-column", "cand")) == 0


def test_recorded_ledger_feeds_the_c01_v1_builder(files):
    tmp_path, mapping, verdicts, led, sha = files
    assert rec.main(_args(tmp_path, mapping, verdicts, led, sha)) == 0
    recorded = pd.read_csv(tmp_path / "out" / "ledger_v0.B01.csv", dtype=str, keep_default_na=False)
    rows = []
    for c in ("C010", "C020", "C030"):
        for image, official, split in ((f"{c}a", "train", "train"), (f"{c}b", "val", "internal_test")):
            rows.append({"image_id": image, "rel_path": f"{image}.png", "official_split": official,
                         "split": split, "category": "healthy", "tb_label": 0, "active_tb_label": 0,
                         "has_boxes": False, "n_boxes": 0, "dup_of": None, "split_version": "v0", "seed": 1})
    v0 = pd.DataFrame(rows)[C01_COLUMNS]
    v0["active_tb_label"] = v0["active_tb_label"].astype("Int8")
    inventory = ledger("C010", "C020", "C030")
    with pytest.raises(Exception, match="no final verdict"):  # C030 is still PENDING
        apply_review(v0, recorded, inventory=inventory)
    with pytest.raises(Exception, match="missing from the ledger"):  # dropping C030 is not allowed either
        apply_review(v0, recorded[recorded.candidate_id.ne("C030")], inventory=inventory)
    done = recorded.copy()
    done.loc[done.candidate_id.eq("C030"), "duplicate_verdict"] = "NOT_DUPLICATE"
    result = apply_review(v0, done, inventory=inventory)
    splits = dict(zip(result.manifest.image_id, result.manifest.split))
    assert splits["C010b"] == EXCLUDED and splits["C020b"] == "internal_test"
