"""Ledger rejections and store reports name rows by ledger data row or give counts, never pair or image IDs."""
import pandas as pd
import pytest

from p1_data import c01_v1


def test_ledger_rejection_names_lines_not_ids():
    ledger = pd.DataFrame([
        {"candidate_id": "cand-secret-1", "image_id_a": "img-secret-a", "split_a": "train",
         "image_id_b": "img-secret-b", "split_b": "development", "duplicate_verdict": "bogus"},
        {"candidate_id": "cand-secret-2", "image_id_a": "img-secret-c", "split_a": "train",
         "image_id_b": "img-missing", "split_b": "train", "duplicate_verdict": "PENDING"},
    ])
    split_of = {"img-secret-a": "train", "img-secret-b": "calibration", "img-secret-c": "train"}
    with pytest.raises(ValueError) as e:
        c01_v1._check_ledger(ledger, split_of)
    msg = str(e.value)
    assert "ledger data row 1:" in msg and "ledger data row 2:" in msg and "ledger line" not in msg
    for secret in ("cand-secret", "img-secret", "img-missing"):
        assert secret not in msg


def test_ledger_data_rows_are_counted_the_same_with_blank_lines_in_the_file(tmp_path):
    header = "candidate_id,image_id_a,split_a,image_id_b,split_b,duplicate_verdict\n"
    good = "cand-1,img-a,train,img-b,development,PENDING\n"
    bad = "cand-2,img-c,train,img-missing,train,PENDING\n"
    path = tmp_path / "ledger.csv"
    path.write_text(header + "\n" + good + "\n\n" + bad, encoding="utf-8")      # bad is on file line 6
    split_of = {"img-a": "train", "img-b": "development", "img-c": "train"}
    with pytest.raises(ValueError) as e:
        c01_v1._check_ledger(c01_v1.read_ledger(path), split_of)
    msg = str(e.value)
    assert "ledger data row 2:" in msg and "row 1:" not in msg and "header and blank lines not counted" in msg
    assert "img-missing" not in msg
