# -*- coding: utf-8 -*-
"""D08/D09 sweep on C01: which rows it reads (train + development only, binary labels only).

    py -3 -m pytest tests/p2_cls/test_p2_08_09_read_c01.py -q
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("p2_08_09_sweep", ROOT / "scripts" / "p2_08_09_sweep_variants.py")
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except ImportError as e:                       # the script imports torch/sklearn helpers at module level
        pytest.skip("sweep script dependencies unavailable: %s" % e)
    return m


def test_read_c01_keeps_only_train_and_development_with_binary_labels(S, tmp_path):
    rows = [("a", "train", "healthy", 0), ("b", "train", "active_tb", 1),
            ("c", "development", "sick_non_tb", 0), ("d", "development", "uncertain_tb", -1),
            ("e", "train", "latent_tb", -1),                       # tb_label -1 dropped even if category looks valid
            ("f", "calibration", "healthy", 0), ("g", "internal_test", "active_tb", 1),
            ("h", "excluded_duplicate", "healthy", 0)]
    p = tmp_path / "c01.csv"
    pd.DataFrame(rows, columns=["image_id", "split", "category", "tb_label"]).to_csv(p, index=False)
    kept, n_unc = S.read_c01(str(p))
    assert sorted(kept.image_id) == ["a", "b", "c"]
    assert n_unc == 2
    assert set(kept.split) <= {"train", "development"}


def _c01(tmp_path, rows):
    p = tmp_path / "c01.csv"
    pd.DataFrame(rows, columns=["image_id", "split", "category", "tb_label"]).to_csv(p, index=False)
    return p


def test_splits_for_labels_equal_tb_label(S, tmp_path):
    rows = [("a", "train", "healthy", 0), ("b", "train", "active_tb", 1), ("c", "train", "latent_tb", 1),
            ("d", "development", "sick_non_tb", 0), ("e", "development", "active_latent_tb", 1)]
    out = S.splits_for(["a", "b", "c", "d", "e"], str(_c01(tmp_path, rows)))
    assert list(out["train"][1]) == [0, 1, 1]
    assert list(out["development"][1]) == [0, 1]


def test_splits_for_stops_on_label_mismatch(S, tmp_path):
    rows = [("a", "train", "healthy", 1), ("b", "development", "active_tb", 1)]   # 'a' contradicts its category
    with pytest.raises(SystemExit):
        S.splits_for(["a", "b"], str(_c01(tmp_path, rows)))
