# -*- coding: utf-8 -*-
"""p2_cls.sealed_v2.write_tables: C08/C09 cover the same images once, and nothing is overwritten."""
import pytest

from p2_cls import sealed_v2 as S


def _rows(ids):
    c08 = [{"image_id": i, "dataset": "tbx11k", "split": "development", "model_id": "radino_regional_g12_max_bin",
            "head": "binary", "variant": S.VARIANT, "clahe": False, "margin": None, "logit_tb": 0.5,
            "logits_3c": None, "p_tb_raw": 0.6225, "p3_healthy": None, "p3_sick_non_tb": None, "p3_tb": None,
            "is_primary": True, "model_sha": "a" * 64, "seed": 17} for i in ids]
    c09 = [{"image_id": i, "dataset": "tbx11k", "split_or_role": "development", "quality_pass": True,
            "quality_reasons": "", "ood_score_k5": 0.1, "ood_score_k1": 0.05, "ood_threshold_k5": 0.24,
            "ood_pass": True, "gate_pass": True} for i in ids]
    return c08, c09


def test_writes_once_and_refuses_overwrite(tmp_path):
    c08, c09 = _rows(["a", "b"])
    side = S.write_tables(c08, c09, tmp_path, "tbx11k", "development")
    assert side["rows"] == 2 and side["gate_pass"] == 2
    with pytest.raises(FileExistsError):
        S.write_tables(c08, c09, tmp_path, "tbx11k", "development")


def test_refuses_mismatched_or_duplicate_images(tmp_path):
    c08, c09 = _rows(["a", "b"])
    with pytest.raises(ValueError):
        S.write_tables(c08, c09[:1], tmp_path, "tbx11k", "development")
    with pytest.raises(ValueError):
        S.write_tables(c08 + c08[:1], c09, tmp_path / "d", "tbx11k", "development")
