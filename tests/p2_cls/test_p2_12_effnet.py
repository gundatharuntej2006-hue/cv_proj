# -*- coding: utf-8 -*-
"""P2-12: the EfficientNet-B3 data path on a tiny synthetic store (random PNGs, made-up IDs).

One CPU epoch at a small image size runs the real path end to end: C01 v1 + C04 v1 manifest in,
C08 (validated) + D12 draft + training log out. The refusals are tested on the same store: a C01
that is not split_version v1 in every row, and a C01 holding a calibration row."""
import json

import numpy as np
import pandas as pd
import pytest

import p2_12_train_effnet_kaggle as E
from p2_cls import contracts as K

C01_COLUMNS = ["image_id", "rel_path", "official_split", "split", "category", "tb_label",
               "active_tb_label", "has_boxes", "n_boxes", "dup_of", "split_version", "seed"]
# (split, category): 5 train (one uncertain, left out) + 3 development, both classes in each
ROWS = [("train", "healthy"), ("train", "sick_non_tb"), ("train", "active_tb"),
        ("train", "latent_tb"), ("train", "uncertain_tb"),
        ("development", "healthy"), ("development", "sick_non_tb"), ("development", "active_tb")]


def make_store(root):
    from PIL import Image
    rng = np.random.default_rng(0)
    img_dir = root / "data/processed/v1/tbx11k/img512"
    img_dir.mkdir(parents=True)
    c01, man = [], []
    for k, (split, cat) in enumerate(ROWS):
        iid = "synth%03d" % k
        rel = "data/processed/v1/tbx11k/img512/%s.png" % iid
        Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8)).save(root / rel)
        tb = -1 if cat == "uncertain_tb" else int(cat not in ("healthy", "sick_non_tb"))
        c01.append([iid, "imgs/x/%s.png" % iid, "train", split, cat, tb, None, False, 0, "",
                    "v1", 17])
        man.append({"image_id": iid, "dataset": "tbx11k", "split": split, "path_img512": rel,
                    "store_version": "v1"})
    (root / "data/splits").mkdir(parents=True)
    pd.DataFrame(c01, columns=C01_COLUMNS).to_csv(root / E.SPLITS_REL, index=False)
    pd.DataFrame(man).to_parquet(root / E.MANIFEST_REL, index=False)
    return root


def args(root, tmp_path):
    return ["--data-root", str(root), "--weights", "none", "--img-size", "32", "--epochs", "1",
            "--batch", "2", "--workers", "0", "--ckpt-dir", str(tmp_path / "ckpt"),
            "--out-dir", str(tmp_path / "out")]


def test_one_epoch_writes_valid_c08_and_d12(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from tbcore.validators import validate_c08_scores
    root = make_store(tmp_path / "extract")
    E.main(args(root, tmp_path))
    out = tmp_path / "out"

    c08 = validate_c08_scores(out / E.C08_NAME)
    assert K.check_c08_invariants(c08) == []
    assert len(c08) == 3 and set(c08.split.astype(str)) == {"development"}
    assert set(c08.model_id) == {"effb3_full_clahe0_bin"} and not c08.clahe.any()
    assert c08.margin.isna().all()

    d12 = json.loads((out / E.D12_NAME).read_text(encoding="utf-8"))
    sha = E.sha256_file(out / E.BEST_NAME)
    assert d12["decision_id"] == "D12" and d12["draft"] is True and d12["locked"] is False
    assert d12["value"]["checkpoint_sha256"] == sha and set(c08.model_sha) == {sha}
    assert d12["value"]["best_epoch"] == 0 and 0.0 <= d12["value"]["dev_auc"] <= 1.0
    assert d12["c01_sha256"] == E.sha256_file(root / E.SPLITS_REL)
    assert d12["counts"] == {"train": 4, "train_tb": 2, "development": 3, "development_tb": 1,
                             "uncertain_label_rows_excluded": 1}
    assert d12["settings"]["imbalance"] == "weighted_sampler" and d12["settings"]["clahe"] is False
    log = pd.read_csv(out / E.LOG_NAME)
    assert list(log.columns) == ["epoch", "train_loss", "dev_auc", "seconds"] and len(log) == 1
    assert "synth" not in (out / E.D12_NAME).read_text() + (out / E.LOG_NAME).read_text()


def test_non_v1_c01_is_refused(tmp_path):
    root = make_store(tmp_path / "extract")
    c01 = pd.read_csv(root / E.SPLITS_REL)
    c01.loc[0, "split_version"] = "v0"
    c01.to_csv(root / E.SPLITS_REL, index=False)
    with pytest.raises(SystemExit, match="split_version must be 'v1' in every row: 1 of 8"):
        E.main(args(root, tmp_path))
    assert not (tmp_path / "out").exists()


def test_calibration_split_is_refused(tmp_path):
    root = make_store(tmp_path / "extract")
    c01 = pd.read_csv(root / E.SPLITS_REL)
    c01.loc[5, "split"] = "calibration"
    c01.to_csv(root / E.SPLITS_REL, index=False)
    with pytest.raises(SystemExit, match="1 rows outside"):
        E.main(args(root, tmp_path))
    assert not (tmp_path / "out").exists()


def test_clahe_store_is_refused(tmp_path):
    root = make_store(tmp_path / "extract")
    man = pd.read_parquet(root / E.MANIFEST_REL)
    man["store_version"] = "v1-clahe"
    man.to_parquet(root / E.MANIFEST_REL, index=False)
    with pytest.raises(SystemExit, match="CLAHE off"):
        E.main(args(root, tmp_path))


def test_default_imbalance_is_weighted_sampler(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(E, "run", lambda a: seen.update(imbalance=a.imbalance, size=a.img_size))
    E.main(["--data-root", str(tmp_path)])
    assert seen == {"imbalance": "weighted_sampler", "size": 512}
