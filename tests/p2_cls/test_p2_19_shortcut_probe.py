"""p2_19 shortcut probe: the embed stage never reads sealed images and logs no image IDs."""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2_rerun_world as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("p2_19_probe", ROOT / "scripts" / "p2_19_shortcut_probe.py")
P19 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P19)


class _Embedder:
    def __init__(self, batch=16):
        pass

    def embed(self, images):
        return np.stack([np.full(4, float(np.mean(im))) for im in images]).astype(np.float32)


def test_embed_stage_skips_sealed_splits_and_logs_counts_only(tmp_path, monkeypatch):
    from PIL import Image
    c01 = W.c01_frame()
    c01_path = tmp_path / "c01 v1.csv"
    c01.to_csv(c01_path, index=False)
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    pd.DataFrame({"image_id": c01.image_id, "mask_path": str(tmp_path / "mask.png")}).to_parquet(tmp_path / "roi.parquet")
    broken = c01[c01.split == "train"].image_id.iloc[0]
    read = []

    def read_image(path, crop):
        read.append(path)
        if path == broken:
            raise OSError("cannot open %s" % path)          # an error message that names the image
        return np.full((32, 32), 100, np.uint8)

    monkeypatch.setattr(P19, "ROI", tmp_path / "roi.parquet")
    monkeypatch.setattr(P19, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(P19, "VARIANTS", ("lungs_only",))
    monkeypatch.setattr(P19.E, "load_manifest",
                        lambda path, variant: (pd.DataFrame({"image_id": c01.image_id, "src_path": c01.image_id}), "x"))
    monkeypatch.setattr(P19.E, "read_image", read_image)
    monkeypatch.setattr(P19.E, "Embedder", _Embedder)
    logged = []
    args = argparse.Namespace(force=False, batch=8, splits=str(c01_path), c01_sha256=W.sha(c01_path))
    P19.stage_embed(args, log=logged.append)

    sealed = set(c01[c01.split.isin(["internal_test", "challenge_test"])].image_id)
    assert read and not sealed & set(read)                   # no sealed image is even opened
    with np.load(tmp_path / "out" / "radino_tbx11k_lungs_only_v1.npz") as z:
        ids = set(z["image_id"].tolist())
    assert not ids & sealed and len(ids) == 60 + 40 + 10 - 1
    text = "\n".join(logged)
    assert W.PREFIX not in text, "an image id reached the log"
    assert "dropped_internal_test 10" in text and "dropped_challenge_test 5" in text
    assert "OSError 1" in text


def test_embedding_needs_the_c01_hash(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(P19, "stage_embed", lambda *a, **k: called.append(1))
    for stage in ("embed", "all"):
        with pytest.raises(SystemExit) as e:
            P19.main(["--stage", stage])
        assert e.value.code == 2
    assert called == []
