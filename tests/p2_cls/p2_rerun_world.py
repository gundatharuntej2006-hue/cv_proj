# -*- coding: utf-8 -*-
"""A small synthetic world for the C01 re-run tests: C01, caches, alien pools, provisional split,
seal and exposure events, all under tmp_path. Every image ID starts with PREFIX, so a test can
assert that no ID reached stdout, stderr or an error message.

Sealed rows (internal_test, challenge_test) get NaN global embeddings and no regional features:
if any step scored them, its numbers would turn NaN or it would stop.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "qzid"
TB = ("active_tb", "latent_tb", "active_latent_tb")
CATS = ["healthy", "active_tb", "healthy", "sick_non_tb", "latent_tb", "healthy"]
SIZES = {"train": 60, "development": 40, "calibration": 10, "internal_test": 10, "challenge_test": 5}
DIM = 16


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def c01_frame():
    rows = []
    for split, n in SIZES.items():
        for k in range(n):
            cat = CATS[k % len(CATS)]
            rows.append({"image_id": "%s%s%03d" % (PREFIX, split[:2], k), "split": split, "category": cat,
                         "tb_label": int(cat in TB), "split_version": "v1"})
    return pd.DataFrame(rows)


def build(tmp_path, regional_drop=0):
    """Returns a dict of paths. regional_drop leaves the last N development images out of the
    regional cache (to exercise p2_31b)."""
    rng = np.random.default_rng(3)
    root = tmp_path / "cache_root"
    emb_dir = root / "artifacts/p2/emb"
    reg_dir = root / "artifacts/p2/regional"
    emb_dir.mkdir(parents=True)
    reg_dir.mkdir(parents=True)
    c01 = c01_frame()
    c01_path = tmp_path / "c01_fixture.csv"
    c01.to_csv(c01_path, index=False)

    y = c01.category.isin(TB).to_numpy()
    base = np.zeros(DIM)
    base[0] = 1.0
    g = base + 0.15 * rng.normal(size=(len(c01), DIM))
    g[y, 1] += 0.6
    sealed = c01.split.isin(["internal_test", "challenge_test"]).to_numpy()
    g[sealed] = np.nan
    # stamped as p2_cls.embed.run stamps them: the stand-in "v0-p2-standin", the C04-built one "v1"
    for name, preproc in (("radino_tbx11k_full_clahe0_v1.npz", "v0-p2-standin"),
                          ("radino_tbx11k_full_clahe0_c04_v1.npz", "v1")):
        np.savez(emb_dir / name, image_id=c01.image_id.to_numpy().astype("<U32"), emb=g.astype(np.float16),
                 preproc_version=np.array(preproc))
    alien = np.zeros(DIM)
    alien[5] = 1.0
    for name in ("radino_ood_nonmedical_v1.npz", "radino_ood_lateral_v1.npz"):
        np.savez(emb_dir / name, emb=(alien + 0.1 * rng.normal(size=(30, DIM))).astype(np.float16))

    keep = c01[c01.split.isin(["train", "development"])]
    if regional_drop:
        keep = keep.iloc[:-regional_drop]
    reg = rng.normal(size=(len(keep), 144, DIM)).astype(np.float32)
    yk = keep.category.isin(TB).to_numpy()
    reg[yk, :3, 2] += 3.0                           # TB: a few strongly abnormal regions
    reg /= np.linalg.norm(reg, axis=2, keepdims=True)
    np.savez(reg_dir / "regional_tbx11k_lungs_g12_v1.npz", image_id=keep.image_id.to_numpy().astype("<U48"),
             reg=reg.astype(np.float16))

    prov = c01[["image_id", "split"]].copy()          # provisional: development and train partly swapped
    dv = prov.index[prov.split == "development"][:20]
    tr = prov.index[prov.split == "train"][:20]
    prov.loc[dv, "split"] = "train"
    prov.loc[tr, "split"] = "development"
    prov_path = tmp_path / "provisional_fixture.csv"
    prov.to_csv(prov_path, index=False)
    seal = tmp_path / "seal_fixture.json"
    seal.write_text(json.dumps({"seal_id": "fixture", "split_sha256": sha(prov_path)}))
    events = tmp_path / "events_fixture.json"
    events.write_text(json.dumps([
        {"event": "fit", "model": "m", "source_split": "train", "kind": "trained_on", "evidence": "none/x.json"},
        {"event": "select", "model": "m", "source_split": "development", "kind": "model_selection",
         "evidence": "none/y.json"},
        {"event": "rehearsal", "model": "m", "source_split": "internal_test", "kind": "sealed_rehearsal",
         "evidence": "none/z.json"}]))
    return {"root": root, "c01": c01_path, "c01_sha": sha(c01_path), "c01_frame": c01,
            "emb_dir": emb_dir, "reg_cache": reg_dir / "regional_tbx11k_lungs_g12_v1.npz",
            "provisional": prov_path, "seal": seal, "events": events,
            "fusion": ROOT / "artifacts/p2/bundle_v2_regional/fusion.json"}


class StubEmbedder:
    """Stands in for RAD-DINO: a deterministic [B,144,DIM] map from the image's mean."""
    def __init__(self):
        self.calls = 0

    def embed(self, images):
        self.calls += 1
        out = np.stack([np.full((144, DIM), float(np.mean(im)) / 255.0) for im in images])
        out[:, :, 0] += 1.0
        return (out / np.linalg.norm(out, axis=2, keepdims=True)).astype(np.float16)


def stub_loader(image_id):
    """No image is opened: a flat synthetic array derived from the ID's length."""
    return np.full((64, 64), 40 + len(image_id), np.uint8), "mask_file"
