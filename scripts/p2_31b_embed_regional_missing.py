# -*- coding: utf-8 -*-
"""Embed only the regional features a C01 version needs and the cache does not hold yet.

The regional cache (artifacts/p2/regional/regional_tbx11k_lungs_g12_v1.npz) covers TBX11K official
train. A C01 version can move an image from official validation into train or development (a P1-07
INCONCLUSIVE group goes to its earliest split), and then p2_37 / p2_44 stop with a count of missing
images. This writes exactly those images, with the same lungs-only masking and the same RAD-DINO
12x12 region embedder as p2_31, to a NEW cache file. Existing caches are never modified.

    py -3 scripts/p2_31b_embed_regional_missing.py --c01 <C01 csv> --c01-sha256 <sha> \\
        --cache artifacts/p2/regional/regional_tbx11k_lungs_g12_v1.npz \\
        --out artifacts/p2/regional/regional_tbx11k_lungs_g12_c01v1_extra.npz

then pass both files to p2_45 (--cache-root finds the first; --extra-cache adds the second).

Only C01 train, development and calibration rows are considered; internal_test and challenge_test
can never be requested. --dry-run prints the counts without loading a model or opening an image.
Masking: the C05 mask file when it exists (as p2_31 did); otherwise the PSPNet mask computed exactly
as serving computes it (pipeline_v2.lungs_only). The GPU is used when present. Only counts are
printed; no image ID is written to stdout or to an error message.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ALLOWED = ("train", "development", "calibration")
IMG_DIR = ROOT / "data/processed/v1/tbx11k/img512"
MASK_DIR = ROOT / "data/processed/v1/masks"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan_missing(c01_path, c01_sha256, caches, splits=ALLOWED):
    """Image IDs in the requested C01 splits that no cache holds. Returns (sorted ids, counts)."""
    import pandas as pd
    bad = sorted(set(splits) - set(ALLOWED))
    if bad:
        raise SystemExit("refusing to embed %s: only %s may be embedded" % (", ".join(bad), ", ".join(ALLOWED)))
    s = sha(c01_path)
    if s != c01_sha256.strip().lower():
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (s, c01_sha256))
    c01 = pd.read_csv(c01_path, dtype={"image_id": str}, usecols=["image_id", "split"])
    want = c01[c01.split.isin(splits)]
    have = set()
    for p in caches:
        with np.load(p) as z:
            have |= set(z["image_id"].astype(str).tolist())
    todo = want[~want.image_id.isin(have)]
    counts = {"requested_splits": list(splits), "rows_in_splits": int(len(want)),
              "already_cached": int(len(want) - len(todo)),
              "to_embed": {k: int(v) for k, v in todo.split.value_counts().sort_index().items()}}
    return sorted(todo.image_id.tolist()), counts


def lungs_only_loader(img_dir=IMG_DIR, mask_dir=MASK_DIR):
    """image_id -> (lungs-only uint8 image, mask source). Same masking as p2_31: pixels outside the
    lungs are set to the image mean."""
    from PIL import Image
    state = {"bundle": {"_segmenter": None}}

    def load(image_id):
        p = Path(img_dir) / ("%s.png" % image_id)
        if not p.is_file():
            raise FileNotFoundError("an image named in C01 is missing from the image folder")
        a = np.array(Image.open(p).convert("L"), np.uint8)
        mp = Path(mask_dir) / p.name
        if mp.is_file():
            m = np.array(Image.open(mp).convert("L"), np.uint8) > 127
            if m.sum():
                o = a.astype(np.float32)
                o[~m] = float(o.mean())
                return np.clip(o, 0, 255).astype(np.uint8), "mask_file"
            return a, "empty_mask"
        from p2_cls import pipeline_v2 as P
        img, info = P.lungs_only(a, state["bundle"])
        return img, ("segmenter" if info["masked"] else "empty_mask")
    return load


def embed_missing(ids, loader, embedder, out, batch=16, log=print):
    """Embed `ids` into a new npz (image_id <U48, reg float16 [n,144,C]); never overwrites."""
    out = Path(out)
    if out.exists():
        raise SystemExit("refusing to overwrite %s; caches are write-once" % out)
    vecs, done, buf, bids, src = [], [], [], [], {}
    t0 = time.perf_counter()
    for k, i in enumerate(ids):
        img, how = loader(i)
        src[how] = src.get(how, 0) + 1
        buf.append(img)
        bids.append(i)
        if len(buf) >= batch or k == len(ids) - 1:
            vecs.append(np.asarray(embedder.embed(buf), dtype=np.float16))
            done.extend(bids)
            buf, bids = [], []
            log("  %d / %d embedded" % (len(done), len(ids)))
    arr = np.concatenate(vecs)
    if arr.shape[:2] != (len(done), 144):
        raise SystemExit("embedder returned shape %s, expected [%d, 144, C]" % (arr.shape, len(done)))
    bad = int((~np.isfinite(arr.reshape(len(arr), -1)).all(axis=1)).sum())
    if bad:                                        # the cache is write-once: never write NaN into it
        raise SystemExit("%d embedded images have features that are not finite; nothing written" % bad)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, image_id=np.asarray(done, dtype="<U48"), reg=arr)
    os.replace(tmp, out)
    return {"rows": len(done), "mask_source": src, "shape": list(arr.shape),
            "minutes": round((time.perf_counter() - t0) / 60, 2), "sha256": sha(out)}


def main(argv=None, embedder=None, loader=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c01", required=True, help="C01 split file")
    ap.add_argument("--c01-sha256", required=True)
    ap.add_argument("--cache", action="append", required=True, help="existing regional npz (repeatable)")
    ap.add_argument("--out", required=True, help="new npz to write (must not exist)")
    ap.add_argument("--splits", nargs="*", default=list(ALLOWED), help="subset of %s" % ", ".join(ALLOWED))
    ap.add_argument("--img-dir", default=str(IMG_DIR))
    ap.add_argument("--mask-dir", default=str(MASK_DIR))
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="print counts only; no model, no image read")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if any(out.resolve() == Path(c).resolve() for c in a.cache):
        raise SystemExit("--out must be a new file, not one of the --cache files")
    if out.exists():
        raise SystemExit("refusing to overwrite %s; caches are write-once" % out)
    ids, counts = plan_missing(a.c01, a.c01_sha256, a.cache, a.splits)
    print("C01 %s: %d rows in %s, %d already cached, to embed %s"
          % (Path(a.c01).name, counts["rows_in_splits"], "/".join(counts["requested_splits"]),
             counts["already_cached"], counts["to_embed"] or "none"))
    if a.dry_run or not ids:
        if not ids:
            print("nothing to embed; no file written")
        return 0
    if embedder is None:
        import p2_31_regional_mil as R
        embedder = R.RegionalEmbedder(batch=a.batch)
    res = embed_missing(ids, loader or lungs_only_loader(a.img_dir, a.mask_dir), embedder, out, a.batch)
    side = {"created": time.strftime("%Y-%m-%d %H:%M"), "c01_file": Path(a.c01).name,
            "c01_sha256": a.c01_sha256.strip().lower(), **counts, **res,
            "source_caches": {Path(c).name: sha(c) for c in a.cache},
            "embedder": "RAD-DINO microsoft/rad-dino@110cbc18 regional 12x12, L2 per region (p2_31.RegionalEmbedder)",
            "masking": "lungs only: C05 mask file when present, else PSPNet as in pipeline_v2.lungs_only"}
    Path(str(out) + ".json").write_text(json.dumps(side, indent=1) + "\n", encoding="utf-8")
    print("wrote %s (%d rows, mask source %s, %.1f min)" % (out, res["rows"], res["mask_source"], res["minutes"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
