# -*- coding: utf-8 -*-
"""Rehearse P2's part of the combined sealed pass on DEVELOPMENT images only.

Scores a seeded sample of development images with p2_cls.sealed_v2 (the same per-image function the
sealed pass will call), writes C08/C09 to a private folder, and compares logit_tb with the locked
development C08 that D22 was fitted on. Prints counts and differences only, never image IDs.

    py -3 scripts/p2_48_sealed_rehearsal.py --splits <C01 v1 csv> --images <img512 dir> \
        --dev-c08 <c08_development.parquet> --out <private dir> [--n 40]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    import pandas as pd
    from PIL import Image
    from p2_cls import sealed_v2 as S

    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--dev-c08", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    c01 = pd.read_csv(a.splits, dtype={"image_id": str})
    dev = c01[c01.split == "development"]
    if len(dev) == 0:
        raise SystemExit("no development rows in the split file")
    ref = pd.read_parquet(a.dev_c08)
    if set(ref.split.astype(str)) != {"development"}:
        raise SystemExit("--dev-c08 must hold development rows only")
    ids = sorted(set(dev.image_id) & set(ref.image_id))
    pick = list(np.random.default_rng(a.seed).choice(ids, size=min(a.n, len(ids)), replace=False))

    c08, c09 = [], []
    for iid in pick:
        img = np.asarray(Image.open(Path(a.images) / ("%s.png" % iid)).convert("L"), dtype=np.uint8)
        r08, r09 = S.score_image(img, iid, "tbx11k", "development")
        c08.append(r08)
        c09.append(r09)
    side = S.write_tables(c08, c09, a.out, "tbx11k", "development")

    got = pd.DataFrame(c08).set_index("image_id").logit_tb
    want = ref.set_index("image_id").loc[got.index, "logit_tb"].astype(float)
    d = (got - want).abs()
    rank = float(pd.Series(got.values).corr(pd.Series(want.values), method="spearman"))
    print("rehearsal: %d development images, %d pass the gate" % (side["rows"], side["gate_pass"]))
    print("logit_tb vs locked development C08: max |diff| %.4f, mean |diff| %.4f, Spearman %.4f"
          % (d.max(), d.mean(), rank))
    print("model %s, head %s..." % (side["model_id"], side["head_sha256"][:12]))
    return 0 if d.max() < 0.05 else 1


if __name__ == "__main__":
    raise SystemExit(main())
