# -*- coding: utf-8 -*-
"""D07 (decisions/p2_quality_rules.json): confirm the quality rules once on the development split.

Applies p2_gate.quality.assess with its DEFAULTS (the D07 values) to every C01 development image of the
C04 v1 img512 store and records the rejection rate (pre-registered limit: at most 1%) with a Wilson
interval and the count per reason. Nothing is tuned here. Reads the images straight from the P1 handoff
extract zip; only development rows are read. Counts only, never image IDs.

    py -3 scripts/p2_50_d07_dev_confirmation.py --extract <p3_c01v1_extract.zip> \\
        --c01-sha256 <sha of the extract's C01> --out artifacts/p2/gate/d07_development_confirmation.json
"""
import argparse
import hashlib
import io
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p2_gate import quality as Q  # noqa: E402

C01_IN_ZIP = "data/splits/tbx11k_splits_v1.csv"
IMG = "data/processed/v1/tbx11k/img512/%s.png"


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", required=True)
    ap.add_argument("--c01-sha256", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    with zipfile.ZipFile(a.extract) as z:
        raw = z.read(C01_IN_ZIP)
        if hashlib.sha256(raw).hexdigest() != a.c01_sha256.strip().lower():
            raise SystemExit("C01 SHA-256 mismatch in the extract")
        c01 = pd.read_csv(io.BytesIO(raw), dtype={"image_id": str})
        dev = c01[c01.split == "development"]
        reasons, rejected = Counter(), 0
        for i in dev.image_id:
            img = np.asarray(Image.open(io.BytesIO(z.read(IMG % i))).convert("L"))
            r = Q.assess(img)
            if not r.passed:
                rejected += 1
                reasons.update(r.reasons)
    n = len(dev)
    out = {"decision": "D07", "split": "development", "c01_sha256": a.c01_sha256.strip().lower(),
           "store": "C04 v1 img512 (P1 handoff extract)", "thresholds": Q.DEFAULTS,
           "n": n, "rejected": rejected, "rate": round(rejected / n, 4), "ci95": wilson(rejected, n),
           "by_reason": dict(sorted(reasons.items())), "limit": 0.01,
           "within_limit": rejected / n <= 0.01}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(out, indent=1) + "\n").encode())
    print(json.dumps({k: out[k] for k in ("n", "rejected", "rate", "ci95", "by_reason", "within_limit")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
