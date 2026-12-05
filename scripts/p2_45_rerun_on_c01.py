# -*- coding: utf-8 -*-
"""Re-run P2's split-dependent outputs on a given C01 file in one command.

The images do not change, so the embeddings and the cached regional features (TBX11K official
train = C01 train + development) are reused. Only three steps are redone, each with the same C01
file and SHA-256 check. If a C01 version moves an image into train/development that is not in that
cache, step 2 stops and names it; embed it first.
  1. D08/D09 preprocessing sweep   (p2_08_09_sweep_variants.py)  -> d08_d09_sweep.json
  2. v2 regional bundle            (p2_37_build_bundle_v2.py)    -> bundle_v2_regional/
  3. C08 development scores        (p2_44_export_c08_v2.py)      -> c08_development.parquet
and a manifest with every input and output hash is written last.

    py -3 scripts/p2_45_rerun_on_c01.py --splits data/splits/tbx11k_splits_v1.csv \
        --c01-sha256 <sha published by P1> --out-dir artifacts/p2/c01_v1_rerun

Writes only into --out-dir (which must not exist yet): the served bundle, decision records and git
are not touched. Calibration C08 is not produced here; it needs cached features for every calibration
image and a team decision (see p2_44 --allow-calibration).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan(splits, c01_sha, out, boot, skip_sweep):
    """All paths are absolute: the steps run with cwd=ROOT, so a relative path would mean
    something different there than here."""
    sweep = [PY, str(ROOT / "scripts/p2_08_09_sweep_variants.py"), "--splits", splits,
             "--c01-sha256", c01_sha, "--out", str(out / "d08_d09_sweep.json"), "--boot", str(boot)]
    bundle = [PY, str(ROOT / "scripts/p2_37_build_bundle_v2.py"), "--splits", splits,
              "--c01-sha256", c01_sha, "--out", str(out / "bundle_v2_regional")]
    c08 = [PY, str(ROOT / "scripts/p2_44_export_c08_v2.py"), "--bundle", str(out / "bundle_v2_regional"),
           "--splits", splits, "--c01-sha256", c01_sha, "--out", str(out / "c08_development.parquet")]
    steps = [] if skip_sweep else [("d08_d09_sweep", sweep)]
    return steps + [("bundle_v2", bundle), ("c08_development", c08)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", required=True, help="C01 split file")
    ap.add_argument("--c01-sha256", required=True, help="SHA-256 published by P1; every step re-checks it")
    ap.add_argument("--out-dir", required=True, help="new directory for all outputs")
    ap.add_argument("--boot", type=int, default=2000, help="paired-bootstrap resamples for the sweep")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the steps and exit")
    a = ap.parse_args(argv)

    out = Path(a.out_dir).resolve()
    splits = str(Path(a.splits).resolve())
    c01_sha = a.c01_sha256.strip().lower()
    if sha(splits) != c01_sha:
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (sha(splits), c01_sha))
    steps = plan(splits, c01_sha, out, a.boot, a.skip_sweep)
    if a.dry_run:
        for name, cmd in steps:
            print("%-16s %s" % (name, " ".join(cmd)))
        return 0
    if out.exists() and not out.is_dir():
        raise SystemExit("--out-dir is a file: %s" % out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("refusing to write into a non-empty directory: %s" % out)
    out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")     # no __pycache__ written by the steps
    t0, done = time.perf_counter(), []
    for name, cmd in steps:
        print("\n== %s" % name, flush=True)
        r = subprocess.run(cmd, cwd=ROOT, env=env)
        if r.returncode != 0:
            raise SystemExit("step %s failed (exit %d); outputs so far are in %s" % (name, r.returncode, out))
        done.append(name)

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "rerun_manifest.json")
    manifest = {"created": time.strftime("%Y-%m-%d %H:%M"), "splits_file": Path(splits).name,
                "splits_sha256": c01_sha, "steps": done, "boot": a.boot,
                "elapsed_min": round((time.perf_counter() - t0) / 60, 1),
                "outputs": {p.relative_to(out).as_posix(): sha(p) for p in files},
                "note": "Nothing outside this directory was written. Review before replacing the served "
                        "bundle or updating any decision record."}
    (out / "rerun_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("\nwrote %s (%d outputs, %.1f min)" % (out / "rerun_manifest.json", len(files), manifest["elapsed_min"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
