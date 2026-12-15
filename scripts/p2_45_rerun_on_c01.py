# -*- coding: utf-8 -*-
"""Re-run P2's split-dependent outputs on a given C01 file in one command, then promote on review.

The images do not change, so the embeddings and the cached regional features are reused; they are
found under --cache-root (default: this repo; the real caches live in the main checkout). The C01
file must match --c01-sha256 and have split_version "v1" in every row (recorded in the manifest;
promote refuses a run without it). D13 uses only the C04-built global embedding
(radino_tbx11k_full_clahe0_c04_v1.npz); the older v0 stand-in is refused. Steps, each with the same
C01 file and SHA-256 check:
  1. exposure re-check             (p2_47_exposure_v1.py)        -> exposure_c01.json/.md (counts only)
  2. D08/D09 preprocessing sweep   (p2_08_09_sweep_variants.py)  -> d08_d09_sweep.json
  3. v2 regional bundle            (p2_37_build_bundle_v2.py)    -> bundle_v2_regional/ (fusion copied)
  4. C08 development scores        (p2_44_export_c08_v2.py)      -> c08_development.parquet
                                                                  + c08_development_labels.parquet (D22 join)
  5. D13 OOD-gate draft            (p2_48_d13_ood_gate.py)       -> d13_ood_gate_draft.json (DRAFT)
and a manifest with every input and output hash is written last.

    py -3 scripts/p2_45_rerun_on_c01.py --c01 data/splits/tbx11k_splits_v1.csv \\
        --c01-sha256 <sha published by P1> --cache-root D:/tb-triage --out-dir artifacts/p2/c01_v1_rerun

If a C01 version moves an image into train/development that the regional cache lacks, step 3 stops
with a count: embed those images first (p2_31b_embed_regional_missing.py) and pass the new file with
--extra-cache. Writes only into --out-dir (which must not exist yet or be empty): the served bundle,
decision records and git are not touched. Calibration C08 is not produced here.

After review, the bundle is promoted into the served location by a separate command that re-checks
every hash in the manifest before and after copying:

    py -3 scripts/p2_45_rerun_on_c01.py promote --run-dir artifacts/p2/c01_v1_rerun --c01-sha256 <sha>
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SERVED = ROOT / "artifacts/p2/bundle_v2_regional"
BUNDLE_FILES = ("head.npz", "bundle.json", "fusion.json")
FUSION = SERVED / "fusion.json"
REG_CACHE = "artifacts/p2/regional/regional_tbx11k_lungs_g12_v1.npz"
EMB_DIR = "artifacts/p2/emb"
ALIENS = {"non_medical": "radino_ood_nonmedical_v1.npz", "laterals": "radino_ood_lateral_v1.npz"}
PROVISIONAL = "artifacts/p2/dryrun/provisional_c01.csv"
PROVISIONAL_SHA256 = "b228f85cb10093076e04bc082063800b2b306eb0d1f080ace6a95bd7d7026ca1"
SEAL = ROOT / "artifacts/p2/sealed/seal_rehearsal1.json"
SEAL_SPLIT = "git:f23f3f8:artifacts/p2/dryrun/provisional_c01.csv"     # the file R1 scored (see p2_47)
EVENTS = ROOT / "docs/p2_exposure_events.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SPLIT_VERSION = "v1"
C04_EMB = "radino_tbx11k_full_clahe0_c04_v1.npz"


def require_split_version(splits):
    """Every C01 row must carry split_version v1; a v0 file with its own SHA is refused. Counts only."""
    with open(splits, newline="", encoding="utf-8-sig") as fh:
        r = csv.DictReader(fh)
        if "split_version" not in (r.fieldnames or []):
            raise SystemExit("C01 has no split_version column; only split_version %r is accepted"
                             % SPLIT_VERSION)
        n = bad = 0
        for row in r:
            n += 1
            bad += (row["split_version"] or "").strip() != SPLIT_VERSION
    if n == 0 or bad:
        raise SystemExit("C01 split_version must be %r in every row: %d of %d rows are not"
                         % (SPLIT_VERSION, bad if n else 0, n))
    return SPLIT_VERSION


def global_emb(emb_dir):
    """The gate's embedding: the C04-built full_clahe0 only. Refuses if it is absent instead of
    falling back to radino_tbx11k_full_clahe0_v1.npz (the v0 stand-in). The file name does not
    decide it: the preproc_version stamped by p2_cls.embed must be "v1"."""
    import numpy as np
    p = Path(emb_dir) / C04_EMB
    if not p.is_file():
        raise SystemExit("the C04 global embedding %s is missing; D13 is not fitted on the v0 "
                         "stand-in (embed with C04 first, or use --skip-d13)" % p)
    with np.load(p) as z:
        stamp = str(z["preproc_version"]) if "preproc_version" in z.files else None
    if stamp != "v1":
        raise SystemExit("%s is stamped preproc_version %s, not v1 (C04-built); D13 is not fitted on it"
                         % (p.name, stamp))
    return p


def plan(splits, c01_sha, out, boot, skip_sweep, cache_root=ROOT, extra_caches=(), fusion_from=FUSION,
         exposure=None, d13=True, margin=None, imbalance="logit_adjusted"):
    """All paths are absolute: the steps run with cwd=ROOT, so a relative path would mean
    something different there than here. `exposure` is a dict of p2_47 inputs, or None to skip."""
    root = Path(cache_root).resolve()
    emb_dir = root / EMB_DIR
    caches = [str(root / REG_CACHE)] + [str(Path(c).resolve()) for c in extra_caches]
    cache_args = [x for c in caches for x in ("--cache", c)]
    steps = []
    if exposure is not None:
        cmd = [PY, str(ROOT / "scripts/p2_47_exposure_v1.py"), "--c01", splits, "--c01-sha256", c01_sha,
               "--provisional", str(Path(exposure["provisional"]).resolve()),
               "--provisional-sha256", exposure["provisional_sha256"],
               "--seal", str(Path(exposure["seal"]).resolve()), "--seal-split", exposure["seal_split"],
               "--exposure-events", str(Path(exposure["events"]).resolve()),
               "--out", str(out / "exposure_c01.json")]
        if exposure.get("human"):
            cmd += ["--human-exposure", str(Path(exposure["human"]).resolve())]
        for s in exposure.get("fail_if") or ():
            cmd += ["--fail-if", s]
        steps.append(("exposure", cmd))
    if not skip_sweep:
        steps.append(("d08_d09_sweep", [PY, str(ROOT / "scripts/p2_08_09_sweep_variants.py"), "--splits", splits,
                                        "--c01-sha256", c01_sha, "--out", str(out / "d08_d09_sweep.json"),
                                        "--boot", str(boot), "--emb-dir", str(emb_dir), "--require-v1"]))
    fusion = ["--fusion-from", str(Path(fusion_from).resolve())] if fusion_from else ["--no-fusion"]
    steps.append(("bundle_v2", [PY, str(ROOT / "scripts/p2_37_build_bundle_v2.py"), "--splits", splits,
                                "--c01-sha256", c01_sha, "--out", str(out / "bundle_v2_regional")]
                  + cache_args + fusion + ["--imbalance", imbalance]))
    steps.append(("c08_development", [PY, str(ROOT / "scripts/p2_44_export_c08_v2.py"),
                                      "--bundle", str(out / "bundle_v2_regional"), "--splits", splits,
                                      "--c01-sha256", c01_sha, "--out", str(out / "c08_development.parquet"),
                                      "--labels-out", str(out / "c08_development_labels.parquet")] + cache_args))
    if d13:
        cmd = [PY, str(ROOT / "scripts/p2_48_d13_ood_gate.py"), "--c01", splits, "--c01-sha256", c01_sha,
               "--emb", str(global_emb(emb_dir)), "--out", str(out / "d13_ood_gate_draft.json")]
        cmd += [x for n, f in ALIENS.items() for x in ("--alien", "%s=%s" % (n, emb_dir / f))]
        if margin is not None:
            cmd += ["--margin", str(margin)]
        steps.append(("d13_draft", cmd))
    return steps


def inputs_of(steps):
    """Every input file a step names, so a missing cache is reported before anything runs."""
    flags = ("--splits", "--c01", "--cache", "--fusion-from", "--emb", "--provisional", "--seal",
             "--exposure-events", "--human-exposure")
    files = []
    for _, cmd in steps:
        for k, tok in enumerate(cmd[:-1]):
            if tok in flags:
                files.append(cmd[k + 1])
            elif tok == "--alien":
                files.append(cmd[k + 1].split("=", 1)[1])
    return sorted(set(files))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["promote"]:
        return promote_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c01", "--splits", dest="splits", required=True, help="C01 split file")
    ap.add_argument("--c01-sha256", required=True, help="SHA-256 published by P1; every step re-checks it")
    ap.add_argument("--out-dir", required=True, help="new directory for all outputs")
    ap.add_argument("--cache-root", default=str(ROOT),
                    help="checkout holding artifacts/p2/emb and artifacts/p2/regional (default: this repo)")
    ap.add_argument("--extra-cache", action="append", default=[],
                    help="additional regional npz from p2_31b_embed_regional_missing.py (repeatable)")
    ap.add_argument("--fusion-from", default=str(FUSION), help="fusion.json copied into the bundle")
    ap.add_argument("--no-fusion", action="store_true")
    ap.add_argument("--boot", type=int, default=2000, help="paired-bootstrap resamples for the sweep")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--skip-exposure", action="store_true")
    ap.add_argument("--skip-d13", action="store_true")
    ap.add_argument("--d13-margin", type=float, default=None)
    ap.add_argument("--provisional", default=None, help="P2's provisional C01 (default: under --cache-root)")
    ap.add_argument("--provisional-sha256", default=PROVISIONAL_SHA256)
    ap.add_argument("--seal", default=str(SEAL))
    ap.add_argument("--seal-split", default=SEAL_SPLIT)
    ap.add_argument("--exposure-events", default=str(EVENTS))
    ap.add_argument("--human-exposure", default=None, help="image_id,who,what CSV kept outside the repo")
    ap.add_argument("--exposure-fail-if", action="append", default=[], metavar="SPLIT")
    ap.add_argument("--imbalance", choices=("logit_adjusted", "weighted_sampler"), default="logit_adjusted",
                    help="class-imbalance method for the bundle head (D10); default: %(default)s")
    ap.add_argument("--dry-run", action="store_true", help="print the steps and exit")
    a = ap.parse_args(argv)

    out = Path(a.out_dir).resolve()
    splits = str(Path(a.splits).resolve())
    c01_sha = a.c01_sha256.strip().lower()
    if sha(splits) != c01_sha:
        raise SystemExit("C01 SHA-256 mismatch: file is %s, expected %s" % (sha(splits), c01_sha))
    split_version = require_split_version(splits)
    exposure = None if a.skip_exposure else {
        "provisional": a.provisional or str(Path(a.cache_root) / PROVISIONAL),
        "provisional_sha256": a.provisional_sha256, "seal": a.seal, "seal_split": a.seal_split,
        "events": a.exposure_events, "human": a.human_exposure, "fail_if": a.exposure_fail_if}
    steps = plan(splits, c01_sha, out, a.boot, a.skip_sweep, a.cache_root, a.extra_cache,
                 None if a.no_fusion else a.fusion_from, exposure, not a.skip_d13, a.d13_margin, a.imbalance)
    if a.dry_run:
        for name, cmd in steps:
            print("%-16s %s" % (name, " ".join(cmd)))
        return 0
    if out.exists() and not out.is_dir():
        raise SystemExit("--out-dir is a file: %s" % out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("refusing to write into a non-empty directory: %s" % out)
    absent = [f for f in inputs_of(steps) if not Path(f).is_file()]
    if absent:
        raise SystemExit("missing inputs (set --cache-root, or use --skip-*):\n  " + "\n  ".join(absent))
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
                "splits_sha256": c01_sha, "split_version": split_version, "steps": done, "boot": a.boot,
                "elapsed_min": round((time.perf_counter() - t0) / 60, 1),
                "inputs": {Path(f).name: sha(f) for f in inputs_of(steps) if f != splits},
                "outputs": {p.relative_to(out).as_posix(): sha(p) for p in files},
                "note": "Nothing outside this directory was written. Review, then promote the bundle with "
                        "'p2_45_rerun_on_c01.py promote'; copy D13 values into the decision record by hand."}
    (out / "rerun_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print("\nwrote %s (%d outputs, %.1f min)" % (out / "rerun_manifest.json", len(files), manifest["elapsed_min"]))
    return 0


# ------------------------------------------------------------------ promote
def verify_run(run, c01_sha256):
    """Every output hash in the manifest matches the file on disk; the bundle is complete and
    internally consistent. Returns the manifest."""
    mp = run / "rerun_manifest.json"
    if not mp.is_file():
        raise SystemExit("no rerun_manifest.json in %s" % run)
    m = json.loads(mp.read_text(encoding="utf-8"))
    if m["splits_sha256"] != c01_sha256.strip().lower():
        raise SystemExit("the run was made on C01 %s, not %s" % (m["splits_sha256"], c01_sha256))
    if m.get("split_version") != SPLIT_VERSION:
        raise SystemExit("the run's manifest records split_version %r, not %r; only a v1 run is promoted"
                         % (m.get("split_version"), SPLIT_VERSION))
    if not {"bundle_v2", "c08_development"} <= set(m["steps"]):
        raise SystemExit("the run did not complete the bundle_v2 and c08_development steps")
    bad = [k for k, v in m["outputs"].items() if not (run / k).is_file() or sha(run / k) != v]
    if bad:
        raise SystemExit("%d outputs no longer match the manifest: %s" % (len(bad), ", ".join(bad)))
    bdir = run / "bundle_v2_regional"
    unlisted = [p.name for p in bdir.iterdir() if "bundle_v2_regional/" + p.name not in m["outputs"]]
    if unlisted:
        raise SystemExit("bundle files not in the manifest: %s" % ", ".join(unlisted))
    meta = json.loads((bdir / "bundle.json").read_text(encoding="utf-8"))
    if sha(bdir / "head.npz") != meta["model"]["weight_sha256"]:
        raise SystemExit("head.npz does not match bundle.json weight_sha256")
    if meta.get("fusion_sha256") and sha(bdir / "fusion.json") != meta["fusion_sha256"]:
        raise SystemExit("fusion.json does not match bundle.json fusion_sha256")
    if meta.get("splits_sha256") != m["splits_sha256"]:
        raise SystemExit("bundle.json was built on a different C01 than the manifest records")
    return m


def promote(run, c01_sha256, to=SERVED):
    run, to = Path(run).resolve(), Path(to).resolve()
    m = verify_run(run, c01_sha256)
    src = run / "bundle_v2_regional"
    to.mkdir(parents=True, exist_ok=True)
    # Copy and verify every file next to the served bundle first, so a failed copy leaves the served
    # bundle untouched. Then swap file by file with bundle.json last: until it lands, a changed
    # head.npz or fusion.json no longer matches the old bundle.json and api_v2 refuses the bundle, and
    # a fusion.json the old bundle.json does not record is never served (api_v2.load drops it), so a
    # byte-identical head still serves only the old bundle. promotion.json is removed first and
    # written last, so a crash in between never leaves a stale record.
    stage = to.parent / (".%s.promote-staging" % to.name)
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    try:
        copied = {}
        for f in BUNDLE_FILES:
            if (src / f).is_file():
                shutil.copyfile(src / f, stage / f)
                copied[f] = sha(stage / f)
                if copied[f] != m["outputs"]["bundle_v2_regional/" + f]:
                    raise SystemExit("%s changed while copying; the served bundle was not touched" % f)
        if (to / "promotion.json").is_file():
            (to / "promotion.json").unlink()
        for f in sorted(BUNDLE_FILES, key=lambda f: f == "bundle.json"):
            if f in copied:
                os.replace(stage / f, to / f)
            elif (to / f).is_file():
                (to / f).unlink()                  # a stale fusion block must not outlive its bundle
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    rec = {"promoted": time.strftime("%Y-%m-%d %H:%M"), "run_dir": run.name,
           "manifest_sha256": sha(run / "rerun_manifest.json"), "splits_file": m["splits_file"],
           "splits_sha256": m["splits_sha256"], "files_sha256": copied,
           "note": "copied by p2_45_rerun_on_c01.py promote after every manifest hash was verified"}
    (to / "promotion.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec


def promote_main(argv):
    ap = argparse.ArgumentParser(prog="p2_45_rerun_on_c01.py promote",
                                 description="Verify a re-run's manifest hashes, then copy its bundle into the "
                                             "served location.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--c01-sha256", required=True, help="the C01 the run must have been made on")
    ap.add_argument("--to", default=str(SERVED), help="served bundle directory (default: %(default)s)")
    a = ap.parse_args(argv)
    rec = promote(a.run_dir, a.c01_sha256, a.to)
    print("promoted %d files into %s (C01 %s); record in promotion.json"
          % (len(rec["files_sha256"]), a.to, rec["splits_sha256"][:12]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
