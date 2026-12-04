"""Read-only readiness checks. Never creates results, locks decisions, or loads sealed data.

Run: python -m p3_ops.preflight [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def inspect(root=ROOT, *, check_cuda=True, data_root=None, stage="all", study_crop=False):
    if stage not in ("setup", "study", "training", "runtime", "all"):
        raise ValueError("Unknown readiness stage")
    root = Path(root)
    data_root = Path(data_root or os.environ.get("TB_DATA_ROOT", root))
    checks = []

    def add(name, ready, detail):
        checks.append({"check": name, "ready": bool(ready), "detail": detail})

    from p3_det.setup import PIN, setup
    try:
        setup(root / "third_party/D-FINE")
        tree = subprocess.check_output(
            ["git", "-C", str(root), "ls-tree", "HEAD", "--", ".gitmodules", "third_party/D-FINE"],
            text=True).splitlines()
        registered = f"160000 commit {PIN}\tthird_party/D-FINE" in tree and any(
            entry.startswith("100644 blob ") and entry.endswith("\t.gitmodules") for entry in tree)
        add("D-FINE pinned submodule", registered,
            f"Checkout and committed gitlink match {PIN}; .gitmodules is committed" if registered
            else "HEAD must contain .gitmodules and the gitlink at the pinned D-FINE revision")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        add("D-FINE pinned submodule", False, str(exc))
    add("real mode", os.environ.get("TB_MOCK") != "1" and os.environ.get("TB_DET_ALLOW_UNLOCKED") != "1",
        "Reported work must not use mocks or unlocked detector mode")
    if stage == "setup":
        return checks
    from p3_det.data.config import D24_FILE, DataPaths, resolve_preprocessing
    from p3_det.decisions import Refused, reviewed_lock_problem, verify_order

    d24 = root / "decisions" / D24_FILE
    margin = None
    if stage == "study":
        from p3_det.metrics.stats import approved_bootstrap_settings

        try:
            count, seed = approved_bootstrap_settings(root / "decisions/p4_analysis_plan.json")
            add("D21 bootstrap", True, f"{count} replicates, base seed {seed}")
        except (OSError, ValueError, Refused) as exc:
            add("D21 bootstrap", False, str(exc))
    else:
        problem = reviewed_lock_problem(d24)
        try:
            if problem is None:
                margin, _, _ = resolve_preprocessing(decisions_dir=d24.parent)
                ordered, detail = verify_order(d24)
                problem = None if ordered else detail.splitlines()[-1]
        except (ValueError, OSError) as exc:
            problem = str(exc)
        add("D24 review and history", problem is None, problem or "Approved D24 and ordered history are present")
    try:
        paths = DataPaths.default(root=data_root, require_release=True)
        add("P1 release index", True, str(paths.release.path))
    except (ValueError, OSError) as exc:
        paths = None
        add("P1 release index", False, str(exc))
    if paths is not None:
        keys = ["c01", "c04", "c06.development.full"]
        if stage == "study":
            keys.append("c06.train.full")
            if study_crop:
                keys.extend(("c05", "c06.train.m0.10", "c06.development.m0.10"))
        if stage in ("training", "all"):
            keys.append("c06.train.full" if margin is None else f"c06.train.m{margin:.2f}")
        if margin is not None:
            keys.extend(("c05", f"c06.development.m{margin:.2f}"))
        for key in keys:
            try:
                path, _ = paths.release.entry(paths.root, key)
                paths.source_bytes(key, path)
                add(key, True, str(path))
            except (ValueError, OSError) as exc:
                add(key, False, str(exc))
    if stage in ("training", "all"):
        for decision_id, filename in (("D16", "p3_det_input_size"), ("D17", "p3_det_checkpoint")):
            decision_path = root / "decisions" / f"{filename}.json"
            try:
                decision = json.loads(decision_path.read_text(encoding="utf-8"))
                criterion = decision.get("criterion_preregistered") if isinstance(decision, dict) else None
            except (OSError, ValueError):
                criterion = None
            references_d24 = isinstance(criterion, str) and "D24" in criterion
            add(f"{decision_id} D24 reference", references_d24,
                "The reviewed criterion must explicitly name the detector preprocessing decision")
    names = []
    if stage in ("runtime", "all"):
        names += ["p3_det_input_size", "p3_det_checkpoint", "p3_det_conf_threshold"]
    if stage == "all":
        names += ["p3_gradcam_config", "p3_licences"]
    for name in names:
        problem = reviewed_lock_problem(root / "decisions" / f"{name}.json")
        add(name, problem is None, problem or "Value, lock and provenance fields present")
    history_names = ("p3_det_input_size", "p3_det_checkpoint", "p3_det_conf_threshold", "p3_gradcam_config")
    for name in history_names if stage != "study" else ():
        if stage == "runtime" and name == "p3_gradcam_config":
            continue
        ready, detail = verify_order(root / "decisions" / f"{name}.json")
        add(f"{name} history", ready, detail.splitlines()[-1])
    import yaml
    sizes = {"study": (512,), "training": (512, 640), "all": (512, 640)}
    for size in sizes.get(stage, ()):
        path = root / f"src/p3_det/configs/dfine_{size}.yaml"
        try:
            schedule = yaml.safe_load(path.read_text())["schedule"]
            add(f"training schedule {size}", all(schedule.get(k) for k in ("epochs", "batch_size")),
                "Fill from measured T4 feasibility; do not guess these values")
        except (OSError, ValueError, KeyError) as exc:
            add(f"training schedule {size}", False, str(exc))
    if check_cuda:
        try:
            import torch
            add("CUDA", torch.cuda.is_available(), f"torch {torch.__version__}")
        except ImportError:
            add("CUDA", False, "PyTorch is not installed")
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--stage", choices=("setup", "study", "training", "runtime", "all"), default="all")
    ap.add_argument("--study-crop", action="store_true", help="Check C05 and cropped C06 for the D24 study")
    ap.add_argument("--data-root", type=Path, help="P1 contract root; also supported through TB_DATA_ROOT")
    ap.add_argument("--no-cuda", action="store_true", help="Inspect CPU readiness without claiming GPU acceptance")
    a = ap.parse_args(argv)
    if a.study_crop and a.stage != "study":
        ap.error("--study-crop requires --stage study")
    checks = inspect(data_root=a.data_root, stage=a.stage, check_cuda=not a.no_cuda, study_crop=a.study_crop)
    if a.json:
        print(json.dumps(checks, indent=2))
    else:
        for c in checks:
            print(f"{'READY' if c['ready'] else 'MISSING'}: {c['check']} - {c['detail']}")
    return 0 if all(c["ready"] for c in checks) else 2


if __name__ == "__main__":
    raise SystemExit(main())
