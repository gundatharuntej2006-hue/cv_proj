"""P3-06: per-session training environment record and the cross-run comparability check.

Every training session appends one ``collect()`` record to ``run_meta.json["environments"]``.
``compare_preprocessing`` and ``select_size`` call ``check_comparable()`` on the runs they compare
and refuse any difference in COMPARED unless an explicit override reason is given (and recorded).

Each record keeps the sorted ``pip freeze --all`` lines and the package names of the lock file the
session ran with (``lock_packages``). Only the pinned packages are compared strictly: each session's
own recorded lock packages plus torch, torchvision and numpy (CUDA and cuDNN are separate keys), and
the runs' lock lists must be identical. Other package differences are reported
(``freeze_other_differences``) without refusing. A record without freeze lines falls back to its
full freeze SHA-256; a record with neither (``pip freeze`` failed) or without a lock list is never
comparable, not even with another such record.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .decisions import Refused

REQUIRED_GPU = "Tesla T4"
COMPARED = ("gpu", "torch", "cuda", "cudnn", "dfine_commit", "pinned_packages", "lock_packages", "seeding",
            "code_bundle_sha256", "init_weights_sha256", "deps_manifest_sha256")
NEVER_EQUAL_WHEN_MISSING = ("pinned_packages", "lock_packages")
LOCK_FILE = Path(__file__).resolve().parents[2] / "requirements" / "p3-kaggle-lock.txt"
ALWAYS_STRICT = ("torch", "torchvision", "numpy")


def _package(line: str) -> tuple[str, str]:
    """(normalised name, the rest of the line) of one freeze or lock line."""
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", line)
    name = re.sub(r"[-_.]+", "-", match.group(1)).lower() if match else line
    return name, line[match.end():].strip() if match else ""


def lock_packages(lock_file: Path = LOCK_FILE) -> list[str]:
    """Sorted normalised names of the packages the lock file pins (recorded by every session)."""
    return sorted({_package(line)[0] for line in lock_file.read_text(encoding="utf-8").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")})


def _strict(env: dict) -> set[str]:
    lock = env.get("lock_packages")
    return (set(lock) if isinstance(lock, list) else set()) | set(ALWAYS_STRICT)


def pip_freeze() -> tuple[str | None, list[str]]:
    """SHA-256 of the sorted ``pip freeze --all`` lines, and the lines."""
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], capture_output=True, text=True,
                             check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, []
    lines = sorted(line.strip() for line in out.splitlines() if line.strip())
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest(), lines


def _gpu_driver() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
                             capture_output=True, text=True, check=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def collect(device: str, seed_util: str, *, part: str | None = None, code_bundle_sha256: str | None = None,
            dfine_commit: str | None = None) -> dict:
    """Environment of this session. Call after seeding, so the cuDNN flags are the ones in use."""
    import torch

    on_gpu = device.startswith("cuda") and torch.cuda.is_available()
    freeze_sha, freeze_lines = pip_freeze()
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "part": part, "device": device,
        "gpu": torch.cuda.get_device_name(0) if on_gpu else None,
        "visible_gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_driver": _gpu_driver() if on_gpu else None,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "seed_util": seed_util, "python": platform.python_version(), "platform": platform.platform(),
        "pip_freeze_sha256": freeze_sha, "pip_freeze_packages": len(freeze_lines), "pip_freeze_lines": freeze_lines,
        "lock_packages": lock_packages(),
        "code_bundle_sha256": code_bundle_sha256, "dfine_commit": dfine_commit,
    }


def gpu_problems(env: dict, previous: list[dict]) -> list[str]:
    """Reasons this session is not on the one required GPU type (empty = fine)."""
    problems = []
    if env["gpu"] != REQUIRED_GPU:
        problems.append(f"GPU is {env['gpu'] or 'none'}, not {REQUIRED_GPU}")
    if env["visible_gpu_count"] != 1:
        problems.append(f"{env['visible_gpu_count']} visible CUDA devices; set CUDA_VISIBLE_DEVICES=0")
    earlier = {e.get("gpu") for e in previous}
    if earlier and earlier != {env["gpu"]}:
        problems.append("GPU differs from earlier sessions of this run")
    return problems


def _seeding(env: dict) -> str:
    return (f"{env.get('seed_util')}; cudnn.deterministic={env.get('cudnn_deterministic')}; "
            f"cudnn.benchmark={env.get('cudnn_benchmark')}")


def _freeze(env: dict) -> dict[str, str] | None:
    lines = env.get("pip_freeze_lines")
    return dict(_package(line) for line in lines) if isinstance(lines, list) and lines else None


def _pinned(env: dict) -> dict | None:
    """The session's pinned package versions; None if ``pip freeze`` failed (never comparable)."""
    packages = _freeze(env)
    if packages is None:                         # older record: only the whole-freeze hash exists
        sha = env.get("pip_freeze_sha256")
        return {"pip_freeze_sha256": sha} if sha else None
    strict = _strict(env)
    return {name: version for name, version in packages.items() if name in strict}


def _lock(env: dict) -> list[str] | None:
    lock = env.get("lock_packages")
    return sorted(lock) if isinstance(lock, list) else None


def signature(meta: dict) -> dict:
    """The COMPARED values of one run. A value that changed between sessions is reported as mixed."""
    envs = meta.get("environments") or [
        {"gpu": meta.get("gpu"), "torch": meta.get("torch"), "cuda": meta.get("cuda"), "seed_util": meta.get("seed_util")}
    ]
    value = {"seeding": _seeding, "pinned_packages": _pinned, "lock_packages": _lock}
    out = {}
    for key in ("gpu", "torch", "cuda", "cudnn", "pinned_packages", "lock_packages", "seeding"):
        values = sorted({json.dumps(value[key](e) if key in value else e.get(key), sort_keys=True) for e in envs})
        out[key] = json.loads(values[0]) if len(values) == 1 else {"mixed": [json.loads(v) for v in values]}
    out["dfine_commit"] = meta.get("dfine_commit")
    out["code_bundle_sha256"] = (meta.get("code_snapshot") or {}).get("manifest_sha256")
    out["init_weights_sha256"] = (meta.get("init") or {}).get("sha256")
    out["deps_manifest_sha256"] = meta.get("deps_manifest_sha256")
    return out


def freeze_differences(metas: dict[str, dict]) -> list[str]:
    """Packages outside every session's pinned set whose freeze lines differ between any two sessions
    (descriptive)."""
    envs = [e for meta in metas.values() for e in meta.get("environments") or []]
    strict = set(ALWAYS_STRICT).union(*(_strict(e) for e in envs))
    freezes = [_freeze(e) for e in envs]
    freezes = [f for f in freezes if f is not None]
    names = set().union(*freezes) if freezes else set()
    return sorted(name for name in names - strict if len({f.get(name) for f in freezes}) > 1)


def resumed(meta: dict) -> bool:
    return len(meta.get("sessions", [])) > 1 or "resumed_at" in meta


def check_comparable(metas: dict[str, dict], override: str | None = None) -> dict:
    """Report the environments of the runs; refuse any difference unless ``override`` gives a reason."""
    if override is not None and not override.strip():
        raise Refused("an environment override needs a written reason")
    sigs = {name: signature(meta) for name, meta in metas.items()}
    mismatches = [key for key in COMPARED
                  if len({json.dumps(s[key], sort_keys=True) for s in sigs.values()}) > 1
                  or any(isinstance(s[key], dict) and set(s[key]) == {"mixed"} for s in sigs.values())
                  or (key in NEVER_EQUAL_WHEN_MISSING and any(s[key] is None for s in sigs.values()))]
    report = {"compared": list(COMPARED), "runs": sigs, "mismatches": mismatches,
              "freeze_other_differences": freeze_differences(metas),
              "resumed_runs": sorted(name for name, meta in metas.items() if resumed(meta)),
              "override": override if mismatches else None}
    if mismatches and override is None:
        raise Refused(f"runs are not comparable: they differ in {', '.join(mismatches)} "
                      "(give an explicit override reason to record an exception)")
    return report
