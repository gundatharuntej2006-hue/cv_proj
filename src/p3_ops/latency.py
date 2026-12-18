"""P3-16: latency experiment E6 (full pipeline, P4's R4 run_batch) on development images.

    python -m p3_ops.latency --mode gpu --orchestrator-factory module:factory --out-dir LOCAL_DIR
    python -m p3_ops.latency --mode cpu --orchestrator-factory module:factory --out-dir LOCAL_DIR

Protocol (fixed before measuring; nothing is tuned to pass):
* Images: development split only (C01), readable (C04 decode_status ok), seeded sample (seed 0) of
  3 + 100; the input given to run_batch is the original file (data/raw/tbx11k/<rel_path>), as at deployment.
* Warm-up: the first 3 images are processed and discarded.
* Each of the 100 images is processed with its own run_batch([path]) call so that the wall-clock time
  of every image is measured independently (cross-check of CaseResult.timing_ms.total).
* Per stage (standardise, gate, segment, classify, detect, explain, total) and for wall-clock: median and
  p95 (numpy linear interpolation) and n. Stages missing from a CaseResult (rejected / unreadable
  images) are excluded from that stage and counted.
* Verdict: PASS if the MEDIAN per-image time is below the target (GPU < 2000 ms, CPU < 10000 ms), using
  the larger of the pipeline total and the wall-clock median; p95 is shown alongside.
* CPU mode also records the process's peak memory and flags it if above 8 GB.

Outputs: e6_<mode>.csv and e6_<mode>.md (aggregates), and e6_<mode>_per_image.csv (local only).
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from importlib import import_module
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "artifacts" / "p3" / "latency"
STAGES = ("standardise", "gate", "segment", "classify", "detect", "explain", "total")
TARGET_MS = {"gpu": 2000.0, "cpu": 10000.0}
N_WARMUP, N_MEASURE, SEED = 3, 100, 0
RAM_BUDGET_GB = 8.0
# Stages a case reaches before stopping (R4 order: standardise -> gate -> segment -> classify -> detect -> explain).
STAGES_RUN = {"ANALYSED": STAGES[:-1], "REJECTED_GATE": ("standardise", "gate"), "UNREADABLE": ("standardise",)}
SUMMARY_FIELDS = ["mode", "stage", "median_ms", "p95_ms", "n", "machine", "date", "git_sha", "c01_version",
                  "peak_rss_gb"]


# --- statistics ------------------------------------------------------------------------------------

def median_p95(values: Sequence[float]) -> tuple[float, float, int]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return float("nan"), float("nan"), 0
    return float(np.median(v)), float(np.percentile(v, 95)), len(v)


@dataclass
class Summary:
    mode: str
    rows: list[dict]
    verdict: str
    decisive_ms: float
    target_ms: float
    n_images: int
    n_not_analysed: int
    peak_rss_gb: float | None
    machine: str


def stages_run(record: dict) -> dict:
    """Stage timings with the stages a case never reached set to None.

    C14's TimingBlock defaults every stage to 0 ms, so a rejected or unreadable case would otherwise
    count as a 0 ms classify/detect/explain and inflate n. Total and wall-clock always count.
    """
    ran = STAGES_RUN.get(record.get("status"), ())
    return {stage: (record.get(stage) if stage in ran or stage == "total" else None) for stage in STAGES} | \
        {"wall_clock": record.get("wall_clock")}


def summarise(mode: str, per_image: list[dict], machine: str, git_sha: str, today: str | None = None,
              peak_rss_gb: float | None = None, *, c01_version: str | None = None) -> Summary:
    today = today or date.today().isoformat()
    timed = [stages_run(r) for r in per_image]
    rows = []
    for stage in (*STAGES, "wall_clock"):
        med, p95, n = median_p95([r.get(stage) for r in timed])
        rows.append({"mode": mode, "stage": stage, "median_ms": round(med, 1), "p95_ms": round(p95, 1), "n": n,
                     "machine": machine, "date": today, "git_sha": git_sha, "c01_version": c01_version,
                     "peak_rss_gb": peak_rss_gb})
    by = {r["stage"]: r for r in rows}
    decisive = max(by["total"]["median_ms"], by["wall_clock"]["median_ms"])
    target = TARGET_MS[mode]
    verdict = "PASS" if decisive < target else "FAIL"
    return Summary(mode, rows, verdict, decisive, target, len(per_image),
                   sum(r.get("status") != "ANALYSED" for r in per_image), peak_rss_gb, machine)


def table_markdown(s: Summary) -> str:
    lines = [f"**E6 latency, {s.mode.upper()}** - {s.machine}",
             ""]
    provenance = s.rows[0]
    if provenance["c01_version"] is not None:
        lines.extend([f"C01 version `{provenance['c01_version']}`, pipeline commit `{provenance['git_sha']}`.", ""])
    lines.extend(["| Stage | Median (ms) | p95 (ms) | n |", "|---|---:|---:|---:|"])
    for r in s.rows:
        name = "wall-clock (cross-check)" if r["stage"] == "wall_clock" else r["stage"]
        lines.append(f"| {name} | {r['median_ms']:.0f} | {r['p95_ms']:.0f} | {r['n']} |")
    p95_total = next(r["p95_ms"] for r in s.rows if r["stage"] == "total")
    lines += ["", f"Target < {s.target_ms / 1000:.0f} s per image (median): **{s.verdict}** "
                  f"(median {s.decisive_ms / 1000:.2f} s, larger of pipeline total and wall-clock; "
                  f"p95 total {p95_total / 1000:.2f} s). {s.n_images} development images after "
                  f"{N_WARMUP} warm-up images; {s.n_not_analysed} not analysed (rejected/unreadable)."]
    if s.peak_rss_gb is not None:
        flag = "" if s.peak_rss_gb <= RAM_BUDGET_GB else f" - ABOVE the {RAM_BUDGET_GB:.0f} GB budget"
        lines.append(f"Peak process memory: {s.peak_rss_gb:.2f} GB{flag}.")
    return "\n".join(lines)


# --- machine ---------------------------------------------------------------------------------------

def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _ram_gb() -> float | None:
    if sys.platform == "win32":
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullTotalPhys / 1e9
        return None
    try:
        kb = next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal"))
        return kb / 1e6
    except (OSError, StopIteration):
        return None


def peak_rss_gb() -> float | None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        k32.GetCurrentProcess.restype = wintypes.HANDLE                     # 64-bit pseudo-handle
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize / 1e9
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e9 if sys.platform == "darwin" else 1e6)


def machine_description(mode: str) -> str:
    ram = _ram_gb()
    gpu = "none (CUDA disabled)"
    if mode == "gpu":
        import torch
        gpu = torch.cuda.get_device_name(0)
    return f"CPU {_cpu_name()}; RAM {ram:.1f} GB; GPU {gpu}; {platform.system()} {platform.release()}" \
        if ram else f"CPU {_cpu_name()}; GPU {gpu}; {platform.system()} {platform.release()}"


def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --- inputs + run -------------------------------------------------------------------------------------

def development_inputs(n: int | None, seed: int = SEED, root: Path | None = None, *,
                       require_release: bool = False) -> list[Path]:
    """Seeded sample of readable development images, as original input files."""
    inputs, _ = _development_sample(n, seed, root, require_release=require_release)
    return inputs


def _development_sample(n: int | None, seed: int = SEED, root: Path | None = None, *,
                        require_release: bool = False) -> tuple[list[Path], str | None]:
    import pyarrow.parquet as pq

    from p3_det.data.config import DataPaths, check_split
    check_split("development")
    paths = DataPaths.default(root=root, require_release=require_release)
    with paths.open_splits() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "development"]
    versions = {row.get("split_version") for row in rows}
    version = next(iter(versions)) if len(versions) == 1 else None
    if require_release and (not version or not version.strip()):
        raise ValueError("C01 development rows must identify one nonempty split_version")
    ok = {r["image_id"] for r in pq.read_table(paths.manifest_source()).to_pylist() if r["decode_status"] == "ok"}
    rows = sorted((r for r in rows if r["image_id"] in ok), key=lambda r: r["image_id"])
    if n is not None and len(rows) < n:
        raise RuntimeError(f"only {len(rows)} readable development images, need {n}")
    if n is not None:
        rows = [rows[i] for i in np.random.default_rng(seed).choice(len(rows), size=n, replace=False)]
    raw_root = (paths.root / "data/raw/tbx11k").resolve()
    inputs = [(raw_root / row["rel_path"]).resolve() for row in rows]
    if any(not path.is_relative_to(raw_root) for path in inputs):
        raise ValueError("C01 rel_path must stay under the TBX11K raw input root")
    return inputs, version


def measure(inputs: Sequence[Path], run_batch: Callable, n_warmup: int = N_WARMUP) -> list[dict]:
    """Warm-up (discarded), then one run_batch([path]) per image; returns per-image records."""
    for p in inputs[:n_warmup]:
        run_batch([str(p)])
    out = []
    for p in inputs[n_warmup:]:
        t0 = time.perf_counter()
        results = run_batch([str(p)])
        wall = (time.perf_counter() - t0) * 1000
        if len(results) != 1:
            raise RuntimeError(f"run_batch returned {len(results)} results for one input")
        cr = results[0]
        cr = cr if isinstance(cr, dict) else (cr.model_dump(mode="json") if hasattr(cr, "model_dump")
                                             else getattr(cr, "__dict__", {}))
        t = cr.get("timing_ms") or {}
        if hasattr(t, "model_dump"):
            t = t.model_dump()
        out.append({"case_id": cr.get("case_id"), "status": cr.get("status"), "wall_clock": round(wall, 1),
                    **{s: t.get(s) for s in STAGES}})
    return out


def _p4_run_batch(factory: str | None = None) -> Callable:
    if os.environ.get("TB_MOCK") == "1":
        raise RuntimeError("Reported E6 measurements cannot use TB_MOCK=1")
    if os.environ.get("TB_DET_ALLOW_UNLOCKED") == "1":
        raise RuntimeError("Reported E6 measurements require the locked detector")
    if factory is None:
        try:
            from p4_pipeline.api import get_default_orchestrator
        except ImportError as e:
            raise RuntimeError("p4_pipeline.api.run_batch (R4, P4) is not available") from e
        orch = get_default_orchestrator()
    else:
        module, _, name = factory.partition(":")
        if not module or not name:
            raise ValueError("orchestrator factory must be module:callable")
        orch = getattr(import_module(module), name)()
    missing = [name for name in ("r1", "r2_cls", "r2_gate", "r3_det", "r3_xai")
               if getattr(orch, name, None) is None]
    if missing:
        raise RuntimeError(f"R4 has unconfigured stages {missing}; refusing to time fallback outputs")
    info = getattr(orch.r3_det, "detector_info", None)
    if callable(info):
        detector = info()
        if detector.get("mock") or not detector.get("locked"):
            raise RuntimeError("R4 requires the real locked detector")
        if hasattr(orch, "r3_detector_input_provider") and not callable(orch.r3_detector_input_provider):
            raise RuntimeError("R4 requires a D24 detector input provider")
    if not callable(getattr(orch, "process_batch", None)):
        raise TypeError("R4 orchestrator must expose process_batch")
    return orch.process_batch


def _force_mode(mode: str) -> None:
    if mode == "cpu":
        if "torch" in sys.modules:
            raise RuntimeError("CPU mode must disable CUDA before torch is imported; run in a fresh process")
        # "-1", not "": on Windows assigning an empty string deletes the variable, leaving CUDA visible.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["TB_DET_DEVICE"] = os.environ["TB_XAI_DEVICE"] = "cpu"
    import torch
    if mode == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU mode requested but CUDA is not available (not falling back to CPU)")
    if mode == "cpu" and torch.cuda.is_available():
        raise RuntimeError("CUDA still visible in CPU mode")


def write_outputs(s: Summary, per_image: list[dict], out_dir: Path = OUT_DIR) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"summary": out_dir / f"e6_{s.mode}.csv", "per_image": out_dir / f"e6_{s.mode}_per_image.csv",
             "markdown": out_dir / f"e6_{s.mode}.md"}
    with open(paths["summary"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(s.rows)
    with open(paths["per_image"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "status", *STAGES, "wall_clock"])
        w.writeheader()
        w.writerows(per_image)
    paths["markdown"].write_text(table_markdown(s) + "\n", encoding="utf-8")
    return paths


def resummarise(mode: str, out_dir: Path) -> Summary:
    """Rebuild e6_<mode>.csv/.md from a run's own per-image file, keeping its recorded provenance.

    The per-image file is read, never rewritten. Use it to apply a summary fix without re-timing.
    """
    def number(value: str):
        return float(value) if value not in (None, "") else None

    with open(out_dir / f"e6_{mode}.csv", newline="") as f:
        recorded = list(csv.DictReader(f))
    with open(out_dir / f"e6_{mode}_per_image.csv", newline="") as f:
        per_image = [{"status": r["status"], **{k: number(r.get(k)) for k in (*STAGES, "wall_clock")}}
                     for r in csv.DictReader(f)]
    if not recorded or {r["mode"] for r in recorded} != {mode}:
        raise ValueError(f"e6_{mode}.csv does not hold a {mode} summary")
    first = recorded[0]
    s = summarise(mode, per_image, first["machine"], first["git_sha"], today=first["date"],
                  peak_rss_gb=number(first.get("peak_rss_gb")), c01_version=first.get("c01_version") or None)
    with open(out_dir / f"e6_{mode}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(s.rows)
    (out_dir / f"e6_{mode}.md").write_text(table_markdown(s) + "\n", encoding="utf-8")
    return s


def run(mode: str, *, inputs: Sequence[Path] | None = None, run_batch: Callable | None = None,
        n_warmup: int = N_WARMUP, out_dir: Path | None = None, orchestrator_factory: str | None = None) -> Summary:
    if mode not in TARGET_MS:
        raise ValueError("mode must be 'gpu' or 'cpu'")
    if inputs is None:
        if out_dir is None:
            raise ValueError("E6 timing requires --out-dir on non-synced local storage")
        out_dir = out_dir.resolve()
        onedrive_roots = (Path(os.environ[key]).resolve() for key in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer")
                          if os.environ.get(key))
        named_onedrive = any(part == "onedrive" or part.startswith("onedrive - ")
                             for part in map(str.casefold, out_dir.parts))
        if named_onedrive or any(out_dir.is_relative_to(root) for root in onedrive_roots):
            raise ValueError("E6 --out-dir must be outside OneDrive")
    _force_mode(mode)
    batch = run_batch if run_batch is not None else _p4_run_batch(orchestrator_factory)
    commit = git_sha()
    c01_version = None
    if inputs is None:
        if commit == "unknown":
            raise RuntimeError("E6 requires an identifiable pipeline Git commit")
        inputs, c01_version = _development_sample(N_WARMUP + N_MEASURE, require_release=True)
        if not all(path.is_file() for path in inputs):
            raise FileNotFoundError("E6 requires every selected raw development input")
    else:
        inputs = list(inputs)
    per_image = measure(inputs, batch, n_warmup)
    s = summarise(mode, per_image, machine_description(mode), commit,
                  peak_rss_gb=peak_rss_gb() if mode == "cpu" else None, c01_version=c01_version)
    write_outputs(s, per_image, out_dir if out_dir is not None else OUT_DIR)
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=sorted(TARGET_MS), required=True)
    ap.add_argument("--orchestrator-factory", metavar="MODULE:CALLABLE",
                    help="Create the fully configured R4 orchestrator after setting CPU/GPU mode")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory on non-synced local storage")
    ap.add_argument("--resummarise", action="store_true",
                    help="Rebuild the summary CSV/Markdown in --out-dir from its per-image CSV; no timing")
    a = ap.parse_args(argv)
    if a.resummarise:
        print(table_markdown(resummarise(a.mode, a.out_dir)))
        return 0
    s = run(a.mode, orchestrator_factory=a.orchestrator_factory, out_dir=a.out_dir)
    print(table_markdown(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
