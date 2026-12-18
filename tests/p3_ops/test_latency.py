"""P3-16: latency E6 statistics (known numbers) and a smoke run on 5 fixture inputs.

P4's R4 run_batch is not in the repo yet: the smoke test injects a test-only stand-in that returns
the C14 stand-in fixtures with their timing_ms.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "tests" / "p3_mock"):
    sys.path.insert(0, str(p))

from p3_case_results import P4_SCENARIOS  # noqa: E402

from p3_ops import latency  # noqa: E402


# --- statistics ------------------------------------------------------------------------------------

def test_median_p95_known_numbers():
    assert latency.median_p95(range(1, 101)) == (50.5, 95.05, 100)          # numpy linear interpolation
    assert latency.median_p95([10, 20, 30]) == (20.0, 29.0, 3)
    assert latency.median_p95([5.0, None, 7.0]) == (6.0, 6.9, 2)             # missing stage excluded
    m, p, n = latency.median_p95([])
    assert np.isnan(m) and np.isnan(p) and n == 0


def _rec(total, wall, status="ANALYSED", **stages):
    return {"case_id": "c_x", "status": status, "total": total, "wall_clock": wall,
            **{s: stages.get(s) for s in latency.STAGES if s != "total"}}


def test_verdict_uses_median_and_larger_of_total_and_wall():
    recs = [_rec(1500, 1600) for _ in range(10)] + [_rec(5000, 5100)]        # one slow outlier
    s = latency.summarise("gpu", recs, "machine", "abc1234", today="2026-10-09")
    assert s.verdict == "PASS" and s.decisive_ms == 1600.0                   # median, wall > total
    by = {r["stage"]: r for r in s.rows}
    assert by["total"]["p95_ms"] > 2000                                      # p95 shown, not decisive
    slow = latency.summarise("gpu", [_rec(1900, 2100) for _ in range(5)], "m", "x")
    assert slow.verdict == "FAIL"                                            # wall-clock median 2.1 s
    assert latency.summarise("cpu", [_rec(9000, 9100)] * 3, "m", "x").verdict == "PASS"
    assert latency.summarise("cpu", [_rec(10000, 9000)] * 3, "m", "x").verdict == "FAIL"   # < 10 s strictly


def test_rows_have_required_columns_and_counts():
    recs = [_rec(1000, 1100, gate=200, detect=None) for _ in range(4)] + [_rec(50, 60, "REJECTED_GATE", gate=50)]
    s = latency.summarise("gpu", recs, "CPU X; RAM 16 GB; GPU Y", "abc1234", today="2026-10-09")
    by = {r["stage"]: r for r in s.rows}
    assert [r["stage"] for r in s.rows] == [*latency.STAGES, "wall_clock"]
    assert all(set(r) == set(latency.SUMMARY_FIELDS) for r in s.rows)
    assert by["gate"]["n"] == 5 and by["detect"]["n"] == 0 and by["total"]["n"] == 5
    assert s.n_not_analysed == 1
    cpu = latency.summarise("cpu", recs, "fixture", "commit", peak_rss_gb=2.75)
    assert {row["peak_rss_gb"] for row in cpu.rows} == {2.75}
    assert "Peak process memory: 2.75 GB" in latency.table_markdown(cpu)
    md = latency.table_markdown(s)
    assert "| Stage | Median (ms) | p95 (ms) | n |" in md and "PASS" in md and "1 not analysed" in md


def _zero_default(status, total, wall, **ran):
    """A C14 TimingBlock: every stage present, 0 ms for those the case never reached."""
    return {"case_id": "c_x", "status": status, "total": total, "wall_clock": wall,
            **{s: ran.get(s, 0) for s in latency.STAGES if s != "total"}}


def test_stages_a_case_never_reached_are_not_counted_as_zero_ms():
    analysed = [_zero_default("ANALYSED", 600, 650, standardise=10, gate=30, classify=150, detect=50, explain=360)
                for _ in range(4)]
    rejected = _zero_default("REJECTED_GATE", 40, 45, standardise=10, gate=30)
    unreadable = _zero_default("UNREADABLE", 5, 6, standardise=5)
    s = latency.summarise("gpu", analysed + [rejected, unreadable], "m", "x")
    by = {r["stage"]: r for r in s.rows}
    assert by["classify"]["n"] == by["detect"]["n"] == by["explain"]["n"] == by["segment"]["n"] == 4
    assert by["classify"]["median_ms"] == 150.0                          # no 0 ms from the stopped cases
    assert by["gate"]["n"] == 5 and by["standardise"]["n"] == 6
    assert by["total"]["n"] == by["wall_clock"]["n"] == 6                  # every measured image still counts
    assert s.n_not_analysed == 2


def test_resummarise_rebuilds_the_summary_from_the_per_image_file(tmp_path):
    analysed = [_zero_default("ANALYSED", 600 + i, 650 + i, standardise=10, gate=30, classify=150, detect=50,
                              explain=360) for i in range(3)]
    rejected = _zero_default("REJECTED_GATE", 40, 45, standardise=10, gate=30)
    s = latency.summarise("cpu", analysed + [rejected], "fixture machine", "f" * 40, today="2026-12-18",
                          peak_rss_gb=3.12, c01_version="v1")
    paths = latency.write_outputs(s, analysed + [rejected], tmp_path)
    with open(paths["summary"], newline="") as f:                          # an old summary counting the 0 ms
        rows = list(csv.DictReader(f))
    for row in rows:
        row["n"] = "4"
    with open(paths["summary"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=latency.SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)
    per_image = paths["per_image"].read_bytes()

    again = latency.resummarise("cpu", tmp_path)
    by = {r["stage"]: r for r in again.rows}
    assert by["classify"]["n"] == 3 and by["total"]["n"] == 4 and again.n_not_analysed == 1
    assert (again.machine, again.peak_rss_gb) == ("fixture machine", 3.12)
    assert {r["git_sha"] for r in again.rows} == {"f" * 40} and {r["c01_version"] for r in again.rows} == {"v1"}
    assert {r["date"] for r in again.rows} == {"2026-12-18"}
    assert paths["per_image"].read_bytes() == per_image                    # never rewritten
    assert "| classify | 150 | 150 | 3 |" in paths["markdown"].read_text(encoding="utf-8")
    paths["summary"].rename(tmp_path / "e6_gpu.csv")                       # a CPU summary under the GPU name
    paths["per_image"].rename(tmp_path / "e6_gpu_per_image.csv")
    with pytest.raises(ValueError, match="gpu summary"):
        latency.resummarise("gpu", tmp_path)


def test_cpu_mode_hides_cuda_with_minus_one_in_a_fresh_process():
    # An empty string deletes the variable on Windows and leaves CUDA visible.
    code = ("import os; from p3_ops import latency; latency._force_mode('cpu'); "
            "print(repr(os.environ.get('CUDA_VISIBLE_DEVICES')))")
    env = {**__import__("os").environ, "PYTHONPATH": str(REPO / "src")}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    out = __import__("subprocess").run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                       timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "'-1'"


@pytest.mark.skipif(sys.platform != "win32", reason="the pyarrow-after-torch crash is Windows-only")
@pytest.mark.parametrize("package", ["p3_det", "p3_xai", "p3_ops"])
def test_p3_packages_load_pyarrow_before_anything_imports_torch(package):
    code = (f"import sys; import {package}; "
            "print('pyarrow.parquet' in sys.modules, 'pandas' in sys.modules, 'torch' in sys.modules)")
    env = {**__import__("os").environ, "PYTHONPATH": str(REPO / "src")}
    out = __import__("subprocess").run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                       timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["True", "True", "False"]


# --- smoke on 5 fixture inputs ----------------------------------------------------------------------

def fake_run_batch():
    """Stand-in for p4_pipeline.api.run_batch: returns the C14 stand-ins in turn (with their timing)."""
    pool = list(P4_SCENARIOS.values())
    calls = []

    def run_batch(paths):
        calls.append(list(paths))
        return [copy.deepcopy(pool[(len(calls) - 1) % len(pool)]) for _ in paths]
    run_batch.calls = calls
    return run_batch


def test_smoke_5_fixture_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(latency, "_force_mode", lambda mode: None)          # don't require a GPU here
    monkeypatch.setattr(latency, "machine_description", lambda mode: "CPU test; RAM 1.0 GB; GPU none")
    inputs = [tmp_path / f"img{i}.png" for i in range(5)]
    rb = fake_run_batch()
    s = latency.run("gpu", inputs=inputs, run_batch=rb, n_warmup=1, out_dir=tmp_path / "out")
    assert len(rb.calls) == 5 and all(len(c) == 1 for c in rb.calls)       # warm-up + one call per image
    assert s.n_images == 4
    with open(tmp_path / "out" / "e6_gpu.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["stage"] for r in rows] == [*latency.STAGES, "wall_clock"]
    assert rows[0]["mode"] == "gpu" and rows[0]["machine"].startswith("CPU test") and rows[0]["date"]
    per = (tmp_path / "out" / "e6_gpu_per_image.csv").read_text()
    assert "img" not in per and "png" not in per                             # case ids only, no paths
    assert "E6 latency, GPU" in (tmp_path / "out" / "e6_gpu.md").read_text()


def test_development_inputs_only_and_seeded(tmp_path):
    pytest.importorskip("pyarrow")
    from p3_det.data.fake_p1 import make_fake_p1_tree
    root = make_fake_p1_tree(tmp_path / "p1", n_per_split=12)
    a = latency.development_inputs(8, root=root)
    assert a == latency.development_inputs(8, root=root) and len(set(a)) == 8
    import csv as _csv
    with open(root / "data/splits/tbx11k_splits_v1.csv", newline="") as f:
        dev = {r["rel_path"] for r in _csv.DictReader(f) if r["split"] == "development"}
    assert all(p.relative_to(root / "data" / "raw" / "tbx11k").as_posix() in dev for p in a)
    with pytest.raises(RuntimeError, match="need"):
        latency.development_inputs(500, root=root)


def test_gpu_release_reports_provenance_without_case_details(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from p3_det.data.config import DataPaths
    from p3_det.data.fake_p1 import make_fake_p1_tree

    root = make_fake_p1_tree(tmp_path / "p1", n_per_split=6)
    paths = DataPaths(root)
    files = {
        key: {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for key, path in (("c01", paths.splits), ("c04", paths.manifest))
    }
    index = tmp_path / "release.json"
    index.write_text(json.dumps({"format": "tbx11k_release_v1", "files": files}), encoding="utf-8")
    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.setenv("TB_DATA_ROOT", str(root))
    monkeypatch.setenv("TB_P1_RELEASE_INDEX", str(index))
    monkeypatch.setattr(latency, "N_MEASURE", 2)
    monkeypatch.setattr(latency, "_force_mode", lambda mode: None)
    monkeypatch.setattr(latency, "machine_description", lambda mode: "fixture")
    commit = "f" * 40
    monkeypatch.setattr(latency, "git_sha", lambda: commit)
    for path in latency.development_inputs(5, require_release=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    out = tmp_path / "local"
    batch = fake_run_batch()
    with pytest.raises(ValueError, match="--out-dir"):
        latency.run("gpu", run_batch=batch)
    with pytest.raises(ValueError, match="outside OneDrive"):
        latency.run("cpu", run_batch=batch, out_dir=tmp_path / "OneDrive" / "E6")
    summary = latency.run("gpu", run_batch=batch, out_dir=out)
    assert len(batch.calls) == 5 and summary.n_images == 2
    with (out / "e6_gpu.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(row["c01_version"] == "v1" and row["git_sha"] == commit and "case_id" not in row for row in rows)
    markdown = (out / "e6_gpu.md").read_text(encoding="utf-8")
    assert f"C01 version `v1`, pipeline commit `{commit}`" in markdown
    assert all(str(call[0]) not in markdown for call in batch.calls)


def test_missing_r4_and_gpu_guard(monkeypatch):
    if __import__("importlib").util.find_spec("p4_pipeline") is None:
        with pytest.raises(RuntimeError, match="run_batch"):
            latency._p4_run_batch()
    import torch
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            latency._force_mode("gpu")
    with pytest.raises(RuntimeError, match="fresh process"):
        latency._force_mode("cpu")                                           # torch already imported here


def test_e6_factory_connects_configured_r4_and_refuses_missing_stages(monkeypatch):
    from types import SimpleNamespace

    batch = fake_run_batch()
    orch = SimpleNamespace(r1=object(), r2_cls=object(), r2_gate=object(), r3_det=object(),
                           r3_xai=object(), process_batch=batch)
    monkeypatch.delenv("TB_MOCK", raising=False)
    monkeypatch.setattr(latency, "import_module", lambda name: SimpleNamespace(build=lambda: orch))
    assert latency._p4_run_batch("fixture:build") is batch
    orch.r3_xai = None
    with pytest.raises(RuntimeError, match="r3_xai"):
        latency._p4_run_batch("fixture:build")


def test_machine_description_and_memory_probe():
    d = latency.machine_description("cpu")
    assert d.startswith("CPU ") and "GPU none (CUDA disabled)" in d
    rss = latency.peak_rss_gb()
    assert rss is not None and 0 < rss < 1000                               # Windows (ctypes) and Unix probes
