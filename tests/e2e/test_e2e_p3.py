"""P3: the P1 extract through the data gate, a tiny real trainer session that hits its deadline, is stopped and
resumed, and the run-comparison tools on what it wrote. The trainer is the real ``python -m p3_det.train``.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

for mod in ("torch", "yaml", "scipy", "faster_coco_eval", "calflops", "pyarrow"):
    pytest.importorskip(mod)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import sha256  # noqa: E402
from e2e_helpers import REPO, cli, ok  # noqa: E402

if not (REPO / "third_party" / "D-FINE" / "train.py").exists():
    pytest.skip("D-FINE submodule not checked out", allow_module_level=True)
import yaml  # noqa: E402

from p3_det.data.config import DataPaths, ReleaseIndex  # noqa: E402
from p3_det.data.extract_gate import verify_extract  # noqa: E402
from p3_det.train.config import load_run_config  # noqa: E402

REASON = "synthetic local test, not a T4"
APPROVAL = "synthetic approval fixture"


def _paths(extract: Path) -> DataPaths:
    return DataPaths(extract, release=ReleaseIndex.load(extract / "data/releases/tbx11k.json"))


def test_data_gate_passes_the_extract_and_names_no_ids(p1_world):
    gate = verify_extract(_paths(p1_world["extract"]), clahe=True)
    assert gate["counts"]["c01_train_development"] == 7
    assert "h1" not in json.dumps(gate)


def test_data_gate_refuses_a_changed_png_and_a_stray_file(p1_world):
    copy = p1_world["base"] / "gate copy"
    shutil.copytree(p1_world["extract"], copy)
    verify_extract(_paths(copy), clahe=True)
    (copy / "stray.bin").write_bytes(b"x")
    with pytest.raises(Exception):
        verify_extract(_paths(copy), clahe=True)
    (copy / "stray.bin").unlink()
    victim = sorted(copy.rglob("*.png"))[0]
    victim.write_bytes(victim.read_bytes() + b"x")
    with pytest.raises(Exception):
        verify_extract(_paths(copy), clahe=True)


def _smoke_config(tmp: Path, name: str = "dfine_512.yaml", epochs: int = 2) -> Path:
    raw = load_run_config(name).raw
    raw["model"]["init"] = "none"
    raw["schedule"].update(epochs=epochs, batch_size=2, eval_batch_size=4, num_workers=0, amp=False,
                           multiscale_stop_epoch=1)
    path = tmp / name
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


LOCKED = {"locked": True, "reviewed_by": "synthetic test fixture", "locked_at": "2026-12-01",
          "git_sha": "a" * 40, "evidence": ["synthetic fixture"]}


def _checkout(tmp: Path) -> Path:
    """A throwaway copy of the code bundle's files with locked synthetic D21/D24 (the repository's are not locked)."""
    from p3_ops import kaggle_bundle
    repo = tmp / "checkout"
    for path in kaggle_bundle.bundle_files(REPO):
        target = repo / path.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    (repo / "decisions/p4_analysis_plan.json").write_text(json.dumps(
        {"decision_id": "D21", "guide_ack": True, **LOCKED, "value": {"bootstrap_replicates": 20, "seed": 0}}))
    (repo / "decisions/p3_detector_preprocessing.json").write_text(json.dumps(
        {"decision_id": "D24", **LOCKED, "value": {"view": "full", "margin": None, "clahe": False}}))
    shutil.copytree(REPO / "third_party/D-FINE", repo / "third_party/D-FINE", ignore=shutil.ignore_patterns(".git"))
    for where in (repo / "third_party/D-FINE", repo):       # the trainer records both commits, so both need one
        git = ["git", "-C", str(where), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "add", "-A"], check=True, capture_output=True)
        subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True)
    return repo


def _session(p1_world, tmp: Path, name: str, *extra: str, arm=("--ablation-view", "full", "--ablation-clahe", "off"),
             config: Path | None = None, deadline: float | None = None):
    """One notebook session as a fresh process, the way the notebook's last code cell builds the command."""
    working, kaggle_input = tmp / f"working-{name}", tmp / "input"
    working.mkdir(parents=True)
    kaggle_input.mkdir(exist_ok=True)
    extract = p1_world["extract"]
    env = {"TB_KAGGLE_INPUT": str(kaggle_input), "TB_KAGGLE_WORKING": str(working), "TB_DATA_ROOT": str(extract),
           "TB_P1_RELEASE_INDEX": str(extract / "data/releases/tbx11k.json")}
    args = ["-m", "p3_det.train", "--config", str(config or tmp / "dfine_512.yaml"), "--part", "A", *arm,
            "--device", "cpu", "--kaggle-evidence-dir", str(working / "p3-evidence"),
            "--kaggle-checkpoint-root", str(working / "p3-checkpoints"), "--r7-approval-ref", APPROVAL,
            "--kaggle-release-index-sha256", sha256(extract / "data/releases/tbx11k.json"),
            "--gpu-override", REASON, "--session-budget-hours", "11"]
    if deadline is not None:
        args += ["--session-deadline-unix", f"{deadline:.0f}"]
    return working, cli(*args, *extra, env=env, cwd=tmp / "checkout", src=tmp / "checkout/src", timeout=1500)


@pytest.fixture(scope="module")
def runs(p1_world, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p3 runs")
    _checkout(tmp)
    _smoke_config(tmp)
    out = {"tmp": tmp}
    # session 1: the deadline passes during startup, so the trainer must finish one epoch and pause cleanly
    work1, proc = _session(p1_world, tmp, "s1", deadline=time.time() + 4)
    out["s1"], out["s1_proc"] = work1, proc
    return out


def _evidence(work: Path) -> Path:
    found = sorted((work / "p3-evidence").glob("*/run_evidence.json"))
    assert len(found) == 1, found
    return found[0].parent


def test_a_passed_deadline_pauses_after_one_epoch_with_a_frozen_handoff(runs):
    proc = runs["s1_proc"]
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    run = _evidence(runs["s1"])
    evidence = json.loads((run / "run_evidence.json").read_text("utf-8"))
    assert evidence["status"] == "paused" and evidence["epochs_completed"] == 1
    assert (run / "handoff_sha256.json").is_file()


def test_resume_with_a_wrong_handoff_hash_is_refused_and_the_right_one_completes(p1_world, runs):
    tmp, run = runs["tmp"], _evidence(runs["s1"])
    attached = tmp / "input" / "a1-output"
    shutil.copytree(runs["s1"], attached)
    resume_dir = attached / "p3-evidence" / run.name
    bad, proc = _session(p1_world, tmp, "bad", "--kaggle-resume-input", str(resume_dir),
                         "--kaggle-resume-manifest-sha256", "0" * 64)
    assert proc.returncode != 0
    assert not list((bad / "p3-evidence").glob("*/run_evidence.json"))        # nothing half-written to hand on
    good, proc = _session(p1_world, tmp, "s2", "--kaggle-resume-input", str(resume_dir),
                          "--kaggle-resume-manifest-sha256", sha256(run / "handoff_sha256.json"))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    done = _evidence(good)
    evidence = json.loads((done / "run_evidence.json").read_text("utf-8"))
    assert evidence["status"] == "complete" and evidence["resumed"] is True and evidence["sessions"] == 2
    runs["baseline"] = done


def test_a_stale_session_cannot_be_resumed_as_a_different_arm(p1_world, runs):
    tmp, run = runs["tmp"], _evidence(runs["s1"])
    resume_dir = tmp / "input" / "a1-output" / "p3-evidence" / run.name
    if not resume_dir.exists():
        pytest.skip("needs the resume test first")
    _work, proc = _session(p1_world, tmp, "wrongarm", "--kaggle-resume-input", str(resume_dir),
                           "--kaggle-resume-manifest-sha256", sha256(run / "handoff_sha256.json"),
                           arm=("--ablation-view", "full", "--ablation-clahe", "on"))
    assert proc.returncode != 0


def test_second_arm_trains_to_completion_and_the_environments_compare(p1_world, runs):
    from p3_det import run_environment
    work, proc = _session(p1_world, runs["tmp"], "clahe", arm=("--ablation-view", "full", "--ablation-clahe", "on"))
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    runs["clahe"] = _evidence(work)
    metas = {k: json.loads((runs[k] / "run_meta.json").read_text("utf-8")) for k in ("baseline", "clahe")}
    run_environment.check_comparable(metas)                    # same code, libraries, seeding: comparable
    metas["clahe"]["environments"][0]["torch"] = "0.0.0"
    with pytest.raises(Exception):
        run_environment.check_comparable(metas)
    run_environment.check_comparable(metas, override="reviewed exception")


def test_compare_preprocessing_and_select_size_on_the_runs(p1_world, runs, tmp_path):
    if "clahe" not in runs:
        pytest.skip("needs the arm runs")
    checkout = runs["tmp"] / "checkout"
    out, draws = tmp_path / "report.json", tmp_path / "draws.csv"
    base = ["-m", "p3_det.compare_preprocessing", "--baseline", str(runs["baseline"]), "--candidate",
            str(runs["clahe"]), "--available-arms-only", "--resamples", "20", "--seed", "0"]
    where = dict(cwd=checkout, src=checkout / "src")
    ok(cli("-m", "p3_det.compare_preprocessing", "--baseline", str(runs["baseline"]), "--resamples", "20", "--seed", "0",
           "--create-resampling-csv", str(draws), **where))
    proc = cli(*base, "--resampling-csv", str(draws), "--out", str(out), **where)
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    assert json.loads(out.read_text("utf-8"))
    again = cli(*base, "--resampling-csv", str(draws), "--out", str(out), **where)
    assert again.returncode != 0                                          # --out is a new file only
    # the study arms are 512 provisional runs: they are not a 512 vs 640 pair, so D16 must refuse, not write
    before = sorted(p.name for p in (checkout / "decisions").iterdir())
    proc = cli("-m", "p3_det.select_size", "compare", "--run512", str(runs["baseline"]), "--run640",
               str(runs["clahe"]), cwd=checkout, src=checkout / "src")
    assert proc.returncode == 2, proc.stdout[-1500:] + proc.stderr[-1500:]
    assert sorted(p.name for p in (checkout / "decisions").iterdir()) == before
