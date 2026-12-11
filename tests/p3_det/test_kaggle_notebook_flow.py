"""P3-06: the private Kaggle training path end to end on FAKE data, with configurable /kaggle roots.

Builds a code bundle (smoke configs, synthetic D21/D24 fixtures in a temporary checkout), a deps
dataset (offline wheels folder, D-FINE git bundle, fake weights) and a fake train/development release,
then runs the notebook's code cells as one fresh process per Kaggle session: Part A Stage 1 pauses and
resumes from its attached output, Part B Stage 2 trains the 640 final. Also covers the trainer's
session budget, crash-path resume from the per-epoch checkpoint flush and its refusals.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

for mod in ("torch", "yaml", "scipy", "faster_coco_eval", "calflops", "pyarrow"):
    pytest.importorskip(mod)
REPO = Path(__file__).resolve().parents[2]
if not (REPO / "third_party" / "D-FINE" / "train.py").exists():
    pytest.skip("D-FINE submodule not checked out", allow_module_level=True)
sys.path.insert(0, str(REPO / "src"))

import yaml  # noqa: E402

from p3_det.data.config import DataPaths, DetectorPreprocessing, ReleaseIndex  # noqa: E402
from p3_det.data.fake_p1 import make_fake_release  # noqa: E402
from p3_det.train import run as tr  # noqa: E402
from p3_det.train.config import load_run_config  # noqa: E402

warnings.filterwarnings("ignore")
LOCKED = {"locked": True, "reviewed_by": "synthetic test fixture", "locked_at": "2026-12-01",
          "git_sha": "a" * 40, "evidence": ["synthetic fixture"]}


def _smoke_yaml(name: str) -> str:
    raw = load_run_config(name).raw
    raw["model"]["init"] = "none"                               # D-FINE-S (the study needs it), random init
    raw["schedule"].update(epochs=2, batch_size=2, eval_batch_size=4, num_workers=0, amp=False,
                           multiscale_stop_epoch=1)
    return yaml.safe_dump(raw)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def kaggle(tmp_path_factory):
    from p3_ops import kaggle_bundle, kaggle_deps

    tmp = tmp_path_factory.mktemp("kaggle")
    repo = tmp / "checkout"
    for path in kaggle_bundle.bundle_files(REPO):
        target = repo / path.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for name in ("dfine_512.yaml", "dfine_640.yaml"):
        (repo / "src/p3_det/configs" / name).write_text(_smoke_yaml(name))
    plan = json.loads((repo / "src/p3_det/configs/kaggle_plan.json").read_text())
    plan["stage1_variant"] = "all_arms"
    (repo / "src/p3_det/configs/kaggle_plan.json").write_text(json.dumps(plan))
    (repo / "decisions/p4_analysis_plan.json").write_text(json.dumps(
        {"decision_id": "D21", "guide_ack": True, **LOCKED, "value": {"bootstrap_replicates": 20, "seed": 0}}))
    (repo / "decisions/p3_detector_preprocessing.json").write_text(json.dumps(
        {"decision_id": "D24", **LOCKED, "value": {"view": "full", "margin": None, "clahe": False}}))
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True)

    inputs = tmp / "input"
    bundle = kaggle_bundle.build(inputs / "p3-code-bundle/p3_code_bundle.zip", repo=repo)
    import zipfile
    code_sha = hashlib.sha256(zipfile.ZipFile(bundle).read("p3_bundle_manifest.json")).hexdigest()
    (tmp / "no-wheels").mkdir()
    (tmp / "dfine_s_coco.pth").write_bytes(b"not used by init none")
    deps = kaggle_deps.build(inputs / "p3-deps", python_version=".".join(platform.python_version_tuple()[:2]),
                             weights=tmp / "dfine_s_coco.pth", wheels_from=tmp / "no-wheels")
    index = make_fake_release(inputs / "tb-extract", n_per_split=6)
    return {"tmp": tmp, "input": inputs, "code_sha": code_sha, "deps_sha": _sha(deps), "index_sha": _sha(index)}


def _session(kaggle, name: str, **params) -> tuple[Path, str]:
    """One Kaggle session: the notebook's code cells in a fresh process with a fresh /kaggle/working."""
    nb = json.loads((REPO / "notebooks/p3/p3_06_train_dfine.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    shared = dict(CODE_BUNDLE_MANIFEST_SHA256=kaggle["code_sha"], DEPS_MANIFEST_SHA256=kaggle["deps_sha"],
                  P1_RELEASE_INDEX_SHA256=kaggle["index_sha"], R7_APPROVAL_REF="synthetic approval fixture",
                  GPU_OVERRIDE="synthetic local test, not a T4")
    overrides = "".join(f"{key} = {value!r}\n" for key, value in {**shared, **params}.items())
    script = kaggle["tmp"] / f"{name}.py"
    script.write_text(cells[0] + "\n" + overrides + "\n".join(cells[1:]), encoding="utf-8")
    working = kaggle["tmp"] / f"working-{name}"
    working.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    env.update(TB_KAGGLE_INPUT=str(kaggle["input"]), TB_KAGGLE_WORKING=str(working), PYTHONPATH="")
    proc = subprocess.run([sys.executable, str(script)], cwd=kaggle["tmp"], env=env, capture_output=True, text=True,
                          timeout=1800)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return working, proc.stdout + proc.stderr


def test_three_part_notebook_flow_pauses_resumes_and_trains_a_final(kaggle):
    work_a1, log = _session(kaggle, "a1", PART="A", STAGE="1", RUN_NUMBER=1, STOP_AFTER_EPOCHS=1)
    assert "data gate passed" in log and "stage1-all_arms-A1-baseline" in log
    run = "ablation_dfine_s_512_full_clahe0_PROVISIONAL"
    first = work_a1 / "p3-evidence" / run
    assert json.loads((first / "run_evidence.json").read_text())["status"] == "paused"
    assert (work_a1 / "p3-checkpoints" / run / "handoff_e0000_end" / tr.HANDOFF_MANIFEST).is_file()  # frozen

    attached = kaggle["input"] / "a1-output"                     # the saved output, attached read-only
    shutil.copytree(work_a1, attached)
    work_a2, log = _session(kaggle, "a2", PART="A", STAGE="1", RUN_NUMBER=1,
                            RESUME_RUN_DIR=str(attached / "p3-evidence" / run),
                            RESUME_MANIFEST_SHA256=_sha(first / tr.HANDOFF_MANIFEST))
    out = work_a2 / "p3-evidence" / run
    evidence = json.loads((out / "run_evidence.json").read_text())
    meta = json.loads((out / "run_meta.json").read_text())
    assert evidence["status"] == "complete" and evidence["resumed"] is True and evidence["sessions"] == 2
    assert [e["part"] for e in meta["environments"]] == ["A", "A"]
    assert all(e["seed_util"] == "tbcore.seed.set_all" for e in meta["environments"])
    assert all(e["gpu_override"]["reason"] == "synthetic local test, not a T4" for e in meta["environments"])
    assert meta["environments"][0]["kaggle_paths"]["overridden"] is True
    assert meta["code_snapshot"]["manifest_sha256"] == kaggle["code_sha"]
    assert meta["sessions"][1]["resumed_from"] == "ckpt_epoch0000.pt"
    assert re.search(r"data gate passed: \{'c01_train_development': 12, ", log)

    work_b, log = _session(kaggle, "b", PART="B", STAGE="2", RUN_NUMBER=1)
    final = work_b / "p3-evidence" / "dfine_s_640_full_clahe0"
    meta = json.loads((final / "run_meta.json").read_text())
    assert meta["input_size"] == 640 and meta["preprocessing"]["provisional"] is False
    assert meta["environments"][0]["part"] == "B"
    assert json.loads((final / "run_evidence.json").read_text())["status"] == "complete"


class _Killed(BaseException):
    """A session killed between the checkpoint save and the handoff manifest."""


def test_kill_after_checkpoint_save_resumes_from_the_last_frozen_handoff(private, monkeypatch, capsys):
    tmp = private["tmp"]
    real_save = tr.save_checkpoint

    def save_then_die(*args, **kwargs):
        real_save(*args, **kwargs)
        if args[3] == 1:                                         # epoch 1 saved, handoff not yet written
            raise _Killed()

    monkeypatch.setattr(tr, "save_checkpoint", save_then_die)
    with pytest.raises(_Killed):
        _train(private, tmp / "k1")
    monkeypatch.undo()
    log = capsys.readouterr().out
    printed = re.findall(r"checkpoint handoff after epoch 0: (\S+) SHA-256 ([0-9a-f]{64})", log)
    assert len(printed) == 1
    manifest, digest = Path(printed[0][0]), printed[0][1]
    assert manifest.parent.name == "handoff_e0000" and _sha(manifest) == digest      # frozen: unchanged
    rd = _train(private, tmp / "k2", kaggle_resume=(manifest.parent, digest))
    meta = json.loads((tmp / "k2/p3-evidence" / rd.name / "run_meta.json").read_text())
    assert meta["sessions"][-1]["status"] == "complete" and meta["sessions"][-1]["start_epoch"] == 1


def test_kill_while_pruning_old_handoffs_leaves_the_last_printed_one_intact(private, monkeypatch, capsys):
    """The new handoff's SHA is printed before older frozen folders are pruned, so a kill during the
    prune never leaves the last printed folder partly deleted."""
    tmp = private["tmp"]
    real_rmtree = shutil.rmtree

    def rmtree_then_die(path, *args, **kwargs):
        path = Path(path)
        if path.name == "handoff_e0000" and path.is_dir():
            (path / "ckpt_epoch0000.pt").unlink()                  # partly deleted when the session dies
            raise _Killed()
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree_then_die)
    with pytest.raises(_Killed):
        _train(private, tmp / "p1")
    monkeypatch.undo()
    printed = re.findall(r"checkpoint handoff after epoch \d+: (\S+) SHA-256 ([0-9a-f]{64})", capsys.readouterr().out)
    manifest, digest = Path(printed[-1][0]), printed[-1][1]
    assert manifest.parent.name == "handoff_e0001"
    fresh = tmp / "p1-restore"
    fresh.mkdir()
    tr._restore_private_kaggle_output(fresh, manifest.parent, digest)   # every file present and unchanged


def test_session_deadline_is_absolute(private):
    import time

    rd = _train(private, private["tmp"] / "d1", session_deadline_unix=time.time())
    meta = json.loads((private["tmp"] / "d1/p3-evidence" / rd.name / "run_meta.json").read_text())
    assert meta["sessions"][0]["stop_reason"] == "session_budget" and meta["sessions"][0]["completed_epochs"] == 1


def test_spare_rerun_has_its_own_run_dir(private):
    rd = _train(private, private["tmp"] / "r1", rerun_of="C1")
    assert rd.name.endswith("_rerun-of-C1")
    meta = json.loads((private["tmp"] / "r1/p3-evidence" / rd.name / "run_meta.json").read_text())
    assert meta["rerun_of"] == "C1"


# --- P1 release -> handoff extract -> data gate -> Part A Stage 1 baseline, one synthetic chain ------------


def test_p1_release_handoff_extract_feeds_the_notebook(kaggle, capfd):
    """C01 v1 from a decided synthetic ledger, ``python -m p1_data.release_v1`` (CLAHE, stub-segmenter C05),
    ``python -m p1_data.handoff``, the P3 data gate, then one epoch of the Part A Stage 1 baseline."""
    sys.path.insert(0, str(REPO / "tests"))
    from p1_synthetic_tree import IMAGES, SANITY, write_tree
    from test_p1_segmentation import FAKE_WEIGHTS, StubSegmenter

    from p1_data import make_masks, make_store
    from p3_det.data.extract_gate import verify_extract

    tmp = kaggle["tmp"] / "p1-chain"
    root = tmp / "proj"
    raw, _v0, v1, _changes, _report = write_tree(root)
    c01_sha = _sha(v1)
    assert make_store.main(["--raw-root", str(raw), "--version", "v1", "--c01", str(v1), "--c01-sha256", c01_sha,
                            "--project-root", str(root),
                            "--report", str(root / "artifacts/p1/c04_v1_validation.json")]) == 0
    digest = json.loads((root / "artifacts/p1/c04_v1_validation.json").read_text())["pixel_digest"]
    assert make_masks.main(["--project-root", str(root), "--version", "v1", "--c01", "data/splits/tbx11k_splits_v1.csv",
                            "--c04-pixel-digest", digest], segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0
    (root / "sanity.json").write_text(json.dumps(SANITY))
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    env["PYTHONPATH"] = str(REPO / "src")
    printed = [capfd.readouterr()]
    p1 = subprocess.run([sys.executable, "-m", "p1_data.release_v1", "--raw-root", str(raw), "--data-root", str(root),
                         "--release-id", "tbx11k-r1", "--c01-sha256", c01_sha,
                         "--c01-report", "artifacts/p1/c01_v1_report.json", "--clahe",
                         "--masks", "data/processed/v1/lung_masks.parquet",
                         "--masks-report", "artifacts/p1/c05_masks_v1_validation.json", "--sanity", "sanity.json"],
                        env=env, capture_output=True, text=True, timeout=600)
    assert p1.returncode == 0, p1.stdout[-2000:] + p1.stderr[-2000:]
    inputs = tmp / "input"                                      # this chain's own /kaggle/input
    for name in ("p3-code-bundle", "p3-deps"):
        shutil.copytree(kaggle["input"] / name, inputs / name)
    extract = inputs / "tb-p1-extract"
    out = subprocess.run([sys.executable, "-m", "p1_data.handoff", "--index", str(root / "data/releases/tbx11k-r1.json"),
                          "--data-root", str(root), "--out", str(extract)],
                         env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    check = subprocess.run([sys.executable, "-m", "p1_data.release", "verify", "--index",
                            str(extract / "data/releases/tbx11k-r1-handoff.json"), "--data-root", str(extract),
                            "--handoff", "--deep"], env=env, capture_output=True, text=True, timeout=600)
    assert check.returncode == 0, check.stdout[-2000:]
    index = extract / "data/releases/tbx11k.json"
    assert f"P1_RELEASE_INDEX_SHA256): {_sha(index)}" in out.stdout
    assert f"(compare on all three parts): {_sha(extract / 'extract_sha256.json')}" in out.stdout

    gate = verify_extract(DataPaths(extract, release=ReleaseIndex.load(index)), clahe=False)
    pixel = json.loads(index.read_text())["files"]["c04"]["pixel_digest"]["value"]
    assert gate["c04_pixel_digest"] == pixel and gate["counts"]["c01_train_development"] == 7

    chain = {**kaggle, "input": inputs, "index_sha": _sha(index)}
    work, log = _session(chain, "p1-a1", PART="A", STAGE="1", RUN_NUMBER=1, STOP_AFTER_EPOCHS=1)
    assert "stage1-all_arms-A1-baseline" in log and f"C04 pixel digest {pixel}" in log
    assert re.search(r"data gate passed: \{'c01_train_development': 7, ", log)
    run = work / "p3-evidence" / "ablation_dfine_s_512_full_clahe0_PROVISIONAL"
    evidence = json.loads((run / "run_evidence.json").read_text())
    assert evidence["status"] == "paused" and evidence["epochs_completed"] == 1
    assert (run / tr.HANDOFF_MANIFEST).is_file() and (run / "run_meta.json").is_file()

    printed.append(capfd.readouterr())
    text = "\n".join([*(c.out + c.err for c in printed), p1.stdout, p1.stderr, out.stdout, out.stderr,
                      check.stdout, check.stderr, json.dumps(gate), log])
    assert not [i for i in IMAGES if re.search(rf"(?<![A-Za-z0-9_-]){i}(?![A-Za-z0-9_-])", text)]


# --- the trainer's private Kaggle session rules, in process ---------------------------------------------


@pytest.fixture(scope="module")
def private(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("private")
    cfg = tmp / "dfine_512.yaml"
    cfg.write_text(_smoke_yaml("dfine_512.yaml"))
    index = make_fake_release(tmp / "data", n_per_split=6)
    return {"tmp": tmp, "cfg": cfg, "paths": DataPaths(index.parents[2], release=ReleaseIndex.load(index))}


def _train(private, working: Path, **kw):
    args = dict(device="cpu", paths=private["paths"], candidate=DetectorPreprocessing(None, False),
                evidence_dir=working / "p3-evidence", kaggle_approval_ref="synthetic approval fixture",
                kaggle_checkpoint_root=working / "p3-checkpoints", part="A", session_budget_hours=11.0,
                gpu_override="synthetic local test, not a T4")
    args.update(kw)
    return tr.train(private["cfg"], **args)


def test_session_budget_stops_cleanly_and_crash_path_resume_uses_the_flushed_checkpoints(private, monkeypatch):
    tmp = private["tmp"]
    with pytest.raises(RuntimeError, match="not Tesla T4.*gpu-override"):
        _train(private, tmp / "w0", gpu_override=None)
    monkeypatch.setattr(tr, "budget_exhausted", lambda *args: True)
    rd = _train(private, tmp / "w1")
    meta = json.loads((tmp / "w1/p3-evidence" / rd.name / "run_meta.json").read_text())
    assert meta["sessions"][0]["status"] == "paused" and meta["sessions"][0]["stop_reason"] == "session_budget"
    assert meta["sessions"][0]["completed_epochs"] == 1
    with pytest.raises(FileExistsError, match="fresh private notebook output"):
        _train(private, tmp / "w1")                              # refused before any training

    monkeypatch.undo()
    frozen = sorted(rd.glob("handoff_e*"))
    assert [path.name for path in frozen] == ["handoff_e0000_end"]                # older frozen folders pruned
    handoff = frozen[0] / tr.HANDOFF_MANIFEST
    with pytest.raises(RuntimeError, match="stays on the account"):
        _train(private, tmp / "w2", part="B", kaggle_resume=(frozen[0], _sha(handoff)))
    rd2 = _train(private, tmp / "w3", kaggle_resume=(frozen[0], _sha(handoff)))
    meta = json.loads((tmp / "w3/p3-evidence" / rd2.name / "run_meta.json").read_text())
    assert [s["status"] for s in meta["sessions"]] == ["paused", "complete"]
    assert len(meta["environments"]) == 2

    (tmp / "w4/p3-checkpoints" / rd.name).mkdir(parents=True)
    (tmp / "w4/p3-checkpoints" / rd.name / "leftover.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="empty scratch space"):
        _train(private, tmp / "w4")
