"""P3-06: a run killed at any point and resumed from its last printed handoff ends exactly where an
uninterrupted run ends (CPU, FAKE data, D-FINE-S random init, 3 epochs).

The kill points are the trainer's crash windows: during an epoch, after the checkpoint save but before
the handoff, and while older handoffs are pruned. Each resumed run must repeat no epoch and skip none,
and its final model, optimiser, scheduler, EMA, warm-up and RNG state, log and detections must equal
the uninterrupted run's bit for bit (on CPU the D-FINE step is deterministic).
"""
from __future__ import annotations

import csv
import json
import re
import shutil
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

import torch  # noqa: E402
import yaml  # noqa: E402

from p3_det.data.config import DataPaths, DetectorPreprocessing, ReleaseIndex  # noqa: E402
from p3_det.data.fake_p1 import make_fake_release  # noqa: E402
from p3_det.train import run as tr  # noqa: E402
from p3_det.train.config import load_run_config  # noqa: E402

warnings.filterwarnings("ignore")
EPOCHS = 3
STATE_KEYS = ("model", "optimizer", "scheduler", "extra", "rng", "epoch", "metrics")
LOG_KEYS = ("epoch", "train_loss", "lr", "steps", "dev_ap50", "dev_n_images", "dev_n_boxes")


class _Killed(BaseException):
    """The Kaggle session dies here."""


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("resume")
    raw = load_run_config("dfine_512.yaml").raw
    raw["model"]["init"] = "none"
    raw["schedule"].update(epochs=EPOCHS, batch_size=2, eval_batch_size=4, num_workers=0, amp=False,
                           multiscale_stop_epoch=2)
    cfg = tmp / "dfine_512.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    index = make_fake_release(tmp / "data", n_per_split=6)
    world = {"tmp": tmp, "cfg": cfg, "paths": DataPaths(index.parents[2], release=ReleaseIndex.load(index))}
    world["reference"] = _train(world, "uninterrupted")
    return world


def _train(world, name: str, **kw) -> Path:
    working = world["tmp"] / name
    args = dict(device="cpu", paths=world["paths"], candidate=DetectorPreprocessing(None, False),
                evidence_dir=working / "p3-evidence", kaggle_approval_ref="synthetic approval fixture",
                kaggle_checkpoint_root=working / "p3-checkpoints", part="A", session_budget_hours=11.0,
                gpu_override="synthetic local test, not a T4")
    args.update(kw)
    return tr.train(world["cfg"], **args)


def _printed_handoffs(text: str) -> list[tuple[Path, str]]:
    return [(Path(m[0]).parent, m[1]) for m in re.findall(r"checkpoint handoff [^:]+: (\S+) SHA-256 ([0-9a-f]{64})",
                                                          text)]


def _same(a, b, where="") -> None:
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for key in a:
            _same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


def _log(rd: Path) -> list[dict]:
    with open(rd / "train_log.csv", newline="") as f:
        return [{k: row[k] for k in LOG_KEYS} for row in csv.DictReader(f)]


def _assert_identical(resumed: Path, reference: Path) -> None:
    last = f"ckpt_epoch{EPOCHS - 1:04d}.pt"
    a = torch.load(resumed / last, map_location="cpu", weights_only=True)
    b = torch.load(reference / last, map_location="cpu", weights_only=True)
    for key in STATE_KEYS:
        _same(a[key], b[key], key)
    assert _log(resumed) == _log(reference)                    # every epoch once, same losses, lr and AP
    for name in ("best.json", "dev_detections_last.json", "dev_detections_best.json"):
        assert json.loads((resumed / name).read_text()) == json.loads((reference / name).read_text()), name


def _resume_from_last_printed(world, name: str, printed: str) -> tuple[Path, dict]:
    source, digest = _printed_handoffs(printed)[-1]
    rd = _train(world, name, kaggle_resume=(source, digest))
    meta = json.loads((rd / "run_meta.json").read_text())
    return rd, meta


def test_reference_run_completes_every_epoch(world):
    meta = json.loads((world["reference"] / "run_meta.json").read_text())
    assert meta["sessions"][-1]["status"] == "complete" and len(meta["sessions"]) == 1
    assert [int(row["epoch"]) for row in _log(world["reference"])] == list(range(EPOCHS))


def test_kill_during_an_epoch_then_resume_matches_the_uninterrupted_run(world, monkeypatch, capsys):
    real = tr.bridge.train_one_epoch

    def die_in_epoch_1(c, loader, epoch):
        if epoch == 1:
            next(iter(loader))                                 # mid-epoch: a batch drawn, nothing saved
            raise _Killed()
        return real(c, loader, epoch)

    monkeypatch.setattr(tr.bridge, "train_one_epoch", die_in_epoch_1)
    with pytest.raises(_Killed):
        _train(world, "kill-in-epoch")
    monkeypatch.undo()
    rd, meta = _resume_from_last_printed(world, "kill-in-epoch-resumed", capsys.readouterr().out)
    assert _printed_handoffs(capsys.readouterr().out)          # the resumed session prints its own handoffs
    assert meta["sessions"][-1]["start_epoch"] == 1 and meta["sessions"][-1]["status"] == "complete"
    _assert_identical(rd, world["reference"])


def test_kill_between_checkpoint_save_and_handoff_then_resume_matches(world, monkeypatch, capsys):
    real = tr.save_checkpoint

    def save_then_die(*args, **kwargs):
        real(*args, **kwargs)
        if args[3] == 1:
            raise _Killed()

    monkeypatch.setattr(tr, "save_checkpoint", save_then_die)
    with pytest.raises(_Killed):
        _train(world, "kill-after-save")
    monkeypatch.undo()
    rd, meta = _resume_from_last_printed(world, "kill-after-save-resumed", capsys.readouterr().out)
    assert meta["sessions"][-1]["start_epoch"] == 1                # epoch 1 is re-run once, not skipped
    _assert_identical(rd, world["reference"])


def test_kill_while_pruning_then_resume_from_the_newest_printed_handoff_matches(world, monkeypatch, capsys):
    real_rmtree = shutil.rmtree

    def rmtree_then_die(path, *args, **kwargs):
        if Path(path).name == "handoff_e0000" and Path(path).is_dir():   # the prune, not the pre-write clean
            (Path(path) / "ckpt_epoch0000.pt").unlink()                     # half-pruned, then the session dies
            raise _Killed()
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", rmtree_then_die)
    with pytest.raises(_Killed):
        _train(world, "kill-in-prune")
    monkeypatch.undo()
    rd, meta = _resume_from_last_printed(world, "kill-in-prune-resumed", capsys.readouterr().out)
    assert meta["sessions"][-1]["start_epoch"] == 2
    _assert_identical(rd, world["reference"])


def test_planned_pause_then_two_resumes_match(world, capsys):
    _train(world, "pause-1", max_epochs=1)
    source, digest = _printed_handoffs(capsys.readouterr().out)[-1]
    _train(world, "pause-2", max_epochs=2, kaggle_resume=(source, digest))
    rd, meta = _resume_from_last_printed(world, "pause-3", capsys.readouterr().out)
    assert [(s["start_epoch"], s["completed_epochs"], s["status"]) for s in meta["sessions"]] == [
        (0, 1, "paused"), (1, 2, "paused"), (2, 3, "complete")]
    _assert_identical(rd, world["reference"])
