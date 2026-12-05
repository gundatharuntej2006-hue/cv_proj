"""P3-06: end-to-end CPU smoke of the D-FINE training wrapper on FAKE P1 data.

Trains D-FINE-N from scratch for 2 tiny epochs at 512 and 640 (with a simulated stop + resume),
then runs select_size on the two runs. Skipped when D-FINE's dependencies are not installed
(e.g. in CI, which installs only requirements/base.txt).
"""
from __future__ import annotations

import csv
import hashlib
import json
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

from p3_det import select_size as ss  # noqa: E402
from p3_det.data.fake_p1 import make_fake_p1_tree  # noqa: E402
from p3_det.train import run as tr  # noqa: E402
from p3_det.train.config import load_run_config  # noqa: E402

warnings.filterwarnings("ignore")


def test_ablation_cli_passes_verified_c04_to_training(tmp_path, monkeypatch):
    monkeypatch.setenv("TB_DATA_ROOT", str(tmp_path))
    monkeypatch.delenv("TB_MOCK", raising=False)
    split = tmp_path / "reviewed.csv"
    split.write_bytes(b"image_id,split\n")
    manifest = tmp_path / "data/processed/v0/manifest.parquet"
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(b"manifest fixture")
    calls = []
    monkeypatch.setattr(tr, "train", lambda *args, **kwargs: calls.append(kwargs))

    args = ["--config", "dfine_512.yaml", "--ablation-view", "full", "--ablation-clahe", "off",
            "--ablation-dir", str(tmp_path / "runs"), "--splits", str(split),
            "--c01-sha256", hashlib.sha256(split.read_bytes()).hexdigest(), "--c04-version", "v0"]
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        tr.main([*args, "--c04-sha256", "0" * 64])
    assert not calls

    assert tr.main([*args, "--c04-sha256", digest, "--stop-after-epochs", "60"]) == 0
    assert calls[0]["c04"].version == "v0"
    assert calls[0]["c04"].sha256 == digest
    assert calls[0]["max_epochs"] == 60


def _smoke_cfg(tmp: Path, name: str) -> Path:
    raw = load_run_config(name).raw
    raw["model"].update(variant="n", dfine_config="configs/dfine/custom/dfine_hgnetv2_n_custom.yml", init="none")
    raw["schedule"].update(epochs=2, batch_size=2, eval_batch_size=4, num_workers=0, amp=False,
                           multiscale_stop_epoch=1)
    p = tmp / name
    p.write_text(yaml.safe_dump(raw))
    return p


def test_notebook_handoff_keeps_case_files_in_approved_store(tmp_path):
    from types import SimpleNamespace

    run = tmp_path / "scratch"
    run.mkdir()
    (run / "ckpt_epoch0000.pt").write_bytes(b"checkpoint")
    (run / "dev_detections_last.json").write_text("[]")
    meta = {"run_dir": "sample", "config": {"schedule": {"epochs": 2}},
            "sessions": [{"completed_epochs": 1, "status": "paused"}]}
    (run / "run_meta.json").write_text(json.dumps(meta))
    with (run / "train_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tr.CSV_FIELDS)
        writer.writeheader()
        writer.writerow({"epoch": 0, "epoch_seconds": 4.1, "peak_mem_gb": 2.75})
    out = tmp_path / "output"
    calls = []

    def push(*, required):
        calls.append(required)
        assert not out.exists()

    store = SimpleNamespace(dir=run, push=push)
    tr._publish_notebook_evidence(store, out, meta)
    files = out / "sample"
    summary = json.loads((files / "run_evidence.json").read_text())
    assert calls == [True]
    assert summary["status"] == "paused" and summary["epochs_completed"] == 1
    assert summary["peak_reserved_gpu_gb"] == 2.75
    assert summary["checkpoint_sha256"]["ckpt_epoch0000.pt"] == hashlib.sha256(b"checkpoint").hexdigest()
    assert sorted(p.name for p in files.iterdir()) == [
        "checkpoints_sha256.txt", "run_evidence.json", "run_meta.json", "train_log.csv",
    ]


def test_private_kaggle_output_and_verified_resume_without_cloud_sync(tmp_path):
    from types import SimpleNamespace

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "ckpt_epoch0059.pt").write_bytes(b"checkpoint fixture")
    (scratch / "dev_detections_last.json").write_text('{"images": []}')
    meta = {"run_dir": "run", "config": {"schedule": {"epochs": 75}},
            "sessions": [{"completed_epochs": 60, "status": "paused"}]}
    (scratch / "run_meta.json").write_text(json.dumps(meta))
    with (scratch / "train_log.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tr.CSV_FIELDS)
        writer.writeheader()
        writer.writerows({"epoch": epoch, "epoch_seconds": 1, "peak_mem_gb": 2} for epoch in range(60))

    def unexpected_sync(**kwargs):
        pytest.fail("Private Kaggle output attempted a cloud sync")

    out = tmp_path / "private"
    tr._publish_notebook_evidence(SimpleNamespace(dir=scratch, push=unexpected_sync), out, meta,
                                 private_kaggle_output=True)
    source = out / "run"
    digest = hashlib.sha256((source / tr.HANDOFF_MANIFEST).read_bytes()).hexdigest()
    destination = tmp_path / "fresh-scratch"
    destination.mkdir()
    tr._restore_private_kaggle_output(destination, source, digest)
    assert (destination / "ckpt_epoch0059.pt").read_bytes() == b"checkpoint fixture"
    assert (destination / "dev_detections_last.json").is_file()
    (source / "ckpt_epoch0059.pt").write_bytes(b"changed")
    second_destination = tmp_path / "another-fresh-scratch"
    second_destination.mkdir()
    with pytest.raises(ValueError, match="resume file SHA-256 mismatch"):
        tr._restore_private_kaggle_output(second_destination, source, digest)
    assert not any(second_destination.iterdir())


def test_private_kaggle_extract_rejects_sealed_rows_and_unapproved_index():
    import io
    from types import SimpleNamespace

    approval_digest = "a" * 64
    header = "split,split_version\ntrain,v1\ndevelopment,v1\n"
    paths = SimpleNamespace(release=SimpleNamespace(sha256=approval_digest), open_splits=lambda: io.StringIO(header))
    tr._validate_kaggle_extract(paths, approval_digest)
    with pytest.raises(ValueError, match="extract SHA-256"):
        tr._validate_kaggle_extract(paths, "b" * 64)
    for split in ("calibration", "internal_test", "challenge_test"):
        paths.open_splits = lambda: io.StringIO(header + f"{split},v1\n")
        with pytest.raises(ValueError, match="only train and development"):
            tr._validate_kaggle_extract(paths, approval_digest)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from types import SimpleNamespace

    tmp = tmp_path_factory.mktemp("p3_06")
    data = make_fake_p1_tree(tmp / "p1", n_per_split=6)
    out = {}
    for name in ("dfine_512.yaml", "dfine_640.yaml"):
        cfg = _smoke_cfg(tmp, name)
        kw = dict(device="cpu", data_root=data, ckpt_root=tmp / "ckpt", decisions_dir=tmp / "no_decisions")
        if name == "dfine_512.yaml":
            def store(run_name):
                path = tmp / "ckpt" / run_name
                path.mkdir(parents=True, exist_ok=True)
                return SimpleNamespace(dir=path, env="kaggle", remote="fixture:checkpoints",
                                       pull=lambda: None, push=lambda **kwargs: None)

            del kw["ckpt_root"]
            kw["evidence_dir"] = tmp / "evidence"
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("TB_RCLONE_REMOTE", "fixture:checkpoints")
                mp.setattr(tr.CheckpointStore, "for_run", store)
                tr.train(cfg, max_epochs=1, **kw)
                out[name] = tr.train(cfg, **kw)
        else:
            tr.train(cfg, max_epochs=1, **kw)
            out[name] = tr.train(cfg, **kw)
    return out


def test_notebook_pause_and_resume_records_exact_checkpoint(runs):
    rd = runs["dfine_512.yaml"]
    output = rd.parents[1] / "evidence" / rd.name
    meta = json.loads((output / "run_meta.json").read_text())
    first, second = meta["sessions"]
    assert meta["c01_split_version"] == "v1" and meta["config_sha256"]
    assert first["status"] == "paused" and first["completed_epochs"] == 1
    assert second["start_epoch"] == 1 and second["resumed_from"] == "ckpt_epoch0000.pt"
    assert second["resumed_from_sha256"] == hashlib.sha256((rd / second["resumed_from"]).read_bytes()).hexdigest()
    assert second["status"] == "complete" and second["completed_epochs"] == 2


def test_run_folder_contents(runs):
    for rd in runs.values():
        assert rd.name.endswith("_m0.10_clahe0_PROVISIONAL")
        for f in ("run_meta.json", "train_log.csv", "dev_ground_truth.json", "dev_detections_last.json",
                  "dev_detections_best.json", "ckpt_best.pt", "best.json"):
            assert (rd / f).exists(), f
        meta = json.loads((rd / "run_meta.json").read_text())
        assert meta["seed"] == 0 and meta["seed_util"] and "resumed_at" in meta
        assert meta["splits"] == {"train": "train", "eval": "development"}
        assert meta["preprocessing"]["provisional"] is True


def test_log_has_each_epoch_once_after_resume(runs):
    for rd in runs.values():
        with open(rd / "train_log.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["epoch"]) for r in rows] == [0, 1]
        assert all(r["dev_ap50"] != "" and int(r["dev_n_images"]) > 0 for r in rows)


def test_detections_in_full512_inside_crop(runs):
    for rd in runs.values():
        det = json.loads((rd / "dev_detections_last.json").read_text())
        assert det["coords"] == "full512" and det["epoch"] == 1
        for im in det["images"]:
            for x0, y0, x1, y1, s in im["boxes"]:
                assert 0 <= x0 < x1 <= 512 and 0 <= y0 < y1 <= 512 and s >= 0.01


def test_select_size_on_smoke_runs(runs, tmp_path):
    path = tmp_path / "p3_det_input_size.json"
    ss.write_criterion(path)
    doc, code = ss.compare(runs["dfine_512.yaml"], runs["dfine_640.yaml"], path=path,
                           evidence_dir=tmp_path / "ev", allow_uncommitted=True)
    # random-init 2-epoch models are useless: the contingency must fire
    assert code == 3 and doc["value"]["contingency"]["triggered"] and not doc["locked"]
    assert doc["value"]["preprocessing"]["provisional"] is True
