"""P3-06: train D-FINE (single class tb_lesion) on train, evaluate AP50 on development every epoch.

    python -m p3_det.train --config dfine_512.yaml            # Kaggle/Colab T4, auto-resume
    python -m p3_det.train --config dfine_512.yaml --smoke    # tiny CPU run on FAKE P1 data

Run directory (synced to Drive by the P3-02 helper), named
``{run_name}_m{margin}_clahe{0|1}[_PROVISIONAL]`` so provisional and locked runs never mix:
    run_meta.json            config, schedule hash, seed (+ which seed utility), preprocessing, versions
    train_log.csv            one row per epoch: loss, lr, development AP50 (+ n), time, peak memory
    dev_ground_truth.json    development GT used for AP (all original boxes, 512 coords)
    dev_detections_last.json development detections of the latest epoch (EMA weights, 512 coords)
    dev_detections_best.json same, best development AP50 epoch so far
    ckpt_epochNNNN.pt (last 2), ckpt_best.pt, best.json   (P3-02 checkpoints)

Splits: train for training, development for evaluation. Nothing else is ever loaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if os.name == "nt":                            # importing pyarrow after torch crashes on Windows
    import pyarrow  # noqa: F401
import torch

from p3_ops.cloud import CheckpointStore, resume_if_exists, save_checkpoint
from p3_ops.seed import set_seed

from .. import run_environment
from ..data import DataPaths, DetDataConfig, TBDetectionDataset
from ..data.config import C04_MANIFESTS, MARGINS, C01Snapshot, C04Snapshot, DetectorPreprocessing, resolve_preprocessing
from ..decisions import PREPROCESSING_ABLATION
from ..metrics import ImageGT, ap50
from . import dfine_bridge as bridge
from .config import DFINE_DIR, REPO, RunConfig, load_run_config, require_trainable

TRAIN_SPLIT, EVAL_SPLIT = "train", "development"
CSV_FIELDS = ["epoch", "train_loss", "lr", "steps", "dev_ap50", "dev_n_images", "dev_n_tb_images",
              "dev_n_boxes", "epoch_seconds", "peak_mem_gb", "seed", "input_size", "margin", "clahe",
              "provisional", "schedule_hash"]
FORMAT = "p3_dev_detections_v1"
EVIDENCE_FILES = ("run_meta.json", "train_log.csv", "run_evidence.json", "best.json", "checkpoints_sha256.txt")
PRIVATE_RUN_FILES = (*EVIDENCE_FILES, "dev_ground_truth.json", "dev_detections_last.json",
                     "dev_detections_best.json")
HANDOFF_MANIFEST = "handoff_sha256.json"
KAGGLE_WORKING = Path(os.environ.get("TB_KAGGLE_WORKING", "/kaggle/working"))
KAGGLE_INPUT = Path(os.environ.get("TB_KAGGLE_INPUT", "/kaggle/input"))
PARTS = ("A", "B", "C")
DEFAULT_SESSION_BUDGET_HOURS = 11.0
PUBLISH_RESERVE_SECONDS = 600
REPLICATE_NOTE = ("Declared before training as descriptive run-to-run noise evidence only; "
                  "not part of the D24 selection rule")


def _git_sha(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def image_subtype(subtypes: list) -> str | None:
    s = {x for x in subtypes if x}
    if not s:
        return None
    if "active+latent" in s or s >= {"active", "latent"}:
        return "active+latent"
    return next(iter(s)) if len(s) == 1 else None


def dev_ground_truth(ds: TBDetectionDataset) -> dict[str, ImageGT]:
    """All development images of the adapter: TB images with their original boxes, non-TB with none."""
    return {s.image_id: ImageGT(s.boxes_full512, image_subtype(s.subtypes) if len(s.boxes_full512) else None)
            for s in ds.samples}


def detections_doc(run_name: str, input_size: int, epoch: int, dets: dict[str, np.ndarray], *,
                   precise: bool = False, min_score: float = 0.01) -> dict:
    return {"format": FORMAT, "model_id": run_name, "input_size": input_size, "coords": "full512",
            "epoch": epoch, "min_score": min_score,
            "images": [{"image_id": k, "boxes": (v if precise else np.round(v, 3)).tolist()}
                       for k, v in sorted(dets.items())]}


def _rewrite_csv(path: Path, keep_before_epoch: int) -> None:
    """On resume, drop log rows of epochs that will be re-run (they were never checkpointed)."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["epoch"]) < keep_before_epoch]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _append_csv(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def run_dir_name(cfg: RunConfig, margin: float | None, clahe: bool, provisional: bool) -> str:
    view = "full" if margin is None else f"m{margin:.2f}"
    return f"{cfg.run_name}_{view}_clahe{int(clahe)}" + ("_PROVISIONAL" if provisional else "")


def logged_ap50(value: float) -> float:
    """The development AP50 as written to train_log.csv; D17 selects on this value."""
    return round(value, 5)


def is_new_best(value: float, best: float) -> bool:
    """Best-checkpoint rule on the logged value, so ckpt_best.pt is the earliest epoch D17 would pick."""
    return logged_ap50(value) > best


def budget_exhausted(now: float, slowest_epoch_seconds: float, deadline: float) -> bool:
    """True if another epoch (1.2x the slowest so far) plus the publish reserve would pass the deadline.

    ``now`` and ``deadline`` share one clock (the trainer passes Unix times; offsets work the same)."""
    return now + 1.2 * slowest_epoch_seconds + PUBLISH_RESERVE_SECONDS > deadline


def train(config: str | Path, *, device: str | None = None, data_root: Path | None = None,
          ckpt_root: Path | None = None, weights_cache: Path | None = None,
          max_epochs: int | None = None, decisions_dir: Path | None = None,
          candidate: DetectorPreprocessing | None = None, c01: C01Snapshot | None = None,
          c04: C04Snapshot | None = None, paths: DataPaths | None = None,
          evidence_dir: Path | None = None, kaggle_approval_ref: str | None = None,
          kaggle_resume: tuple[Path, str] | None = None, kaggle_checkpoint_root: Path | None = None,
          part: str | None = None, session_budget_hours: float | None = None, gpu_override: str | None = None,
          replicate: int | None = None, session_deadline_unix: float | None = None, rerun_of: str | None = None,
          deps_manifest_sha256: str | None = None) -> Path:
    session_started = datetime.now(timezone.utc)
    session_clock = time.monotonic()
    if session_deadline_unix is None and session_budget_hours is not None:
        session_deadline_unix = session_started.timestamp() + session_budget_hours * 3600
    if kaggle_approval_ref and evidence_dir is None:
        raise ValueError("Private Kaggle training requires an evidence directory")
    if evidence_dir is not None and ckpt_root is not None:
        raise ValueError("Notebook evidence requires the approved remote instead of a local checkpoint root")
    if candidate is not None and ckpt_root is None and evidence_dir is None:
        raise ValueError("Detector preprocessing comparisons require a separate local output directory")
    if kaggle_approval_ref and part not in PARTS:
        raise ValueError(f"Private Kaggle training requires the part label ({', '.join(PARTS)})")
    if replicate is not None and (candidate is None or replicate < 1):
        raise ValueError("A replicate is a numbered repeat of a D24 study arm")
    if rerun_of is not None and not re.fullmatch(r"[ABC][0-9]+", rerun_of):
        raise ValueError("A spare rerun names the plan entry it reruns, e.g. C1")
    cfg = load_run_config(config)
    require_trainable(cfg)                     # epochs / batch_size must be set (P3-01)
    s = cfg.schedule
    seed_util = set_seed(cfg.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(s["amp"]) and device.startswith("cuda")
    if c04 is not None and (candidate is None or c01 is None):
        raise ValueError("A verified C04 manifest requires an ablation with verified C01")
    if paths is not None and any(value is not None for value in (data_root, c01, c04)):
        raise ValueError("Choose a release or explicit legacy input paths")
    paths = paths or (DataPaths(data_root or DataPaths.default().root, c01, c04)
                      if any(value is not None for value in (data_root, c01, c04))
                      else DataPaths.default(require_release=os.environ.get("TB_MOCK") != "1"))
    if paths.release is not None and candidate is None and resolve_preprocessing(decisions_dir=decisions_dir)[2]:
        raise PermissionError("Final training requires locked D24")
    if paths.release is not None and candidate is not None and (cfg.input_size != 512 or cfg.model["variant"] != "s"):
        raise ValueError("The D24 release study uses D-FINE-S at 512")

    common = dict(input_size=cfg.input_size, seed=cfg.seed)
    if candidate is None:
        common.update(margin=cfg.data["margin"], clahe=cfg.data["clahe"])
    else:
        common["candidate"] = candidate
    train_ds = TBDetectionDataset(DetDataConfig(TRAIN_SPLIT, aug=cfg.augment, **common), paths, decisions_dir)
    dev_ds = TBDetectionDataset(DetDataConfig(EVAL_SPLIT, augment=False, eval_mode=True, **common), paths,
                                decisions_dir)
    prep = {"margin": train_ds.margin, "clahe": train_ds.clahe, "provisional": train_ds.provisional}

    name = run_dir_name(cfg, **prep)
    if candidate is not None:
        name = f"ablation_{name}"
    if replicate is not None:
        name = f"{name}_replicate{replicate}"
    if rerun_of is not None:
        name = f"{name}_rerun-of-{rerun_of}"
    if kaggle_approval_ref:
        if (evidence_dir / name).exists():
            raise FileExistsError(f"Save each session to a fresh private notebook output: {evidence_dir / name}")
        store = CheckpointStore(dir=Path(kaggle_checkpoint_root or KAGGLE_WORKING / "p3-checkpoints") / name,
                                env="local")
        store.dir.mkdir(parents=True, exist_ok=True)
        if kaggle_resume is not None:
            _restore_private_kaggle_output(store.dir, *kaggle_resume)
        elif any(store.dir.iterdir()):
            raise ValueError("Private Kaggle training starts in empty scratch space; "
                             "resume only from a verified prior output")
    elif ckpt_root:
        store = CheckpointStore(dir=Path(ckpt_root) / name, env="local")
        store.dir.mkdir(parents=True, exist_ok=True)
    else:
        store = CheckpointStore.for_run(name)
        if evidence_dir is not None and (store.env != "kaggle" or not os.environ.get("TB_RCLONE_REMOTE")
                                         or store.remote is None):
            raise RuntimeError("Notebook training requires an explicitly approved Kaggle checkpoint remote")
        store.pull()
    rd = store.dir
    print(f"[p3-06] run dir {rd}  device={device} amp={amp}  {prep}", flush=True)

    meta_path = rd / "run_meta.json"
    meta = {
        "run_name": cfg.run_name, "run_dir": name, "input_size": cfg.input_size, "config": cfg.raw,
        "config_file": cfg.path.name, "schedule_hash": cfg.schedule_hash, "seed": cfg.seed, "seed_util": seed_util,
        "preprocessing": prep, "splits": {"train": TRAIN_SPLIT, "eval": EVAL_SPLIT},
        "train_data": train_ds.describe(), "dev_data": dev_ds.describe(),
        "dfine_commit": _git_sha(DFINE_DIR), "repo_git_sha": _git_sha(REPO),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "platform": platform.platform(), "device": device, "amp": amp,
    }
    if evidence_dir is not None:
        manifest_path = REPO / "p3_bundle_manifest.json"
        if manifest_path.is_file():
            from p3_ops.kaggle_bundle import verify

            manifest = verify(REPO)
            meta["repo_git_sha"] = manifest.get("git_sha")
            meta["code_snapshot"] = {"manifest_sha256": bridge.sha256_file(manifest_path),
                                     "working_tree_dirty": manifest.get("working_tree_dirty")}
        if not meta["repo_git_sha"] or not meta["dfine_commit"]:
            raise RuntimeError("Notebook evidence requires identifiable P3 and D-FINE commits")
        meta["config_sha256"] = bridge.sha256_file(cfg.path)
        with paths.open_splits() as split_csv:
            versions = {row.get("split_version") for row in csv.DictReader(split_csv)
                        if row["split"] in (TRAIN_SPLIT, EVAL_SPLIT)}
        if len(versions) != 1 or not next(iter(versions)):
            raise RuntimeError("Notebook evidence requires one identifiable C01 train/development split version")
        meta["c01_split_version"] = versions.pop()
        if kaggle_approval_ref:
            meta["r7_approval_ref"] = kaggle_approval_ref
    if replicate is not None:
        meta["replicate"] = {"number": replicate, "note": REPLICATE_NOTE}
    if rerun_of is not None:
        meta["rerun_of"] = rerun_of
    if deps_manifest_sha256 is not None:
        meta["deps_manifest_sha256"] = deps_manifest_sha256.lower()
    if candidate is not None or not prep["provisional"]:
        meta["development_artifact_precision"] = "native"
    if candidate is not None:
        meta["purpose"] = PREPROCESSING_ABLATION
        files = [paths.full_boxes(EVAL_SPLIT)]
        if c04 is None:
            files.append(paths.manifest)
        if c01 is None:
            files.insert(0, paths.splits)
        if candidate.margin is None:
            files.append(paths.full_boxes(TRAIN_SPLIT))
        else:
            files += [paths.lung_roi, paths.coco(TRAIN_SPLIT, candidate.margin), paths.coco(EVAL_SPLIT, candidate.margin)]
        if paths.release is None:
            meta["input_sha256"] = {p.relative_to(paths.root).as_posix(): bridge.sha256_file(p) for p in files}
        if c01 is not None:
            meta["input_sha256"]["c01_split"] = c01.sha256
        if c04 is not None:
            meta["input_sha256"][C04_MANIFESTS[c04.version]] = c04.sha256
            meta["c04_manifest_verified"] = True
    if paths.release is not None:
        release_keys = ["c01", "c04", f"c06.{EVAL_SPLIT}.full"]
        if train_ds.margin is None:
            release_keys.append(f"c06.{TRAIN_SPLIT}.full")
        else:
            release_keys.extend(("c05", f"c06.{TRAIN_SPLIT}.m{train_ds.margin:.2f}",
                                 f"c06.{EVAL_SPLIT}.m{train_ds.margin:.2f}"))
        meta["release"] = {"sha256": paths.release.sha256,
                           "files": {key: paths.release.entry(paths.root, key)[1].lower()
                                     for key in release_keys}}
        if candidate is not None:
            meta["input_sha256"] = {key: meta["release"]["files"][key] for key in release_keys}
            meta["c04_manifest_verified"] = True
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        for k in ("schedule_hash", "input_size", "seed", "preprocessing"):
            if old[k] != meta[k]:
                raise RuntimeError(f"existing run in {rd} has a different {k} ({old[k]} != {meta[k]}); "
                                   "use a new run_name instead of resuming")
        if old.get("release") != meta.get("release"):
            raise RuntimeError(f"P1 release inputs in {rd} have changed; use a new run name")
        if old.get("replicate") != meta.get("replicate"):
            raise RuntimeError(f"existing run in {rd} has a different replicate label")
        if evidence_dir is not None and any(old.get(k) != meta.get(k) for k in (
                "repo_git_sha", "dfine_commit", "code_snapshot", "config_sha256", "r7_approval_ref",
                "deps_manifest_sha256", "rerun_of")):
            raise RuntimeError("Notebook code or config changed between sessions; use the original snapshot")
        if candidate is not None and (old.get("purpose") != meta["purpose"]
                                      or old.get("development_artifact_precision")
                                      != meta["development_artifact_precision"]
                                      or old.get("input_sha256") != meta["input_sha256"]
                                      or old.get("c04_manifest_verified") != meta.get("c04_manifest_verified")):
            raise RuntimeError(f"ablation inputs or artifact format in {rd} have changed; use a new output directory")
        meta = {**old, "resumed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    else:
        if candidate is not None and any(rd.glob("ckpt_*.pt")):
            raise RuntimeError(f"ablation checkpoints in {rd} have no run metadata; use a new output directory")
        meta["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    env = run_environment.collect(device, seed_util, part=part, dfine_commit=_git_sha(DFINE_DIR),
                                  code_bundle_sha256=(meta.get("code_snapshot") or {}).get("manifest_sha256"))
    env["kaggle_paths"] = {"working": str(KAGGLE_WORKING), "input": str(KAGGLE_INPUT),
                           "overridden": any(os.environ.get(k) for k in ("TB_KAGGLE_WORKING", "TB_KAGGLE_INPUT"))}
    previous = meta.get("environments", [])
    if kaggle_approval_ref:
        if previous and {e.get("part") for e in previous} != {part}:
            raise RuntimeError("Every session of a run stays on the account of its part")
        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("P3 training runs as a single process on one GPU")
        if not seed_util.startswith("tbcore"):
            raise RuntimeError("Private Kaggle training requires tbcore seeding from the code bundle")
        problems = run_environment.gpu_problems(env, previous)
        if problems and not (gpu_override and gpu_override.strip()):
            raise RuntimeError("; ".join(problems) + " (a recorded --gpu-override reason is required)")
        env["gpu_override"] = {"reason": gpu_override, "problems": problems} if problems else None
    meta["environments"] = [*previous, env]

    precise = meta.get("development_artifact_precision") == "native"
    gt = dev_ground_truth(dev_ds)
    _atomic_json(rd / "dev_ground_truth.json", {
        "split": EVAL_SPLIT, "coords": "full512", "preprocessing": prep,
        "images": {k: {"boxes": (v.boxes if precise else v.boxes.round(3)).tolist(),
                       "subtype": v.subtype} for k, v in sorted(gt.items())},
        "excluded": {k: v for k, v in dev_ds.stats.items() if k.startswith("skipped")}})

    c = bridge.build(cfg, device, amp)
    extra = {k: v for k, v in (("ema", c.ema), ("scaler", c.scaler), ("warmup", c.warmup)) if v is not None}
    state = resume_if_exists(rd, c.model, c.optimizer, c.lr_scheduler, extra=extra)
    if state.resumed_from is None and cfg.model["init"] == "coco":
        wpath = bridge.fetch_weights(cfg.model["init_url"], weights_cache or Path(tempfile.gettempdir()) / "p3_weights")
        report = bridge.load_pretrained(c.model, wpath)
        if c.ema is not None:
            c.ema.module.load_state_dict(c.model.state_dict())
        meta["init"] = {"url": cfg.model["init_url"], "sha256": bridge.sha256_file(wpath),
                        "loaded_tensors": report["loaded"], "skipped_shape": report["skipped_shape"],
                        "missing": len(report["missing"])}
        print(f"[p3-06] COCO init: {report['loaded']} tensors loaded, heads re-initialised: "
              f"{report['skipped_shape']}", flush=True)
    elif state.resumed_from is None:
        meta["init"] = {"url": None, "note": "random init (smoke/test only)"}
    _atomic_json(meta_path, meta)
    _rewrite_csv(rd / "train_log.csv", state.start_epoch)

    collate = bridge.make_train_collate(cfg)
    loader = torch.utils.data.DataLoader(
        bridge.DFineTargets(train_ds), batch_size=s["batch_size"], shuffle=True, drop_last=True,
        num_workers=s["num_workers"], collate_fn=collate, generator=torch.Generator().manual_seed(cfg.seed),
        persistent_workers=False)
    best = (state.best or {}).get("metrics", {}).get("dev_ap50")
    best = -1.0 if best is None else logged_ap50(float(best))
    last_epoch = s["epochs"] if max_epochs is None else min(s["epochs"], max_epochs)
    session = None
    if evidence_dir is not None:
        sessions = meta.setdefault("sessions", [])
        session = {
            "started_at": session_started.isoformat(timespec="seconds"),
            "start_epoch": state.start_epoch,
            "resumed_from": state.resumed_from.name if state.resumed_from else None,
            "resumed_from_sha256": bridge.sha256_file(state.resumed_from) if state.resumed_from else None,
            "skipped_checkpoints": [path.name for path in state.skipped],
            "requested_epoch_count": last_epoch,
            "completed_epochs": state.start_epoch,
            "status": "in_progress",
            "part": part,
            "session_budget_hours": session_budget_hours,
            "session_deadline_utc": (datetime.fromtimestamp(session_deadline_unix, timezone.utc).isoformat(
                timespec="seconds") if session_deadline_unix is not None else None),
        }
        sessions.append(session)
        _atomic_json(meta_path, meta)

    stop_reason = "stop_after_epochs" if last_epoch < s["epochs"] else "complete"
    slowest = 0.0
    for epoch in range(state.start_epoch, last_epoch):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        collate.set_epoch(epoch)
        loader.generator.manual_seed(cfg.seed * 1000 + epoch)      # resumable shuffling
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        stats = bridge.train_one_epoch(c, loader, epoch)
        eval_model = c.ema.module if c.ema is not None else c.model
        dets = bridge.predict(c, eval_model, dev_ds, s["eval_batch_size"], amp, cfg.eval["min_score"])
        r = ap50(dets, gt, ci=False)
        is_best = is_new_best(r.value, best)
        best = max(best, logged_ap50(r.value))
        doc = detections_doc(name if candidate is not None else cfg.run_name, cfg.input_size, epoch, dets,
                             precise=precise, min_score=cfg.eval["min_score"])
        _atomic_json(rd / "dev_detections_last.json", doc)
        if is_best:
            _atomic_json(rd / "dev_detections_best.json", doc)
        _append_csv(rd / "train_log.csv", {
            "epoch": epoch, **stats, "dev_ap50": logged_ap50(r.value), "dev_n_images": r.n_images,
            "dev_n_tb_images": r.n_tb_images, "dev_n_boxes": r.n_boxes,
            "epoch_seconds": round(time.time() - t0, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3) if torch.cuda.is_available() else "",
            "seed": cfg.seed, "input_size": cfg.input_size, **prep, "schedule_hash": cfg.schedule_hash})
        save_checkpoint(c.model, c.optimizer, c.lr_scheduler, epoch,
                        {"dev_ap50": r.value, "train_loss": stats["train_loss"]}, cfg.seed, rd,
                        is_best=is_best, extra=extra)
        if session is not None:
            session["completed_epochs"] = epoch + 1
            _atomic_json(meta_path, meta)
        if kaggle_approval_ref:
            frozen, digest = _write_handoff(rd, meta, f"handoff_e{epoch:04d}")   # flushed every epoch
            print(f"[p3-06] checkpoint handoff after epoch {epoch}: {frozen / HANDOFF_MANIFEST} SHA-256 {digest}",
                  flush=True)
            _prune_handoffs(rd, frozen)                                          # only after the SHA is printed
        store.push()
        print(f"[p3-06] epoch {epoch}/{s['epochs'] - 1} loss {stats['train_loss']:.4f} "
              f"dev AP50 {r.value:.4f} (n={r.n_images}, boxes={r.n_boxes}) {time.time() - t0:.0f}s"
              + ("  best" if is_best else ""), flush=True)
        slowest = max(slowest, time.time() - t0)
        if (session_deadline_unix is not None and epoch + 1 < last_epoch
                and budget_exhausted(time.time(), slowest, session_deadline_unix)):
            stop_reason = "session_budget"
            print(f"[p3-06] session deadline (budget {session_budget_hours} h) reached after epoch {epoch}; "
                  "saving and stopping. Resume in a fresh session on the same account.", flush=True)
            break
    if session is not None:
        session["status"] = "complete" if session["completed_epochs"] == s["epochs"] else "paused"
        session["stop_reason"] = "complete" if session["status"] == "complete" else stop_reason
        session["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        session["elapsed_seconds_before_final_sync"] = round(time.monotonic() - session_clock, 1)
        _atomic_json(meta_path, meta)
        if kaggle_approval_ref:
            done = session["completed_epochs"] - 1
            frozen, digest = _write_handoff(rd, meta, f"handoff_e{done:04d}_end")
            print(f"[p3-06] checkpoint handoff at session end: {frozen / HANDOFF_MANIFEST} SHA-256 {digest}",
                  flush=True)
            _prune_handoffs(rd, frozen)
        _publish_notebook_evidence(store, evidence_dir, meta, private_kaggle_output=bool(kaggle_approval_ref))
    return rd


def _write_run_evidence(rd: Path, meta: dict) -> tuple[dict, dict]:
    log_path = rd / "train_log.csv"
    with log_path.open(newline="") as log:
        rows = list(csv.DictReader(log))
    completed = [int(row["epoch"]) for row in rows]
    if completed != list(range(meta["sessions"][-1]["completed_epochs"])):
        raise RuntimeError("Training log does not match the completed checkpoint epochs")
    checkpoints = {p.name: bridge.sha256_file(p) for p in sorted(rd.glob("ckpt_*.pt"))}
    if not checkpoints:
        raise RuntimeError("No completed checkpoints available for notebook evidence")
    peaks = [float(row["peak_mem_gb"]) for row in rows if row["peak_mem_gb"]]
    summary = {
        "run_dir": meta["run_dir"], "configured_epochs": meta["config"]["schedule"]["epochs"],
        "epochs_completed": len(completed), "last_completed_epoch": completed[-1] if completed else None,
        "status": meta["sessions"][-1]["status"], "peak_reserved_gpu_gb": max(peaks, default=None),
        "logged_epoch_seconds": round(sum(float(row["epoch_seconds"]) for row in rows), 1),
        "checkpoint_sha256": checkpoints,
        "sessions": len(meta["sessions"]), "resumed": len(meta["sessions"]) > 1,
        "stop_reasons": [session.get("stop_reason") for session in meta["sessions"]],
    }
    _atomic_json(rd / "run_evidence.json", summary)
    (rd / "checkpoints_sha256.txt").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in checkpoints.items()), encoding="utf-8"
    )
    return summary, checkpoints


def _write_handoff(rd: Path, meta: dict, label: str) -> tuple[Path, str]:
    """Freeze a resume source: copy the evidence, logs and checkpoints into ``rd/<label>`` with a hash
    manifest. The folder is never written again. The caller prints its SHA-256 and only then calls
    ``_prune_handoffs``, so a session killed at any point (during the next checkpoint save, the next
    handoff or the prune) still has, intact, the folder whose SHA-256 was printed last."""
    _, checkpoints = _write_run_evidence(rd, meta)
    frozen = rd / label
    staging = rd / f".{label}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    files = {}
    for name in (*PRIVATE_RUN_FILES, "ckpt_best.pt", *checkpoints):
        if (rd / name).is_file():
            shutil.copyfile(rd / name, staging / name)
            files[name] = bridge.sha256_file(staging / name)
    _atomic_json(staging / HANDOFF_MANIFEST, files)
    shutil.rmtree(frozen, ignore_errors=True)
    staging.rename(frozen)
    return frozen, bridge.sha256_file(frozen / HANDOFF_MANIFEST)


def _prune_handoffs(rd: Path, keep: Path) -> None:
    """Remove the frozen folders older than ``keep``; call only after ``keep``'s SHA-256 is printed."""
    for old in rd.glob("handoff_e*"):
        if old != keep and old.is_dir():
            shutil.rmtree(old, ignore_errors=True)


def _publish_notebook_evidence(store: CheckpointStore, evidence_dir: Path, meta: dict, *,
                               private_kaggle_output: bool = False) -> None:
    rd = store.dir
    summary, checkpoints = _write_run_evidence(rd, meta)
    completed = list(range(summary["epochs_completed"]))
    output = evidence_dir / meta["run_dir"]
    if private_kaggle_output:
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise FileExistsError(f"Save each session to a fresh private notebook output: {output}")
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".p3-evidence-") as temp:
            staging = Path(temp) / "run"
            staging.mkdir()
            files = {}
            for name in (*PRIVATE_RUN_FILES, *checkpoints):
                source = rd / name
                if source.is_file():
                    shutil.copyfile(source, staging / name)
                    files[name] = checkpoints[name] if name in checkpoints else bridge.sha256_file(staging / name)
            _atomic_json(staging / HANDOFF_MANIFEST, files)
            staging.rename(output)
        print(f"[p3-06] {HANDOFF_MANIFEST} SHA-256: {bridge.sha256_file(output / HANDOFF_MANIFEST)}", flush=True)
    else:
        store.push(required=True)
        output.mkdir(parents=True, exist_ok=True)
        for name in EVIDENCE_FILES:
            source = rd / name
            if source.is_file():
                shutil.copyfile(source, output / name)
    print(f"[p3-06] {summary['status']}: {len(completed)} completed epochs. Evidence: {output}", flush=True)


def _restore_private_kaggle_output(destination: Path, source: Path, expected_sha256: str) -> None:
    manifest = source / HANDOFF_MANIFEST
    if bridge.sha256_file(manifest) != expected_sha256.lower():
        raise ValueError("Private Kaggle resume manifest SHA-256 mismatch")
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or not {"run_meta.json", "train_log.csv"}.issubset(entries):
        raise ValueError("Private Kaggle resume manifest is incomplete")
    if not any(re.fullmatch(r"ckpt_epoch[0-9]+\.pt", name) for name in entries):
        raise ValueError("Private Kaggle resume output is missing an epoch checkpoint")
    if any(destination.iterdir()):
        raise ValueError("Private Kaggle resume requires fresh scratch space")
    for name, digest in entries.items():
        if (name not in PRIVATE_RUN_FILES and name != "ckpt_best.pt"
                and not re.fullmatch(r"ckpt_epoch[0-9]+\.pt", name)):
            raise ValueError(f"Unexpected file in private Kaggle resume manifest: {name}")
        if bridge.sha256_file(source / name) != digest:
            raise ValueError(f"Private Kaggle resume file SHA-256 mismatch: {name}")
    for name in entries:
        shutil.copyfile(source / name, destination / name)


def _validate_kaggle_extract(paths: DataPaths, expected_sha256: str) -> None:
    if paths.release is None or paths.release.sha256 != expected_sha256.lower():
        raise ValueError("Release index does not match the approved P1 extract SHA-256")
    with paths.open_splits() as split_csv:
        scope = {(row.get("split"), row.get("split_version")) for row in csv.DictReader(split_csv)}
    if scope != {(TRAIN_SPLIT, "v1"), (EVAL_SPLIT, "v1")}:
        raise ValueError("Private Kaggle training requires a C01 v1 extract with only train and development rows")


def main(argv=None) -> int:
    import sys
    import warnings
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="dfine_512.yaml / dfine_640.yaml (src/p3_det/configs)")
    ap.add_argument("--device")
    ap.add_argument("--stop-after-epochs", type=int, metavar="COUNT",
                    help="Stop after this many total completed epochs, without changing the configured schedule")
    ap.add_argument("--kaggle-evidence-dir", type=Path,
                    help="Write the run handoff to Kaggle output")
    ap.add_argument("--r7-approval-ref", help="Recorded team approval for private Kaggle output with no Drive sync")
    ap.add_argument("--kaggle-release-index-sha256", help="SHA-256 of P1's approved train/development extract index")
    ap.add_argument("--kaggle-resume-input", type=Path, help="Approved private Kaggle output mounted as read-only input")
    ap.add_argument("--kaggle-resume-manifest-sha256", help="Printed SHA-256 of the prior session's handoff manifest")
    ap.add_argument("--kaggle-checkpoint-root", type=Path,
                    help="Checkpoint scratch under /kaggle/working, saved with the notebook output "
                         "(default /kaggle/working/p3-checkpoints)")
    ap.add_argument("--part", choices=PARTS, help="Kaggle part (one account per part); recorded every session")
    ap.add_argument("--session-budget-hours", type=float, default=DEFAULT_SESSION_BUDGET_HOURS,
                    help="Private Kaggle sessions save and stop before this wall-clock budget (default 11.0)")
    ap.add_argument("--session-deadline-unix", type=float,
                    help="Absolute session deadline (the notebook passes its start + budget, so the data gate "
                         "and setup count); default: this command's start + --session-budget-hours")
    ap.add_argument("--deps-manifest-sha256", help="SHA-256 of the deps dataset manifest (recorded and compared)")
    ap.add_argument("--rerun-of", metavar="PART_NUMBER",
                    help="Stage 2 spare: the plan entry this run reruns from scratch (e.g. C1); own run folder")
    ap.add_argument("--gpu-override", metavar="REASON",
                    help="Recorded reason to train on anything other than one Tesla T4")
    ap.add_argument("--weights-cache", type=Path, help="Folder holding the COCO initial weights (offline)")
    ap.add_argument("--replicate", type=int, metavar="N",
                    help="Numbered same-seed repeat of a D24 arm (descriptive noise evidence only)")
    ap.add_argument("--smoke", action="store_true", help="CPU, FAKE P1 data, D-FINE-N, 2 epochs, no download")
    ap.add_argument("--smoke-dir", type=Path, help="New directory for synthetic smoke outputs")
    ap.add_argument("--ablation-view", choices=("full", "lung"), help="Run one provisional detector candidate")
    ap.add_argument("--ablation-margin", type=float, choices=MARGINS, help="Required for the lung view")
    ap.add_argument("--ablation-clahe", choices=("off", "on"), help="Required for an ablation")
    ap.add_argument("--ablation-dir", type=Path, help="Separate local output directory for the ablation")
    ap.add_argument("--splits", type=Path, help="Reviewed C01 split CSV for a non-synthetic ablation")
    ap.add_argument("--c01-sha256", help="Expected SHA-256 supplied by P1 for that C01 file")
    ap.add_argument("--c04-version", choices=C04_MANIFESTS, help="Approved manifest version under TB_DATA_ROOT")
    ap.add_argument("--c04-sha256", help="Expected SHA-256 supplied by P1 for that C04 manifest")
    args = ap.parse_args(argv)
    started_unix = time.time()
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        ap.error("--stop-after-epochs must be positive")
    if not 0 < args.session_budget_hours <= 12:
        ap.error("--session-budget-hours must be in (0, 12]")
    if args.replicate is not None and (args.ablation_view is None or args.replicate < 1):
        ap.error("--replicate N (N >= 1) repeats a D24 study arm")
    if args.rerun_of is not None and (args.ablation_view is not None or not re.fullmatch(r"[ABC][0-9]+",
                                                                                         args.rerun_of)):
        ap.error("--rerun-of PART_NUMBER (e.g. C1) is for a Stage 2 spare rerun only")
    if args.session_deadline_unix is not None and not (
            started_unix < args.session_deadline_unix <= started_unix + 12 * 3600):
        ap.error("--session-deadline-unix must be after the start and at most 12 h later (Kaggle's session limit)")
    deadline = args.session_deadline_unix or started_unix + args.session_budget_hours * 3600
    if args.kaggle_evidence_dir is not None and any(
            (args.smoke, args.ablation_dir is not None, args.splits is not None, args.c04_version is not None)):
        ap.error("Notebook evidence mode uses the verified release and approved remote")
    resume = None
    kaggle_inputs = (args.kaggle_release_index_sha256, args.kaggle_resume_input, args.kaggle_resume_manifest_sha256)
    if (any(kaggle_inputs) or any(value is not None for value in (args.kaggle_checkpoint_root, args.part,
                                                                  args.gpu_override))) and not args.r7_approval_ref:
        ap.error("Private Kaggle output and resume require the recorded R-7 approval")
    if args.r7_approval_ref:
        if not args.r7_approval_ref.strip() or args.kaggle_evidence_dir is None or not re.fullmatch(
                r"[0-9a-fA-F]{64}", args.kaggle_release_index_sha256 or ""):
            ap.error("Private Kaggle output requires an approval reference, evidence directory and approved index SHA-256")
        if args.part is None:
            ap.error("Private Kaggle training requires --part")
        if not args.kaggle_evidence_dir.resolve().is_relative_to(KAGGLE_WORKING.resolve()):
            ap.error("Private notebook evidence must be written under /kaggle/working")
        checkpoint_root = (args.kaggle_checkpoint_root or KAGGLE_WORKING / "p3-checkpoints").resolve()
        evidence_root = args.kaggle_evidence_dir.resolve()
        if (not checkpoint_root.is_relative_to(KAGGLE_WORKING.resolve())
                or checkpoint_root.is_relative_to(evidence_root) or evidence_root.is_relative_to(checkpoint_root)):
            ap.error("Checkpoints go under /kaggle/working, separate from the evidence directory")
        if (args.kaggle_resume_input is None) != (args.kaggle_resume_manifest_sha256 is None):
            ap.error("Provide both the approved resume input and its manifest SHA-256")
        if args.kaggle_resume_input is not None:
            source = args.kaggle_resume_input.resolve()
            if not source.is_relative_to(KAGGLE_INPUT.resolve()) or not re.fullmatch(
                    r"[0-9a-fA-F]{64}", args.kaggle_resume_manifest_sha256):
                ap.error("Resume input must be a mounted Kaggle input with a verified manifest SHA-256")
            resume = (source, args.kaggle_resume_manifest_sha256)
    if args.smoke_dir is not None and not args.smoke:
        ap.error("--smoke-dir requires --smoke")
    candidate = None
    if args.ablation_view is not None:
        if (args.ablation_view == "lung") != (args.ablation_margin is not None):
            ap.error("--ablation-margin is required for lung and cannot be used for full")
        if args.ablation_clahe is None:
            ap.error("--ablation-clahe is required for an ablation")
        candidate = DetectorPreprocessing(args.ablation_margin, args.ablation_clahe == "on")
    elif any(value is not None for value in (args.ablation_margin, args.ablation_clahe, args.ablation_dir)):
        ap.error("ablation options require --ablation-view")
    if args.smoke and args.ablation_dir is not None:
        ap.error("use --smoke-dir for synthetic ablation output")
    if args.smoke and any(value is not None for value in (args.splits, args.c01_sha256, args.c04_version,
                                                         args.c04_sha256)):
        ap.error("--smoke uses synthetic data and cannot take C01 or C04 inputs")
    if (args.c04_version is None) != (args.c04_sha256 is None):
        ap.error("--c04-version and --c04-sha256 must be provided together")
    warnings.filterwarnings("default", message="PROVISIONAL")
    if not args.smoke:
        if os.environ.get("TB_MOCK") == "1":
            ap.error("Use --smoke for synthetic data.")
        if candidate is not None and args.ablation_dir is None and args.kaggle_evidence_dir is None:
            ap.error("--ablation-dir is required for a local ablation")
        explicit_inputs = any(value is not None for value in (args.splits, args.c01_sha256, args.c04_version))
        try:
            if explicit_inputs:
                if candidate is None or args.splits is None or args.c01_sha256 is None:
                    ap.error("Explicit provisional ablations require --splits and --c01-sha256")
                root = Path(os.environ.get("TB_DATA_ROOT", REPO))
                c01 = C01Snapshot.verify(args.splits, args.c01_sha256)
                c04 = (C04Snapshot.verify(root, args.c04_version, args.c04_sha256)
                       if args.c04_version is not None else None)
                train(args.config, device=args.device, ckpt_root=args.ablation_dir, candidate=candidate,
                      data_root=root, c01=c01, c04=c04, max_epochs=args.stop_after_epochs,
                      weights_cache=args.weights_cache, replicate=args.replicate)
                return 0
            else:
                paths = DataPaths.default(require_release=True)
            if args.r7_approval_ref:
                _validate_kaggle_extract(paths, args.kaggle_release_index_sha256)
                from ..data.extract_gate import verify_extract

                if candidate is not None:
                    clahe = candidate.clahe
                else:
                    clahe = resolve_preprocessing()[1]
                gate = verify_extract(paths, clahe=clahe)
                print(f"[p3-06] data gate passed: {gate['counts']}; C04 pixel digest {gate['c04_pixel_digest']}",
                      flush=True)
            if candidate is not None and paths.release is not None:
                from ..decisions import Refused
                from ..metrics.stats import approved_bootstrap_settings

                try:
                    approved_bootstrap_settings()
                except Refused as exc:
                    ap.error(str(exc))
            if candidate is None and resolve_preprocessing()[2]:
                ap.error("Final training requires locked D24")
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        train(args.config, device=args.device, ckpt_root=args.ablation_dir, candidate=candidate, paths=paths,
              max_epochs=args.stop_after_epochs, evidence_dir=args.kaggle_evidence_dir,
              kaggle_approval_ref=args.r7_approval_ref, kaggle_resume=resume,
              kaggle_checkpoint_root=args.kaggle_checkpoint_root, part=args.part,
              session_budget_hours=args.session_budget_hours if args.r7_approval_ref else None,
              session_deadline_unix=deadline if args.r7_approval_ref else None,
              gpu_override=args.gpu_override, weights_cache=args.weights_cache, replicate=args.replicate,
              rerun_of=args.rerun_of, deps_manifest_sha256=args.deps_manifest_sha256)
        return 0
    import yaml
    from ..data.fake_p1 import add_clahe_columns, make_fake_p1_tree
    if args.smoke_dir is None:
        work = Path(tempfile.mkdtemp(prefix="p3_06_smoke_"))
    else:
        work = args.smoke_dir.resolve()
        try:
            work.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            ap.error(f"smoke output directory already exists: {work}")
    cfg = load_run_config(args.config).raw
    cfg["model"].update(variant="n", dfine_config="configs/dfine/custom/dfine_hgnetv2_n_custom.yml", init="none")
    cfg["schedule"].update(epochs=2, batch_size=2, eval_batch_size=4, num_workers=0, amp=False,
                           multiscale_stop_epoch=1)
    smoke_cfg = work / Path(args.config).name
    smoke_cfg.write_text(yaml.safe_dump(cfg))
    rd = train(smoke_cfg, device="cpu",
               data_root=add_clahe_columns(make_fake_p1_tree(work / "p1", n_per_split=6,
                                                             full_annotations=candidate is not None)),
               ckpt_root=work / "ckpt", decisions_dir=work / "no_decisions", candidate=candidate,
               max_epochs=args.stop_after_epochs, replicate=args.replicate)
    print(f"[p3-06] smoke run ok: {rd}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
