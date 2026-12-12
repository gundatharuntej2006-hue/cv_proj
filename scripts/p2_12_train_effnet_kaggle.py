# -*- coding: utf-8 -*-
"""P2-12: EfficientNet-B3 baseline, trained on a Kaggle T4. Produces C08 (effb3) and D12.

This is the CNN baseline the methodology compares the frozen RAD-DINO head against. Unlike
the RAD-DINO path it fine-tunes the whole network, so it trains on a GPU with real images
rather than on precomputed embeddings — P2-01 measured that a T4 handles it but the laptop
only holds batch 8 at 512px.

Designed to be launched by Atul on Kaggle (kaggle/p2_effnet/), not run here. It:
  - reads the C04 v1 image store (512 px PNGs) and the C01 v1 splits from the P1 extract,
  - uses the full image (D09: no lung crop while the PSPNet licence is open), CLAHE off
    (D08: the `v1` store, never `v1-clahe`) and the same imbalance method as the RAD-DINO
    head (D10: weighted_sampler), so the comparison is like-for-like,
  - uses the same binary TB labels as the RAD-DINO binary head (heads.binary_labels) and
    leaves out rows with an uncertain TB label (category uncertain_tb or tb_label -1),
  - trains on split == train only and early-stops on development AUC; a C01 holding any
    other split, or any row whose split_version is not v1, is refused before training,
  - checkpoints each epoch and resumes from the last checkpoint after a killed session,
  - exports development C08 in the shared schema (validated before it is written), a D12
    draft with the checkpoint SHA-256, and a per-epoch training log. No IDs are printed.

    python scripts/p2_12_train_effnet_kaggle.py --data-root <extract root> \\
        --c01-sha256 <published C01 v1 SHA-256> --out-dir /kaggle/working/p2_effnet_out

Local use is a smoke test only: `--smoke` builds the model and runs a few steps on random
tensors to prove the training loop and the resume logic work before a Kaggle run.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p2_cls import contracts as K                                    # noqa: E402
from p2_cls import heads as H                                        # noqa: E402

IMG_SIZE = 512
SEED = 17
SPLIT_VERSION = "v1"
ALLOWED_SPLITS = ("train", "development")
MODEL_ID = "effb3_full_clahe0_bin"
VARIANT = "full_clahe0"
SPLITS_REL = "data/splits/tbx11k_splits_v1.csv"
MANIFEST_REL = "data/processed/v1/manifest.parquet"
C08_NAME = "scores_tbx11k_development_v1_effb3.parquet"
BEST_NAME = MODEL_ID + "_best.pt"
LOG_NAME = "effnet_b3_train_log.csv"
D12_NAME = "d12_effnet_baseline_draft.json"
LR = 1e-4
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def set_seed(s):
    import torch
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def build_model(n_classes=2, weights="imagenet"):
    """weights: 'imagenet' (timm download, needs Internet), 'none' (random init, tests only),
    or a path to a local copy of timm's efficientnet_b3 ImageNet weights (Internet off)."""
    import timm
    if weights == "none":
        return timm.create_model("efficientnet_b3", pretrained=False, num_classes=n_classes)
    if weights == "imagenet":
        return timm.create_model("efficientnet_b3", pretrained=True, num_classes=n_classes)
    if not Path(weights).is_file():
        raise SystemExit("--weights file not found: %s" % weights)
    return timm.create_model("efficientnet_b3", pretrained=True, num_classes=n_classes,
                             pretrained_cfg_overlay={"file": str(weights)})


def sha256_file(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def save_ckpt(path, model, opt, epoch, best_auc, extra=None):
    import torch
    tmp = str(path) + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "epoch": epoch, "best_auc": best_auc, **(extra or {})}, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model, opt):
    import torch
    ck = torch.load(path, map_location="cpu")
    model.load_state_dict(ck["model"])
    if opt is not None and "opt" in ck:
        opt.load_state_dict(ck["opt"])
    return ck["epoch"], ck["best_auc"]


def auc(y, p):
    import pandas as pd
    y = np.asarray(y).astype(int)
    r = pd.Series(np.asarray(p, float)).rank().to_numpy()
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def smoke_test(imbalance):
    """Prove the loop, AMP, and resume work on random tensors. No data, no download."""
    import torch
    print("SMOKE: building EfficientNet-B3 (ImageNet weights) ...")
    set_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(dev) if dev == "cuda" else None
    lossf = torch.nn.CrossEntropyLoss()
    bs = 8 if dev == "cuda" else 2
    x = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=dev)
    y = torch.randint(0, 2, (bs,), device=dev)
    t0 = time.perf_counter()
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        if scaler:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else:
            loss = lossf(model(x), y); loss.backward(); opt.step()
    dt = time.perf_counter() - t0
    print("SMOKE: 3 steps ok on %s, %.2fs (loss %.3f), imbalance=%s" % (dev, dt, float(loss), imbalance))
    # resume round-trip
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "ckpt.pt"
        save_ckpt(ck, model, opt, epoch=5, best_auc=0.8)
        m2 = build_model(2).to(dev); o2 = torch.optim.AdamW(m2.parameters(), lr=1e-4)
        ep, ba = load_ckpt(ck, m2, o2)
        assert ep == 5 and abs(ba - 0.8) < 1e-9
        print("SMOKE: checkpoint save/resume round-trip ok (epoch %d, best_auc %.2f, sha %s)"
              % (ep, ba, sha256_file(ck)[:12]))
    print("SMOKE PASS — ready for a Kaggle run with --data-root.")


# ----------------------------------------------------------------- data (C01 + C04)
def read_c01(path):
    """C01 v1 train + development rows with a binary label. Refuses a file holding any other
    split or any row not of split_version v1. Returns (frame, n_uncertain_dropped). Counts only."""
    import pandas as pd
    c01 = pd.read_csv(path, dtype={"image_id": str, "split": str, "split_version": str},
                      keep_default_na=False)
    need = {"image_id", "split", "category", "tb_label", "split_version"}
    if not need.issubset(c01.columns):
        raise SystemExit("C01 needs columns %s" % sorted(need))
    bad = int((c01.split_version.str.strip() != SPLIT_VERSION).sum())
    if len(c01) == 0 or bad:
        raise SystemExit("C01 split_version must be %r in every row: %d of %d rows are not"
                         % (SPLIT_VERSION, bad, len(c01)))
    other = int((~c01.split.isin(ALLOWED_SPLITS)).sum())
    if other:
        raise SystemExit("C01 holds %d rows outside %s; this script reads only train and "
                         "development, so it refuses the file" % (other, list(ALLOWED_SPLITS)))
    unc = (c01.category == "uncertain_tb") | c01.tb_label.astype(str).isin(["-1", "-1.0"])
    c01 = c01[~unc].copy()
    y = H.binary_labels(c01.category.tolist())
    differ = int((y != c01.tb_label.astype(int).to_numpy()).sum())
    if differ:
        raise SystemExit("%d C01 rows: category label differs from tb_label" % differ)
    c01["y"] = y
    return c01, int(unc.sum())


def join_store(c01, manifest_path, data_root):
    """Attach the C04 v1 (CLAHE off) image path to each C01 row. Refuses the CLAHE store."""
    import pandas as pd
    m = pd.read_parquet(manifest_path, columns=["image_id", "split", "path_img512", "store_version"])
    if set(m.store_version.astype(str)) != {SPLIT_VERSION}:
        raise SystemExit("C04 manifest store_version must be %r (D08: CLAHE off), got %s"
                         % (SPLIT_VERSION, sorted(set(m.store_version.astype(str)))))
    if m.path_img512.astype(str).str.contains("v1-clahe").any():
        raise SystemExit("C04 manifest points at the v1-clahe store; D08 uses CLAHE off")
    other = int((~m.split.isin(ALLOWED_SPLITS)).sum())
    if other:
        raise SystemExit("C04 manifest holds %d rows outside %s" % (other, list(ALLOWED_SPLITS)))
    j = c01.merge(m[["image_id", "split", "path_img512"]], on="image_id", how="left",
                  suffixes=("", "_c04"))
    if int(j.path_img512.isna().sum()):
        raise SystemExit("%d C01 rows have no C04 image" % int(j.path_img512.isna().sum()))
    if int((j.split != j.split_c04).sum()):
        raise SystemExit("%d rows: C01 and C04 disagree on the split" % int((j.split != j.split_c04).sum()))
    j["path"] = [str(Path(data_root) / p) for p in j.path_img512]
    missing = sum(not os.path.isfile(p) for p in j.path)
    if missing:
        raise SystemExit("%d C04 image files are missing under --data-root" % missing)
    return j


class ImageSet:
    """Grey 512 px PNG -> 3-channel ImageNet-normalised tensor. No augmentation."""

    def __init__(self, paths, labels, img_size):
        self.paths, self.labels, self.img_size = list(paths), np.asarray(labels, np.int64), img_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            im = im.convert("L")
            if im.size != (self.img_size, self.img_size):
                im = im.resize((self.img_size, self.img_size), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32) / 255.0
        a = (np.repeat(a[None], 3, axis=0) - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
        return torch.from_numpy(a), int(self.labels[i])


# ----------------------------------------------------------------- training
def predict(model, loader, dev):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                lg = model(xb)
            out.append(lg.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def softmax_tb(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, 1] / e.sum(axis=1)


def write_c08(dv, logits, model_sha, out_path):
    """Build development C08 rows, run the contract validators, then write. No IDs printed."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tbcore.validators import validate_c08_scores
    p_tb = softmax_tb(logits)
    logit_tb = logits[:, 1] - logits[:, 0]            # sigmoid(logit_tb) == p_tb_raw
    recs = [{
        "image_id": str(i), "dataset": "tbx11k", "split": "development",
        "model_id": MODEL_ID, "head": "binary", "variant": VARIANT,
        "clahe": False, "margin": None,
        "logit_tb": float(logit_tb[k]), "logits_3c": None, "p_tb_raw": float(p_tb[k]),
        "p3_healthy": None, "p3_sick_non_tb": None, "p3_tb": None,
        "is_primary": False, "model_sha": model_sha, "seed": SEED,
    } for k, i in enumerate(dv.image_id)]
    table = pa.Table.from_pylist(recs, schema=K.C08_SCHEMA)
    bad = K.check_c08_invariants(pd.DataFrame(recs))
    if bad:
        raise SystemExit("C08 invariants violated: %s" % bad)
    tmp = Path(str(out_path) + ".tmp.parquet")
    pq.write_table(table, tmp)
    back = validate_c08_scores(tmp)
    if len(back) != len(dv) or set(back.split.astype(str)) != {"development"}:
        tmp.unlink()
        raise SystemExit("C08 re-read check failed")
    os.replace(tmp, out_path)
    return p_tb


def run(a):
    root = Path(a.data_root)
    splits = Path(a.splits) if a.splits else root / SPLITS_REL
    manifest = Path(a.manifest) if a.manifest else root / MANIFEST_REL
    c01_sha = sha256_file(splits)
    if a.c01_sha256 and c01_sha != a.c01_sha256.lower():
        raise SystemExit("C01 SHA-256 does not match --c01-sha256")
    c01, n_unc = read_c01(splits)
    rows = join_store(c01, manifest, root)
    tr = rows[rows.split == "train"].reset_index(drop=True)
    dv = rows[rows.split == "development"].reset_index(drop=True)
    if len(tr) == 0 or len(dv) == 0 or dv.y.nunique() < 2:
        raise SystemExit("need train rows and development rows of both classes")
    print("C01 v1: %d train (%d TB) / %d development (%d TB); %d uncertain-label rows left out"
          % (len(tr), int(tr.y.sum()), len(dv), int(dv.y.sum()), n_unc))

    import torch
    from tbcore.validators import validate_c08_scores  # noqa: F401  (fail before training, not after)

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(a.ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ck, best_ck = ckpt_dir / "ckpt_last.pt", ckpt_dir / BEST_NAME

    set_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else None
    if dev != "cuda":
        print("WARNING: no GPU; this is only usable for tests at a tiny --img-size")
    settings = {"model": "efficientnet_b3", "weights": "imagenet" if a.weights == "imagenet"
                else ("none" if a.weights == "none" else "imagenet (local file)"),
                "variant": VARIANT, "clahe": False, "crop": "none (full image, D09)",
                "store": "C04 v1 img512", "img_size": a.img_size, "imbalance": a.imbalance,
                "epochs": a.epochs, "patience": a.patience, "batch": a.batch, "seed": SEED,
                "optimizer": "AdamW", "lr": LR, "amp": dev == "cuda", "augmentation": "none",
                "early_stopping": "development AUC"}

    model = build_model(2, a.weights).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda") if dev == "cuda" else None

    prior = np.bincount(tr.y, minlength=2).astype(np.float64); prior /= prior.sum()
    g = torch.Generator()
    if a.imbalance == "weighted_sampler":               # same weights as heads.train_head
        w = (1.0 / np.clip(prior, 1e-9, None))[tr.y.to_numpy()]
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True, generator=g)
        logit_adjust = None
    else:                                               # logit_adjusted
        sampler = torch.utils.data.RandomSampler(range(len(tr)), generator=g)
        logit_adjust = torch.tensor(np.log(np.clip(prior, 1e-9, None)), dtype=torch.float32, device=dev)
    pin = dev == "cuda"
    tr_loader = torch.utils.data.DataLoader(
        ImageSet(tr.path, tr.y, a.img_size), batch_size=a.batch, sampler=sampler, drop_last=True,
        num_workers=a.workers, pin_memory=pin, persistent_workers=a.workers > 0)
    dv_loader = torch.utils.data.DataLoader(
        ImageSet(dv.path, dv.y, a.img_size), batch_size=a.batch, shuffle=False,
        num_workers=a.workers, pin_memory=pin, persistent_workers=a.workers > 0)
    lossf = torch.nn.CrossEntropyLoss()

    start, best_auc, best_epoch, history = 0, -1.0, -1, []
    if last_ck.exists():
        ck = torch.load(last_ck, map_location="cpu")
        if ck.get("settings") != settings or ck.get("c01_sha256") != c01_sha:
            raise SystemExit("%s was written with other settings or another C01; move it away "
                             "to start fresh" % last_ck)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        if scaler and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start, best_auc, best_epoch, history = ck["epoch"] + 1, ck["best_auc"], ck["best_epoch"], ck["history"]
        print("resumed after epoch %d (best dev AUC %.4f at epoch %d)" % (ck["epoch"], best_auc, best_epoch))

    t_run = time.perf_counter()
    for epoch in range(start, a.epochs):
        if best_epoch >= 0 and epoch - best_epoch > a.patience:
            break                                       # patience as in heads.train_head
        t0 = time.perf_counter()
        g.manual_seed(SEED + epoch)                     # same batches after a resume
        model.train()
        tot, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                lg = model(xb)
                if logit_adjust is not None:
                    lg = lg + logit_adjust
                loss = lossf(lg.float(), yb)
            if scaler:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            else:
                loss.backward(); opt.step()
            tot += float(loss) * len(yb); n += len(yb)
        dev_auc = auc(dv.y, softmax_tb(predict(model, dv_loader, dev)))
        secs = time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": round(tot / max(n, 1), 6),
                        "dev_auc": round(dev_auc, 6), "seconds": round(secs, 1)})
        improved = dev_auc > best_auc + 1e-5
        if improved:
            best_auc, best_epoch = dev_auc, epoch
            tmp = str(best_ck) + ".tmp"
            torch.save(model.state_dict(), tmp); os.replace(tmp, best_ck)
        save_ckpt(last_ck, model, opt, epoch, best_auc,
                  extra={"best_epoch": best_epoch, "history": history, "settings": settings,
                         "c01_sha256": c01_sha, "scaler": scaler.state_dict() if scaler else None})
        print("epoch %2d  loss %.4f  dev AUC %.4f%s  %.0fs"
              % (epoch, history[-1]["train_loss"], dev_auc, "  *best" if improved else "", secs),
              flush=True)
    train_secs = time.perf_counter() - t_run

    # Score development with the best checkpoint, validate, write the outputs.
    model.load_state_dict(torch.load(best_ck, map_location="cpu"))
    shutil.copy2(best_ck, out_dir / BEST_NAME)
    ck_sha = sha256_file(out_dir / BEST_NAME)
    logits = predict(model, dv_loader, dev)
    p_tb = write_c08(dv, logits, ck_sha, out_dir / C08_NAME)
    final_auc = auc(dv.y, p_tb)

    with open(out_dir / LOG_NAME, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["epoch", "train_loss", "dev_auc", "seconds"])
        wr.writeheader(); wr.writerows(history)
    secs = [h["seconds"] for h in history]
    d12 = {
        "decision_id": "D12", "owner": "p2", "draft": True,
        "title": "EfficientNet-B3 Baseline Weights",
        "criterion_preregistered": "Best development AUC checkpoint; recorded SHA-256 hash",
        "candidates": ["effnet_b3_pretrained"],
        "value": {"checkpoint_sha256": ck_sha, "dev_auc": round(final_auc, 4),
                  "best_epoch": best_epoch, "model_id": MODEL_ID},
        "evidence": [BEST_NAME, C08_NAME, LOG_NAME],
        "data_used": list(ALLOWED_SPLITS),
        "c01_sha256": c01_sha, "c04_manifest_sha256": sha256_file(manifest),
        "split_version": SPLIT_VERSION,
        "counts": {"train": len(tr), "train_tb": int(tr.y.sum()), "development": len(dv),
                   "development_tb": int(dv.y.sum()), "uncertain_label_rows_excluded": n_unc},
        "settings": settings,
        "timing": {"device": dev, "gpu": gpu, "epochs_run": len(history),
                   "seconds_total_this_session": round(train_secs, 1),
                   "seconds_per_epoch_mean": round(float(np.mean(secs)), 1) if secs else None},
        "versions": {"torch": torch.__version__, "timm": __import__("timm").__version__},
        "reviewed_by": "", "guide_ack": False, "locked": False,
    }
    with open(out_dir / D12_NAME, "w", encoding="utf-8") as fh:
        json.dump(d12, fh, indent=1)
    print("best epoch %d, development AUC %.4f; checkpoint sha256 %s" % (best_epoch, final_auc, ck_sha))
    print("wrote %s, %s, %s, %s in %s" % (BEST_NAME, C08_NAME, LOG_NAME, D12_NAME, out_dir))
    return d12


def main(argv=None):
    ap = argparse.ArgumentParser(description="P2-12: EfficientNet-B3 baseline (Kaggle T4)")
    ap.add_argument("--smoke", action="store_true", help="build + a few steps on random tensors, no data")
    ap.add_argument("--data-root", help="root of the P1 C01 v1 extract (holds data/splits, data/processed)")
    ap.add_argument("--manifest", help="C04 image manifest (default: <data-root>/%s)" % MANIFEST_REL)
    ap.add_argument("--splits", help="C01 split file (default: <data-root>/%s)" % SPLITS_REL)
    ap.add_argument("--c01-sha256", help="refuse a C01 file with another SHA-256")
    ap.add_argument("--imbalance", default="weighted_sampler", choices=list(H.APPROVED_IMBALANCE))
    ap.add_argument("--weights", default="imagenet",
                    help="imagenet (download), a local timm efficientnet_b3 weight file, or none (tests)")
    ap.add_argument("--ckpt-dir", default="/kaggle/working/ckpt", help="resume reads ckpt_last.pt here")
    ap.add_argument("--out-dir", default="/kaggle/working/p2_effnet_out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE, help=argparse.SUPPRESS)  # tests only
    a = ap.parse_args(argv)

    if a.smoke:
        smoke_test(a.imbalance)
        return
    if not a.data_root:
        raise SystemExit("a real run needs --data-root (the C01 v1 extract); or use --smoke")
    run(a)


if __name__ == "__main__":
    sys.exit(main())
