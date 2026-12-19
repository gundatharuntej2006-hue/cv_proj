"""One-shot sealed scoring under an existing P4 gate token.

Never run this during development. All D01-D23 must already be locked by their
owners. The internal split has been exposed in an earlier P2 rehearsal: this
runner does not make it an untouched test set. No token is issued by this script.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from p3_det import api as detector, c10
from p3_det.data.boxes import document_boxes, original_boxes
from p3_det.data.config import DataPaths, resolve_preprocessing
from p3_det.export_c10 import split_images
from p3_xai import api as xai, c11
from p3_xai.metrics import localisation_row, SUBTYPE_FROM_C01
from . import _tbcore_adapter as shared

ROOT = Path(__file__).resolve().parents[2]


def run(split, *, dataset="tbx11k", model_id, full_model_id=None, paths=None, out_root=None, token_dir=None,
        regional_bundle=None, exclusions=None, exclusions_sha256=None, raw_root=None):
    combined = exclusions is not None or exclusions_sha256 is not None
    if combined and (exclusions is None or exclusions_sha256 is None or regional_bundle is None):
        raise ValueError("Combined scoring requires reviewed exclusions, their SHA-256 and the regional bundle")
    if combined and split not in ("internal_test", "challenge_test"):
        raise ValueError("Combined scoring supports the C01 internal and challenge splits")
    model_ids = [model_id] + ([full_model_id] if full_model_id else [])
    if any(not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", mid) for mid in model_ids):
        raise ValueError("Unsafe model id")
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("Primary and full-image comparator must have different model ids")
    if dataset != "tbx11k":
        raise ValueError("This runner supports the TBX11K C01 contract only")
    if os.environ.get("TB_MOCK") == "1" or os.environ.get("TB_DET_ALLOW_UNLOCKED") == "1":
        raise PermissionError("Sealed export refuses mock and unlocked-model modes")
    if split not in ("internal_test", "challenge_test", "external_test"):
        raise ValueError("A sealed split is required")
    code_paths = ["src", "decisions", "contracts"] + ([".gitignore"] if combined else [])
    dirty = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", *code_paths]).returncode
    untracked = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard",
                                        "--", *code_paths], text=True).strip()
    if dirty or untracked:
        raise PermissionError("Commit reviewed code and decisions before a sealed run; token SHA must identify the code")
    paths = paths or DataPaths.default(require_release=True)
    if combined:
        private_root = ROOT / "runs" / "p4-sealed-combined"
        out_root = Path(out_root or private_root)
        if out_root.resolve() != private_root:
            raise ValueError("Combined outputs must stay in the local runs/p4-sealed-combined directory")
        output_base = private_root
        out_root = output_base / split
    else:
        out_root = Path(out_root or ROOT / "artifacts/p3")
    gate = Path(token_dir or ROOT / "artifacts/p4/gate")
    if split == "challenge_test":
        prior_path = (output_base / "internal_test" if combined else out_root) / "sealed/internal_test.json"
        prior = json.loads(prior_path.read_text())
        if prior.get("status") != "complete":
            raise PermissionError("Complete internal_test before challenge_test")
    decisions = shared.validate_gate()
    from p3_xai.export_c11 import check_registry, p2_provider
    if check_registry(model_ids).startswith("unverified"):
        raise PermissionError("A real D14 model registry is required")
    margin, clahe, provisional = resolve_preprocessing()
    if provisional:
        raise PermissionError("Sealed export requires locked preprocessing")
    info = detector.detector_info()  # verifies checkpoint before consuming a token
    if info.get("mock") or not info.get("locked"):
        raise PermissionError("Sealed export requires the real locked detector")
    regional = regional_bundle is not None
    if regional:
        from p3_xai.regional import load_approved

        explainer = load_approved(Path(regional_bundle), model_id)
    else:
        explainer = xai.explainer()  # requires a real P2 provider before the token is consumed
    explainers = {model_id: explainer}
    if full_model_id:
        from p3_xai.gradcam import GradCamExplainer
        explainers[full_model_id] = GradCamExplainer(p2_provider(full_model_id, "full")())
    explanation_specs = {}
    for mid, loaded in explainers.items():
        loaded_id = getattr(getattr(loaded, "module", None), "model_id", None)
        if loaded_id != mid:
            raise PermissionError(f"Loaded explanation model {loaded_id!r} does not match registered model {mid!r}")
        explanation_specs[mid] = loaded.spec.as_record()
    if regional:
        explanation_specs[model_id]["regional_approval"] = explainer.approval
    # Provider/specification errors must occur before the single-use token is consumed.
    json.dumps(explanation_specs, allow_nan=False)
    if split == "internal_test":
        # The internal_test boxes are built inside the token scope, never before it. Only check
        # that the official file exists here; it is not opened until the token is claimed.
        if raw_root is None:
            raise ValueError("internal_test needs --raw-root: its C06 boxes are built after the token claim")
        if not (Path(raw_root) / "annotations" / "json" / "TBX11K_val.json").is_file():
            raise FileNotFoundError("The official TBX11K val annotation file is required for internal_test")
    elif split != "challenge_test" and not paths.full_boxes(split).is_file():
        raise FileNotFoundError("All original full-image boxes are required for sealed localisation")
    sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    evaluation = None
    if combined:
        from p4_eval.combined_sealed import CombinedEvaluation

        evaluation = CombinedEvaluation(split, paths, model_id, regional_bundle, decisions,
                                        exclusions, exclusions_sha256)
        if out_root.exists() or out_root.is_symlink():
            raise FileExistsError("Combined output directory already exists for this split")
    audit_path = out_root / "sealed" / f"{split}.json"
    if audit_path.exists():
        raise FileExistsError("A P3 sealed run record already exists; no repeat evaluation")
    expected_token_fields = evaluation.token_fields if combined else None
    with shared.sealed_scope(dataset, split, gate, sha, expected_token_fields=expected_token_fields) as token:
        if combined:
            out_root.mkdir(parents=True, exist_ok=False)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit = {"status": "started", "split": split, "dataset": dataset, "git_sha": sha,
                 "token_id": token["token_id"], "detector": info, "xai_model_id": model_id,
                 "explanation_spec": explanation_specs[model_id], "explanation_specs": explanation_specs}
        if combined:
            audit.update(evaluation.token_fields)
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        try:
            if split == "internal_test":
                # First step after the claim: build and validate the full-image C06 boxes.
                gt, audit["c06_internal_test_full"] = sealed_boxes(paths, split, raw_root, gate, token)
                audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
            labels = evaluation.cohort() if combined else None
            cohort = {"image_ids": list(labels)} if combined else {}
            images, skipped = split_images(paths, split, dataset, margin, clahe, **cohort)
            if not images:
                raise ValueError("No readable images in the selected sealed split")
            if combined and (skipped or [iid for iid, _, _ in images] != list(labels)):
                raise ValueError("Detector inputs do not match the frozen eligible cohort")
            from p3_xai.classifier_preprocessing import classifier_preprocessing

            classifier_margin, classifier_clahe = (None, False) if regional else classifier_preprocessing()
            classifier_images, _ = split_images(paths, split, dataset, classifier_margin, classifier_clahe, **cohort)
            classifier_inputs = {iid: (path, crop) for iid, path, crop in classifier_images}
            if classifier_inputs.keys() != {iid for iid, _, _ in images}:
                raise ValueError("Classifier input images do not match the detector cohort")
            # Challenge labels/boxes are withheld. Export predictions and heatmaps
            # without trying to manufacture or read challenge ground truth.
            if split != "internal_test":
                gt = {} if split == "challenge_test" else original_boxes(paths, split, required=True)
            if not combined:
                with paths.open_splits() as f:
                    labels = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == split}
            entries, rows = [], {mid: [] for mid in model_ids}
            heatmap_paths = []
            for iid, path, crop in images:
                with Image.open(path) as detector_image:
                    img = np.asarray(detector_image.convert("L"), dtype=np.uint8)
                result = detector.detect(img, crop)
                entries.append(c10.entry(iid, crop, result.boxes_full512, result.scores, info["conf_threshold"]))
                classifier_path, classifier_crop = classifier_inputs[iid]
                if classifier_path == path:
                    classifier_img = img
                else:
                    with Image.open(classifier_path) as classifier_image:
                        classifier_img = np.asarray(classifier_image.convert("L"), dtype=np.uint8)
                if combined:
                    evaluation.score(classifier_img, iid, labels[iid], entries[-1])
                boxes = gt.get(iid, {}).get("boxes", [])
                subtype = None
                if len(boxes):
                    subtype = SUBTYPE_FROM_C01.get(labels[iid].get("category"))
                    if subtype is None:
                        from p3_det.train.run import image_subtype
                        subtype = image_subtype(gt[iid].get("subtypes", []))
                    if subtype is None:
                        raise ValueError(f"{iid}: unknown localisation subtype")
                for mid, loaded in explainers.items():
                    if mid == model_id and regional:
                        model_crop = [0, 0, 512, 512]
                        heatmap = loaded(classifier_img)
                    elif mid == model_id:
                        model_crop = classifier_crop
                        heatmap = xai.explain(classifier_img, model_crop)
                    else:
                        model_crop = [0, 0, 512, 512]
                        heatmap = loaded(classifier_img, model_crop)
                    hp = c11.heatmap_path(out_root / "xai", mid, split, iid)
                    hp.parent.mkdir(parents=True, exist_ok=True)
                    np.save(hp, heatmap)
                    c11.validate_heatmap(hp, model_crop)
                    heatmap_paths.append(hp)
                    if len(boxes):
                        rows[mid].append(asdict(localisation_row(iid, mid, heatmap, boxes, subtype)))
            detections_doc = c10.document(info["model_id"], info["input_size"], info["conf_threshold"], entries)
            detections = c10.write(out_root / "det" / f"detections_{dataset}_{split}_v1.json", detections_doc)
            tables = {mid: c11.write_table(c11.table_path(out_root / "xai", mid, split), rows[mid])
                      for mid in model_ids}
            produced = [detections, *tables.values(), *heatmap_paths]
            if combined:
                produced.extend(evaluation.write(out_root / "p4", detections_doc, sha))
            audit.update(status="complete", n_images=len(images), n_skipped=skipped,
                         detections=str(detections), localisation=str(tables[model_id]),
                         localisation_tables={mid: str(path) for mid, path in tables.items()},
                         localisation_evaluable=split != "challenge_test")
            audit["artifact_sha256"] = {
                str(p.relative_to(out_root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in produced}
        except BaseException as exc:
            audit.update(status="failed", error=type(exc).__name__)
            raise
        finally:
            audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit_path


def sealed_boxes(paths, split, raw_root, token_dir, token):
    """Build and validate the full-image C06 boxes of ``split`` under the claimed token.

    Returns (``original_boxes``-style ground truth, aggregate record without image IDs). Any
    build or validation error propagates, so the run is recorded as failed before scoring."""
    import pandas as pd
    from p1_data.make_boxes import json_bytes, sealed_full_document

    with paths.open_splits() as f:
        c01 = pd.read_csv(f, dtype={"image_id": str, "split": str, "category": str}, keep_default_na=False)
    c04 = pd.read_parquet(paths.manifest_source())
    doc = sealed_full_document(split, raw_root=raw_root, c01=c01, c04=c04, token_dir=token_dir, token=token)
    record = {"built_in_run": True, "sha256": hashlib.sha256(json_bytes(doc)).hexdigest(),
              "n_images": len(doc["images"]), "n_boxes": len(doc["annotations"]), "check_c06": "pass"}
    return document_boxes(doc, f"C06 {split} full (built in run)"), record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("internal_test", "challenge_test", "external_test"), required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--full-model-id", help="Registered full-image comparator, exported under the same token")
    ap.add_argument("--regional-bundle", type=Path, help="P2 v2 bundle pinned by a reviewed regional D19")
    ap.add_argument("--exclusions", type=Path, help="Run combined P2/P3/P4 scoring with this frozen record")
    ap.add_argument("--exclusions-sha256", help="Reviewed SHA-256 of the frozen exclusions record")
    ap.add_argument("--raw-root", type=Path,
                    help="TBX11K root (annotations/json/); internal_test boxes are built after the token claim")
    ap.add_argument("--dataset", default="tbx11k")
    a = ap.parse_args()
    print(run(a.split, dataset=a.dataset, model_id=a.model_id, full_model_id=a.full_model_id,
              regional_bundle=a.regional_bundle, exclusions=a.exclusions, exclusions_sha256=a.exclusions_sha256,
              raw_root=a.raw_root))


if __name__ == "__main__":
    main()
