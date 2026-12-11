"""Report paired development AP50 for completed provisional detector runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from .data.config import C04_MANIFESTS
from .decisions import PREPROCESSING_ABLATION, Refused
from .metrics import ap50, ap50_difference
from .metrics.detection import ap50_resamples
from .metrics.stats import approved_bootstrap_settings
from .run_environment import check_comparable
from .select_size import load_run

FULL_DEV_BOXES = "data/boxes/v1/coco_development_full.json"
FIXED_SETTINGS = ("input_size", "schedule_hash", "seed", "dfine_commit", "repo_git_sha", "init", "amp")
EVIDENCE_FILES = ("run_meta.json", "train_log.csv", "dev_ground_truth.json", "dev_detections_last.json")
SIMPLICITY_ORDER = ((None, False), (None, True), (0.10, False), (0.10, True))
MIN_AP50_GAIN = 0.01
ANALYSIS_ID = "p3_detector_preprocessing_v1"
DRAW_HEADER = ["replicate", "stratum", "draw_position", "image_id"]


def _derived_seed(base_seed: int) -> int:
    seed_material = f"D21:v1|{base_seed}|{ANALYSIS_ID}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(seed_material).digest()[:4], "big")


def _draw_batches(gt, ids, resamples, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    tb = np.array([gt[image_id].is_tb for image_id in ids])
    groups = [
        ("tb", np.flatnonzero(tb)),
        ("non_tb", np.flatnonzero(~tb)),
    ]
    for replicate in range(resamples):
        offset = 0
        for stratum, group in groups:
            sampled = rng.choice(group, size=len(group), replace=True)
            yield replicate, stratum, offset, sampled
            offset += len(group)


def _read_resampling_csv(path, gt, resamples, base_seed):
    raw = path.read_bytes()
    if b"\r" in raw or not raw.endswith(b"\n"):
        raise Refused("resampling CSV must use LF line endings")
    seed = _derived_seed(base_seed)
    ids = sorted(gt)
    draws = np.empty((resamples, len(ids)), dtype=np.intp)
    with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != DRAW_HEADER:
            raise Refused("invalid resampling CSV header")
        for replicate, stratum, offset, sampled in _draw_batches(gt, ids, resamples, seed):
            for position, index in enumerate(sampled):
                if next(rows, None) != [str(replicate), stratum, str(position), ids[index]]:
                    raise Refused(f"resampling CSV differs from D21 at replicate {replicate}, "
                                  f"{stratum} draw {position}")
            draws[replicate, offset:offset + len(sampled)] = sampled
        if next(rows, None) is not None:
            raise Refused("resampling CSV has extra rows")
    return draws, {"analysis_id": ANALYSIS_ID, "derived_seed": seed, "rng": "PCG64",
                   "resampling_csv_sha256": hashlib.sha256(raw).hexdigest()}


def _load_candidate(path: Path, *, replicate: bool = False) -> tuple[dict, tuple[float | None, bool], dict[str, str]]:
    run = load_run(path, expected_purpose=PREPROCESSING_ABLATION)
    meta, gt, detections = run["meta"], run["gt_doc"], run["det_doc"]
    if meta.get("replicate") is not None and not replicate:
        raise Refused(f"{path.name}: a declared replicate is descriptive noise evidence, not a study arm")
    prep = meta["preprocessing"]
    if prep.get("provisional") is not True or not isinstance(prep.get("clahe"), bool) or "margin" not in prep:
        raise Refused(f"{path.name}: expected explicit provisional preprocessing")
    if gt.get("split") != "development" or gt.get("coords") != "full512":
        raise Refused(f"{path.name}: expected full-image development ground truth")
    if detections.get("model_id") != meta["run_dir"] or detections.get("input_size") != meta["input_size"]:
        raise Refused(f"{path.name}: detections don't match the recorded run")
    if len(detections["images"]) != len(run["dets"]) or run["dets"].keys() != run["gt"].keys():
        raise Refused(f"{path.name}: detections must cover each development image exactly once")
    if not all(np.isfinite(v).all() for v in run["dets"].values()) or not all(
            np.isfinite(v.boxes).all() for v in run["gt"].values()):
        raise Refused(f"{path.name}: non-finite detections or ground truth")
    hashes = meta["input_sha256"]
    if meta.get("release") is not None:
        keys = ("c01", "c04", "c06.development.full")
        if any(not hashes.get(key) for key in keys):
            raise Refused(f"{path.name}: incomplete release digests")
        shared = {key: hashes[key] for key in keys}
        shared["release_index"] = meta["release"]["sha256"]
        return run, (prep["margin"], prep["clahe"]), shared
    split_key = "c01_split" if "c01_split" in hashes else "data/splits/tbx11k_splits_v1.csv"
    manifests = [key for key in C04_MANIFESTS.values() if hashes.get(key)]
    if len(manifests) != 1 or not hashes.get(split_key) or not hashes.get(FULL_DEV_BOXES):
        raise Refused(f"{path.name}: expected split, exactly one manifest, and original development-box digest")
    if manifests[0] == C04_MANIFESTS["v0"] and meta.get("c04_manifest_verified") is not True:
        raise Refused(f"{path.name}: provisional C04 v0 must be verified at training")
    shared = {key: hashes[key] for key in (split_key, manifests[0], FULL_DEV_BOXES)}
    return run, (prep["margin"], prep["clahe"]), shared


def _load_baseline(path: Path) -> tuple[dict, dict[str, str]]:
    run, prep, shared = _load_candidate(path)
    if prep != SIMPLICITY_ORDER[0]:
        raise Refused("baseline must use full images with CLAHE off")
    if run["meta"]["input_size"] != 512:
        raise Refused("the detector preprocessing study uses the 512 configuration")
    if not any(image.is_tb for image in run["gt"].values()):
        raise Refused("AP50 requires at least one annotated development lesion")
    return run, shared


def _create_resampling_csv(path: Path, baseline: Path, *, resamples: int, seed: int) -> None:
    reference, shared = _load_baseline(baseline)
    if "release_index" in shared and (resamples, seed) != approved_bootstrap_settings():
        raise Refused("Release study bootstrap settings must match D21")
    gt = reference["gt"]
    ids = sorted(gt)
    with path.open("x", encoding="utf-8", newline="") as stream:
        rows = csv.writer(stream, lineterminator="\n")
        rows.writerow(DRAW_HEADER)
        for replicate, stratum, _, sampled in _draw_batches(gt, ids, resamples, _derived_seed(seed)):
            rows.writerows((replicate, stratum, position, ids[index]) for position, index in enumerate(sampled))


def compare(baseline: Path, candidates: list[Path], *, resamples: int, seed: int,
            resampling_csv: Path | None = None, allow_subset: bool = False,
            baseline_replicate: Path | None = None, environment_override: str | None = None) -> dict:
    if not allow_subset and len(candidates) != len(SIMPLICITY_ORDER) - 1:
        raise Refused("provide the baseline and all three other protocol candidates")
    if resamples < 1 or seed < 0:
        raise ValueError("provide a positive bootstrap count and a non-negative seed")
    reference, shared = _load_baseline(Path(baseline))
    if "release_index" in shared:
        if resampling_csv is None or (resamples, seed) != approved_bootstrap_settings():
            raise Refused("Release study requires canonical resampling CSV and the locked D21 settings")
    gt = reference["gt"]
    precision = reference["meta"].get("development_artifact_precision", "rounded_3dp")
    accepted = {SIMPLICITY_ORDER[0]: reference}
    for path in map(Path, candidates):
        run, prep, inputs = _load_candidate(path)
        if prep not in SIMPLICITY_ORDER:
            raise Refused(f"{path.name}: preprocessing is outside the study matrix")
        if prep in accepted:
            raise Refused(f"{path.name}: duplicate preprocessing candidate")
        if inputs != shared or run["gt_doc"]["images"] != reference["gt_doc"]["images"]:
            raise Refused(f"{path.name}: different development ground truth or shared input digests")
        if run["meta"].get("c04_manifest_verified", False) != reference["meta"].get("c04_manifest_verified", False):
            raise Refused(f"{path.name}: differs from baseline in C04 manifest verification")
        for key in FIXED_SETTINGS:
            if run["meta"][key] != reference["meta"][key]:
                raise Refused(f"{path.name}: differs from baseline in {key}")
        if run["det_doc"]["min_score"] != reference["det_doc"]["min_score"]:
            raise Refused(f"{path.name}: differs from baseline in detection score floor")
        if run["meta"].get("development_artifact_precision", "rounded_3dp") != precision:
            raise Refused(f"{path.name}: differs from baseline in development artifact precision")
        accepted[prep] = run
    replicate = None
    if baseline_replicate is not None:
        replicate, prep, inputs = _load_candidate(Path(baseline_replicate), replicate=True)
        if replicate["meta"].get("replicate") is None or prep != SIMPLICITY_ORDER[0]:
            raise Refused("the baseline replicate must be a declared replicate of full images with CLAHE off")
        if inputs != shared or replicate["gt_doc"]["images"] != reference["gt_doc"]["images"]:
            raise Refused("the baseline replicate used different development ground truth or inputs")
        for key in FIXED_SETTINGS:
            if replicate["meta"][key] != reference["meta"][key]:
                raise Refused(f"the baseline replicate differs from the baseline in {key}")
    environment = check_comparable(
        {run["meta"]["run_dir"]: run["meta"] for run in [*accepted.values(), *([replicate] if replicate else [])]},
        environment_override)

    ordered_settings = [settings for settings in SIMPLICITY_ORDER if settings in accepted]
    bootstrap = {"resamples": resamples, "seed": seed, "confidence": 0.95,
                 "paired": True, "strata": ["tb", "non_tb"]}
    report = {"status": "provisional", "split": "development", "coords": "full512",
              "development_artifact_precision": precision, "baseline": reference["meta"]["run_dir"],
              "shared_input_sha256": shared, "c01_verified_at_training": bool({"c01", "c01_split"} & shared.keys()),
              "c04_verified_at_training": reference["meta"].get("c04_manifest_verified", False),
              "fixed_training_settings": {key: reference["meta"][key] for key in FIXED_SETTINGS},
              "environment": environment, "bootstrap": bootstrap, "minimum_ap50_gain": MIN_AP50_GAIN}
    if resampling_csv is not None:
        draws, provenance = _read_resampling_csv(resampling_csv, gt, resamples, seed)
        bootstrap.update(provenance)
        canonical_scores = {prep: ap50_resamples(run["dets"], gt, draws) for prep, run in accepted.items()}
    else:
        canonical_scores = {}
    results = []
    comparisons = []
    invalid = []
    for settings in ordered_settings:
        run = accepted[settings]
        meta = run["meta"]
        train_counts = {key: count for key, count in meta.get("train_data", {}).items()
                        if key in ("n", "positives", "negatives", "fallback_full") or key.startswith("skipped_")}
        metric = ap50(run["dets"], gt, ci=resampling_csv is None, B=resamples, seed=seed).as_dict()
        data = {"run": meta["run_dir"], "preprocessing": meta["preprocessing"],
                "train_counts": train_counts, "ap50": metric,
                "artifact_sha256": {name: hashlib.sha256((run["dir"] / name).read_bytes()).hexdigest()
                                    for name in EVIDENCE_FILES}}
        if "fallback_full" in meta.get("dev_data", {}):
            data["development_fallback_full"] = meta["dev_data"]["fallback_full"]
        if settings in canonical_scores:
            scores = canonical_scores[settings]
            bad = np.flatnonzero(~np.isfinite(scores)).tolist()
            data["replicate_ap50"] = [float(score) if np.isfinite(score) else None for score in scores]
            if bad or not math.isfinite(metric["value"]):
                invalid.append({"run": meta["run_dir"], "invalid_replicate_count": len(bad),
                                "invalid_replicate_ids": bad, "nonfinite_point_estimate": not math.isfinite(metric["value"])})
                metric["value"] = None if not math.isfinite(metric["value"]) else metric["value"]
                metric["ci_low"] = metric["ci_high"] = None
            else:
                metric["ci_low"], metric["ci_high"] = np.percentile(scores, [2.5, 97.5]).tolist()
                metric["ci_method"] = "bootstrap_percentile"
        results.append(data)
    if replicate is not None:
        rep_metric = ap50(replicate["dets"], gt, ci=False).as_dict()
        gap = rep_metric["value"] - results[0]["ap50"]["value"]
        noise = {"run": replicate["meta"]["run_dir"], "replicate": replicate["meta"]["replicate"],
                 "ap50": rep_metric["value"], "ap50_minus_baseline": gap,
                 "abs_gap_at_least_minimum_gain": bool(abs(gap) >= MIN_AP50_GAIN),
                 "use": "descriptive only; does not change the selection rule"}
        if resampling_csv is not None:
            diff = ap50_resamples(replicate["dets"], gt, draws) - canonical_scores[SIMPLICITY_ORDER[0]]
            noise["ap50_minus_baseline_ci"] = np.percentile(diff, [2.5, 97.5]).tolist()
        report["baseline_replicate"] = noise
    if invalid:
        return dict(report, status="invalid", runs=results, comparisons=[], choice_for_review=None,
                    invalid_runs=invalid)

    current_settings = SIMPLICITY_ORDER[0]
    current_data = results[0]
    for settings, data in zip(ordered_settings[1:], results[1:]):
        current = accepted[current_settings]
        run = accepted[settings]
        if resampling_csv is None:
            delta = ap50_difference(current["dets"], run["dets"], gt, B=resamples, seed=seed).as_dict()
            # Preserve the existing exploratory tolerance around the promotion threshold.
            meets_margin = delta["value"] >= MIN_AP50_GAIN or math.isclose(
                delta["value"], MIN_AP50_GAIN, rel_tol=0, abs_tol=1e-12)
        else:
            sample_diff = canonical_scores[settings] - canonical_scores[current_settings]
            lo, hi = np.percentile(sample_diff, [2.5, 97.5]).tolist()
            delta = dict(data["ap50"], name="ap50_difference",
                         value=data["ap50"]["value"] - current_data["ap50"]["value"], ci_low=lo, ci_high=hi)
            meets_margin = delta["value"] >= MIN_AP50_GAIN
        promoted = meets_margin and delta["ci_low"] > 0
        comparison = {"current": current_data["run"], "candidate": data["run"],
                      "paired_ap50_difference": delta, "promoted": promoted}
        if resampling_csv is not None:
            comparison["replicate_ap50_difference"] = sample_diff.tolist()
        comparisons.append(comparison)
        if promoted:
            current_settings, current_data = settings, data
    return dict(report, runs=results, comparisons=comparisons, choice_for_review=current_data["run"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--resamples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    resampling = parser.add_mutually_exclusive_group()
    resampling.add_argument("--resampling-csv", type=Path, help="Read canonical D21 draws using the D21 base seed")
    resampling.add_argument("--create-resampling-csv", type=Path, help="Write canonical D21 draws from the baseline")
    parser.add_argument("--available-arms-only", action="store_true",
                        help="Compare a reviewed subset of available arms, in protocol order")
    parser.add_argument("--baseline-replicate", type=Path,
                        help="Declared same-seed baseline replicate: reported as descriptive noise only")
    parser.add_argument("--environment-override", metavar="REASON",
                        help="Recorded reason to compare runs whose GPU, libraries, seeding or code differ")
    parser.add_argument("--out", type=Path, help="New JSON file (default: print to stdout)")
    args = parser.parse_args(argv)
    try:
        if args.create_resampling_csv is not None:
            if args.candidate or args.out is not None:
                parser.error("--create-resampling-csv uses only the baseline and bootstrap settings")
            if args.resamples < 1 or args.seed < 0:
                parser.error("provide a positive bootstrap count and a non-negative seed")
            _create_resampling_csv(args.create_resampling_csv, args.baseline, resamples=args.resamples, seed=args.seed)
            return 0
        result = compare(args.baseline, args.candidate, resamples=args.resamples, seed=args.seed,
                         resampling_csv=args.resampling_csv, allow_subset=args.available_arms_only,
                         baseline_replicate=args.baseline_replicate,
                         environment_override=args.environment_override)
        report = json.dumps(result, indent=2, allow_nan=False)
        if args.out is None:
            print(report)
        else:
            with args.out.open("x", encoding="utf-8") as stream:
                stream.write(report + "\n")
    except (OSError, ValueError, KeyError, TypeError, csv.Error, Refused) as exc:
        parser.error(str(exc))
    return 2 if result["status"] == "invalid" else 0


if __name__ == "__main__":
    raise SystemExit(main())
