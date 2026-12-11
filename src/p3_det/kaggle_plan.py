"""P3-06: resolve one Kaggle training run from the three-part plan (configs/kaggle_plan.json).

    python -m p3_det.kaggle_plan --part A --stage 1 [--run-number 2] [--rerun-of B 1]

Prints the trainer arguments for that run. The notebook calls ``resolve`` with only PART, STAGE
and RUN_NUMBER, so the arm, config and run name always come from the bundled plan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PLAN = Path(__file__).resolve().parent / "configs" / "kaggle_plan.json"
PARTS = ("A", "B", "C")
STAGE1_VARIANTS = ("all_arms", "no_crop_arms", "baseline_only")


def load(path: Path = PLAN) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("format") != "p3_kaggle_plan_v1":
        raise ValueError("Unsupported P3 Kaggle plan")
    return plan


def resolve(part: str, stage: str, run_number: int = 1, *, rerun_of: tuple[str, int] | None = None,
            path: Path = PLAN) -> dict:
    """The trainer arguments of one plan entry, for the account of ``part``."""
    plan = load(path)
    stage = str(stage)
    if part not in PARTS:
        raise ValueError(f"PART must be one of {PARTS}")
    if stage == "1":
        variant = plan.get("stage1_variant")
        if variant not in STAGE1_VARIANTS:
            raise ValueError("The team has not recorded the Stage 1 variant (eligible arms) in the plan yet")
    elif stage == "2":
        variant = "finals"
    else:
        raise ValueError("STAGE must be '1' (D24 study arms) or '2' (finals)")
    source_part, source_number = rerun_of or (part, run_number)
    if rerun_of is not None and (part != "A" or stage != "2"):
        raise ValueError("Only the Stage 2 spare (Part A) reruns another part's entry")
    queue = plan["stages"][stage][variant].get(source_part, [])
    if not 1 <= source_number <= len(queue):
        raise ValueError(f"Part {source_part} has {len(queue)} run(s) in stage {stage} ({variant})")
    entry = queue[source_number - 1]
    args = ["--part", part]
    if "arm" in entry:
        arm = plan["arms"][entry["arm"]]
        args = ["--config", plan["configs"]["512"], *args, "--ablation-view", arm["view"],
                "--ablation-clahe", arm["clahe"]]
        if arm["view"] == "lung":
            args += ["--ablation-margin", f"{arm['margin']:.2f}"]
        if entry.get("replicate") is not None:
            args += ["--replicate", str(entry["replicate"])]
        name = entry["arm"] + (f"_replicate{entry['replicate']}" if entry.get("replicate") else "")
    else:
        args = ["--config", plan["configs"][str(entry["final"])], *args]
        if rerun_of is not None:
            args += ["--rerun-of", f"{source_part}{source_number}"]
        name = f"final_{entry['final']}"
    label = f"stage{stage}-{variant}-{source_part}{source_number}-{name}"
    return {"part": part, "stage": stage, "variant": variant, "entry": entry, "label": label, "args": args,
            "rerun_of": list(rerun_of) if rerun_of else None, "optional": bool(entry.get("optional"))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=PARTS)
    ap.add_argument("--stage", required=True, choices=("1", "2"))
    ap.add_argument("--run-number", type=int, default=1)
    ap.add_argument("--rerun-of", nargs=2, metavar=("PART", "RUN_NUMBER"))
    ap.add_argument("--plan", type=Path, default=PLAN)
    a = ap.parse_args(argv)
    rerun = (a.rerun_of[0], int(a.rerun_of[1])) if a.rerun_of else None
    try:
        run = resolve(a.part, a.stage, a.run_number, rerun_of=rerun, path=a.plan)
    except ValueError as exc:
        ap.error(str(exc))
    print(run["label"])
    print(" ".join(run["args"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
