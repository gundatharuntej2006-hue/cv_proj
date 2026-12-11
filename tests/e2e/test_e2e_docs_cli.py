"""The commands the user docs print, checked against the real CLIs (no data is read).

Docs: docs/p1_c01_v1_build.md, docs/p3_kaggle_runbook.md and, when present, the Kaggle parts COMMON.md.
Every ``python -m <module> [subcommand] --flag ...`` in them must name a module that starts, and every
flag it shows must be one that module's ``--help`` lists. The three-part plan resolves for every
PART x STAGE x Stage 1 variant into trainer flags that ``p3_det.train.run`` accepts, and matches the
runbook's assignment table (section 7.3).
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_helpers import REPO, cli, ok  # noqa: E402

COMMON = Path(r"D:\tb-prep-overnight\kaggle_parts\out\COMMON.md")
DOCS = [REPO / "docs/p1_c01_v1_build.md", REPO / "docs/p3_kaggle_runbook.md"] + ([COMMON] if COMMON.is_file() else [])
COMMAND = re.compile(r"(?:python|py -3) -m ([a-z0-9_]+(?:\.[a-z0-9_]+)+)([^`\n]*)")
SUBCOMMANDS = {"p1_data.release": ("build", "verify", "notes"), "p1_data.handoff": ("verify",),
               "p3_det.select_size": ("compare", "criterion"), "p3_ops.kaggle_deps": ("build",)}


def doc_commands() -> list[tuple[str, str, str, tuple[str, ...]]]:
    """(doc name, module, subcommand, flags) for every documented command; continuation lines joined."""
    found = []
    for doc in DOCS:
        text = re.sub(r"\\\n\s*", " ", doc.read_text(encoding="utf-8"))
        for module, rest in COMMAND.findall(text):
            words = rest.split()
            sub = words[0] if words and words[0] in SUBCOMMANDS.get(module, ()) else ""
            flags = tuple(sorted(set(re.findall(r"(?<![\w-])--[a-z0-9][a-z0-9-]*", rest))))
            found.append((doc.name, module, sub, flags))
    return sorted(set(found))


@lru_cache(maxsize=None)
def help_text(module: str, sub: str) -> str:
    return ok(cli("-m", module, *([sub] if sub else []), "--help", timeout=300))


COMMANDS = doc_commands()


def test_the_docs_show_the_commands_this_check_expects():
    modules = {m for _, m, _, _ in COMMANDS}
    assert {"p1_data.release_v1", "p1_data.handoff", "p1_data.release", "p3_ops.kaggle_bundle"} <= modules
    if COMMON.is_file():                             # these two are documented only in the Kaggle COMMON.md
        assert {"p3_det.compare_preprocessing", "p3_det.select_size"} <= modules


@pytest.mark.parametrize("doc, module, sub, flags", COMMANDS, ids=[f"{d}:{m} {s}".strip() for d, m, s, _ in COMMANDS])
def test_every_documented_command_and_flag_exists(doc, module, sub, flags):
    text = help_text(module, sub)
    assert "usage:" in text, f"`python -m {module} {sub} --help` printed no usage (did it run instead?)"
    missing = [f for f in flags if not re.search(rf"(?<![\w-]){re.escape(f)}(?![\w-])", text)]
    assert not missing, f"{doc}: `python -m {module} {sub}` has no {missing}"


# --- the three-part plan, every PART x STAGE --------------------------------------------------------------

PLAN = REPO / "src/p3_det/configs/kaggle_plan.json"
RUNBOOK_TABLE = {   # docs/p3_kaggle_runbook.md section 7.3, as (stage, variant) -> part -> arm names in order
    ("1", "all_arms"): {"A": ["baseline", "lung0.10-on"], "B": ["full-on"], "C": ["lung0.10-off", "replicate"]},
    ("1", "no_crop_arms"): {"A": ["baseline"], "B": ["full-on"], "C": ["replicate"]},
    ("1", "baseline_only"): {"A": ["baseline"], "B": [], "C": ["replicate"]},
    ("2", "finals"): {"A": [], "B": ["final640"], "C": ["final512"]},
}


def _arm_name(args: list[str]) -> str:
    flags = dict(zip(args[::2], args[1::2]))
    if "--ablation-view" not in flags:
        return "final" + ("640" if flags["--config"].endswith("640.yaml") else "512")
    if "--replicate" in flags:
        return "replicate"
    if flags["--ablation-view"] == "full":
        return "baseline" if flags["--ablation-clahe"] == "off" else "full-on"
    return f"lung{flags['--ablation-margin']}-{flags['--ablation-clahe']}"


def _resolve_all(plan_path: Path, stage: str, part: str) -> list[list[str]]:
    """Every run of one part in one stage, through the CLI the coordinator uses."""
    runs, number = [], 1
    while True:
        proc = cli("-m", "p3_det.kaggle_plan", "--part", part, "--stage", stage, "--run-number", str(number),
                   "--plan", str(plan_path), timeout=120)
        if proc.returncode != 0:
            assert f"Part {part} has {number - 1} run(s)" in proc.stderr, proc.stderr[-800:]
            return runs
        label, args = proc.stdout.strip().splitlines()
        assert label.startswith(f"stage{stage}-")
        runs.append(args.split())
        number += 1


@pytest.fixture(scope="module")
def trainer_help() -> str:
    return help_text("p3_det.train.run", "")


@pytest.mark.parametrize("stage, variant", list(RUNBOOK_TABLE))
def test_plan_resolves_every_part_into_trainer_flags_that_match_the_runbook(tmp_path, trainer_help, stage, variant):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["stage1_variant"] == "no_crop_arms"    # the team's recorded choice (docs/team_decisions_2026-12-11.md)
    if stage == "1":
        plan["stage1_variant"] = variant
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    for part, expected in RUNBOOK_TABLE[(stage, variant)].items():
        runs = _resolve_all(path, stage, part)
        assert [_arm_name(a) for a in runs] == expected, (part, runs)
        for args in runs:
            assert args[args.index("--part") + 1] == part
            for flag in (a for a in args if a.startswith("--")):
                assert re.search(rf"(?<![\w-]){flag}(?![\w-])", trainer_help), flag
            config = args[args.index("--config") + 1]
            assert (REPO / "src/p3_det/configs" / config).is_file() or Path(config).is_file(), config


def test_stage1_refuses_until_the_variant_is_recorded(tmp_path):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    plan["stage1_variant"] = None
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    proc = cli("-m", "p3_det.kaggle_plan", "--part", "A", "--stage", "1", "--plan", str(path), timeout=120)
    assert proc.returncode == 2 and "not recorded the Stage 1 variant" in proc.stderr


def test_the_committed_plan_runs_the_recorded_stage1_arms():
    out = ok(cli("-m", "p3_det.kaggle_plan", "--part", "A", "--stage", "1", timeout=120))
    assert out.splitlines()[0] == "stage1-no_crop_arms-A1-baseline"


def test_spare_rerun_only_from_part_a_in_stage_2():
    out = ok(cli("-m", "p3_det.kaggle_plan", "--part", "A", "--stage", "2", "--rerun-of", "B", "1", timeout=120))
    assert "--rerun-of B1" in out and "dfine_640.yaml" in out
    for part, stage in (("B", "2"), ("A", "1")):
        proc = cli("-m", "p3_det.kaggle_plan", "--part", part, "--stage", stage, "--rerun-of", "C", "1", timeout=120)
        assert proc.returncode == 2
