"""P1-07 -> C01 v1: apply final duplicate-review outcomes to the C01 v0 manifest.

    python -m p1_data.c01_v1 --v0 <tbx11k_splits_v0.csv> --ledger <ledger.csv> [--ledger ...] \
        --inventory <p107_review_ledger_v0.csv> --inventory <p107_within_split_ledger_v0.csv> \
        --out <tbx11k_splits_v1.csv> --changes <c01_v1_changes.csv> --report <report.json> \
        [--allow-pending-train-only] [--previous <tbx11k_splits_v1.csv>] [--force]

Rules applied (agreed unless marked):

* Verdicts are ``DUPLICATE``, ``NOT_DUPLICATE`` and ``INCONCLUSIVE`` (P1-07 rev 4, R-6 clause 1).
  ``INCONCLUSIVE`` here means *still unresolved after adjudication* (R-6 clause 4).
* ``NOT_DUPLICATE``: no change.
* ``INCONCLUSIVE`` (R-6 clauses 4-5): unresolved pairs that share an image form one connected
  group. If a group spans more than one split, every image in it moves to the earliest split
  among them, in the order train, development, calibration, internal_test. No image of an
  unresolved pair is set to ``excluded_duplicate``. Each move is listed with the reason
  ``"unresolved P1-07 group, kept together"``.
* ``DUPLICATE`` (proposal 13, open point 1, accepted by all four on 2026-12-05): the
  image in the later split is set to ``excluded_duplicate`` with ``dup_of`` = the kept image;
  within one split, the ledger's second image (``image_id_b``) is excluded.
* Pending pairs: an error, unless ``--allow-pending-train-only`` is given and both images are in
  ``train`` (proposal 13, T2: train-only within-split pairs may follow in C01 v1.1).
* A follow-up release (``--previous``, e.g. v1.1 against v1): only previous ``train`` rows may change,
  only to ``excluded_duplicate``; development, calibration and internal_test rows stay byte-for-byte the
  same (proposal 13, T2, P3's condition). The report gives ``frozen_rows_sha256`` for every release.

* Coverage: the ledgers must contain every candidate of the agreed inventory (``--inventory``: the
  committed v0 ledgers, 72 + 88 pairs), with the same image pair, and no other candidate. A missing row
  is an error, never "no change"; deferred train-only pairs must be present as ``PENDING`` (P4, PR #7).

Cases the rules do not cover stop with :class:`NeedsTeamDecision` instead of guessing: an image in
more than one ``DUPLICATE`` pair, or an image shared between a ``DUPLICATE`` pair and any pair
that is not ``NOT_DUPLICATE``.

Validation-first and atomic, like ``make_splits``: nothing is written unless every check passes,
and an existing output with different content is replaced only with ``--force``. This module
reads only the C01 v0 CSV and the review ledgers; it never reads images or the neutral-ID mapping.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.artifacts import (ArtifactConflict, atomic_write_text, environment, failed_report_path,
                               publish_bytes, say)
from p1_data.splits import C01_COLUMNS

SPLIT_ORDER = ("train", "development", "calibration", "internal_test")
FINAL_VERDICTS = frozenset({"DUPLICATE", "NOT_DUPLICATE", "INCONCLUSIVE"})
PENDING = "PENDING"
EXCLUDED = "excluded_duplicate"
MOVE_REASON = "unresolved P1-07 group, kept together"
EXCLUDE_REASON = "confirmed P1-07 duplicate"
DUPLICATE_RULE_STATUS = ("agreed: proposal 13 open point 1, accepted by P1, P2, P3 and P4 (2026-12-05): later "
                         "split excluded; within a split, image_id_b excluded; dup_of = the kept image")
LEDGER_COLUMNS = ("candidate_id", "image_id_a", "split_a", "image_id_b", "split_b", "duplicate_verdict")
CHANGE_COLUMNS = ["image_id", "candidate_ids", "from_split", "to_split", "dup_of", "reason"]
OFFICIAL_ALLOWED = {"train": {"train", "development"}, "val": {"calibration", "internal_test"},
                    "test": {"challenge_test"}}


class ReviewIncomplete(ValueError):
    """Some pairs have no final verdict, so C01 v1 cannot be frozen."""


class NeedsTeamDecision(ValueError):
    """The ledger contains a case the agreed rules do not cover."""


@dataclass
class C01V1Result:
    manifest: pd.DataFrame
    changes: pd.DataFrame
    pending_train_only: list[str] = field(default_factory=list)
    verdict_counts: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- loading


def read_c01(path: str | Path) -> pd.DataFrame:
    """Read a C01 CSV so that unchanged rows serialise back byte-for-byte."""
    return pd.read_csv(path, dtype={"image_id": str, "rel_path": str, "official_split": str,
                                    "split": str, "category": str, "dup_of": object,
                                    "split_version": str, "active_tb_label": "Int8"})


def read_ledger(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def c01_csv_bytes(manifest: pd.DataFrame) -> bytes:
    buffer = io.StringIO()
    manifest.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8")


# --------------------------------------------------------------------------- building


def _rank(split: str) -> int:
    return SPLIT_ORDER.index(split)


def _check_ledger(ledger: pd.DataFrame, split_of: dict[str, str]) -> pd.DataFrame:
    missing = [c for c in LEDGER_COLUMNS if c not in ledger.columns]
    if missing:
        raise ValueError(f"ledger is missing columns: {missing}")
    frame = ledger.loc[:, list(LEDGER_COLUMNS)].astype(str).apply(lambda col: col.str.strip())
    problems: list[str] = []
    if frame.candidate_id.duplicated().any():
        problems.append(f"duplicate candidate_id: {len(set(frame.candidate_id[frame.candidate_id.duplicated()]))} value(s)")
    pairs = [frozenset((a, b)) for a, b in zip(frame.image_id_a, frame.image_id_b)]
    if any(len(p) < 2 for p in pairs):
        problems.append("self-pair (image_id_a == image_id_b)")
    if len(set(pairs)) != len(pairs):
        problems.append("the same unordered pair appears more than once")
    # Rows are named by their ledger data row (1 = first row after the header; blank lines, which
    # read_csv skips, are not counted; several ledger files count on in the order given), never by
    # pair or image ID. File line numbers would drift after a blank line.
    for line, row in enumerate(frame.itertuples(index=False), start=1):
        for side, image, split in (("a", row.image_id_a, row.split_a), ("b", row.image_id_b, row.split_b)):
            if image not in split_of:
                problems.append(f"ledger data row {line}: image_{side} is not in C01 v0")
            elif split_of[image] != split:
                problems.append(f"ledger data row {line}: image_{side} is {split_of[image]} in C01 v0, ledger says {split}")
            elif split not in SPLIT_ORDER:
                problems.append(f"ledger data row {line}: split {split} is outside P1-07 scope")
        if row.split_a in SPLIT_ORDER and row.split_b in SPLIT_ORDER and _rank(row.split_a) > _rank(row.split_b):
            problems.append(f"ledger data row {line}: pair order is not train < development < calibration < internal_test")
        if row.duplicate_verdict not in FINAL_VERDICTS | {PENDING}:
            problems.append(f"ledger data row {line}: unknown verdict {row.duplicate_verdict!r}")
    if problems:
        raise ValueError("ledger rejected (data rows numbered from 1; header and blank lines not counted): "
                         + "; ".join(problems[:20]))
    return frame


def _check_inventory(frame: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Every agreed candidate must be in the ledger with the same pair, and nothing else (P4, PR #7)."""
    missing_cols = [c for c in LEDGER_COLUMNS[:5] if c not in inventory.columns]
    if missing_cols:
        raise ValueError(f"inventory is missing columns: {missing_cols}")
    inv = inventory.loc[:, list(LEDGER_COLUMNS[:5])].astype(str).apply(lambda col: col.str.strip())
    if inv.empty:
        raise ValueError("the candidate inventory is empty")
    if inv.candidate_id.duplicated().any():
        raise ValueError("the candidate inventory repeats a candidate_id")
    expected = {r.candidate_id: (r.image_id_a, r.split_a, r.image_id_b, r.split_b)
                for r in inv.itertuples(index=False)}
    supplied = {r.candidate_id: (r.image_id_a, r.split_a, r.image_id_b, r.split_b)
                for r in frame.itertuples(index=False)}
    extra = sorted(set(supplied) - set(expected))
    if extra:
        raise ValueError(f"{len(extra)} ledger candidate(s) are not in the agreed inventory")
    changed = sorted(c for c in supplied if supplied[c] != expected[c])
    if changed:
        raise ValueError(f"{len(changed)} candidate(s) differ from the inventory pair")
    missing = sorted(set(expected) - set(supplied))
    if missing:
        raise ReviewIncomplete(f"{len(missing)} of {len(expected)} inventory candidate(s) are missing from the "
                               f"ledger; omitted rows are never treated as reviewed. "
                               "Deferred train-only pairs must be present as PENDING.")


def _components(edges: list[tuple[str, str]]) -> list[set[str]]:
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in edges:
        parent[find(a)] = find(b)
    groups: dict[str, set[str]] = {}
    for node in list(parent):
        groups.setdefault(find(node), set()).add(node)
    return list(groups.values())


def apply_review(v0: pd.DataFrame, ledger: pd.DataFrame, *, inventory: pd.DataFrame,
                 allow_pending_train_only: bool = False, split_version: str = "v1") -> C01V1Result:
    """Return C01 v1 and its change list. Raises instead of guessing (see module docstring).

    ``inventory`` is the agreed candidate list (the committed v0 ledgers). The ledger must contain every
    inventory candidate, with the same image pair, and nothing else; a missing row is never read as
    "no change"."""
    if list(v0.columns) != C01_COLUMNS:
        raise ValueError(f"C01 v0 columns differ from {C01_COLUMNS}")
    if not v0.image_id.is_unique:
        raise ValueError("C01 v0 image_id is not unique")
    if v0.split.eq(EXCLUDED).any():
        raise ValueError(f"C01 v0 already has {EXCLUDED} rows; apply_review starts from v0")
    split_of = dict(zip(v0.image_id, v0.split))
    frame = _check_ledger(ledger, split_of)
    _check_inventory(frame, inventory)

    verdict_counts = {k: int(v) for k, v in frame.duplicate_verdict.value_counts().sort_index().items()}
    pending = frame[frame.duplicate_verdict.eq(PENDING)]
    train_only = pending.split_a.eq("train") & pending.split_b.eq("train")
    blocking = pending[~train_only] if allow_pending_train_only else pending
    if len(blocking):
        raise ReviewIncomplete(f"{len(blocking)} pair(s) have no final verdict "
                               "; C01 v1 cannot be frozen")
    pending_train_only = sorted(pending.candidate_id[train_only]) if allow_pending_train_only else []

    dup = frame[frame.duplicate_verdict.eq("DUPLICATE")]
    other = frame[~frame.duplicate_verdict.isin(["DUPLICATE", "NOT_DUPLICATE"])]
    dup_images = pd.concat([dup.image_id_a, dup.image_id_b])
    if dup_images.duplicated().any():
        raise NeedsTeamDecision("an image is in more than one DUPLICATE pair (a duplicate chain); "
                                "the agreed rule covers single pairs only")
    shared = set(dup_images) & (set(other.image_id_a) | set(other.image_id_b))
    if shared:
        raise NeedsTeamDecision(f"{len(shared)} image(s) are in both a DUPLICATE pair and an unresolved or "
                                "pending pair; R-6 does not say which rule wins")

    v1 = v0.copy()
    v1["dup_of"] = v1["dup_of"].astype(object)
    row = {image: i for i, image in enumerate(v1.image_id)}
    changes: list[dict[str, object]] = []

    unresolved = frame[frame.duplicate_verdict.eq("INCONCLUSIVE")]
    members: dict[str, list[str]] = {}
    for r in unresolved.itertuples(index=False):
        for image in (r.image_id_a, r.image_id_b):
            members.setdefault(image, []).append(r.candidate_id)
    for group in _components(list(zip(unresolved.image_id_a, unresolved.image_id_b))):
        target = min((split_of[i] for i in group), key=_rank)
        for image in sorted(group):
            if split_of[image] != target:
                v1.iat[row[image], v1.columns.get_loc("split")] = target
                changes.append({"image_id": image, "candidate_ids": ";".join(sorted(members[image])),
                                "from_split": split_of[image], "to_split": target, "dup_of": None,
                                "reason": MOVE_REASON})

    for r in dup.itertuples(index=False):
        excluded, kept = r.image_id_b, r.image_id_a  # pair order: split_a <= split_b (checked)
        v1.iat[row[excluded], v1.columns.get_loc("split")] = EXCLUDED
        v1.iat[row[excluded], v1.columns.get_loc("dup_of")] = kept
        changes.append({"image_id": excluded, "candidate_ids": r.candidate_id,
                        "from_split": split_of[excluded], "to_split": EXCLUDED, "dup_of": kept,
                        "reason": EXCLUDE_REASON})

    v1["split_version"] = split_version
    change_frame = pd.DataFrame(changes, columns=CHANGE_COLUMNS).sort_values("image_id").reset_index(drop=True)
    return C01V1Result(v1, change_frame, pending_train_only, verdict_counts)


# --------------------------------------------------------------------------- validation


def validate_v1(v1: pd.DataFrame, v0: pd.DataFrame, changes: pd.DataFrame) -> dict[str, object]:
    """Check that v1 differs from v0 exactly by the listed changes, each allowed by the rules."""
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    check("columns equal C01 v0", list(v1.columns) == list(v0.columns) == C01_COLUMNS)
    same_ids = list(v1.image_id) == list(v0.image_id)
    check("same images in the same order as v0", same_ids)
    check("image_id unique", v1.image_id.is_unique)
    check("split_version is one value and differs from v0",
          v1.split_version.nunique() == 1 and set(v1.split_version) != set(v0.split_version),
          sorted(set(v1.split_version)))
    if not same_ids:
        return {"checks": checks, "all_pass": False}

    listed = dict(zip(changes.image_id, changes.itertuples(index=False)))
    check("each image changed at most once", changes.image_id.is_unique)
    frozen = [c for c in C01_COLUMNS if c not in ("split", "dup_of", "split_version")]
    altered = [c for c in frozen
               if not v0[c].reset_index(drop=True).equals(v1[c].reset_index(drop=True))]
    check("columns other than split, dup_of and split_version unchanged", not altered, altered)

    differs = sorted(i for i, a, b, da, db in zip(v0.image_id, v0.split, v1.split, v0.dup_of, v1.dup_of)
                     if a != b or (pd.notna(da) or pd.notna(db)) and da != db)
    check("v1 differs from v0 exactly on the listed images", differs == sorted(listed),
          {"unlisted": len(set(differs) - set(listed)),
           "listed_but_unchanged": len(set(listed) - set(differs))})

    split_v1 = dict(zip(v1.image_id, v1.split))
    split_v0 = dict(zip(v0.image_id, v0.split))
    bad = []
    for image, change in listed.items():
        if change.from_split != split_v0.get(image) or change.to_split != split_v1.get(image):
            bad.append(image)
        elif change.reason == MOVE_REASON:
            if change.to_split not in SPLIT_ORDER or _rank(change.to_split) >= _rank(change.from_split):
                bad.append(image)
        elif change.reason == EXCLUDE_REASON:
            kept = change.dup_of
            if change.to_split != EXCLUDED or kept not in split_v1 or split_v1[kept] == EXCLUDED:
                bad.append(image)
        else:
            bad.append(image)
    check("every change matches v0/v1 and an allowed rule (moves go to an earlier split; "
          "an excluded image points at a kept image)", not bad, {"count": len(bad)} if bad else None)

    excluded = v1[v1.split.eq(EXCLUDED)]
    check("dup_of is set exactly on excluded_duplicate rows",
          excluded.dup_of.notna().all() and v1[v1.split.ne(EXCLUDED)].dup_of.isna().all())
    moved = {i for i, c in listed.items() if c.reason == MOVE_REASON}
    leak = [i for i, o, s in zip(v1.image_id, v1.official_split, v1.split)
            if s != EXCLUDED and i not in moved and s not in OFFICIAL_ALLOWED.get(o, set())]
    check("no cross-official-split placement except listed R-6 moves", not leak, {"count": len(leak)} if leak else None)

    sizes = {k: int(v) for k, v in v1.split.value_counts().sort_index().items()}
    return {"split_sizes": sizes, "n_changes": int(len(changes)),
            "n_moved": len(moved), "n_excluded": int(len(excluded)),
            "checks": checks, "all_pass": all(c["pass"] for c in checks)}


FROZEN_SPLITS = ("development", "calibration", "internal_test")


def frozen_rows_sha256(manifest: pd.DataFrame) -> str:
    """SHA-256 of the development, calibration and internal_test rows, without ``split_version``.

    Equal values mean those rows are byte-for-byte the same in two releases."""
    rows = manifest[manifest.split.isin(FROZEN_SPLITS)].drop(columns="split_version")
    return hashlib.sha256(c01_csv_bytes(rows.reset_index(drop=True))).hexdigest()


def compare_releases(previous: pd.DataFrame, current: pd.DataFrame) -> dict[str, object]:
    """Check a follow-up release (e.g. v1.1) against the previous one (proposal 13, T2).

    Allowed: only ``train`` rows of the previous release change, and only by becoming
    ``excluded_duplicate``. Development, calibration and internal_test rows stay byte-for-byte
    the same (except ``split_version``), and earlier exclusions stay as they were."""
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    same_ids = list(previous.image_id) == list(current.image_id)
    check("release: same images in the same order as the previous release", same_ids)
    check("release: split_version differs from the previous release",
          set(previous.split_version).isdisjoint(set(current.split_version)),
          {"previous": sorted(set(previous.split_version)), "current": sorted(set(current.split_version))})
    if not same_ids:
        return {"checks": checks, "all_pass": False}

    before, after = previous.split.tolist(), current.split.tolist()
    changed = [i for i, a, b in zip(previous.image_id, before, after) if a != b]
    bad = [i for i, a, b in zip(previous.image_id, before, after) if a != b and (a != "train" or b != EXCLUDED)]
    check("release: only previous train rows change, and only to excluded_duplicate", not bad, {"count": len(bad)} if bad else None)
    prev_dup = dict(zip(previous.image_id, previous.dup_of))
    cur_dup = dict(zip(current.image_id, current.dup_of))
    kept = [i for i, s in zip(previous.image_id, before)
            if s == EXCLUDED and not (cur_dup[i] == prev_dup[i])]
    check("release: earlier exclusions unchanged (same dup_of)", not kept, {"count": len(kept)} if kept else None)
    old, new = frozen_rows_sha256(previous), frozen_rows_sha256(current)
    check("release: development, calibration and internal_test rows byte-for-byte unchanged",
          old == new, {"previous": old, "current": new})
    return {"n_changed_since_previous": len(changed), "frozen_rows_sha256": new,
            "checks": checks, "all_pass": all(c["pass"] for c in checks)}


# --------------------------------------------------------------------------- CLI


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--v0", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, action="append", required=True,
                        help="a P1-07 review ledger CSV; repeat for several ledgers")
    parser.add_argument("--inventory", type=Path, action="append", required=True,
                        help="the agreed candidate inventory (the committed v0 ledgers); repeat for each")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--changes", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--split-version", default="v1")
    parser.add_argument("--allow-pending-train-only", action="store_true")
    parser.add_argument("--previous", type=Path,
                        help="the previous C01 release (e.g. v1 when building v1.1); its development, "
                             "calibration and internal_test rows must stay byte-for-byte the same")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    v0 = read_c01(args.v0)
    ledger = pd.concat([read_ledger(p) for p in args.ledger], ignore_index=True)
    inventory = pd.concat([read_ledger(p) for p in args.inventory], ignore_index=True)
    report: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {"v0": {"path": args.v0.as_posix(), "sha256": _sha256(args.v0)},
                   "ledgers": [{"path": p.as_posix(), "sha256": _sha256(p)} for p in args.ledger],
                   "inventory": [{"path": p.as_posix(), "sha256": _sha256(p)} for p in args.inventory],
                   "inventory_candidates": int(len(inventory))},
        "rules": {"unresolved": f"R-6 clause 5: connected groups to the earliest split; reason {MOVE_REASON!r}",
                  "duplicate": DUPLICATE_RULE_STATUS,
                  "allow_pending_train_only": args.allow_pending_train_only},
    }
    try:
        result = apply_review(v0, ledger, inventory=inventory,
                              allow_pending_train_only=args.allow_pending_train_only,
                              split_version=args.split_version)
    except (ReviewIncomplete, NeedsTeamDecision, ValueError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        failed = failed_report_path(args.report)
        atomic_write_text(failed, json.dumps(report, indent=2) + "\n")
        say(f"not built: {report['error']}; see {failed.as_posix()}", stream=sys.stderr)
        return 1

    report.update(validate_v1(result.manifest, v0, result.changes))
    report["frozen_rows_sha256"] = frozen_rows_sha256(result.manifest)
    if args.previous is not None:
        release = compare_releases(read_c01(args.previous), result.manifest)
        report["previous"] = {"path": args.previous.as_posix(), "sha256": _sha256(args.previous),
                              "n_changed_since_previous": release.get("n_changed_since_previous")}
        report["checks"] = report["checks"] + release["checks"]
        report["all_pass"] = report["all_pass"] and release["all_pass"]
    report["verdict_counts"] = result.verdict_counts
    report["pending_train_only"] = len(result.pending_train_only)
    report["reproducibility"] = environment()
    data = c01_csv_bytes(result.manifest)
    changes = c01_csv_bytes(result.changes) if len(result.changes) else (",".join(CHANGE_COLUMNS) + "\n").encode()
    report["sha256"] = hashlib.sha256(data).hexdigest()
    report["changes_sha256"] = hashlib.sha256(changes).hexdigest()

    for item in report["checks"]:
        say(("PASS " if item["pass"] else "FAIL ") + item["check"])
    if not report["all_pass"]:
        report["publish"] = "not published: validation failed"
        failed = failed_report_path(args.report)
        atomic_write_text(failed, json.dumps(report, indent=2) + "\n")
        say(f"validation failed; nothing published; see {failed.as_posix()}", stream=sys.stderr)
        return 1
    conflicts = [p.as_posix() for p, d in ((args.out, data), (args.changes, changes))
                 if not args.force and p.exists() and p.read_bytes() != d]
    if conflicts:  # refuse before writing either file, so the pair is never half-published
        say(f"{', '.join(conflicts)} already exist(s) with different content; refusing to overwrite "
            "(pass --force to replace)", stream=sys.stderr)
        return 2
    try:
        report["publish"] = {"manifest": publish_bytes(args.out, data, force=args.force),
                             "changes": publish_bytes(args.changes, changes, force=args.force)}
    except ArtifactConflict as exc:
        say(str(exc), stream=sys.stderr)
        return 2
    atomic_write_text(args.report, json.dumps(report, indent=2, default=str) + "\n")
    say(json.dumps({k: report[k] for k in ("split_sizes", "n_moved", "n_excluded", "sha256", "publish")},
                   indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
