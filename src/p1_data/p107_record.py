"""P1-07: record a batch's verdicts in the review ledger after reveal (NID clause 6, R-6).

    python -m p1_data.p107_record --batch B01 --mapping <revealed mapping.csv> --commitment <sha256> \
        --verdicts <verdicts.csv> --ledger <ledger.csv> [--ledger ...] --out-dir <dir> \
        --reviewer P3 --approver P4 [--label-column neutral_label] [--candidate-column candidate_id] [--force]

Run only after reveal. Reveal comes after every first-round verdict and any required adjudication has
been recorded (NID clause 6). The steps:

1. The revealed mapping's SHA-256 must equal the commitment posted before review (NID clause 4).
2. ``verdicts.csv`` holds the records collected by neutral label, one row per pair, with the columns
   ``neutral_label, reviewer_verdict, reviewer_reasons, approver_verdict, approver_reasons,
   adjudication_verdict, adjudication_reasons, notes``. Reasons are ``;``-separated R-6 clause 2 codes.
3. R-6 is enforced:
   - verdicts are ``DUPLICATE`` / ``NOT_DUPLICATE`` / ``INCONCLUSIVE``;
   - reason codes come from the fixed list, and ``OTHER`` needs text in ``notes``;
   - an ``INCONCLUSIVE`` verdict or a disagreement needs an adjudication verdict, and adjudication
     fields must stay empty otherwise;
   - an adjudicated ``INCONCLUSIVE`` stays ``INCONCLUSIVE`` (unresolved, R-6 clause 4).
4. The batch must be complete: every label in the mapping has a record, and there are no extra labels.
5. Each pair's ledger row must still be ``PENDING``. Recorded verdicts are never overwritten.

Outputs, in ``--out-dir`` (nothing is written unless every check passes):

* one updated copy of each input ledger (``<name>.<batch>.csv``). The inputs are never modified;
* ``p107_<batch>_records.csv``: the neutral and the candidate ID with every verdict and reason;
* ``p107_<batch>_record_report.json``.

Only the neutral label and candidate-ID columns of the mapping are read. Image IDs come from the ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from p1_data.artifacts import (ArtifactConflict, atomic_write_text, failed_report_path, publish_bytes,
                               say)

VERDICTS = ("DUPLICATE", "NOT_DUPLICATE", "INCONCLUSIVE")
REASON_CODES = frozenset({
    "PIXEL_ALIGNED_NOISE_ONLY", "MASK_OR_OVERLAY_ONLY", "CROP_OR_PAD_ONLY", "INTENSITY_OR_WINDOW_ONLY",
    "ANATOMY_MISALIGNED", "DIFFERENT_INSPIRATION_OR_POSITION", "DEVICE_OR_OBJECT_DIFFERS",
    "LESION_APPEARANCE_DIFFERS", "NOISE_PATTERN_DIFFERS", "INSUFFICIENT_EVIDENCE", "OTHER",
})
VERDICT_COLUMNS = ("neutral_label", "reviewer_verdict", "reviewer_reasons", "approver_verdict",
                   "approver_reasons", "adjudication_verdict", "adjudication_reasons", "notes")
PENDING = "PENDING"
COMPLETE = "COMPLETE"


class RecordRejected(ValueError):
    """The batch cannot be recorded; nothing is written."""


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _csv(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def _reasons(text: str) -> list[str]:
    return [r.strip() for r in text.split(";") if r.strip()]


def final_verdicts(records: pd.DataFrame) -> pd.DataFrame:
    """Check each record against R-6 and add ``needs_adjudication`` and ``final_verdict``."""
    missing = [c for c in VERDICT_COLUMNS if c not in records.columns]
    if missing:
        raise RecordRejected(f"verdicts file is missing columns: {missing}")
    frame = records.loc[:, list(VERDICT_COLUMNS)].astype(str).apply(lambda col: col.str.strip())
    problems: list[str] = []
    if frame.neutral_label.duplicated().any():
        problems.append(f"repeated labels: {sorted(set(frame.neutral_label[frame.neutral_label.duplicated()]))}")
    needs, final = [], []
    for r in frame.itertuples(index=False):
        label = r.neutral_label
        for role in ("reviewer", "approver"):
            if getattr(r, f"{role}_verdict") not in VERDICTS:
                problems.append(f"{label}: {role} verdict {getattr(r, f'{role}_verdict')!r} is not one of {VERDICTS}")
            codes = _reasons(getattr(r, f"{role}_reasons"))
            if not codes:
                problems.append(f"{label}: {role} gave no reason code")
        need = (r.reviewer_verdict != r.approver_verdict) or "INCONCLUSIVE" in (r.reviewer_verdict, r.approver_verdict)
        adjudicated = bool(r.adjudication_verdict or r.adjudication_reasons)
        if need:
            if r.adjudication_verdict not in VERDICTS:
                problems.append(f"{label}: adjudication required (R-6 clause 3) but the verdict is "
                                f"{r.adjudication_verdict!r}")
            elif not _reasons(r.adjudication_reasons):
                problems.append(f"{label}: adjudication gave no reason code")
        elif adjudicated:
            problems.append(f"{label}: adjudication recorded although reviewer and approver agree")
        all_codes = _reasons(r.reviewer_reasons) + _reasons(r.approver_reasons) + _reasons(r.adjudication_reasons)
        unknown = sorted(set(all_codes) - REASON_CODES)
        if unknown:
            problems.append(f"{label}: unknown reason codes {unknown}")
        if "OTHER" in all_codes and not r.notes:
            problems.append(f"{label}: reason OTHER requires written text in notes")
        needs.append(need)
        final.append(r.adjudication_verdict if need else r.reviewer_verdict)
    if problems:
        raise RecordRejected("verdicts rejected: " + "; ".join(problems[:20]))
    frame["needs_adjudication"] = needs
    frame["final_verdict"] = final
    return frame


def join_mapping(records: pd.DataFrame, mapping: pd.DataFrame, *, label_column: str,
                 candidate_column: str) -> pd.DataFrame:
    for column in (label_column, candidate_column):
        if column not in mapping.columns:
            raise RecordRejected(f"mapping has no column {column!r}")
    pairs = mapping[[label_column, candidate_column]].astype(str).apply(lambda col: col.str.strip())
    pairs.columns = ["neutral_label", "candidate_id"]
    if pairs.neutral_label.duplicated().any() or pairs.candidate_id.duplicated().any():
        raise RecordRejected("mapping repeats a neutral label or a candidate ID")
    in_map, in_records = set(pairs.neutral_label), set(records.neutral_label)
    if in_map != in_records:
        raise RecordRejected(f"batch incomplete or mismatched (NID clause 6): labels without records "
                             f"{sorted(in_map - in_records)}, records without a mapped label "
                             f"{sorted(in_records - in_map)}")
    return records.merge(pairs, on="neutral_label", how="left", validate="one_to_one")


def apply_to_ledgers(ledgers: dict[str, pd.DataFrame], records: pd.DataFrame, *, batch: str,
                     reviewer: str, approver: str) -> dict[str, pd.DataFrame]:
    """Return updated copies of the ledgers; every candidate must be in exactly one and still PENDING."""
    owner: dict[str, str] = {}
    for name, ledger in ledgers.items():
        for candidate in ledger.candidate_id.astype(str):
            if candidate in owner:
                raise RecordRejected(f"candidate {candidate} is in more than one ledger")
            owner[candidate] = name
    updated = {name: ledger.copy() for name, ledger in ledgers.items()}
    problems = []
    for r in records.itertuples(index=False):
        name = owner.get(r.candidate_id)
        if name is None:
            problems.append(f"{r.neutral_label}: candidate {r.candidate_id} is in no ledger")
            continue
        ledger = updated[name]
        at = ledger.index[ledger.candidate_id.astype(str).eq(r.candidate_id)][0]
        if str(ledger.at[at, "duplicate_verdict"]) != PENDING:
            problems.append(f"{r.candidate_id}: already recorded as {ledger.at[at, 'duplicate_verdict']}; "
                            "recorded verdicts are never overwritten")
            continue
        detail = (f"{batch} {r.neutral_label}: reviewer {r.reviewer_verdict} ({r.reviewer_reasons}); "
                  f"approver {r.approver_verdict} ({r.approver_reasons})")
        if r.needs_adjudication:
            detail += f"; adjudication {r.adjudication_verdict} ({r.adjudication_reasons})"
        if r.notes:
            detail += f"; notes: {r.notes}"
        previous = str(ledger.at[at, "comments"]) if "comments" in ledger.columns else ""
        ledger.at[at, "duplicate_verdict"] = r.final_verdict
        ledger.at[at, "visual_review_status"] = COMPLETE
        ledger.at[at, "reviewer"] = reviewer
        ledger.at[at, "reviewer_approval"] = approver
        ledger.at[at, "comments"] = f"{previous} | {detail}" if previous and previous != "nan" else detail
    if problems:
        raise RecordRejected("ledger update rejected: " + "; ".join(problems[:20]))
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--commitment", required=True, help="the mapping SHA-256 posted before review")
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--approver", required=True)
    parser.add_argument("--label-column", default="neutral_label")
    parser.add_argument("--candidate-column", default="candidate_id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    report: dict[str, object] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "batch": args.batch,
        "commitment": args.commitment.strip().lower(),
        "inputs": {"verdicts_sha256": sha256_file(args.verdicts),
                   "ledgers": [{"path": p.as_posix(), "sha256": sha256_file(p)} for p in args.ledger]},
    }
    report_path = args.out_dir / f"p107_{args.batch}_record_report.json"
    try:
        mapping_sha = sha256_file(args.mapping)
        report["mapping_sha256"] = mapping_sha
        if mapping_sha != report["commitment"]:
            raise RecordRejected("the revealed mapping does not match the posted commitment (NID clause 4)")
        records = final_verdicts(pd.read_csv(args.verdicts, dtype=str, keep_default_na=False))
        mapping = pd.read_csv(args.mapping, dtype=str, keep_default_na=False)
        records = join_mapping(records, mapping, label_column=args.label_column,
                               candidate_column=args.candidate_column)
        ledgers = {p.name: pd.read_csv(p, dtype=str, keep_default_na=False) for p in args.ledger}
        if len(ledgers) != len(args.ledger):
            raise RecordRejected("two ledgers have the same file name")
        updated = apply_to_ledgers(ledgers, records, batch=args.batch, reviewer=args.reviewer,
                                   approver=args.approver)
    except RecordRejected as exc:
        report["error"] = str(exc)
        failed = failed_report_path(report_path)
        atomic_write_text(failed, json.dumps(report, indent=2) + "\n")
        say(f"not recorded: {exc}; see {failed.as_posix()}", stream=sys.stderr)
        return 1

    columns = ["neutral_label", "candidate_id", *VERDICT_COLUMNS[1:], "needs_adjudication", "final_verdict"]
    outputs = {args.out_dir / f"p107_{args.batch}_records.csv": _csv(records[columns])}
    for path in args.ledger:
        outputs[args.out_dir / f"{path.stem}.{args.batch}.csv"] = _csv(updated[path.name])
    conflicts = [p.as_posix() for p, data in outputs.items()
                 if not args.force and p.exists() and p.read_bytes() != data]
    if conflicts:
        say(f"{', '.join(conflicts)} already exist(s) with different content; refusing to overwrite",
            stream=sys.stderr)
        return 2
    try:
        report["publish"] = {p.name: publish_bytes(p, data, force=args.force) for p, data in outputs.items()}
    except ArtifactConflict as exc:
        say(str(exc), stream=sys.stderr)
        return 2
    report["outputs_sha256"] = {p.name: hashlib.sha256(d).hexdigest() for p, d in outputs.items()}
    report["final_verdicts"] = {k: int(v) for k, v in records.final_verdict.value_counts().sort_index().items()}
    report["adjudicated"] = int(records.needs_adjudication.sum())
    atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    say(json.dumps({k: report[k] for k in ("batch", "final_verdicts", "adjudicated", "publish")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
