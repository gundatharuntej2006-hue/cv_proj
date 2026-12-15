"""No-Test-Tuning Gate: Governance enforcement, decisions validation, and sealed-data token issuance.

A sealed-split token is issued only when:
  * every decision D01-D24 exists once, matches the C16 schema, is locked with a 40-hex
    commit, a reviewer and existing evidence, and uses only its allowed data (non-empty);
  * D24 carries the record fields from docs/p3_detector_preprocessing_protocol.md
    ("Proposed registry and gate change") and D14 holds full SHA-256 values that match the
    P2 registry and any model file present on disk;
  * the sealed-run prerequisite record (docs/p4_sealed_prerequisites.md) validates against the
    C01 file passed in, the C01 SHA-256 matches that record (split SHA check) and the record's
    own SHA-256 matches the reviewed value.

Tokens are created exclusively (temp file hard-linked into place; an existing token is never
replaced, even by a concurrent unlock). Every issued token is appended to the tracked
docs/p4_gate_audit.md (read by the P3 checks H2/H4) and to an untracked JSON-lines file next to
the tokens. There is no opt-out. Both audit lines are written and synced before the token is
created, so a token never exists without its audit; an audit line whose token was never created
(a crash in between) still refuses a reissue.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tbcore.guard import AUDIT_FIELDS, AUDIT_NAME  # shared with the guard, which checks the audit
from tbcore.hashing import file_sha256
from tbcore.paths import get_contracts_dir, get_decisions_dir, get_repo_root, resolve_path
from tbcore.schemas import DecisionRecord
from tbcore.validators import validate_c16_decision
from tbcore.version import compute_decisions_hash, get_full_git_sha
from p4_eval.sealed_prereq import (
    SUPPORTED_SPLITS, SealedPrerequisiteError, build_exclusions_record, validate_exclusions_record,
)

DECISION_IDS = [f"D{i:02d}" for i in range(1, 25)]
SEALED_TARGETS = ("internal_test", "challenge_test", "external_test", "ood_eval")
TRACKED_AUDIT = "docs/p4_gate_audit.md"
C16_SCHEMA = "schemas/c16_decision.schema.json"

ALLOWED_DATA_USED = {
    "D01": ["none"],
    "D02": ["images_only_all_splits"],
    "D03": ["development", "none"],
    "D04": ["none"],
    "D05": ["none"],
    "D06": ["images_only_all_splits"],
    "D07": ["development"],
    "D08": ["train", "development"],
    "D09": ["train", "development"],
    "D10": ["train", "development"],
    "D11": ["train", "development"],
    "D12": ["train", "development"],
    "D13": ["train", "development"],
    "D14": ["none"],
    "D15": ["none"],
    "D16": ["train", "development"],
    "D17": ["train", "development"],
    "D18": ["development"],
    "D19": ["development"],
    "D20": ["none"],
    "D21": ["none"],
    "D22": ["development"],
    "D23": ["calibration"],
    "D24": ["train", "development"],
}

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
D24_BASELINE_ARM = {"view": "full", "margin": None, "clahe": False}


class GateValidationError(Exception):
    """Raised when gate preconditions or decision locks fail."""
    pass


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _arm_errors(arm, label: str) -> List[str]:
    if not isinstance(arm, dict):
        return [f"{label} must be an object with view, margin and clahe"]
    errors = []
    view, margin = arm.get("view"), arm.get("margin")
    if view not in ("full", "lung"):
        errors.append(f"{label}.view must be 'full' or 'lung'")
    if not isinstance(arm.get("clahe"), bool):
        errors.append(f"{label}.clahe must be true or false")
    if "margin" not in arm:
        errors.append(f"{label}.margin is required (null for the full view)")
    elif view == "full" and margin is not None:
        errors.append(f"{label}.margin must be null for the full view")
    elif view == "lung" and (isinstance(margin, bool) or not isinstance(margin, (int, float))
                             or margin < 0):
        errors.append(f"{label}.margin must be a number >= 0 for the lung view")
    return errors


def d24_record_errors(rec: DecisionRecord) -> List[str]:
    """D24 record rules (protocol lines 31-46); the C16 schemas apply the same rules to locked D24."""
    v = rec.value if isinstance(rec.value, dict) else {}
    errors = []
    if rec.owner != "p3":
        errors.append("owner must be p3")
    if v.get("evidence_split") != "development":
        errors.append("value.evidence_split must be 'development'")
    selected = {k: v.get(k) for k in ("view", "margin", "clahe") if k in v}
    errors += _arm_errors(selected, "value")
    arms = v.get("approved_arms")
    if not isinstance(arms, list) or not arms:
        errors.append("value.approved_arms must be a non-empty list")
    else:
        for i, arm in enumerate(arms):
            errors += _arm_errors(arm, f"value.approved_arms[{i}]")
        if D24_BASELINE_ARM not in arms:
            errors.append("value.approved_arms must retain the full-image CLAHE-off baseline")
        if selected not in arms:
            errors.append("the selected view/margin/clahe is not one of value.approved_arms")
    if not isinstance(v.get("protocol_commit"), str) or not _HEX40.fullmatch(v["protocol_commit"]):
        errors.append("value.protocol_commit must be a 40-hex commit")
    if not isinstance(v.get("p1_release"), str) or not v["p1_release"].strip():
        errors.append("value.p1_release must name the P1 release")
    digests = v.get("input_digests")
    if not isinstance(digests, dict) or not digests or not all(
            isinstance(d, str) and _HEX64.fullmatch(d) for d in digests.values()):
        errors.append("value.input_digests must map each input to a 64-hex SHA-256")
    d21 = v.get("d21_settings")
    if not isinstance(d21, dict) or not (
            _is_int(d21.get("bootstrap_replicates")) and d21["bootstrap_replicates"] >= 1
            and _is_int(d21.get("master_seed"))
            and isinstance(d21.get("analysis_id"), str) and d21["analysis_id"].strip()):
        errors.append("value.d21_settings needs bootstrap_replicates, master_seed and analysis_id")
    for key in ("comparison_artifacts", "runtime_interface_evidence"):
        refs = v.get(key)
        if not isinstance(refs, list) or not refs or not all(isinstance(r, str) and r for r in refs):
            errors.append(f"value.{key} must be a non-empty list of evidence paths")
        elif any(r not in rec.evidence for r in refs):
            errors.append(f"every value.{key} entry must also be listed in evidence")
    return errors


D24_D21_KEYS = (("bootstrap_replicates", "bootstrap_replicates"), ("master_seed", "seed"),
                ("analysis_id", "bootstrap_analysis_id"))   # D24 d21_settings key, D21 value key


def d24_d21_errors(d24: DecisionRecord, d21: DecisionRecord) -> List[str]:
    """D24's d21_settings must repeat the locked D21 bootstrap settings (B, master seed, analysis ID)."""
    settings = d24.value.get("d21_settings") if isinstance(d24.value, dict) else None
    d21_value = d21.value if isinstance(d21.value, dict) else {}
    if not isinstance(settings, dict):
        return []   # d24_record_errors already reports the missing settings
    return [f"value.d21_settings.{k} is {settings.get(k)!r} but D21 value.{d21_key} is "
            f"{d21_value.get(d21_key)!r}"
            for k, d21_key in D24_D21_KEYS if settings.get(k) != d21_value.get(d21_key)]


def d03_no_crop_errors(d03: DecisionRecord, d24: Optional[DecisionRecord]) -> List[str]:
    """Allow an unused D03 only for a locked, entirely full-image D24 study."""
    unused = d03.value.get("status") == "not_used_in_v1"
    if "none" not in d03.data_used and not unused:
        return []

    errors = []
    reason = d03.value.get("reason")
    if (d03.data_used != ["none"] or not unused
            or "ranges" not in d03.value or d03.value["ranges"] is not None
            or not isinstance(reason, str) or not reason.strip()):
        errors.append("D03 no-crop record requires data_used=['none'], status='not_used_in_v1', "
                      "null ranges and a reason")

    settings = d24.value if d24 is not None else {}
    arms = settings.get("approved_arms")
    if (d24 is None or not d24.locked or settings.get("view") != "full"
            or not isinstance(arms, list) or not arms
            or any(not isinstance(arm, dict) or arm.get("view") != "full" for arm in arms)):
        errors.append("D03 no-crop record requires a locked D24 with only full-image arms")
    return errors


def _registry_entries(evidence_root: Path, rec: DecisionRecord) -> Dict[str, dict]:
    """model_id -> P2 registry entry, from D14's JSON evidence files that exist."""
    entries: Dict[str, dict] = {}
    for reference in rec.evidence:
        path = (evidence_root / reference.split("#", 1)[0]).resolve()
        if path.suffix != ".json" or not path.is_file():
            continue
        try:
            models = json.loads(path.read_text(encoding="utf-8")).get("models", [])
        except (OSError, ValueError, AttributeError):
            continue
        for m in models if isinstance(models, list) else []:
            if isinstance(m, dict) and isinstance(m.get("model_id"), str):
                entries[m["model_id"]] = m
    return entries


def d14_registry_errors(rec: DecisionRecord, evidence_root: Path) -> List[str]:
    """D14 must hold full SHA-256 values that agree with the P2 registry and model files."""
    errors = []
    if not isinstance(rec.value, dict) or not rec.value:
        return ["value must map each frozen model_id to its SHA-256"]
    for model_id, digest in rec.value.items():
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            errors.append(f"{model_id}: placeholder or truncated hash (need 64 lowercase hex)")
    registry = _registry_entries(evidence_root, rec)
    for model_id, digest in rec.value.items():
        entry = registry.get(model_id)
        if entry is None:
            continue
        if entry.get("weight_sha256") != digest:
            errors.append(f"{model_id}: P2 registry weight_sha256 differs from D14")
        weight = entry.get("weight_path")
        if isinstance(weight, str) and weight:
            path = Path(weight) if Path(weight).is_absolute() else evidence_root / weight
            if path.is_file() and file_sha256(path) != digest:
                errors.append(f"{model_id}: model file SHA-256 does not match D14")
    return errors


def _c16_schema_errors(data: dict) -> List[str]:
    import jsonschema
    schema = json.loads((get_contracts_dir() / C16_SCHEMA).read_text(encoding="utf-8"))
    validator = jsonschema.Draft7Validator(schema, format_checker=jsonschema.FormatChecker())
    return [f"schema: {'/'.join(map(str, e.absolute_path)) or '<record>'}: {e.message}"
            for e in sorted(validator.iter_errors(data), key=lambda e: list(map(str, e.absolute_path)))]


def decision_record_errors(d_id: str, name: str, data: dict, evidence_root: Path) -> Tuple[Optional[DecisionRecord], List[str]]:
    """The gate's checks for one decision record: (record or None if unreadable, error messages).

    An empty list means the record is locked, reviewed, evidenced and within its data_used rules.
    """
    invalid = []
    try:
        rec = validate_c16_decision(data)
    except Exception as e:
        return None, [f"{d_id} ({name}): {e}"]
    invalid += [f"{d_id} ({name}) {msg}" for msg in _c16_schema_errors(data)]

    if not rec.locked:
        invalid.append(f"{d_id} ({name}) is not locked (locked=false)")
    if rec.locked and not rec.locked_at:
        invalid.append(f"{d_id} ({name}) has no locked_at timestamp")
    if not rec.git_sha or not _HEX40.fullmatch(rec.git_sha):
        invalid.append(f"{d_id} ({name}) has missing or placeholder git_sha")
    if not rec.reviewed_by:
        invalid.append(f"{d_id} ({name}) has no reviewer")
    if not rec.evidence:
        invalid.append(f"{d_id} ({name}) has no evidence")
    for reference in rec.evidence:
        path = (evidence_root / reference.split("#", 1)[0]).resolve()
        if not path.is_relative_to(evidence_root.resolve()) or not path.is_file():
            invalid.append(f"{d_id} ({name}) cites missing evidence: {reference}")

    # Verify allowed data_used
    expected_data = ALLOWED_DATA_USED.get(d_id, [])
    if not rec.data_used:
        invalid.append(f"{d_id} ({name}) has empty data_used; allowed: {expected_data}")
    for du in rec.data_used:
        if du not in expected_data:
            invalid.append(
                f"{d_id} uses '{du}' which violates governance; allowed: {expected_data}"
            )

    if d_id == "D24":
        invalid += [f"D24 ({name}) {msg}" for msg in d24_record_errors(rec)]
    if d_id == "D14":
        invalid += [f"D14 ({name}) {msg}" for msg in d14_registry_errors(rec, evidence_root)]
    return rec, invalid


def check_all_decisions(dec_dir: Optional[Path] = None) -> Dict[str, DecisionRecord]:
    """
    Validates all 24 decision files (D01-D24) against the C16 schema, locks, provenance,
    evidence, allowed data_used rules and the D14/D24 record rules before sealed-data access.
    """
    custom_dec_dir = dec_dir is not None
    if dec_dir is None:
        dec_dir = get_decisions_dir()

    decisions: Dict[str, DecisionRecord] = {}
    missing = []
    invalid = []
    evidence_root = dec_dir.parent if custom_dec_dir else get_repo_root()

    # Read each file once so duplicate IDs cannot silently shadow one another.
    by_id: Dict[str, list[tuple[Path, dict]]] = {}
    for jf in sorted(dec_dir.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            by_id.setdefault(data["decision_id"], []).append((jf, data))
        except (OSError, ValueError, KeyError, TypeError) as e:
            invalid.append(f"{jf.name}: unreadable decision record: {e}")

    for d_id in DECISION_IDS:
        matches = by_id.get(d_id, [])
        if not matches:
            missing.append(d_id)
            continue
        if len(matches) != 1:
            invalid.append(f"{d_id}: duplicate records: {', '.join(p.name for p, _ in matches)}")
            continue

        jf, data = matches[0]
        rec, errors = decision_record_errors(d_id, jf.name, data, evidence_root)
        invalid += errors
        if rec is not None:
            decisions[d_id] = rec

    if "D03" in decisions:
        invalid += d03_no_crop_errors(decisions["D03"], decisions.get("D24"))
    if "D21" in decisions and "D24" in decisions:
        invalid += [f"D24 {msg}" for msg in d24_d21_errors(decisions["D24"], decisions["D21"])]
    if missing:
        invalid.append(f"Missing decision files for: {', '.join(missing)}")
    if invalid:
        raise GateValidationError(f"Invalid decision files:\n" + "\n".join(invalid))

    return decisions


def verify_gate_prerequisites(split_name: str, c01_path: Path, exclusions_path: Path,
                              exclusions_sha256: str, dec_dir: Optional[Path] = None) -> dict:
    """Verifies decisions D01-D24, then the sealed prerequisite record and the C01 split SHA.

    Returns a summary (SHA-256s, counts, decisions digest); raises ``GateValidationError``.
    """
    decisions = check_all_decisions(dec_dir)
    try:
        summary = validate_exclusions_record(exclusions_path, c01_path, split_name,
                                             exclusions_sha256)
    except SealedPrerequisiteError as e:
        raise GateValidationError(f"Sealed-run prerequisites not met: {e}") from e
    summary["n_decisions"] = len(decisions)
    summary["decisions_hash"] = compute_decisions_hash(dec_dir or get_decisions_dir())
    return summary


def _create_json_exclusive(path: Path, data: dict) -> None:
    """Write ``data`` to a temp file, then hard-link it to ``path``; refuse if ``path`` exists.

    ``os.link`` fails if the target exists, so of two concurrent issuers only one creates the
    token and the other gets GateValidationError; the content is complete when it appears.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError as e:
            raise GateValidationError(
                f"A token for '{data.get('split')}' already exists at {path}; "
                "reissuing would overwrite the single-use record.") from e
    finally:
        if tmp.exists():
            tmp.unlink()


def _audit_has_split(audit_path: Path, split_name: str) -> bool:
    """True if the JSON-lines audit records a token for ``split_name``; an unreadable audit refuses."""
    if not audit_path.exists():
        return False
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as e:
            raise GateValidationError(f"{audit_path} has an unreadable line; refusing to issue") from e
        if not isinstance(entry, dict) or entry.get("split") == split_name:
            return True
    return False


def issue_token(split_name: str, out_dir: Optional[Path] = None, *,
                c01_path: Optional[Path] = None, exclusions_path: Optional[Path] = None,
                exclusions_sha256: Optional[str] = None, dec_dir: Optional[Path] = None) -> Path:
    """
    Validates all governance gates and issues a single-use unlock token for sealed data.
    """
    if split_name not in SEALED_TARGETS:
        raise GateValidationError(f"Split/role '{split_name}' is not a sealed dataset.")

    # Validate decisions first, then the sealed-run prerequisites and the split SHA.
    _ = check_all_decisions(dec_dir)
    if c01_path is None or exclusions_path is None or exclusions_sha256 is None:
        raise GateValidationError(
            "Sealed-run prerequisites not met: the C01 file, the exclusions record and its "
            "reviewed SHA-256 are required (docs/p4_sealed_prerequisites.md).")
    summary = verify_gate_prerequisites(split_name, Path(c01_path), Path(exclusions_path),
                                        exclusions_sha256, dec_dir)
    git_sha = get_full_git_sha()
    if git_sha is None:
        raise GateValidationError("Cannot resolve the current 40-hex git commit; refusing to "
                                  "issue a token with unknown provenance.")

    if out_dir is None:
        out_dir = resolve_path("artifacts/p4/gate")
    out_dir.mkdir(parents=True, exist_ok=True)

    token_file = out_dir / f"token_{split_name}.json"
    if token_file.exists():
        raise GateValidationError(
            f"A token for '{split_name}' already exists at {token_file}; "
            "reissuing would overwrite the single-use record."
        )
    # Single use means once per split, not once per token file: deleting a spent token (and its
    # .consumed claim) must not buy a second one. The audit next to the tokens is the record.
    if token_file.with_name(token_file.name + ".consumed").exists() or _audit_has_split(
            out_dir / AUDIT_NAME, split_name):
        raise GateValidationError(
            f"A token for '{split_name}' was already issued from {out_dir} (see {AUDIT_NAME}); "
            "the sealed split is single-use and is not reissued.")

    issued = datetime.now(timezone.utc)
    token_data = {
        "token_id": f"tok_{split_name}_{git_sha[:12]}_{int(issued.timestamp())}",
        "split": split_name,
        "issued_at": issued.isoformat(),
        "consumed": False,
        "consumed_at": None,
        "git_sha": git_sha,
        "c01_sha256": summary["c01_sha256"],
        "exclusions_sha256": summary["exclusions_sha256"],
        "eligible_denominator": summary["eligible_denominator"],
        "decisions_hash": summary["decisions_hash"],
    }
    if token_file.exists():  # a concurrent issuer won since the check above: leave no audit line
        raise GateValidationError(
            f"A token for '{split_name}' already exists at {token_file}; "
            "reissuing would overwrite the single-use record."
        )

    # Audit first (synced), then the token: a crash in between leaves an audit line without a
    # token, which refuses a reissue above, and never a usable token without its audit. An error
    # raised here (a locked audit file, Ctrl-C, a concurrent issuer that won) is not a crash:
    # this run's own audit lines are taken back so a split is never spent without a token.
    audit = {k: token_data[k] for k in AUDIT_FIELDS}
    jsonl_line = json.dumps(audit, sort_keys=True) + "\n"
    md_line = (f"- **{issued.strftime('%Y-%m-%d %H:%M:%S UTC')}** | "
               f"Issued token for `{split_name}` | ID: `{token_data['token_id']}` | Commit: `{git_sha}`\n")
    audit_file = resolve_path(TRACKED_AUDIT)
    written: List[Tuple[Path, str]] = []
    try:
        for path, line in ((out_dir / AUDIT_NAME, jsonl_line), (audit_file, md_line)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as af:
                written.append((path, line))
                af.write(line)
                af.flush()
                os.fsync(af.fileno())
        _create_json_exclusive(token_file, token_data)
    except BaseException:
        for path, line in written:
            _remove_audit_line(path, line)
        raise

    return token_file


def _remove_audit_line(path: Path, line: str) -> None:
    """Take back one audit line this run wrote (exact match, last occurrence), atomically."""
    try:
        data = path.read_bytes()
    except OSError:
        return
    target = line.replace("\n", os.linesep).encode("utf-8")   # as text-mode append wrote it
    pos = data.rfind(target)
    if pos < 0:
        return
    tmp = path.with_name(f".{path.name}.{os.getpid()}.rollback")
    with open(tmp, "wb") as f:
        f.write(data[:pos] + data[pos + len(target):])
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _add_prereq_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("split", choices=list(SEALED_TARGETS))
    p.add_argument("--c01", type=Path, required=True, help="C01 v1 split file to be scored")
    p.add_argument("--exclusions", type=Path, required=True,
                   help="sealed exclusions record (docs/p4_sealed_prerequisites.md)")
    p.add_argument("--exclusions-sha256", required=True,
                   help="SHA-256 of the exclusions record as recorded at review")


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="P4 No-Test-Tuning Gate Governance Tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check", help="Verify all decision files and gate readiness")
    builder = subparsers.add_parser("build-exclusions", help="Build and validate a local exclusions record")
    builder.add_argument("split", choices=SUPPORTED_SPLITS)
    builder.add_argument("--c01", type=Path, required=True)
    builder.add_argument("--c01-sha256", required=True, help="approved C01 v1 SHA-256")
    builder.add_argument("--exposure", type=Path, action="append", required=True,
                         help="reviewed image-level exposure CSV (repeat for multiple CSVs)")
    builder.add_argument("--confirmed-duplicates", type=Path,
                         help="reviewed CSV with image_id and duplicate_of columns")
    builder.add_argument("--out", type=Path, required=True, help="new private exclusions JSON")
    validator = subparsers.add_parser(
        "validate-exclusions", help="Validate exclusions without checking decisions or issuing a token")
    _add_prereq_args(validator)
    prereq_parser = subparsers.add_parser(
        "prereq", help="Verify decisions and the sealed-run prerequisites without issuing")
    _add_prereq_args(prereq_parser)
    unlock_parser = subparsers.add_parser("unlock", help="Issue single-use token for sealed split access")
    _add_prereq_args(unlock_parser)

    args = parser.parse_args(argv)

    if args.command in ("build-exclusions", "validate-exclusions"):
        try:
            if args.command == "build-exclusions":
                summary = build_exclusions_record(args.c01, args.c01_sha256, args.split,
                                                  args.exposure, args.out, args.confirmed_duplicates)
            else:
                summary = validate_exclusions_record(args.exclusions, args.c01, args.split,
                                                     args.exclusions_sha256)
        except SealedPrerequisiteError as e:
            print(f"[EXCLUSIONS FAIL] {e}", file=sys.stderr)
            sys.exit(1)
        print(f"[EXCLUSIONS PASS] {args.split}: {summary['eligible_denominator']} of "
              f"{summary['n_split_rows']} eligible; {summary['n_viewer_excluded']} directly exposed; "
              f"{summary['n_duplicate_excluded']} confirmed duplicates excluded.")
        print(f"C01 SHA-256: {summary['c01_sha256']}")
        print(f"Exclusions SHA-256: {summary['exclusions_sha256']}")
        if summary["eligible_denominator"] == 0:
            print("No eligible cases remain for scoring.")
        sys.exit(0)

    if args.command == "check":
        try:
            decs = check_all_decisions()
            print(f"[GATE PASS] All {len(decs)} decisions (D01-D24) are valid and locked.")
            sys.exit(0)
        except Exception as e:
            print(f"[GATE FAIL] Preconditions not met: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "prereq":
        try:
            s = verify_gate_prerequisites(args.split, args.c01, args.exclusions,
                                          args.exclusions_sha256)
            print(f"[GATE PASS] {args.split}: decisions valid; eligible denominator "
                  f"{s['eligible_denominator']} of {s['n_split_rows']}.")
            sys.exit(0)
        except Exception as e:
            print(f"[GATE FAIL] Preconditions not met: {e}", file=sys.stderr)
            sys.exit(1)

    elif args.command == "unlock":
        try:
            tok = issue_token(args.split, c01_path=args.c01, exclusions_path=args.exclusions,
                              exclusions_sha256=args.exclusions_sha256)
            print(f"[GATE UNLOCKED] Issued single-use token: {tok}")
            sys.exit(0)
        except Exception as e:
            print(f"[GATE ERROR] Failed to unlock: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
