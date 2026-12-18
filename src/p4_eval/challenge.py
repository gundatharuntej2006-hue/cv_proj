"""TBX11K Online Challenge submission packaging implementing Section 4.6 category mapping.

Exactly one official submission (P4-13). Order of use:
  1. ``p4_eval.gate unlock challenge_test ...`` issues the single-use P4 token.
  2. Challenge images are scored with the token checked but not consumed.
  3. ``format_challenge_submission`` validates every score, refuses a second submission
     (ledger ``submission_ledger.jsonl`` next to the file), serialises and writes a temp file,
     then consumes the token and moves the file into place. A serialisation or write error
     leaves the token unspent. Nothing is uploaded from here.
     Recovery: once the token is claimed the synced temp file ``.submission_tbx11k_v1.json.tmp``
     is the paid submission and is kept. If the move or the ledger row then fails (or the
     process dies), rerun ``format_challenge_submission`` with the same scores, or call
     ``finish_pending_submission``: either moves that file into place and writes the ledger row.
     Neither claims a second token.
  4. ``cohort_counts`` / Table 12.8 read challenge labels only after the ledger records that
     submission.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from tbcore.paths import get_artifacts_dir, resolve_path
from tbcore.guard import SealedSplitAccessError, check_split_access, require_gate_audit_line
from tbcore.version import compute_file_sha256, get_full_git_sha
from p4_eval.tables import create_table_row


LEDGER_NAME = "submission_ledger.jsonl"


class ChallengeSubmissionError(RuntimeError):
    """The submission was refused; no file was written."""


def _checked_scores(df_cls_scores: pd.DataFrame) -> pd.DataFrame:
    if df_cls_scores is None or len(df_cls_scores) == 0:
        raise ChallengeSubmissionError("no challenge scores given")
    if "p_tb_raw" not in df_cls_scores.columns:
        raise ChallengeSubmissionError("scores have no p_tb_raw column; there is no default score")
    p = pd.to_numeric(df_cls_scores["p_tb_raw"], errors="coerce")
    bad = int((p.isna() | (p < 0) | (p > 1)).sum())
    if bad:
        raise ChallengeSubmissionError(f"{bad} row(s) have a missing or out-of-range p_tb_raw")
    if df_cls_scores["image_id"].duplicated().any():
        raise ChallengeSubmissionError(
            f"{int(df_cls_scores['image_id'].duplicated().sum())} duplicate image_id row(s)")
    return df_cls_scores


def _json_default(o):
    """numpy scalars and arrays (common in detector output) as plain JSON values."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _pending_path(submission_json: Path) -> Path:
    """The temp file that becomes the submission; after the token claim it is the paid file."""
    return submission_json.with_name(f".{submission_json.name}.tmp")


def _token_spent(gate_token_dir: Optional[Path]) -> bool:
    """True if the gate-issued challenge_test token has been claimed (claim file or consumed flag).

    A token without its gate audit line was not issued by the gate, so it never counts as spent:
    a hand-written token or claim file cannot make finish_pending_submission record a file."""
    if gate_token_dir is None:
        gate_token_dir = resolve_path("artifacts/p4/gate")
    token_file = Path(gate_token_dir) / "token_challenge_test.json"
    try:
        data = json.loads(token_file.read_text(encoding="utf-8"))
        require_gate_audit_line(token_file.parent, data, "challenge_test")
    except (OSError, ValueError, AttributeError, SealedSplitAccessError):
        return False
    if data.get("split") != "challenge_test":
        return False
    return token_file.with_name(token_file.name + ".consumed").exists() or bool(data.get("consumed", False))


def _append_ledger(out_dir: Path, submission_json: Path, data: dict) -> str:
    """Append the one ledger row for ``submission_json`` (synced); return the file SHA-256."""
    sha = compute_file_sha256(submission_json)
    with open(out_dir / LEDGER_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps({"file": submission_json.name, "sha256": sha, "git_sha": data["git_sha"],
                            "n_images": len(data["classification"]), "written_at": data["timestamp"]},
                           sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return sha


def finish_pending_submission(out_dir: Optional[Path] = None,
                              gate_token_dir: Optional[Path] = None) -> Tuple[Path, str]:
    """Finish a submission whose token was claimed but whose file move or ledger row is missing.

    Moves the kept temp file into place (if still pending) and writes the ledger row from the
    file's own content. Never claims a token. Refuses if a submission is already recorded, if
    the token is not spent (then nothing is paid for; run ``format_challenge_submission``) or
    if there is no pending file.
    """
    if out_dir is None:
        out_dir = resolve_path("artifacts/p4/challenge")
    out_dir = Path(out_dir)
    submission_json = out_dir / "submission_tbx11k_v1.json"
    tmp = _pending_path(submission_json)
    if ledger_entries(out_dir):
        raise ChallengeSubmissionError(
            "a challenge submission is already recorded; exactly one submission is allowed")
    if not _token_spent(gate_token_dir):
        raise ChallengeSubmissionError(
            "the challenge token is not spent, so no submission is pending; nothing to finish")
    if tmp.exists():
        if submission_json.exists():
            raise ChallengeSubmissionError(
                "both a pending temp file and a submission file exist; resolve by hand")
        os.replace(tmp, submission_json)
    elif not submission_json.exists():
        raise ChallengeSubmissionError("no pending submission file to finish")
    try:
        data = json.loads(submission_json.read_text(encoding="utf-8"))
        sha = _append_ledger(out_dir, submission_json, data)
    except (ValueError, KeyError, TypeError) as e:
        raise ChallengeSubmissionError("the pending submission file is not a complete submission") from e
    return submission_json, sha


def ledger_entries(out_dir: Path) -> List[dict]:
    p = Path(out_dir) / LEDGER_NAME
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _submission_data(df_cls_scores, df_det_boxes, git_sha):
    cls_records = []
    for _, row in df_cls_scores.iterrows():
        p_tb = float(row["p_tb_raw"])
        p3 = row.get("three_class")
        if isinstance(p3, dict):
            p_healthy = float(p3.get("healthy", 1.0 - p_tb))
            p_sick = float(p3.get("sick_non_tb", 0.0))
            if not (0.0 <= p_healthy <= 1.0 and 0.0 <= p_sick <= 1.0):
                # Checked before the token: an invalid file would spend the one submission.
                raise ChallengeSubmissionError(
                    "a three_class probability is non-finite or outside [0, 1]")
        else:
            p_healthy = float(1.0 - p_tb)
            p_sick = 0.0

        cls_records.append({
            "image_id": str(row["image_id"]),
            "prob_healthy": p_healthy,
            "prob_sick_non_tb": p_sick,
            "prob_active_tb": p_tb,
            "prob_latent_tb": 0.0,
        })

    return {
        "schema_version": "1.0",
        "mapping_rule": "Section 4.6 pre-registered mapping: p(active_tb)=p(tb), p(latent)=0, all boxes class=1",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "classification": cls_records,
        "detection_boxes": df_det_boxes.get("images", []) if df_det_boxes else [],
    }


def _write_combined_submission(df_cls_scores, df_det_boxes, out_dir, git_sha):
    """Write predictions already produced in the combined runner's claimed scope."""
    data = _submission_data(_checked_scores(df_cls_scores), df_det_boxes, git_sha)
    path = out_dir / "submission_tbx11k_v1.json"
    payload = json.dumps(data, indent=2, default=_json_default, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    _append_ledger(out_dir, path, data)


def format_challenge_submission(
    df_cls_scores: pd.DataFrame,
    df_det_boxes: Optional[dict] = None,
    out_dir: Optional[Path] = None,
    gate_token_dir: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Format a standalone challenge submission and claim its P4 token."""
    df_cls_scores = _checked_scores(df_cls_scores)
    if out_dir is None:
        out_dir = resolve_path("artifacts/p4/challenge")
    out_dir.mkdir(parents=True, exist_ok=True)

    submission_json = out_dir / "submission_tbx11k_v1.json"
    tmp = _pending_path(submission_json)
    spent_before = _token_spent(gate_token_dir)
    # Finish an interrupted paid submission without making a second claim.
    pending = spent_before and (tmp.exists() or submission_json.exists())
    if ledger_entries(out_dir) or (submission_json.exists() and not pending):
        raise ChallengeSubmissionError(
            "a challenge submission is already recorded; exactly one submission is allowed")
    git_sha = get_full_git_sha()
    if git_sha is None:
        raise ChallengeSubmissionError("cannot resolve the current 40-hex git commit")
    sub_data = _submission_data(df_cls_scores, df_det_boxes, git_sha)
    # Serialise and write the temp file first: an error here must not spend the token.
    try:
        payload = json.dumps(sub_data, indent=2, default=_json_default, allow_nan=False).encode("utf-8")
    except ValueError as e:                  # strict JSON: NaN or Infinity would make an invalid file
        raise ChallengeSubmissionError(
            "the submission is not strict JSON (NaN or Infinity?); nothing was written") from e
    if pending:
        paid = json.loads((tmp if tmp.exists() else submission_json).read_text(encoding="utf-8"))
        new = json.loads(payload)
        if any(paid.get(k) != new[k] for k in ("classification", "detection_boxes")):
            raise ChallengeSubmissionError(
                "the token was already spent on a pending submission with different scores; "
                "call finish_pending_submission to record that one (no second submission)")
        return finish_pending_submission(out_dir, gate_token_dir)
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        # The single-use P4 gate token is claimed before the file exists.
        try:
            check_split_access("challenge_test", token_dir=gate_token_dir, consume_token=True)
        except SealedSplitAccessError as e:
            raise ChallengeSubmissionError(f"P4 gate refused: {e}") from e
    except BaseException:
        # Keep the synced temp file only if this run spent the token: it is then the paid file.
        if spent_before or not _token_spent(gate_token_dir):
            tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, submission_json)
    return submission_json, _append_ledger(out_dir, submission_json, sub_data)


def log_challenge_submission(
    submission_path: Path,
    file_sha: str,
    returned_metrics: Dict[str, float],
    log_file: Optional[Path] = None
):
    """Logs the single official submission to docs/p4_codabench_log.md.

    Only a file written by ``format_challenge_submission`` can be logged: its SHA-256 must
    match the file on disk and the submission ledger, and the commit comes from the ledger.
    """
    if compute_file_sha256(submission_path) != file_sha:
        raise ChallengeSubmissionError("file_sha does not match the submission file on disk")
    entries = [e for e in ledger_entries(Path(submission_path).parent) if e.get("sha256") == file_sha]
    if len(entries) != 1:
        raise ChallengeSubmissionError("the submission is not in the submission ledger")
    if log_file is None:
        log_file = resolve_path("docs/p4_codabench_log.md")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\n### Submission — {ts}\n")
        f.write(f"- **File:** `{submission_path.name}`\n")
        f.write(f"- **SHA-256:** `{file_sha}`\n")
        f.write(f"- **Git Commit:** `{entries[0]['git_sha']}`\n")
        f.write(f"- **Returned Metrics (Verbatim):**\n")
        for k, v in returned_metrics.items():
            f.write(f"  - `{k}`: {v:.4f}\n")
        f.write(
            f"- **Known Limitation Note:** Category mapping fixed in D21: all boxes mapped to ActiveTuberculosis. "
            f"Latent TB AP is near-zero by construction; category-agnostic detection is the primary comparator.\n"
        )


def _require_recorded_submission(submission_dir: Optional[Path]) -> None:
    """Refuse unless the one challenge submission is in the ledger and its file still matches."""
    if submission_dir is None:
        submission_dir = resolve_path("artifacts/p4/challenge")
    entries = ledger_entries(Path(submission_dir))
    if len(entries) != 1:
        raise ChallengeSubmissionError(
            "no recorded submission (exactly one ledger entry is required); challenge labels "
            "are read only after the submission")
    f = Path(submission_dir) / entries[0].get("file", "")
    if not f.is_file() or compute_file_sha256(f) != entries[0].get("sha256"):
        raise ChallengeSubmissionError("the submission file does not match the submission ledger")


def cohort_counts(cohort_path: Path, submission_dir: Optional[Path] = None) -> Tuple[int, int]:
    """(n_tb, n_non_tb) from the challenge cohort file (csv with image_id, tb_label).

    Refuses until the single submission is recorded: ``submission_dir`` (default
    ``artifacts/p4/challenge``) must hold exactly one ledger entry whose file matches its SHA-256.
    The labels are not read before that. If a ``split`` column is present only ``challenge_test``
    rows count. Missing labels refuse.
    """
    _require_recorded_submission(submission_dir)
    df = pd.read_csv(cohort_path)
    if "split" in df.columns:
        df = df[df["split"].astype(str) == "challenge_test"]
    if len(df) == 0 or "tb_label" not in df.columns:
        raise ValueError("cohort file needs challenge_test rows with a tb_label column")
    labels = pd.to_numeric(df["tb_label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()) <= {0, 1}:
        raise ValueError("cohort tb_label must be 0/1 for every row; counts cannot be derived")
    if df["image_id"].duplicated().any():
        raise ValueError("cohort file has duplicate image_id rows")
    return int((labels == 1).sum()), int((labels == 0).sum())


def generate_table_12_8_challenge(
    returned_metrics: Dict[str, float],
    cohort_path: Path,
    model_id: str,
    out_dir: Optional[Path] = None,
    submission_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Generates Table 12.8 recording challenge metrics with mandatory mapping caveat.

    n_tb / n_non_tb come from the cohort file, only after the submission is recorded
    (see ``cohort_counts``); the platform returns point values only.
    """
    n_tb, n_non_tb = cohort_counts(cohort_path, submission_dir=submission_dir)
    if out_dir is None:
        out_dir = resolve_path("artifacts/p4/tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for metric_name, val in returned_metrics.items():
        rows.append(create_table_row(
            table_id="t12_8",
            metric=metric_name,
            value=val,
            ci_low=val,
            ci_high=val,
            ci_method="wilson",
            n_tb=n_tb,
            n_non_tb=n_non_tb,
            dataset="tbx11k",
            split="challenge_test",
            model_id=model_id,
            note=("Reported verbatim from challenge platform; Section 4.6 mapping applied; "
                  "no confidence interval (ci_low = ci_high = value)")
        ))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "t12_8_challenge.csv", index=False)
    return df
