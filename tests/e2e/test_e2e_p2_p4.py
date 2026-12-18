"""P2 -> P4: the C01 v1 rerun and promote, the C08 export, P4's fit on that C08, then the sealed-test gate and the
one challenge submission. Every step is the real CLI or a fresh process; no image ID may reach any output."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import sha256  # noqa: E402
from e2e_helpers import REPO, cli, ok  # noqa: E402

sys.path.insert(0, str(REPO / "tests" / "p2_cls"))
sys.path.insert(0, str(REPO / "tests" / "p4_eval"))
import p2_rerun_world as W  # noqa: E402
from tests.gate_tokens import write_gate_token  # noqa: E402

SCRIPT = str(REPO / "scripts/p2_45_rerun_on_c01.py")


@pytest.fixture(scope="module")
def p2(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p2 world")
    w = W.build(tmp)
    run = tmp / "run"
    proc = cli(SCRIPT, "--c01", str(w["c01"]), "--c01-sha256", w["c01_sha"], "--out-dir", str(run),
               "--cache-root", str(w["root"]), "--fusion-from", str(w["fusion"]), "--boot", "20",
               "--provisional", str(w["provisional"]), "--provisional-sha256", W.sha(w["provisional"]),
               "--seal", str(w["seal"]), "--seal-split", str(w["provisional"]),
               "--exposure-events", str(w["events"]))
    return {**w, "tmp": tmp, "run": run, "proc": proc}


def _clean(text: str) -> None:
    assert W.PREFIX not in text, "an image id reached the output"


def test_rerun_on_v1_writes_a_manifest_and_names_no_ids(p2):
    out = ok(p2["proc"])
    _clean(out)
    manifest = json.loads((p2["run"] / "rerun_manifest.json").read_text("utf-8"))
    assert manifest["split_version"] == "v1"
    for name, digest in manifest["outputs"].items():
        assert sha256(p2["run"] / name) == digest


def test_rerun_refuses_a_stale_c01_hash_and_an_existing_out_dir(p2):
    stale = cli(SCRIPT, "--c01", str(p2["c01"]), "--c01-sha256", "0" * 64, "--out-dir", str(p2["tmp"] / "run2"),
                "--cache-root", str(p2["root"]), "--boot", "20")
    assert stale.returncode != 0 and not (p2["tmp"] / "run2").exists()
    _clean(stale.stdout + stale.stderr)
    again = cli(SCRIPT, "--c01", str(p2["c01"]), "--c01-sha256", p2["c01_sha"], "--out-dir", str(p2["run"]),
                "--cache-root", str(p2["root"]), "--boot", "20")
    assert again.returncode != 0


def test_promote_checks_the_c01_and_every_file_hash(p2):
    ok(p2["proc"])
    served = p2["tmp"] / "served"
    wrong = cli(SCRIPT, "promote", "--run-dir", str(p2["run"]), "--c01-sha256", "0" * 64, "--to", str(served))
    assert wrong.returncode != 0 and not served.exists()
    ok(cli(SCRIPT, "promote", "--run-dir", str(p2["run"]), "--c01-sha256", p2["c01_sha"], "--to", str(served)))
    assert (served / "promotion.json").is_file()
    copy = p2["tmp"] / "run_tampered"
    shutil.copytree(p2["run"], copy)
    head = copy / "bundle_v2_regional/head.npz"
    raw = bytearray(head.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    head.write_bytes(bytes(raw))
    bad = cli(SCRIPT, "promote", "--run-dir", str(copy), "--c01-sha256", p2["c01_sha"],
              "--to", str(p2["tmp"] / "served2"))
    assert bad.returncode != 0 and not (p2["tmp"] / "served2").exists()


def test_c08_from_p2_is_accepted_by_the_p4_fit(p2, tmp_path):
    """The handoff P2 -> P4: P2's development C08 and the C01 it was made on, fed to fit_triage as documented."""
    ok(p2["proc"])
    c08 = pd.read_parquet(p2["run"] / "c08_development.parquet")
    as_csv = tmp_path / "c08.csv"
    c08.to_csv(as_csv, index=False)
    c01 = p2["c01_frame"].copy()                           # the P2 fixture keeps few columns; P4 wants the full C01
    for col, val in (("rel_path", "x.png"), ("official_split", "train"), ("active_tb_label", 0), ("has_boxes", False),
                     ("n_boxes", 0), ("dup_of", ""), ("seed", 1)):
        c01[col] = val
    c01["active_tb_label"] = c01["tb_label"]
    c01.to_csv(tmp_path / "c01_full.csv", index=False)
    args = ["-m", "p4_stats.fit_triage", "temperature", "--c08", str(as_csv), "--c01", str(tmp_path / "c01_full.csv"),
            "--out-dir", str(tmp_path / "cal")]
    first = cli(*args)                                     # P2 exports is_primary=False: P4 must be told the model
    assert first.returncode == 1 and "--model-id" in first.stderr
    proc = cli(*args, "--model-id", str(c08["model_id"].iloc[0]))
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    _clean(proc.stdout + proc.stderr)
    assert (tmp_path / "cal/dev_temperature_fit.json").is_file()
    assert json.loads((tmp_path / "cal/d22_proposal_DRAFT.json").read_text("utf-8"))["locked"] is False


def test_fit_refuses_a_c08_that_holds_a_sealed_row(p2, tmp_path):
    ok(p2["proc"])
    c08 = pd.read_parquet(p2["run"] / "c08_development.parquet")
    row = c08.iloc[[0]].copy()
    row["split"] = "internal_test"
    bad = tmp_path / "c08_bad.csv"
    pd.concat([c08, row]).to_csv(bad, index=False)
    proc = cli("-m", "p4_stats.fit_triage", "temperature", "--c08", str(bad), "--c01", str(p2["c01"]),
               "--out-dir", str(tmp_path / "cal"))
    assert proc.returncode == 1
    assert not (tmp_path / "cal/dev_temperature_fit.json").exists()


# --- P4: the gate and the challenge submission, in a throwaway checkout (the gate keys off the repo root) --------

@pytest.fixture(scope="module")
def p4(tmp_path_factory):
    from gate_fixtures import write_decisions, write_prereqs
    repo = tmp_path_factory.mktemp("p4 repo") / "repo"
    shutil.copytree(REPO / "src", repo / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "contracts", repo / "contracts") if (REPO / "contracts").is_dir() else None
    write_decisions(repo)
    c01, excl, sha = write_prereqs(repo)
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True, capture_output=True)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True)
    return {"repo": repo, "c01": c01, "excl": excl, "sha": sha}


def _gate(p4, *args):
    return cli("-m", "p4_eval.gate", *args, cwd=p4["repo"], src=p4["repo"] / "src")


def _token_args(p4, split="internal_test", sha=None):
    return [split, "--c01", str(p4["c01"]), "--exclusions", str(p4["excl"]), "--exclusions-sha256", sha or p4["sha"]]


def test_gate_check_and_prereq_then_wrong_hash_and_wrong_split_are_refused(p4):
    ok(_gate(p4, "check"))
    out = ok(_gate(p4, "prereq", *_token_args(p4)))
    assert "eligible denominator 4 of 6" in out
    assert _gate(p4, "unlock", *_token_args(p4, sha="0" * 64)).returncode == 1
    assert _gate(p4, "unlock", *_token_args(p4, split="development")).returncode != 0
    assert not list((p4["repo"] / "artifacts").rglob("token_*.json"))        # nothing issued by a refusal


def test_unlock_issues_one_token_and_a_second_unlock_is_refused(p4):
    ok(_gate(p4, "unlock", *_token_args(p4)))
    tokens = list((p4["repo"] / "artifacts").rglob("token_internal_test.json"))
    assert len(tokens) == 1 and json.loads(tokens[0].read_text("utf-8"))["consumed"] is False
    again = _gate(p4, "unlock", *_token_args(p4))
    assert again.returncode == 1 and "already exists" in again.stderr


def _submit(p4, scores: str, *, break_replace: bool = False, token_dir: Path | None = None):
    """One challenge submission in a fresh process against the checkout (optionally crashing in the final move)."""
    token_dir = token_dir or p4["repo"] / "artifacts/p4/gate"
    code = textwrap.dedent(f"""
        import os, sys, pandas as pd
        from pathlib import Path
        from p4_eval import challenge
        if {break_replace!r}:
            real = os.replace
            def boom(src, dst, *a, **k):
                if str(dst).endswith("submission_tbx11k_v1.json"):
                    raise OSError("disk full")
                return real(src, dst, *a, **k)
            os.replace = boom
        df = pd.DataFrame({scores})
        try:
            path, sha = challenge.format_challenge_submission(df, out_dir=Path(sys.argv[1]), gate_token_dir=Path(sys.argv[2]))
            print("OK", sha)
        except Exception as e:
            print(type(e).__name__, e); sys.exit(3)
    """)
    out = p4["repo"] / "artifacts/p4/challenge"
    return cli("-c", code, str(out), str(token_dir), cwd=p4["repo"], src=p4["repo"] / "src")


def _challenge_token(p4):
    path = p4["repo"] / "artifacts/p4/gate"
    write_gate_token(path, "challenge_test")
    return path


GOOD = "{'image_id': ['c1', 'c2', 'c3'], 'p_tb_raw': [0.1, 0.5, 0.9]}"


def test_bad_scores_are_refused_and_the_token_stays_unspent(p4):
    gate_dir = _challenge_token(p4)
    for bad in ("{'image_id': ['c1', 'c2'], 'p_tb_raw': [0.1, float('nan')]}",
                "{'image_id': ['c1', 'c1'], 'p_tb_raw': [0.1, 0.2]}",
                "{'image_id': ['c1', 'c2'], 'p_tb_raw': [0.1, 1.5]}"):
        proc = _submit(p4, bad)
        assert proc.returncode == 3, proc.stdout + proc.stderr
    assert (gate_dir / "token_challenge_test.json").is_file()
    assert not (gate_dir / "token_challenge_test.json.consumed").exists()
    assert not list((p4["repo"] / "artifacts/p4/challenge").glob("submission_*"))


def test_a_crash_after_the_token_is_claimed_leaves_the_user_able_to_retry(p4):
    gate_dir = _challenge_token(p4)
    crashed = _submit(p4, GOOD, break_replace=True)
    assert crashed.returncode == 3
    # The token is spent and the paid file is kept; rerunning the same command finishes it.
    retry = _submit(p4, GOOD)
    assert retry.returncode == 0, retry.stdout + retry.stderr
    token_back = not (gate_dir / "token_challenge_test.json.consumed").exists()
    sub = p4["repo"] / "artifacts/p4/challenge/submission_tbx11k_v1.json"
    submitted = sub.is_file()
    assert token_back or submitted
    ledger = (p4["repo"] / "artifacts/p4/challenge/submission_ledger.jsonl").read_text("utf-8").splitlines()
    assert len(ledger) == 1 and json.loads(ledger[0])["sha256"] == sha256(sub)
    assert not list(sub.parent.glob("*.tmp"))


def test_one_submission_then_a_second_is_refused_even_with_a_fresh_token(p4):
    shutil.rmtree(p4["repo"] / "artifacts/p4/challenge", ignore_errors=True)
    shutil.rmtree(p4["repo"] / "artifacts/p4/gate", ignore_errors=True)
    _challenge_token(p4)
    first = _submit(p4, GOOD)
    assert first.returncode == 0, first.stdout + first.stderr
    sub = p4["repo"] / "artifacts/p4/challenge/submission_tbx11k_v1.json"
    data = json.loads(sub.read_text("utf-8"))
    assert [r["prob_active_tb"] for r in data["classification"]] == [0.1, 0.5, 0.9]
    ledger = (p4["repo"] / "artifacts/p4/challenge/submission_ledger.jsonl").read_text("utf-8").splitlines()
    assert len(ledger) == 1 and json.loads(ledger[0])["sha256"] == sha256(sub)
    _challenge_token(p4)
    second = _submit(p4, GOOD)
    assert second.returncode == 3 and "exactly one submission" in second.stdout
    assert sha256(sub) == json.loads(ledger[0])["sha256"]
