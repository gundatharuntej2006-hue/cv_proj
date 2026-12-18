"""scripts/p1_after_review.ps1 run for real (PowerShell) on a synthetic tree: P1-07 recording to the upload zip.

Every step runs through its real CLI. The only stand-in is the PSPNet model in ``make_masks``: a
test-only ``sitecustomize`` on PYTHONPATH swaps ``segmentation.load_pspnet`` for the stub segmenter
of ``test_p1_segmentation`` (the real weights and 8,400 X-rays are not part of a test).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_synthetic_tree import IMAGES, SANITY, write_tree  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "p1_after_review.ps1"
BUILD_PARTS = Path(os.environ.get("TB_BUILD_PARTS", r"D:\tb-prep-overnight\kaggle_parts\build_parts.py"))
RELEASE = "tbx11k-r1"
LEDGER_COLUMNS = ["candidate_id", "image_id_a", "split_a", "image_id_b", "split_b", "cosine_similarity",
                  "visual_review_status", "duplicate_verdict", "evidence_reference", "proposed_action",
                  "reviewer", "reviewer_approval", "comments"]
# (ledger, candidate, a, b): C002 stays PENDING (train-only, deferred to v1.1)
PAIRS = [("cross", "C001", "h4", "h5"), ("within", "C000", "h1", "h3"), ("within", "C002", "s1", "tb1")]
SHIM = '''"""Test only: the stub segmenter instead of PSPNet in every Python the run script starts."""
try:
    from p1_data import segmentation
except ImportError:
    pass
else:
    def _stub_loader(cache_dir=None):
        import sys
        sys.path.insert(0, {tests!r})
        from test_p1_segmentation import FAKE_WEIGHTS, StubSegmenter
        return StubSegmenter(), FAKE_WEIGHTS
    segmentation.load_pspnet = _stub_loader
'''

pytestmark = [
    pytest.mark.skipif(shutil.which("powershell.exe") is None, reason="needs Windows PowerShell"),
    pytest.mark.skipif(not BUILD_PARTS.is_file(), reason="needs the coordinator's kaggle_parts/build_parts.py"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ids_in(text: str) -> list[str]:
    return [i for i in IMAGES if re.search(rf"(?<![A-Za-z0-9_-]){i}(?![A-Za-z0-9_-])", text)]


def _tree(base: Path) -> dict:
    """Synthetic raw tree + C01 v0 + a C04 v0 store, two PENDING ledgers and two batches of review records."""
    root = base / "proj"
    raw, _v0, v1, changes, report = write_tree(root)
    for leftover in (v1, changes, report, root / "artifacts/p1/ledger.csv", root / "artifacts/p1/inventory.csv"):
        leftover.unlink()                                       # the script must build C01 v1 itself
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    subprocess.run([sys.executable, "-m", "p1_data.make_store", "--raw-root", str(raw), "--project-root", str(root)],
                   check=True, env=env, capture_output=True)    # C04 v0, so the refresh check runs
    review = base / "review files"
    review.mkdir()
    ledgers = {}
    for name in ("cross", "within"):
        rows = [{"candidate_id": c, "image_id_a": a, "split_a": IMAGES[a][2], "image_id_b": b,
                 "split_b": IMAGES[b][2], "cosine_similarity": "0.99", "visual_review_status": "NOT_STARTED",
                 "duplicate_verdict": "PENDING", "evidence_reference": "", "proposed_action": "", "reviewer": "",
                 "reviewer_approval": "", "comments": ""} for led, c, a, b in PAIRS if led == name]
        ledgers[name] = review / f"p107_{name}_ledger_v0.csv"
        pd.DataFrame(rows)[LEDGER_COLUMNS].to_csv(ledgers[name], index=False)
    records = {"B01": ("C000", "DUPLICATE", "PIXEL_ALIGNED_NOISE_ONLY", "", ""),
               "B02": ("C001", "INCONCLUSIVE", "INSUFFICIENT_EVIDENCE", "INCONCLUSIVE", "INSUFFICIENT_EVIDENCE")}
    batches = {}
    for batch, (candidate, verdict, reasons, adjudication, adj_reasons) in records.items():
        mapping, verdicts = review / f"{batch}_mapping.csv", review / f"{batch}_verdicts.csv"
        pd.DataFrame([{"neutral_label": f"{batch}-P01", "candidate_id": candidate, "swap": "0",
                       "nonce": "ab" * 32}]).to_csv(mapping, index=False)
        pd.DataFrame([{"neutral_label": f"{batch}-P01", "reviewer_verdict": verdict, "reviewer_reasons": reasons,
                       "approver_verdict": verdict, "approver_reasons": reasons, "adjudication_verdict": adjudication,
                       "adjudication_reasons": adj_reasons, "notes": ""}]).to_csv(verdicts, index=False)
        batches[batch] = (mapping, sha256(mapping), verdicts)
    (review / "sanity.json").write_text(json.dumps(SANITY), encoding="utf-8")
    shim = base / "shim"
    shim.mkdir()
    (shim / "sitecustomize.py").write_text(SHIM.format(tests=str(REPO / "tests")), encoding="utf-8")
    return {"root": root, "raw": raw, "ledgers": ledgers, "batches": batches, "review": review, "shim": shim,
            "out": base / "p1 out", "zip_out": base / "zip out"}


def _run(t: dict, *, commitments: list[str] | None = None) -> subprocess.CompletedProcess:
    def q(value) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    def lst(values) -> str:
        return ",".join(q(v) for v in values)

    b = t["batches"]
    commitments = commitments or [b[k][1] for k in b]
    command = (f"& {q(SCRIPT)} -ProjectRoot {q(t['root'])} -RawRoot {q(t['raw'])} -OutDir {q(t['out'])} "
               f"-Inventory {lst(t['ledgers'].values())} -Batch {lst(b)} -Mapping {lst(v[0] for v in b.values())} "
               f"-Commitment {lst(commitments)} -Verdicts {lst(v[2] for v in b.values())} "
               f"-Reviewer 'P3','P3' -Approver 'P4','P4' -Sanity {q(t['review'] / 'sanity.json')} "
               f"-AllowPendingTrainOnly -ReleaseId {RELEASE} -BuildParts {q(BUILD_PARTS)} "
               f"-ZipOut {q(t['zip_out'])} -Python {q(sys.executable)}; exit $LASTEXITCODE")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TB_")}
    env["PYTHONPATH"] = str(t["shim"])
    return subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    t = _tree(tmp_path_factory.mktemp("after review"))     # a space in every path, on purpose
    proc = _run(t)
    assert proc.returncode == 0, f"exit {proc.returncode}\n{proc.stdout[-4000:]}\n{proc.stderr[-3000:]}"
    return t, proc


def test_every_step_runs_in_order_and_passes(run):
    _t, proc = run
    steps = ["P1-07 record batch B01", "P1-07 record batch B02", "C01 v1 build", "C01 v1 validation",
             "C04 v1 store", "C04 v1 CLAHE store", "C05 lung masks (PSPNet)", "C05 lung ROI", "C06 boxes",
             "release_v1", "handoff extract", "handoff verify", "release verify --handoff --deep", "upload zip"]
    at = [proc.stdout.find(f"== {s}") for s in steps]
    assert -1 not in at and at == sorted(at), dict(zip(steps, at))
    assert "ALL STEPS PASSED" in proc.stdout and "refresh check is skipped" not in proc.stdout


def test_results_file_holds_the_hashes_of_the_files_built(run):
    t, proc = run
    extract = t["out"] / "extract"
    zip_path = t["zip_out"] / "extract" / "p3_c01v1_extract.zip"
    text = (t["out"] / "p1_results.txt").read_text(encoding="ascii")
    for value in (sha256(t["root"] / "data/splits/tbx11k_splits_v1.csv"),
                  sha256(extract / "data/releases/tbx11k.json"),
                  sha256(extract / f"data/releases/{RELEASE}-handoff.json"),
                  sha256(extract / "extract_sha256.json"), sha256(zip_path)):
        assert value in text and value in proc.stdout
    assert len(re.findall(r"\b[0-9a-f]{64}\b", text)) == 5


def test_review_outcomes_reach_c01_v1_and_the_extract(run):
    t, _ = run
    v1 = pd.read_csv(t["root"] / "data/splits/tbx11k_splits_v1.csv", dtype=str).set_index("image_id")
    assert v1.at["h3", "split"] == "excluded_duplicate" and v1.at["h3", "dup_of"] == "h1"
    assert v1.at["h5", "split"] == "calibration"                         # unresolved group kept together
    report = json.loads((t["root"] / "artifacts/p1/c01_v1_report.json").read_text(encoding="utf-8"))
    assert report["all_pass"] and report["pending_train_only"] == 1
    for name in ("cross", "within"):                                      # input ledgers never modified
        assert set(pd.read_csv(t["ledgers"][name], dtype=str).duplicate_verdict) == {"PENDING"}
    extract = t["out"] / "extract"
    index = json.loads((extract / f"data/releases/{RELEASE}-handoff.json").read_text(encoding="utf-8"))
    c01 = pd.read_csv(extract / index["files"]["c01"]["path"], dtype=str)
    assert set(c01.split) == {"train", "development"} and len(c01) == 7
    assert (t["root"] / "data/processed/v1/lung_roi.parquet").is_file()
    assert (t["root"] / "data/boxes/v1/coco_train_m0.10.json").is_file()


def test_output_has_no_image_ids(run):
    _t, proc = run
    assert not _ids_in(proc.stdout + proc.stderr)


def test_rerun_of_the_same_command_changes_nothing(run):
    t, _ = run
    before = (t["out"] / "p1_results.txt").read_bytes()
    index = t["root"] / f"data/releases/{RELEASE}.json"
    index_sha = sha256(index)
    proc = _run(t)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert (t["out"] / "p1_results.txt").read_bytes() == before and sha256(index) == index_sha


def test_a_wrong_commitment_stops_at_the_first_step(tmp_path):
    t = _tree(tmp_path)
    proc = _run(t, commitments=["0" * 64, t["batches"]["B02"][1]])
    assert proc.returncode == 1
    assert "STOPPED: step 'P1-07 record batch B01'" in proc.stdout
    assert "== C01 v1 build" not in proc.stdout
    assert not (t["root"] / "data/splits/tbx11k_splits_v1.csv").exists()
    assert not _ids_in(proc.stdout + proc.stderr)
