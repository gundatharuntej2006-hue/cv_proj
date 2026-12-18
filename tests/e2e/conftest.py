"""One synthetic P1 release shared by the e2e tests, built the way docs/p1_c01_v1_build.md says."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2e_helpers import REPO, cli, ok  # noqa: E402

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tests"))
RELEASE = "tbx11k-r1"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="session")
def p1_world(tmp_path_factory):
    """C01 v1 -> C04 v1 (+CLAHE, via the CLI) -> C05/C06 -> release_v1 (CLI) -> handoff extract (CLI)."""
    from p1_synthetic_tree import SANITY, write_tree
    from test_p1_segmentation import FAKE_WEIGHTS, StubSegmenter

    from p1_data import make_masks

    base = tmp_path_factory.mktemp("e2e world")                 # a space in the path, on purpose
    root = base / "proj"
    raw, v0, v1, changes, report = write_tree(root)
    c01_sha = sha256(v1)
    ok(cli("-m", "p1_data.make_store", "--raw-root", str(raw), "--version", "v1", "--c01", str(v1),
           "--c01-sha256", c01_sha, "--project-root", str(root), "--clahe", cwd=root))
    ok(cli("-m", "p1_data.make_store", "--raw-root", str(raw), "--version", "v1", "--c01", str(v1),
           "--c01-sha256", c01_sha, "--project-root", str(root), cwd=root))   # rerun changes nothing
    digest = json.loads((root / "artifacts/p1/c04_v1_validation.json").read_text("utf-8"))["pixel_digest"]
    import torch
    det = torch.are_deterministic_algorithms_enabled()      # make_masks turns it on process-wide
    try:
        assert make_masks.main(["--project-root", str(root), "--version", "v1", "--c01",
                                "data/splits/tbx11k_splits_v1.csv", "--c04-pixel-digest", digest],
                               segmenter=StubSegmenter(), weights_sha256=FAKE_WEIGHTS) == 0
    finally:
        torch.use_deterministic_algorithms(det)             # later CUDA tests in this process need it off
    (root / "sanity.json").write_text(json.dumps(SANITY), encoding="utf-8")
    out = ok(cli("-m", "p1_data.release_v1", "--raw-root", str(raw), "--data-root", str(root),
                 "--release-id", RELEASE, "--c01-sha256", c01_sha, "--c01-report", "artifacts/p1/c01_v1_report.json",
                 "--c01-changes", "artifacts/p1/c01_v1_changes.csv", "--v0", "data/splits/tbx11k_splits_v0.csv",
                 "--clahe", "--masks", "data/processed/v1/lung_masks.parquet",
                 "--masks-report", "artifacts/p1/c05_masks_v1_validation.json", "--sanity", "sanity.json",
                 cwd=root))
    extract = base / "extract folder"
    hand = ok(cli("-m", "p1_data.handoff", "--index", str(root / f"data/releases/{RELEASE}.json"),
                  "--data-root", str(root), "--out", str(extract)))
    return {"root": root, "raw": raw, "v0": v0, "v1": v1, "c01_sha": c01_sha, "extract": extract,
            "release_out": out, "handoff_out": hand, "base": base}
