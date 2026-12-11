"""P3-06 Kaggle readiness: three-part plan, data gate, environment record, bundle, deps and D17 ties.

All data is synthetic (p3_det.data.fake_p1); nothing here opens real images or split files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

for mod in ("torch", "yaml", "pyarrow", "PIL"):
    pytest.importorskip(mod)
import pyarrow  # noqa: E402,F401  (before torch on Windows)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from p3_det import kaggle_plan, lock_checkpoint, run_environment  # noqa: E402
from p3_det.data.config import DataPaths  # noqa: E402
from p3_det.data.extract_gate import verify_extract  # noqa: E402
from p3_det.data.fake_p1 import make_fake_p1_tree, make_fake_release, write_release_index  # noqa: E402
from p3_det.decisions import Refused  # noqa: E402

# --- plan ------------------------------------------------------------------------------------------


def _plan(tmp_path, variant):
    plan = json.loads(kaggle_plan.PLAN.read_text(encoding="utf-8"))
    plan["stage1_variant"] = variant
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def _labels(path, stage):
    out = {}
    for part in kaggle_plan.PARTS:
        n = 1
        while True:
            try:
                out.setdefault(part, []).append(kaggle_plan.resolve(part, stage, n, path=path)["label"].split("-", 3)[3])
            except ValueError:
                break
            n += 1
    return out


def test_plan_assigns_every_run_to_one_part_as_designed(tmp_path):
    assert _labels(_plan(tmp_path, "all_arms"), "1") == {
        "A": ["baseline", "lung_m0.10_clahe_on"], "B": ["full_clahe_on"],
        "C": ["lung_m0.10_clahe_off", "baseline_replicate1"]}
    assert _labels(_plan(tmp_path, "no_crop_arms"), "1") == {
        "A": ["baseline"], "B": ["full_clahe_on"], "C": ["baseline_replicate1"]}
    assert _labels(_plan(tmp_path, "baseline_only"), "1") == {"A": ["baseline"], "B": [], "C": ["baseline_replicate1"]}
    assert _labels(_plan(tmp_path, "all_arms"), "2") == {"A": [], "B": ["final_640"], "C": ["final_512"]}


def test_plan_refuses_until_the_team_records_the_stage1_variant_and_builds_trainer_args(tmp_path):
    with pytest.raises(ValueError, match="Stage 1 variant"):
        kaggle_plan.resolve("A", "1", path=_plan(tmp_path, None))     # an unset variant is refused
    assert kaggle_plan.resolve("A", "1")["label"] == "stage1-no_crop_arms-A1-baseline"   # the committed choice
    path = _plan(tmp_path, "all_arms")
    run = kaggle_plan.resolve("C", "1", 2, path=path)
    assert run["args"] == ["--config", "dfine_512.yaml", "--part", "C", "--ablation-view", "full",
                           "--ablation-clahe", "off", "--replicate", "1"]
    lung = kaggle_plan.resolve("A", "1", 2, path=path)["args"]
    assert lung[-2:] == ["--ablation-margin", "0.10"]
    final = kaggle_plan.resolve("B", "2", path=path)
    assert final["args"] == ["--config", "dfine_640.yaml", "--part", "B"]
    spare = kaggle_plan.resolve("A", "2", rerun_of=("C", 1), path=path)
    assert spare["args"] == ["--config", "dfine_512.yaml", "--part", "A", "--rerun-of", "C1"]
    assert spare["rerun_of"] == ["C", 1]
    with pytest.raises(ValueError, match="spare"):
        kaggle_plan.resolve("B", "2", rerun_of=("C", 1), path=path)
    with pytest.raises(ValueError, match="has 0 run"):
        kaggle_plan.resolve("A", "2", path=path)


def test_plan_cli_prints_the_run_and_turns_every_wrong_choice_into_a_usage_error(tmp_path, capsys):
    path = str(_plan(tmp_path, "all_arms"))
    (tmp_path / "unset").mkdir()
    unset = str(_plan(tmp_path / "unset", None))
    assert kaggle_plan.main(["--part", "A", "--stage", "2", "--rerun-of", "B", "1", "--plan", path]) == 0
    label, args = capsys.readouterr().out.splitlines()
    assert label == "stage2-finals-B1-final_640" and args.endswith("--part A --rerun-of B1")
    for wrong in (["--part", "a", "--stage", "1"],                       # lowercase part
                  ["--part", "A", "--stage", "3"],                       # no such stage
                  ["--part", "A", "--stage", "1", "--plan", unset],      # variant not recorded
                  ["--part", "A", "--stage", "1", "--run-number", "3", "--plan", path],
                  ["--part", "A", "--stage", "1", "--run-number", "0", "--plan", path],
                  ["--part", "B", "--stage", "2", "--rerun-of", "C", "1", "--plan", path],   # spare is Part A
                  ["--part", "A", "--stage", "2", "--rerun-of", "c", "1", "--plan", path],   # lowercase source
                  ["--part", "A", "--stage", "1", "--rerun-of", "B", "1", "--plan", path]):  # Stage 1 never reruns
        with pytest.raises(SystemExit) as exit_info:
            kaggle_plan.main(wrong)
        assert exit_info.value.code == 2, wrong
    assert capsys.readouterr().out == ""                                  # nothing printed for a refused run


def test_trainer_parser_accepts_every_plan_entry(tmp_path, monkeypatch, capsys):
    from p3_det.train import run as tr

    path = _plan(tmp_path, "all_arms")
    monkeypatch.setattr(tr, "KAGGLE_WORKING", tmp_path / "working")
    seen = []
    monkeypatch.setattr(tr.DataPaths, "default", staticmethod(lambda **kw: (_ for _ in ()).throw(ValueError("stop"))))
    for stage in ("1", "2"):
        for part in kaggle_plan.PARTS:
            for n in (1, 2):
                try:
                    run = kaggle_plan.resolve(part, stage, n, path=path)
                except ValueError:
                    continue
                argv = [*run["args"], "--kaggle-evidence-dir", str(tmp_path / "working/p3-evidence"),
                        "--r7-approval-ref", "ref", "--kaggle-release-index-sha256", "a" * 64]
                with pytest.raises(SystemExit) as exc:
                    tr.main(argv)
                assert exc.value.code == 2 and capsys.readouterr().err.strip().endswith("error: stop")
                seen.append(run["label"])
    assert len(seen) == 7


# --- data gate -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return make_fake_release(tmp_path_factory.mktemp("release") / "data", n_per_split=6)


def _load(index: Path) -> DataPaths:
    from p3_det.data.config import ReleaseIndex

    return DataPaths(index.parents[2], release=ReleaseIndex.load(index))


def test_fake_release_passes_the_data_gate_with_counts_only(release, capsys):
    result = verify_extract(_load(release), clahe=False)
    assert result["counts"]["c01_train_development"] == 12 and result["counts"]["c04_rows"] == 12
    assert result["counts"]["image_files"] == 24 and result["counts"]["image_files_hash_checked"] == 24
    assert result["pixel_digest_matches_index"] is True
    assert verify_extract(_load(release), clahe=True)["counts"]["image_files_hash_checked"] == 24
    with open(release.parents[2] / "data/splits/tbx11k_splits_v1.csv", newline="") as f:
        ids = [row["image_id"] for row in csv.DictReader(f)]
    assert not any(image_id in json.dumps(result) for image_id in ids)


def _copy(release: Path, tmp_path: Path) -> Path:
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(release.parents[2], root)
    return root / "data/releases/tbx11k.json"


def _reindex(index: Path, key: str) -> None:
    doc = json.loads(index.read_text())
    root = index.parents[2]
    doc["files"][key]["sha256"] = hashlib.sha256((root / doc["files"][key]["path"]).read_bytes()).hexdigest()
    index.write_text(json.dumps(doc))


def test_data_gate_refuses_extra_changed_or_missing_images(release, tmp_path):
    index = _copy(release, tmp_path)
    folder = index.parents[2] / "data/processed/v1/tbx11k/img512"
    images = sorted(folder.iterdir())
    (folder / "x9999.png").write_bytes(images[0].read_bytes())
    with pytest.raises(ValueError, match="1 files that the release index does not list"):
        verify_extract(_load(index), clahe=False)
    (folder / "x9999.png").unlink()
    images[1].write_bytes(images[1].read_bytes() + b"\0")
    with pytest.raises(ValueError, match="1 image files differ"):
        verify_extract(_load(index), clahe=False)
    images[1].unlink()
    with pytest.raises(ValueError, match="1 C04 images are missing"):
        verify_extract(_load(index), clahe=False)


def test_data_gate_refuses_sealed_rows_in_c04_c05_c06(tmp_path):
    root = make_fake_p1_tree(tmp_path / "full", n_per_split=6, full_annotations=True)
    c01 = root / "data/splits/tbx11k_splits_v1.csv"
    rows = [r for r in csv.DictReader(c01.open(newline="")) if r["split"] in ("train", "development")]
    with c01.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = {"c01": "data/splits/tbx11k_splits_v1.csv", "c04": "data/processed/v1/manifest.parquet"}
    with pytest.raises(ValueError, match="C04 lists 24 images outside"):
        verify_extract(_load(write_release_index(root, keys)), clahe=False)
    keys = {"c01": keys["c01"], "c04": keys["c04"], "c06.development.m0.10": "data/boxes/v1/coco_internal_test_m0.10.json"}
    import pyarrow as pa
    import pyarrow.parquet as pq
    allowed = {r["image_id"] for r in rows}
    manifest = root / "data/processed/v1/manifest.parquet"
    pq.write_table(pa.Table.from_pylist([r for r in pq.read_table(manifest).to_pylist() if r["image_id"] in allowed]),
                   manifest)
    with pytest.raises(ValueError, match="C06 development.m0.10 lists 6 images outside"):
        verify_extract(_load(write_release_index(root, keys)), clahe=False)
    keys = {"c01": keys["c01"], "c04": keys["c04"], "c05": "data/processed/v1/lung_roi.parquet"}
    with pytest.raises(ValueError, match="C05 lists 96 images outside"):
        verify_extract(_load(write_release_index(root, keys)), clahe=False)


def test_data_gate_needs_per_image_hashes_for_the_images_a_run_uses(release, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    index = _copy(release, tmp_path)
    manifest = index.parents[2] / "data/processed/v1/manifest.parquet"
    rows = pq.read_table(manifest).to_pylist()
    for row in rows:
        row["sha256_img512_clahe"] = None
    pq.write_table(pa.Table.from_pylist(rows), manifest)
    _reindex(index, "c04")
    assert verify_extract(_load(index), clahe=False)["counts"]["image_files_hash_checked"] == 24  # store hashes
    with pytest.raises(ValueError, match="no per-image sha256_img512_clahe"):
        verify_extract(_load(index), clahe=True)


def test_fake_tree_and_release_mirror_p1_clahe_layout(release, tmp_path):
    import pyarrow.parquet as pq

    full = make_fake_p1_tree(tmp_path / "full", n_per_split=2)
    main = pq.read_table(full / "data/processed/v1/manifest.parquet").column_names
    assert "path_img512_clahe" not in main and "sha256_img512_clahe" not in main      # P1 store.py: no column
    store = pq.read_table(full / "data/processed/v1-clahe/manifest.parquet").to_pylist()
    assert all(row["path_img512"].startswith("data/processed/v1-clahe/tbx11k/img512/") for row in store)
    index = json.loads(release.read_text())
    assert "c04.clahe" in index["files"]                       # the extract: own store plus the columns
    columns = pq.read_table(release.parents[2] / index["files"]["c04"]["path"]).column_names
    assert {"path_img512_clahe", "sha256_img512_clahe"} <= set(columns)


def test_data_gate_checks_the_clahe_store(release, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    index = _copy(release, tmp_path)
    root = index.parents[2]
    store = root / json.loads(index.read_text())["files"]["c04.clahe"]["path"]
    rows = pq.read_table(store).to_pylist()
    pq.write_table(pa.Table.from_pylist([*rows, {**rows[0], "image_id": "x9999"}]), store)
    _reindex(index, "c04.clahe")
    with pytest.raises(ValueError, match="C04 CLAHE lists 1 images outside"):
        verify_extract(_load(index), clahe=False)
    rows[0] = {**rows[0], "sha256_img512": "0" * 64}
    pq.write_table(pa.Table.from_pylist(rows), store)
    _reindex(index, "c04.clahe")
    with pytest.raises(ValueError, match="CLAHE store and the C04 CLAHE columns differ"):
        verify_extract(_load(index), clahe=False)
    pq.write_table(pa.Table.from_pylist(rows[1:]), store)
    _reindex(index, "c04.clahe")
    with pytest.raises(ValueError, match="CLAHE store does not list the same images as C04"):
        verify_extract(_load(index), clahe=False)


def test_data_gate_refuses_files_anywhere_in_the_root_that_the_index_does_not_list(release, tmp_path):
    index = _copy(release, tmp_path)
    root = index.parents[2]
    sibling = root / "data/processed/v1/tbx11k/img512_internal_test"
    sibling.mkdir()
    image = next((root / "data/processed/v1/tbx11k/img512").iterdir())
    for k in range(5):
        (sibling / f"x{k}.png").write_bytes(image.read_bytes())
    with pytest.raises(ValueError, match="5 files that the release index does not list"):
        verify_extract(_load(index), clahe=False)
    for path in sibling.iterdir():
        path.unlink()
    sibling.rmdir()
    (root / "data/splits/full_copy.csv").write_bytes((root / "data/splits/tbx11k_splits_v1.csv").read_bytes())
    with pytest.raises(ValueError, match="1 files that the release index does not list"):
        verify_extract(_load(index), clahe=False)
    (root / "data/splits/full_copy.csv").unlink()
    doc = json.loads(index.read_text())
    (root / "NOTICE.md").write_text("attribution")
    doc["other_files"] = ["NOTICE.md"]                        # declared extras (NOTICE, hash manifest) pass
    index.write_text(json.dumps(doc))
    assert verify_extract(_load(index), clahe=False)["pixel_digest_matches_index"] is True


def link_dir(link: Path, target: Path, kind: str) -> None:
    """A directory symlink or (Windows) junction at ``link``; skips the test if the OS refuses it."""
    if kind == "junction":
        if sys.platform != "win32":
            pytest.skip("junctions are Windows only")
        import _winapi

        _winapi.CreateJunction(str(target.resolve()), str(link))
        return
    try:
        link.symlink_to(target.resolve(), target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot create symlinks")


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_data_gate_refuses_a_symlink_or_junction_anywhere_in_the_root(release, tmp_path, kind):
    index = _copy(release, tmp_path)
    root = index.parents[2]
    outside = tmp_path / "outside"
    outside.mkdir()
    image = next((root / "data/processed/v1/tbx11k/img512").iterdir())
    for k in range(3):
        (outside / f"x{k}.png").write_bytes(image.read_bytes())
    link_dir(root / "data/processed/v1/tbx11k/img512_internal_test", outside, kind)
    with pytest.raises(ValueError, match="1 symlinks or junctions"):
        verify_extract(_load(index), clahe=False)


def test_data_gate_refuses_a_symlinked_file(release, tmp_path):
    index = _copy(release, tmp_path)
    root = index.parents[2]
    (tmp_path / "outside.csv").write_bytes(b"x")
    try:
        (root / "data/splits/full_copy.csv").symlink_to(tmp_path / "outside.csv")
    except OSError:
        pytest.skip("this account cannot create symlinks")
    with pytest.raises(ValueError, match="1 symlinks or junctions"):
        verify_extract(_load(index), clahe=False)


def test_data_gate_requires_the_c04_pixel_digest_over_ok_rows(release, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    index = _copy(release, tmp_path)
    doc = json.loads(index.read_text())
    digest = doc["files"]["c04"].pop("pixel_digest")
    index.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="no 64-hex C04 pixel digest"):
        verify_extract(_load(index), clahe=False)
    doc["files"]["c04"]["pixel_digest"] = {"value": "0" * 64}
    index.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="pixel digest differs"):
        verify_extract(_load(index), clahe=False)
    doc["files"]["c04"]["pixel_digest"] = digest                # unreadable rows are not part of P1's digest
    index.write_text(json.dumps(doc))
    manifest = index.parents[2] / doc["files"]["c04"]["path"]
    rows = pq.read_table(manifest).to_pylist()
    rows[0]["decode_status"] = "unreadable"
    pq.write_table(pa.Table.from_pylist(rows), manifest)
    _reindex(index, "c04")
    from PIL import Image

    from tbcore.hashing import pixel_digest, pixel_sha256
    ok = {}
    for row in rows[1:]:
        with Image.open(index.parents[2] / row["path_img512"]) as im:
            ok[row["image_id"]] = pixel_sha256(np.asarray(im))
    doc = json.loads(index.read_text())
    doc["files"]["c04"]["pixel_digest"] = {"value": pixel_digest(ok)}
    index.write_text(json.dumps(doc))
    assert verify_extract(_load(index), clahe=False)["pixel_digest_matches_index"] is True


# --- environment -----------------------------------------------------------------------------------


def _env(**changes):
    return {"gpu": "Tesla T4", "visible_gpu_count": 1, "part": "A", **changes}


def test_gpu_rule_is_one_tesla_t4_for_every_session():
    assert run_environment.gpu_problems(_env(), []) == []
    assert run_environment.gpu_problems(_env(gpu="Tesla P100-PCIE-16GB"), []) == [
        "GPU is Tesla P100-PCIE-16GB, not Tesla T4"]
    assert "set CUDA_VISIBLE_DEVICES=0" in run_environment.gpu_problems(_env(visible_gpu_count=2), [])[0]
    assert run_environment.gpu_problems(_env(gpu=None), [])[0] == "GPU is none, not Tesla T4"
    assert run_environment.gpu_problems(_env(), [_env(gpu="NVIDIA L4")])[-1].startswith("GPU differs")


def test_environment_record_has_versions_freeze_hash_and_seeding():
    from p3_ops.seed import set_seed

    env = run_environment.collect("cpu", set_seed(0), part="B", code_bundle_sha256="c" * 64, dfine_commit="d")
    assert env["part"] == "B" and env["gpu"] is None and env["torch"]
    assert len(env["pip_freeze_sha256"]) == 64 and env["pip_freeze_packages"] > 10
    assert env["seed_util"] == "tbcore.seed.set_all"                  # full checkout includes tbcore
    sig = run_environment.signature({"environments": [env], "code_snapshot": {"manifest_sha256": "c" * 64}})
    assert sig["code_bundle_sha256"] == "c" * 64 and "cudnn.deterministic" in sig["seeding"]


LOCK = ["calflops", "faster-coco-eval", "loguru", "matplotlib", "pyarrow", "pycocotools", "pydantic", "pyyaml",
        "scipy", "tensorboard", "transformers"]


def _freeze_env(lines, **changes):
    return {"gpu": "Tesla T4", "torch": "2.6.0", "cuda": "12.4", "cudnn": 90100, "seed_util": "tbcore.seed.set_all",
            "cudnn_deterministic": True, "cudnn_benchmark": False, "pip_freeze_lines": lines,
            "pip_freeze_sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(), "lock_packages": LOCK,
            **changes}


FREEZE = ["numpy==2.1.0", "rich==13.0.0", "scipy==1.17.1", "torch==2.6.0+cu124", "torchvision==0.21.0+cu124"]


def test_freeze_lines_are_recorded_and_only_pinned_packages_are_strict():
    from p3_ops.seed import set_seed

    env = run_environment.collect("cpu", set_seed(0))
    assert env["pip_freeze_lines"] == sorted(env["pip_freeze_lines"])
    assert len(env["pip_freeze_lines"]) == env["pip_freeze_packages"]

    def meta(lines):
        return {"environments": [_freeze_env(lines)]}

    other = [line.replace("rich==13.0.0", "rich==14.0.0") for line in FREEZE]
    report = run_environment.check_comparable({"a": meta(FREEZE), "b": meta(other)})
    assert report["mismatches"] == [] and report["freeze_other_differences"] == ["rich"]
    for pinned in ("scipy==1.17.1", "numpy==2.1.0", "torchvision==0.21.0+cu124"):
        changed = [f"{line.split('==')[0]}==9.9.9" if line == pinned else line for line in FREEZE]
        with pytest.raises(Refused, match="differ in pinned_packages"):
            run_environment.check_comparable({"a": meta(FREEZE), "b": meta(changed)})


def test_each_session_records_the_lock_list_it_ran_with():
    from p3_ops.seed import set_seed

    assert run_environment.collect("cpu", set_seed(0))["lock_packages"] == LOCK


def test_a_missing_or_failed_pip_freeze_is_never_comparable():
    failed = _freeze_env([], pip_freeze_sha256=None)                # what collect() records when pip fails
    for a, b in ((failed, dict(failed)), ({k: v for k, v in failed.items() if not k.startswith("pip_")}, failed)):
        with pytest.raises(Refused, match="differ in pinned_packages"):
            run_environment.check_comparable({"a": {"environments": [a]}, "b": {"environments": [b]}})


def test_strict_packages_come_from_each_runs_own_lock_list():
    other = [line.replace("rich==13.0.0", "rich==14.0.0") for line in FREEZE]
    lock = [*LOCK, "rich"]                                          # rich pinned in the lock these runs used
    with pytest.raises(Refused, match="differ in pinned_packages"):
        run_environment.check_comparable({"a": {"environments": [_freeze_env(FREEZE, lock_packages=lock)]},
                                          "b": {"environments": [_freeze_env(other, lock_packages=lock)]}})
    with pytest.raises(Refused, match="differ in .*lock_packages"):  # the two runs pinned different packages
        run_environment.check_comparable({"a": {"environments": [_freeze_env(FREEZE)]},
                                          "b": {"environments": [_freeze_env(FREEZE, lock_packages=lock)]}})
    unrecorded = {k: v for k, v in _freeze_env(FREEZE).items() if k != "lock_packages"}
    with pytest.raises(Refused, match="differ in lock_packages"):     # no recorded lock list: never comparable
        run_environment.check_comparable({"a": {"environments": [unrecorded]},
                                          "b": {"environments": [dict(unrecorded)]}})


@pytest.mark.parametrize(("change", "field"), [
    ({"init": {"sha256": "b" * 64}}, "init_weights_sha256"),
    ({"deps_manifest_sha256": "e" * 64}, "deps_manifest_sha256"),
])
def test_init_weights_and_deps_manifest_are_compared(change, field):
    base = {"environments": [_freeze_env(FREEZE)], "init": {"sha256": "a" * 64}, "deps_manifest_sha256": "d" * 64}
    assert run_environment.check_comparable({"a": base, "b": dict(base)})["mismatches"] == []
    with pytest.raises(Refused, match=f"differ in {field}"):
        run_environment.check_comparable({"a": base, "b": {**base, **change}})


def test_notebook_budget_is_an_absolute_deadline_from_notebook_start():
    nb = json.loads((REPO / "notebooks/p3/p3_06_train_dfine.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "'--session-deadline-unix', f'{NOTEBOOK_STARTED + SESSION_BUDGET_HOURS * 3600:.0f}'" in code
    assert "'--deps-manifest-sha256', DEPS_MANIFEST_SHA256" in code


# --- D17 tie rule ------------------------------------------------------------------------------------


def test_best_checkpoint_follows_the_logged_value_and_earliest_tie():
    from p3_det.train import run as tr

    values = [0.4, 0.512341, 0.512343, 0.5]                # epochs 1 and 2 differ only below 1e-5
    best, best_epochs = -1.0, []
    for epoch, value in enumerate(values):
        if tr.is_new_best(value, best):
            best_epochs.append(epoch)
        best = max(best, tr.logged_ap50(value))
    log = [{"epoch": str(e), "dev_ap50": str(tr.logged_ap50(v))} for e, v in enumerate(values)]
    assert best_epochs[-1] == lock_checkpoint.best_epoch(log)[0] == 1


@pytest.mark.parametrize("offset_hours", [12.5, 24.0, -0.1, 0.0])
def test_session_deadline_must_fall_within_twelve_hours_of_the_start(offset_hours, capsys, monkeypatch):
    from p3_det.train import run as tr

    monkeypatch.setattr(tr.time, "time", lambda: 1_800_000_000.0)
    with pytest.raises(SystemExit):
        tr.main(["--config", "dfine_512.yaml", "--session-deadline-unix", str(1_800_000_000 + offset_hours * 3600)])
    assert "--session-deadline-unix must be after the start and at most 12 h later" in capsys.readouterr().err


def test_a_session_deadline_within_twelve_hours_passes_that_check(capsys, monkeypatch):
    from p3_det.train import run as tr

    monkeypatch.setattr(tr.time, "time", lambda: 1_800_000_000.0)
    monkeypatch.setenv("TB_MOCK", "1")                       # stop right after the argument checks
    with pytest.raises(SystemExit):
        tr.main(["--config", "dfine_512.yaml", "--session-deadline-unix", str(1_800_000_000 + 12 * 3600)])
    err = capsys.readouterr().err
    assert "Use --smoke for synthetic data" in err and "session-deadline-unix must" not in err


def test_session_budget_leaves_room_for_one_more_epoch_and_the_publish():
    from p3_det.train import run as tr

    budget = 11 * 3600
    assert not tr.budget_exhausted(9 * 3600, 400, budget)
    assert tr.budget_exhausted(budget - tr.PUBLISH_RESERVE_SECONDS - 400, 400, budget)


# --- resume state ----------------------------------------------------------------------------------


def test_resume_restores_ema_scaler_and_every_rng(tmp_path):
    import random

    import numpy as np
    import torch

    from p3_ops.cloud import resume_if_exists, save_checkpoint

    if not (REPO / "third_party/D-FINE/src/optim/ema.py").exists():
        pytest.skip("D-FINE submodule not checked out")
    sys.path.insert(0, str(REPO / "third_party/D-FINE"))
    from src.optim.ema import ModelEMA

    def parts():
        torch.manual_seed(1)
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [500])
        return model, optimizer, scheduler, ModelEMA(model, decay=0.9999, warmups=1000), torch.amp.GradScaler("cpu")

    model, optimizer, scheduler, ema, scaler = parts()
    for _ in range(3):
        scaler.scale(model(torch.randn(8, 4)).sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
        ema.update(model)
    scaler.update(1024.0)
    random.seed(5), np.random.seed(5), torch.manual_seed(5)
    save_checkpoint(model, optimizer, scheduler, 0, {"dev_ap50": 0.1}, 0, tmp_path,
                    extra={"ema": ema, "scaler": scaler})
    expected = (random.random(), np.random.rand(), torch.rand(1).item())

    model2, optimizer2, scheduler2, ema2, scaler2 = parts()
    random.seed(9), np.random.seed(9), torch.manual_seed(9)
    state = resume_if_exists(tmp_path, model2, optimizer2, scheduler2, extra={"ema": ema2, "scaler": scaler2})
    assert state.start_epoch == 1
    assert ema2.updates == 3 and all(torch.equal(a, b) for a, b in zip(
        ema.module.state_dict().values(), ema2.module.state_dict().values()))
    assert scaler2.get_scale() == 1024.0
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected
    # the training sampler is re-seeded from (seed, epoch), so a resumed epoch shuffles identically
    g1, g2 = torch.Generator().manual_seed(0 * 1000 + 1), torch.Generator().manual_seed(0 * 1000 + 1)
    assert torch.equal(torch.randperm(50, generator=g1), torch.randperm(50, generator=g2))


# --- code bundle and deps --------------------------------------------------------------------------


def test_bundle_alone_seeds_through_tbcore_like_a_full_checkout(tmp_path):
    from p3_ops import kaggle_bundle

    archive = zipfile.ZipFile(kaggle_bundle.build(tmp_path / "b.zip"))
    names = archive.namelist()
    assert {"src/tbcore/seed.py", "src/p3_det/configs/kaggle_plan.json", "requirements/p3-kaggle-lock.txt"} <= set(names)
    archive.extractall(tmp_path / "x")
    kaggle_bundle.verify(tmp_path / "x")
    out = subprocess.run([sys.executable, "-I", "-c",
                          "import sys; sys.path.insert(0, 'src'); from p3_ops.seed import set_seed; print(set_seed(0))"],
                         cwd=tmp_path / "x", capture_output=True, text=True, check=True).stdout.strip()
    assert out == "tbcore.seed.set_all"


def test_lock_pins_every_package_and_never_torch():
    lines = [line.strip() for line in (REPO / "requirements/p3-kaggle-lock.txt").read_text().splitlines()
             if line.strip() and not line.startswith("#")]
    assert lines and all("==" in line for line in lines)
    assert not any(line.lower().startswith(("torch", "torchvision", "nvidia")) for line in lines)


def test_deps_dataset_build_verify_and_offline_install_command(tmp_path, monkeypatch):
    from p3_ops import kaggle_deps

    if not (REPO / "third_party/D-FINE/.git").exists():
        pytest.skip("D-FINE checkout not available")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "scipy-1.17.1-cp311-cp311-manylinux2014_x86_64.whl").write_bytes(b"wheel")
    (wheels / "torch-2.6.0-cp311-cp311-manylinux2014_x86_64.whl").write_bytes(b"image provides it")
    weights = tmp_path / "dfine_s_coco.pth"
    weights.write_bytes(b"weights fixture")
    manifest = kaggle_deps.build(tmp_path / "deps", python_version="3.11", weights=weights, wheels_from=wheels)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    deps = kaggle_deps.find(tmp_path)
    doc = kaggle_deps.verify(deps, digest)
    assert sorted(doc["files"]) == ["dfine/dfine.bundle", "p3-kaggle-lock.txt", "weights/dfine_s_coco.pth",
                                    "wheels/scipy-1.17.1-cp311-cp311-manylinux2014_x86_64.whl"]
    cmd = kaggle_deps.install_command(deps, tmp_path / "c.txt")
    assert "--no-index" in cmd and cmd[cmd.index("-c") + 1] == str(tmp_path / "c.txt")
    with pytest.raises(ValueError, match="targets Python 2.7"):
        kaggle_deps.install(deps, dict(doc, python_version="2.7"), REPO / "requirements/p3-kaggle-lock.txt")
    with pytest.raises(ValueError, match="different requirements lock"):
        kaggle_deps.install(deps, doc, REPO / "requirements/p3.txt")
    assert kaggle_deps.restore_dfine(deps, tmp_path / "D-FINE") == doc["dfine_commit"]
    (deps / "weights/dfine_s_coco.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        kaggle_deps.verify(deps, digest)
    (deps / "extra.txt").write_text("x")
    with pytest.raises(ValueError, match="differ from its manifest"):
        kaggle_deps.verify(deps, digest)


def test_data_gate_refuses_a_junction_without_os_path_isjunction(release, tmp_path, monkeypatch):
    """Python 3.11 has no os.path.isjunction; the gate must still see a junction and not walk into it."""
    index = _copy(release, tmp_path)
    root = index.parents[2]
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x0.png").write_bytes(b"x")
    link_dir(root / "data/processed/v1/tbx11k/img512_internal_test", outside, "junction")
    monkeypatch.delattr(os.path, "isjunction", raising=False)
    with pytest.raises(ValueError, match="1 symlinks or junctions"):
        verify_extract(_load(index), clahe=False)
