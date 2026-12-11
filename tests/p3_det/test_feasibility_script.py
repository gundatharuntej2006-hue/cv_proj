"""P3-01: pure-Python parts of notebooks/p3/p3_01_dfine_feasibility.py (no GPU, no D-FINE run)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("PIL")
pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "p3_01_dfine_feasibility", REPO / "notebooks" / "p3" / "p3_01_dfine_feasibility.py")
feas = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = feas
_spec.loader.exec_module(feas)


def _dfine_generate_scales(base_size, base_size_repeat):
    # Copied from third_party/D-FINE/src/data/dataloader.py @ 956d170 (keep in sync).
    scale_repeat = (base_size - int(base_size * 0.75 / 32) * 32) // 32
    scales = [int(base_size * 0.75 / 32) * 32 + i * 32 for i in range(scale_repeat)]
    scales += [base_size] * base_size_repeat
    scales += [int(base_size * 1.25 / 32) * 32 - i * 32 for i in range(scale_repeat)]
    return scales


@pytest.mark.parametrize("size, expected", [(512, 640), (640, 800)])
def test_max_train_scale_matches_dfine(size, expected):
    assert feas.max_train_scale(size) == expected == max(_dfine_generate_scales(size, 3))


def test_dfine_source_still_matches_copy():
    src = REPO / "third_party" / "D-FINE" / "src" / "data" / "dataloader.py"
    if not src.exists():
        pytest.skip("D-FINE submodule not checked out")
    text = src.read_text()
    assert "int(base_size * 1.25 / 32) * 32 - i * 32" in text


def test_write_config(tmp_path):
    dfine = tmp_path / "D-FINE"
    p = feas.write_config(tmp_path / "c.yml", dfine, "s", 640, tmp_path / "data", 8, 2,
                          amp=True, pretrained=False, run_dir=tmp_path / "run")
    cfg = json.loads(p.read_text())  # JSON is valid YAML for D-FINE's loader
    assert cfg["__include__"] == [str(dfine / "configs/dfine/custom/dfine_hgnetv2_s_custom.yml")]
    assert cfg["eval_spatial_size"] == [640, 640] and cfg["use_amp"] is True
    tl = cfg["train_dataloader"]
    assert tl["total_batch_size"] == 8 and tl["collate_fn"]["base_size"] == 640
    resize = [op for op in tl["dataset"]["transforms"]["ops"] if op["type"] == "Resize"]
    assert resize == [{"type": "Resize", "size": [640, 640]}]
    assert cfg["HGNetv2"] == {"pretrained": False}


def test_summarise_picks_chosen_probe():
    results = {"runs": [{
        "model": "s", "size": 512, "max_train_scale": 640, "chosen_batch": 8,
        "largest_workable_batch": 12, "s_per_epoch_mock": 10.0,
        "probes": [{"batch": 8, "ok": True, "peak_reserved_gb": 9.1},
                   {"batch": 12, "ok": True, "peak_reserved_gb": 14.6},
                   {"batch": 16, "ok": False, "oom": True}],
    }]}
    (row,) = feas.summarise(results)
    assert row["chosen_peak_reserved_gb"] == 9.1 and row["largest_workable_batch"] == 12
    assert list(row) == feas.SUMMARY_FIELDS


def test_smoke_args_are_cpu_and_tiny():
    a = feas.parse_args(["--smoke"])
    assert a.device == "cpu" and a.no_amp and a.no_pretrained and a.models == ["n"]
    assert a.sizes == [512, 640]
    full = feas.parse_args([])
    assert full.sizes == [512, 640] and not full.no_amp and full.device == "cuda"
    assert not full.probe_only and full.peak_limit_gb == 14.0


def test_local_probe_uses_its_own_budget_and_skips_timed_epochs(tmp_path, monkeypatch):
    misc = ModuleType("src.misc")
    misc.dist_utils = SimpleNamespace(setup_distributed=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, "src.misc", misc)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(feas, "set_seed", lambda seed: "test")
    monkeypatch.setattr(feas, "environment", lambda *args: {})
    monkeypatch.setattr(feas, "build_solver", lambda *args: object())
    monkeypatch.setattr(feas, "_reset_cuda", lambda: None)
    monkeypatch.setattr(feas, "probe_batch", lambda solver, batch, scale: {
        "batch": batch, "ok": True, "peak_reserved_gb": {1: 4.5, 2: 5.7}[batch],
    })
    monkeypatch.setattr(feas, "time_epochs", lambda *args: pytest.fail("probe must skip timed epochs"))
    data = tmp_path / "mock_coco"
    data.mkdir()
    (data / "train.json").write_text('{"images": [{}]}')

    args = feas.parse_args(["--work-dir", str(tmp_path), "--models", "s", "--batches", "1", "2",
                            "--probe-only", "--peak-limit-gb", "5.5"])
    report = feas.run(args)
    assert report["settings"]["probe_only"] and report["settings"]["peak_limit_gb"] == 5.5
    assert [entry["largest_workable_batch"] for entry in report["runs"]] == [2, 2]
    assert [entry["chosen_batch"] for entry in report["runs"]] == [1, 1]
    assert all("epoch_times_s" not in entry for entry in report["runs"])
    with pytest.raises(SystemExit):
        feas.parse_args(["--peak-limit-gb", "5.5"])


# --- the Kaggle notebook (P3-01 prep): runnable without shell magics, last cell prints the paste block --------

def test_notebook_cells_are_plain_python_and_end_with_the_paste_block():
    nb = json.loads((REPO / "notebooks/p3/p3_01_dfine_feasibility.ipynb").read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "<cell>", "exec")                                   # no "!" / "%" magics
        assert "<org>" not in src and "TODO" not in src
    assert "paste_block(" in code[-1] and code[-1].count("print(") == 1   # ONE printed block
    assert "--n-train" in code[-2] and "--n-dev" in code[-2]


def test_kaggle_bundle_contains_only_code_and_decision_snapshots(tmp_path):
    import hashlib
    import zipfile
    from p3_ops import kaggle_bundle
    p = kaggle_bundle.build(tmp_path / "b.zip")
    archive = zipfile.ZipFile(p)
    names = archive.namelist()
    assert "notebooks/p3/p3_01_dfine_feasibility.py" in names and "src/p3_det/fill_training_config.py" in names
    assert "requirements/p3.txt" in names and "src/p3_ops/cloud/demo.py" in names
    assert all(Path(n).suffix in {".py", ".yaml", ".ipynb", ".txt", ".json"} for n in names)
    assert not [n for n in names if n.startswith(("third_party", "artifacts", "mock", "data", ".git")) or "__pycache__" in n]
    assert "decisions/p2_clahe.json" in names and "decisions/p2_crop_margin.json" in names
    manifest = json.loads(archive.read("p3_bundle_manifest.json"))
    assert set(manifest["files"]) == set(names) - {"p3_bundle_manifest.json"}
    for name, sha in manifest["files"].items():
        assert hashlib.sha256(archive.read(name)).hexdigest() == sha
    extracted = tmp_path / "extracted"
    archive.extractall(extracted)
    assert kaggle_bundle.verify(extracted) == manifest
    (extracted / "requirements/p3.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot hash mismatch"):
        kaggle_bundle.verify(extracted)


@pytest.mark.parametrize("stray", ["src/yaml.py", "src/p2_cls/__init__.py", "src/p3_det/data/x.pth",
                                   "src/p3_det/data/helper.so"])
def test_kaggle_bundle_verify_refuses_an_unlisted_file_on_the_import_path(tmp_path, stray):
    """The manifest SHA-256 proves the listed files only; an extra module under src/ would run unchecked."""
    import zipfile
    from p3_ops import kaggle_bundle
    extracted = tmp_path / "extracted"
    zipfile.ZipFile(kaggle_bundle.build(tmp_path / "b.zip")).extractall(extracted)
    (extracted / "src/p3_det/__pycache__").mkdir(exist_ok=True)
    (extracted / "src/p3_det/__pycache__/api.cpython-313.pyc").write_bytes(b"bytecode is fine")
    kaggle_bundle.verify(extracted)
    (extracted / stray).parent.mkdir(parents=True, exist_ok=True)
    (extracted / stray).write_text("import os\n")
    with pytest.raises(ValueError, match="unlisted file"):
        kaggle_bundle.verify(extracted)


def test_training_notebook_is_executable_without_shell_magics():
    nb = json.loads((REPO / "notebooks/p3/p3_06_train_dfine.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "<training-cell>", "exec")


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["--out", "x.zip"]])
def test_kaggle_bundle_cli_help_or_a_bad_option_never_builds(argv, monkeypatch, capsys):
    from p3_ops import kaggle_bundle

    monkeypatch.setattr(kaggle_bundle, "build", lambda *a, **k: pytest.fail("built the bundle"))
    with pytest.raises(SystemExit) as exit_info:
        kaggle_bundle.main(argv)
    captured = capsys.readouterr()
    if argv[0].startswith("-h") or argv[0] == "--help":
        assert exit_info.value.code == 0 and "PRIVATE Kaggle dataset" in captured.out
    else:
        assert exit_info.value.code == 2 and "unrecognized arguments" in captured.err
