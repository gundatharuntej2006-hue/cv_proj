"""TA-07a inventory: counts from listings and JSON only; image files are never decoded."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "p2_46_ta07a_inventory.py"


def _tree(root):
    imgs = root / "imgs"
    layout = {"health": ["h0001.png", "h0002.png"], "sick": ["s0001.png"], "tb": ["tb0001.png"],
              "extra/da+db/train": ["x1.png"], "test": ["unknown_1.png", "unknown_2.png", "unknown_3.png"]}
    for d, names in layout.items():
        (imgs / d).mkdir(parents=True, exist_ok=True)
        for n in names:
            (imgs / d / n).write_bytes(b"not an image")   # decoding would fail
    lists = root / "lists"
    lists.mkdir()
    tv = ["health/h0001.png", "health/h0002.png", "sick/s0001.png", "tb/tb0001.png"]
    for n, rows in {"TBX11K_train.txt": tv[:3], "TBX11K_val.txt": tv[3:], "TBX11K_trainval.txt": tv,
                    "all_train.txt": tv[:3], "all_val.txt": tv[3:],
                    "all_trainval.txt": tv + ["extra/da+db/train/x1.png"],
                    "all_test.txt": ["test/unknown_%d.png" % i for i in (1, 2, 3)]}.items():
        (lists / n).write_text("\n".join(rows) + "\n", encoding="utf-8")
    js = root / "annotations" / "json"
    js.mkdir(parents=True)
    def j(files):
        return {"images": [{"file_name": f} for f in files], "annotations": [], "categories": []}
    (js / "all_test.json").write_text(json.dumps(j(["test/unknown_%d.png" % i for i in (1, 2, 3)])))
    (js / "all_trainval.json").write_text(json.dumps(j(tv + ["extra/da+db/train/x1.png"])))
    (js / "TBX11K_trainval.json").write_text(json.dumps(j(tv)))


def test_counts_and_reconciliation_from_metadata_only(tmp_path):
    _tree(tmp_path)
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(tmp_path), str(tmp_path / "none.zip")],
                       capture_output=True, text=True, check=True)
    out = json.loads(r.stdout)
    assert out["folder_counts"] == {"health": 2, "sick": 1, "tb": 1, "extra": 1, "test": 3}
    assert out["list_counts"]["all_test.txt"] == 3
    assert out["json"]["all_test.json"]["images"] == 3
    assert out["test_folder_vs_all_test_json"] == {"in_both": 3, "folder_only": 0, "json_only": 0}
    assert out["name_overlap"] == {"test_vs_trainval": 0, "test_vs_extra": 0}
    assert out["c17_population"] == {"TBX11K_trainval_list": 4, "health+sick+tb_files": 4}
    assert "zip_counts" not in out
