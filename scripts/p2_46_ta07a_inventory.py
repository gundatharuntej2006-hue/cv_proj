"""TA-07a metadata-only inventory: file listings, names, counts, annotation JSON entries.
No image is opened, decoded or hashed."""
import json, os, re, sys, zipfile
from collections import Counter
from pathlib import Path

R = Path(sys.argv[1])          # .../TBX11K
ZIP = Path(sys.argv[2])        # TBX11K.zip
out = {}

def listing(sub):
    return sorted(p.relative_to(R / "imgs").as_posix() for p in (R / "imgs" / sub).rglob("*") if p.is_file())

files = {d: listing(d) for d in ("health", "sick", "tb", "extra", "test")}
out["folder_counts"] = {d: len(v) for d, v in files.items()}
out["test_name_prefixes"] = dict(Counter(re.sub(r"\d+.*$", "", Path(f).name) for f in files["test"]))
out["test_subdirs"] = dict(Counter(str(Path(f).parent) for f in files["test"]))
out["test_extensions"] = dict(Counter(Path(f).suffix for f in files["test"]))

def lst(name):
    p = R / "lists" / name
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

L = {n: lst(n) for n in ("TBX11K_train.txt", "TBX11K_val.txt", "TBX11K_trainval.txt",
                          "all_train.txt", "all_val.txt", "all_trainval.txt", "all_test.txt")}
out["list_counts"] = {n: len(v) for n, v in L.items()}
out["all_test_list_prefix_dirs"] = dict(Counter(v.split("/")[0] for v in L["all_test.txt"]))
out["all_test_list_examples_format"] = L["all_test.txt"][0].count("/")

J = {}
for n in ("all_test.json", "all_trainval.json", "TBX11K_trainval.json"):
    d = json.load(open(R / "annotations" / "json" / n, encoding="utf-8"))
    imgs = d.get("images", [])
    J[n] = {"images": len(imgs), "annotations": len(d.get("annotations", [])),
            "categories": [c.get("name") for c in d.get("categories", [])],
            "file_name_dirs": dict(Counter(i["file_name"].split("/")[0] for i in imgs))}
out["json"] = J

test_json = json.load(open(R / "annotations" / "json" / "all_test.json", encoding="utf-8"))
test_json_names = {Path(i["file_name"]).name for i in test_json["images"]}
test_folder_names = {Path(f).name for f in files["test"]}
test_list_names = {Path(v).name for v in L["all_test.txt"]}
out["test_folder_vs_all_test_json"] = {
    "in_both": len(test_folder_names & test_json_names),
    "folder_only": len(test_folder_names - test_json_names),
    "json_only": len(test_json_names - test_folder_names)}
out["test_folder_vs_all_test_list"] = {
    "in_both": len(test_folder_names & test_list_names),
    "folder_only": len(test_folder_names - test_list_names),
    "list_only": len(test_list_names - test_folder_names)}
folder_only = sorted(test_folder_names - test_json_names)
out["folder_only_prefixes"] = dict(Counter(re.sub(r"\d+.*$", "", n) for n in folder_only))

# ID overlap by file name only (no content): test names vs train/val/extra names
trval_names = {Path(f).name for d in ("health", "sick", "tb") for f in files[d]}
extra_names = {Path(f).name for f in files["extra"]}
out["name_overlap"] = {"test_vs_trainval": len(test_folder_names & trval_names),
                       "test_vs_extra": len(test_folder_names & extra_names)}

# C17 population: 8,400 = TBX11K_trainval list
out["c17_population"] = {"TBX11K_trainval_list": len(L["TBX11K_trainval.txt"]),
                         "health+sick+tb_files": sum(len(files[d]) for d in ("health", "sick", "tb"))}

# archive listing (names and sizes only)
if ZIP.exists():
    with zipfile.ZipFile(ZIP) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
    out["zip_counts"] = dict(Counter(n.split("/")[2] if n.count("/") >= 3 and "/imgs/" in n else "other"
                                     for n in names))

print(json.dumps(out, indent=1))
