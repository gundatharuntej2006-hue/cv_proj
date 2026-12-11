# -*- coding: utf-8 -*-
"""Blinded viewing packets for one P1-07 batch (key-holder: P2, TA-17a v4).

Reads the key holder's CSV mapping (from p2_42_neutral_ids.py make --out *.csv) and writes, for each pair,
one PNG named by its neutral label with the two images side by side at native resolution, in the mapping's
left/right order. Also writes packet_hashes.csv (each viewer records these at the start of a session) and an
empty verdicts_<batch>.csv in the p1_data.p107_record format. Prints counts only, never an image ID.

    py -3 scripts/p2_43_p107_packets.py --mapping <private>/b01_mapping.csv --splits data/splits/tbx11k_splits_v0.csv \
        --raw-root <TBX11K root> --out <private>/B01_packets

The packets hold no image ID and no candidate ID. Run it before the mapping leaves the device; after that the
viewing laptop needs only the packet folder.
"""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
VERDICT_COLUMNS = ("neutral_label", "reviewer_verdict", "reviewer_reasons", "approver_verdict",
                   "approver_reasons", "adjudication_verdict", "adjudication_reasons", "notes")
GAP = 32


def _private_path(out):
    spec = importlib.util.spec_from_file_location("p2_42_neutral_ids", HERE / "p2_42_neutral_ids.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.private_path(out)


def side_by_side(left: Image.Image, right: Image.Image) -> Image.Image:
    left, right = left.convert("L"), right.convert("L")
    h = max(left.height, right.height)
    sheet = Image.new("L", (left.width + GAP + right.width, h), 128)
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.width + GAP, 0))
    return sheet


def build(mapping_rows, paths, out: Path, batch: str):
    out.mkdir(parents=True)
    hashes = []
    for row in sorted(mapping_rows, key=lambda r: r["neutral_label"]):
        sheet = side_by_side(Image.open(paths[row["left"]]), Image.open(paths[row["right"]]))
        target = out / f"{row['neutral_label']}.png"
        sheet.save(target, format="PNG")
        hashes.append((row["neutral_label"], hashlib.sha256(target.read_bytes()).hexdigest()))
    with open(out / "packet_hashes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["neutral_label", "packet_sha256"])
        w.writerows(hashes)
    with open(out / f"verdicts_{batch}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(VERDICT_COLUMNS)
        w.writerows([[label] + [""] * (len(VERDICT_COLUMNS) - 1) for label, _ in hashes])
    return len(hashes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mapping", required=True, type=Path)
    ap.add_argument("--splits", required=True, type=Path, help="C01 split file with image_id and rel_path")
    ap.add_argument("--raw-root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    out = _private_path(a.out)
    with open(a.mapping, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"neutral_label", "left", "right"} <= set(rows[0]):
        raise SystemExit("the mapping needs neutral_label, left and right (p2_42 make --out *.csv)")
    batch = rows[0]["neutral_label"].split("-")[0]
    with open(a.splits, newline="", encoding="utf-8") as f:
        rel = {r["image_id"]: r["rel_path"] for r in csv.DictReader(f)}
    needed = {r[side] for r in rows for side in ("left", "right")}
    missing = [i for i in needed if i not in rel or not (a.raw_root / rel[i]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(needed)} images not found in the split file or raw root")
    n = build(rows, {i: a.raw_root / rel[i] for i in needed}, out, batch)
    print(f"wrote {n} packets, packet_hashes.csv and verdicts_{batch}.csv to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
