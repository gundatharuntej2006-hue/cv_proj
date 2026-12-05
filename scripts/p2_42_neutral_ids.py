# -*- coding: utf-8 -*-
"""Neutral-ID mapping for the blinded P1-07 duplicate review (key-holder: P2).

Gives every candidate pair a random neutral ID and a random left/right order, writes the mapping
to a private file outside the repository, and prints its SHA-256. Only that hash is shared before
the review; the file is revealed after the verdicts are recorded and checked with `verify`.
The file contains a 256-bit random nonce, so the hash cannot be guessed from the pair list.

    py -3 scripts/p2_42_neutral_ids.py make --pairs pairs.csv --batch B01 --out D:/private/b01_mapping.json
    py -3 scripts/p2_42_neutral_ids.py verify --mapping D:/private/b01_mapping.json --sha256 <hash>

pairs.csv needs the columns image_id_a and image_id_b. Do not create a mapping for real use until
the team has approved the neutral-ID procedure.
"""
import argparse
import csv
import hashlib
import json
import os
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_mapping(pairs, batch):
    """pairs: list of (image_id_a, image_id_b). Returns the mapping dict."""
    if len(set(map(frozenset, pairs))) != len(pairs):
        raise ValueError("duplicate pair in the input")
    used, entries = set(), []
    for a, b in pairs:
        nid = "%s-%s" % (batch, secrets.token_hex(4))
        while nid in used:
            nid = "%s-%s" % (batch, secrets.token_hex(4))
        used.add(nid)
        swapped = secrets.randbelow(2) == 1
        left, right = (b, a) if swapped else (a, b)
        entries.append({"neutral_id": nid, "left": left, "right": right, "swapped": swapped})
    entries.sort(key=lambda e: e["neutral_id"])        # listing order no longer follows the input
    return {"batch": batch, "nonce": secrets.token_hex(32), "pairs": entries}


def mapping_bytes(mapping):
    return json.dumps(mapping, sort_keys=True, indent=1).encode("utf-8")


def private_path(out):
    """Refuse paths inside any git checkout or in a OneDrive-synced folder (R-7)."""
    out = Path(out).resolve()
    if any((p / ".git").exists() for p in out.parents):
        raise SystemExit("refusing to write the mapping inside a git repository: %s" % out)
    synced = [Path(os.environ[k]).resolve() for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
              if os.environ.get(k)]
    if "onedrive" in str(out).lower() or any(s == out or s in out.parents for s in synced):
        raise SystemExit("refusing to write the mapping to a OneDrive-synced folder: %s" % out)
    if out.exists():
        raise SystemExit("refusing to overwrite an existing mapping: %s" % out)
    return out


def read_pairs(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"image_id_a", "image_id_b"} <= set(rows[0]):
        raise SystemExit("%s needs columns image_id_a, image_id_b" % path)
    return [(r["image_id_a"].strip(), r["image_id_b"].strip()) for r in rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make")
    mk.add_argument("--pairs", required=True)
    mk.add_argument("--batch", required=True)
    mk.add_argument("--out", required=True)
    vf = sub.add_parser("verify")
    vf.add_argument("--mapping", required=True)
    vf.add_argument("--sha256", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "make":
        out = private_path(a.out)
        data = mapping_bytes(make_mapping(read_pairs(a.pairs), a.batch))
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "xb") as f:                     # "x": never overwrite, even in a race
            f.write(data)
        print("wrote %s (%d pairs)" % (out, len(json.loads(data)["pairs"])))
        print("SHA-256 commitment: %s" % hashlib.sha256(data).hexdigest())
        return 0
    actual = hashlib.sha256(Path(a.mapping).read_bytes()).hexdigest()
    if actual != a.sha256.strip().lower():
        print("MISMATCH: file %s, commitment %s" % (actual, a.sha256))
        return 1
    print("MATCH: %s" % actual)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
