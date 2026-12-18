# -*- coding: utf-8 -*-
"""Neutral-ID mapping for the blinded P1-07 duplicate review (key-holder: P2).

Gives every candidate pair a random neutral ID and a random left/right order, writes the mapping
to a private file outside the repository, and prints its SHA-256. Only that hash is shared before
the review; the file is revealed after the verdicts are recorded and checked with `verify`.
The file contains a 256-bit random nonce, so the hash cannot be guessed from the pair list.

    py -3 scripts/p2_42_neutral_ids.py make --pairs pairs.csv --batch B01 --out D:/private/b01_mapping.json
    py -3 scripts/p2_42_neutral_ids.py verify --mapping D:/private/b01_mapping.json --sha256 <hash>

pairs.csv needs the columns image_id_a and image_id_b. With an --out ending in .csv, pairs.csv also needs
candidate_id (the ledger rows), and the mapping is written in the format p1_data.p107_record reads
(neutral_label, candidate_id, left, right, swap, nonce), so the posted hash is the one checked at recording.
Do not create a mapping for real use until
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


def make_mapping(pairs, batch, candidates=None):
    """pairs: list of (image_id_a, image_id_b); candidates: their candidate IDs, if known. Returns the mapping dict."""
    if len(set(map(frozenset, pairs))) != len(pairs):
        raise ValueError("duplicate pair in the input")
    used, entries = set(), []
    for i, (a, b) in enumerate(pairs):
        nid = "%s-%s" % (batch, secrets.token_hex(4))
        while nid in used:
            nid = "%s-%s" % (batch, secrets.token_hex(4))
        used.add(nid)
        swapped = secrets.randbelow(2) == 1
        left, right = (b, a) if swapped else (a, b)
        entries.append({"neutral_id": nid, "left": left, "right": right, "swapped": swapped})
        if candidates is not None:
            entries[-1]["candidate_id"] = candidates[i]
    entries.sort(key=lambda e: e["neutral_id"])        # listing order no longer follows the input
    return {"batch": batch, "nonce": secrets.token_hex(32), "pairs": entries}


def mapping_bytes(mapping):
    return json.dumps(mapping, sort_keys=True, indent=1).encode("utf-8")


def mapping_csv_bytes(mapping):
    """The mapping in the p1_data.p107_record format; the nonce is repeated on every row."""
    lines = ["neutral_label,candidate_id,left,right,swap,nonce"]
    lines += ["%s,%s,%s,%s,%d,%s" % (e["neutral_id"], e["candidate_id"], e["left"], e["right"], e["swapped"],
                                     mapping["nonce"]) for e in mapping["pairs"]]
    return ("\n".join(lines) + "\n").encode("utf-8")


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


def read_pairs(path, need_candidates=False):
    """Returns (pairs, candidate IDs or None)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = {"image_id_a", "image_id_b"} | ({"candidate_id"} if need_candidates else set())
    if not rows or not need <= set(rows[0]):
        raise SystemExit("%s needs columns %s" % (path, ", ".join(sorted(need))))
    pairs = [(r["image_id_a"].strip(), r["image_id_b"].strip()) for r in rows]
    candidates = [r["candidate_id"].strip() for r in rows] if need_candidates else None
    if candidates is not None and len(set(candidates)) != len(candidates):
        raise SystemExit("%s repeats a candidate_id" % path)
    return pairs, candidates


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
        as_csv = out.suffix.lower() == ".csv"
        pairs, candidates = read_pairs(a.pairs, need_candidates=as_csv)
        mapping = make_mapping(pairs, a.batch, candidates)
        data = mapping_csv_bytes(mapping) if as_csv else mapping_bytes(mapping)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "xb") as f:                     # "x": never overwrite, even in a race
            f.write(data)
        print("wrote %s (%d pairs)" % (out, len(mapping["pairs"])))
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
