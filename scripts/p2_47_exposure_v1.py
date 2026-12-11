# -*- coding: utf-8 -*-
"""Exposure re-check for a new C01 version: how many images in each split were already seen by a
P2 model (or a person), by exposure kind. Counts only; no image ID is printed or written.

docs/p2_c01_v0_exposure.md was done by hand for C01 v0. This repeats it for any C01 version from
a list of exposure events, each naming a split of P2's provisional C01:

    [{"event": "R1 sealed rehearsal", "model": "radino_full_clahe0_bin", "source_split": "internal_test",
      "kind": "sealed_rehearsal", "evidence": "artifacts/p2/sealed/seal_rehearsal1.json"}, ...]

kind is one of model_selection, scored_with_labels, sealed_rehearsal (the audit's three) or
trained_on (a head was fitted on those images).

    py -3 scripts/p2_47_exposure_v1.py --c01 <C01 v1 csv> --c01-sha256 <sha> \\
        --provisional <provisional_c01.csv> --provisional-sha256 <sha> \\
        --seal artifacts/p2/sealed/seal_rehearsal1.json \\
        --seal-split git:f23f3f8:artifacts/p2/dryrun/provisional_c01.csv \\
        --exposure-events docs/p2_exposure_events.json \\
        [--human-exposure <csv outside the repo>] --out <run dir>/exposure_c01.json [--fail-if internal_test]

The seal's split_sha256 is checked against the file it scored. R1 hashed the provisional C01 as it
was on 2026-10-14 (git f23f3f8, CRLF checkout): a later commit changed other columns, so the current
provisional file has a different hash although no image changed split. --seal-split names that
file; a git:REV:PATH value is read from git and accepted in either line-ending form. Images exposed
by a sealed_rehearsal event are taken from the verified seal file; all other events from
--provisional. If the seal does not match, the sealed_rehearsal events are refused.

The human-exposure CSV (image_id, who, what) lives outside the repo; a path inside it is refused.
Output: JSON with a count per (C01 split, exposure kind), per event, and the input SHAs, plus a
markdown table next to it. --fail-if SPLIT exits non-zero (after writing) when any image of SPLIT
is exposed to a model or a person; a SPLIT that is not in C01 is refused before anything is written.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("trained_on", "model_selection", "scored_with_labels", "sealed_rehearsal")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_bytes(spec):
    """A path, or git:REV:PATH (read from this repo's history). Returns candidate byte strings: the
    blob as stored and, for git, its CRLF form (the seal hashed a Windows checkout)."""
    if spec.startswith("git:"):
        _, rev, path = spec.split(":", 2)
        raw = subprocess.run(["git", "show", "%s:%s" % (rev, path)], cwd=ROOT, capture_output=True,
                             check=True).stdout
        lf = raw.replace(b"\r\n", b"\n")
        return [lf, lf.replace(b"\n", b"\r\n")]
    return [Path(spec).read_bytes()]


def split_map(data):
    import io
    import pandas as pd
    df = pd.read_csv(io.BytesIO(data), dtype={"image_id": str}, usecols=["image_id", "split"])
    if df.image_id.duplicated().any():
        raise SystemExit("a split file has %d duplicated image_id rows" % int(df.image_id.duplicated().sum()))
    return dict(zip(df.image_id, df.split))


def check_sha(data, expected, what):
    s = sha_bytes(data)
    if s != expected.strip().lower():
        raise SystemExit("%s SHA-256 mismatch: file is %s, expected %s" % (what, s, expected))
    return s


def resolve_seal(seal_path, provisional_bytes, seal_split=None):
    """Which split file the seal scored. Returns (bytes of that file, report)."""
    seal = json.loads(Path(seal_path).read_text(encoding="utf-8"))
    want = seal["split_sha256"]
    rep = {"seal_id": seal.get("seal_id"), "seal_split_sha256": want,
           "provisional_sha256": sha_bytes(provisional_bytes),
           "provisional_matches_seal": sha_bytes(provisional_bytes) == want}
    if rep["provisional_matches_seal"]:
        rep["scored_file"] = "the --provisional file"
        return provisional_bytes, rep
    if seal_split:
        for cand in read_bytes(seal_split):
            if sha_bytes(cand) == want:
                rep["scored_file"] = seal_split
                rep["scored_file_line_endings"] = "CRLF" if b"\r\n" in cand else "LF"
                return cand, rep
        rep["scored_file"] = None
        rep["problem"] = "--seal-split does not hash to the seal's split_sha256"
        return None, rep
    rep["scored_file"] = None
    rep["problem"] = "seal split_sha256 differs from --provisional and no --seal-split was given"
    return None, rep


def exposure(c01, prov, events, seal_map=None, human_ids=None, members=None):
    """Counts per C01 split and kind, and per event. c01/prov/seal_map: image_id -> split.

    members: optional dict, filled with split -> {kind: set of image_ids} for --membership-out."""
    splits = sorted(set(c01.values()))
    by_split = {s: {i for i, v in c01.items() if v == s} for s in splits}
    exposed = {s: {k: set() for k in KINDS} for s in splits}
    per_event = []
    for ev in events:
        src = seal_map if ev["kind"] == "sealed_rehearsal" else prov
        pool = {i for i, v in src.items() if v == ev["source_split"]}
        row = {"event": ev["event"], "kind": ev["kind"], "source_split": ev["source_split"],
               "source_images": len(pool), "in_c01": {}}
        for s in splits:
            hit = by_split[s] & pool
            exposed[s][ev["kind"]] |= hit
            row["in_c01"][s] = len(hit)
        per_event.append(row)
    table = {}
    for s in splits:
        any_model = set().union(*exposed[s].values())
        table[s] = {"images": len(by_split[s]), **{k: len(v) for k, v in exposed[s].items()},
                    "any_model_exposure": len(any_model),
                    "not_in_provisional": len(by_split[s] - prov.keys())}
        if human_ids is not None:
            table[s]["human"] = len(by_split[s] & human_ids)
    if members is not None:
        members.update({s: {"images": by_split[s], **exposed[s]} for s in splits})
    return table, per_event


def load_events(path):
    events = json.loads(Path(path).read_text(encoding="utf-8"))
    for ev in events:
        miss = {"event", "model", "source_split", "kind", "evidence"} - set(ev)
        if miss:
            raise SystemExit("exposure event is missing %s" % sorted(miss))
        if ev["kind"] not in KINDS:
            raise SystemExit("exposure event kind must be one of %s" % ", ".join(KINDS))
    return events


def markdown(rec):
    cols = list(KINDS) + ["any_model_exposure", "not_in_provisional"] + (["human"] if rec["human_exposure"] else [])
    lines = ["# P2 exposure of %s (sha256 %s)" % (rec["c01_file"], rec["c01_sha256"]), "",
             "Counts of images only. Generated by scripts/p2_47_exposure_v1.py on %s." % rec["created"], "",
             "| C01 split | images | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for s, r in rec["by_split"].items():
        lines.append("| %s | %d | " % (s, r["images"]) + " | ".join(str(r[c]) for c in cols) + " |")
    lines += ["", "| event | kind | source split | " + " | ".join(rec["by_split"]) + " |",
              "|---|---|---|" + "---:|" * len(rec["by_split"])]
    for e in rec["events"]:
        lines.append("| %s | %s | %s | " % (e["event"], e["kind"], e["source_split"])
                     + " | ".join(str(e["in_c01"][s]) for s in rec["by_split"]) + " |")
    lines += ["", "Seal check: %s" % json.dumps(rec["seal_check"]), ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c01", required=True)
    ap.add_argument("--c01-sha256", required=True)
    ap.add_argument("--provisional", required=True)
    ap.add_argument("--provisional-sha256", required=True)
    ap.add_argument("--seal", required=True)
    ap.add_argument("--seal-split", default=None, help="the file the seal scored (path or git:REV:PATH)")
    ap.add_argument("--exposure-events", required=True)
    ap.add_argument("--human-exposure", default=None, help="CSV image_id,who,what kept outside the repo")
    ap.add_argument("--out", required=True, help="JSON to write; a .md table is written next to it")
    ap.add_argument("--fail-if", action="append", default=[], metavar="SPLIT")
    ap.add_argument("--membership-out", default=None,
                    help="private CSV outside the repo: image_id, split, one 0/1 column per kind, any_model_exposure")
    ap.add_argument("--membership-split", action="append", default=[], metavar="SPLIT",
                    help="split(s) written to --membership-out (default internal_test)")
    a = ap.parse_args(argv)
    if a.membership_out and Path(a.membership_out).resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit("--membership-out must live outside the repository")

    c01_b = Path(a.c01).read_bytes()
    prov_b = Path(a.provisional).read_bytes()
    c01_sha = check_sha(c01_b, a.c01_sha256, "C01")
    prov_sha = check_sha(prov_b, a.provisional_sha256, "provisional C01")
    events = load_events(a.exposure_events)
    seal_b, seal_rep = resolve_seal(a.seal, prov_b, a.seal_split)
    if seal_b is None and any(e["kind"] == "sealed_rehearsal" for e in events):
        raise SystemExit("cannot place the sealed_rehearsal events: %s" % seal_rep["problem"])
    c01, prov = split_map(c01_b), split_map(prov_b)
    seal_map = split_map(seal_b) if seal_b is not None else None
    if seal_map is not None:
        seal_rep["images_whose_split_differs_from_provisional"] = sum(
            1 for i, v in seal_map.items() if prov.get(i) != v)

    human, human_rep = None, None
    if a.human_exposure:
        hp = Path(a.human_exposure).resolve()
        if hp.is_relative_to(ROOT.resolve()):
            raise SystemExit("--human-exposure must live outside the repository")
        import pandas as pd
        h = pd.read_csv(hp, dtype={"image_id": str})
        if not {"image_id", "who", "what"} <= set(h.columns):
            raise SystemExit("--human-exposure needs columns image_id, who, what")
        human = set(h.image_id)
        human_rep = {"file": hp.name, "sha256": sha_bytes(hp.read_bytes()), "rows": int(len(h)),
                     "images": len(human), "not_in_c01": len(human - c01.keys())}

    members = {}
    by_split, per_event = exposure(c01, prov, events, seal_map, human, members)
    unknown = sorted(set(a.fail_if) - set(by_split))
    if unknown:
        raise SystemExit("--fail-if %s: not a C01 split (C01 has %s); nothing written"
                         % (", ".join(unknown), ", ".join(by_split)))
    member_rep = None
    if a.membership_out:
        msplits = a.membership_split or ["internal_test"]
        bad_m = sorted(set(msplits) - set(by_split))
        if bad_m:
            raise SystemExit("--membership-split %s: not a C01 split; nothing written" % ", ".join(bad_m))
        rows = ["image_id,split," + ",".join(KINDS) + ",any_model_exposure"]
        for s in msplits:
            m = members[s]
            for i in sorted(m["images"]):
                flags = [int(i in m[k]) for k in KINDS]
                rows.append(",".join([i, s] + [str(f) for f in flags] + [str(int(any(flags)))]))
        mb = ("\n".join(rows) + "\n").encode("utf-8")
        mp = Path(a.membership_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_bytes(mb)
        member_rep = {"file": mp.name, "sha256": sha_bytes(mb), "splits": msplits,
                      "rows": len(rows) - 1,
                      "unexposed": {s: by_split[s]["images"] - by_split[s]["any_model_exposure"] for s in msplits},
                      "note": "private image-level file kept outside the repo; share counts and hashes only"}
    ev_hash = {}
    for e in events:
        p = ROOT / e["evidence"]
        ev_hash[e["evidence"]] = sha_bytes(p.read_bytes()) if p.is_file() else "missing"
    rec = {"created": time.strftime("%Y-%m-%d %H:%M"),
           "c01_file": Path(a.c01).name, "c01_sha256": c01_sha,
           "provisional_file": Path(a.provisional).name, "provisional_sha256": prov_sha,
           "exposure_events_sha256": sha_bytes(Path(a.exposure_events).read_bytes()),
           "evidence_sha256": ev_hash, "seal_check": seal_rep, "human_exposure": human_rep,
           "membership": member_rep,
           "by_split": by_split, "events": per_event,
           "note": "Image-ID membership only; no image opened, nothing scored. Counts only."}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(markdown(rec), encoding="utf-8")
    for s, r in by_split.items():
        print("%-18s %5d images | %s" % (s, r["images"], ", ".join(
            "%s %d" % (k, r[k]) for k in list(KINDS) + ["any_model_exposure", "not_in_provisional", "human"] if k in r)))
    print("seal %s: %s" % (seal_rep["seal_id"], "verified (%s)" % seal_rep["scored_file"]
                           if seal_rep["scored_file"] else seal_rep["problem"]))
    print("wrote %s" % out)
    bad = [s for s in a.fail_if if by_split[s]["any_model_exposure"] or by_split[s].get("human", 0)]
    if bad:
        raise SystemExit("exposed images in %s (see %s)" % (", ".join(
            "%s: %d model-exposed%s" % (s, by_split[s]["any_model_exposure"],
                                        ", %d human-exposed" % by_split[s]["human"]
                                        if "human" in by_split[s] else "") for s in bad), out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
