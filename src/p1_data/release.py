"""P1 dataset release: build and verify the release index, write the TBX11K notice (items 1.3, 1.4).

The index follows the TA-34/35 draft v3 (``docs`` draft "dataset release index"); it is **not approved**,
so every index this tool writes has ``status: provisional`` and an empty ``approved_by``. Three commands:

``build``
    Reads a small JSON spec (which files belong to the release), hashes every file, counts rows, links
    ``built_from`` and pixel digests, and writes ``data/releases/<release_id>.json`` together with
    ``data/releases/<release_id>.NOTICE.md`` (TBX11K attribution and licence statements, no image IDs).
    The index is verified *before* anything is written, and a release is immutable: an existing index
    or notice with different content is never replaced. ``--set-current`` also writes ``CURRENT``.

``verify``
    The release-index check of item 1.4, runnable by P1 and by every consumer. It re-hashes every file
    under the data root and checks rows, ``built_from`` links, the C04 pixel-digest links, the C01
    build report (required for every non-mock release), the notice, and that no image ID appears in
    the index or the notice. ``--deep`` also reads every C04 PNG: the pixel digest is recomputed and each
    file must have its ``sha256_img512`` bytes (missing or changed files are counted, never named).
    ``--expect C01=<sha256>`` compares a file with the hash received through
    the agreed R-7 handoff. ``--handoff`` is the recipient's TA-17 item 2.13 scope check: every C04,
    C05 and C06 row must be a core TBX11K train or development image, checked from metadata before any
    PNG is read; if it fails, ``--deep`` reads nothing.

``notes``
    Renders the "[at release]" facts of the C01 release notes (identity, outcome counts, split sizes)
    from the C01 v1 build report and the index, as Markdown. With ``--changes`` it adds the C01 change
    list as counts by rule and split move (the file must match the report's ``changes_sha256``); with
    ``--exposure`` (a private CSV of ``member, image_id[, kind]`` declarations) it adds the exposure
    table: images per member and C01 split, and all members together. Counts only, never image IDs.

Spec format for ``build`` (paths are POSIX, relative to the data root)::

    {"release_id": "tbx11k-r1",
     "limitations": ["TBX11K official test not held"],
     "entries": [
       {"contract": "C01", "path": "data/splits/tbx11k_splits_v1.csv", "version": "v1",
        "validation_report": "artifacts/p1/c01_v1_report.json",
        "decisions": [{"id": "D06", "locked": false, "git_sha": null}],
        "built_from": [{"contract": "C17", "path": "artifacts/p2/c17.csv"}]},
       {"contract": "C04", "path": "data/processed/v1/manifest.parquet", "version": "v1",
        "built_from": ["C01"], "pixel_digest": "compute"},
       {"contract": "C06", "path": "data/boxes/v1/coco_train_full.json", "version": "v1",
        "split": "train", "margin": "full", "built_from": ["C01"]}]}

``built_from`` items are either the name of a contract in the same release (C01, C02, C04 or C05, each
at most once per release) or ``{"contract", "path"}`` / ``{"contract", "sha256"}`` for an input outside
it. ``pixel_digest`` on C04 is a 64-hex value, ``"compute"`` (decode every PNG listed in the manifest),
or ``{"value": "unavailable", "reason": ...}``. A second C04 entry with ``"variant": "clahe"`` lists the
optional CLAHE-on store (``make_store --clahe``) with its own pixel digest; ``built_from: ["C04"]`` and
the other contracts' pixel-digest links always mean the standard store.

The index also carries ``files``, the key -> ``{path, sha256}`` map the P3 detector reads
(``docs/p3_detector_preprocessing_protocol.md``): ``c01``, ``c02``, ``c04``, ``c04.clahe``, ``c05``,
``c06.<split>.full`` and ``c06.<split>.m<margin>``, one per entry, with the SHA-256 of the delivered
bytes. ``verify`` requires it on every non-mock release and checks it against the verified entries.

Detector index: the P3 reader accepts only ``format: "tbx11k_release_v1"`` with a ``files`` map
(``docs/p3_detector_preprocessing_protocol.md``). Until TA-34/35 settles one canonical format, the
handoff extract (``p1_data.handoff``) writes both: this index, and ``data/releases/tbx11k.json`` in the
P3 format (``detector_index``: the detector keys of ``files``, plus the C04 pixel digest). The P1
index names it under ``detector_index`` with its SHA-256, and ``verify`` checks that the file has that
hash and is exactly what ``detector_index`` derives from the verified entries.

Hashes are file-byte SHA-256 (``p1_data.store.file_sha256``). The shared hashing rule (TA-36) is still
open; when it is agreed this module should call it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image

from p1_data import store
from p1_data.artifacts import ArtifactConflict, _git, atomic_write_text, publish_bytes, say

INDEX_FORMAT = "P1 release index, DRAFT TA-34/35 v3 (not approved)"
RELEASE_DIR = "data/releases"
SINGLE_CONTRACTS = ("C01", "C02", "C04", "C05")
CONTRACTS = (*SINGLE_CONTRACTS, "C06")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
RELEASE_ID = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}$")
TOP_KEYS = ("format", "release_id", "status", "approved_by", "created_at", "git_sha", "entries")
ENTRY_KEYS = ("contract", "path", "version", "split", "margin", "rows", "sha256", "content_sha256",
              "pixel_digest", "built_from", "validation_report", "decisions")
CONTENT_KEYS = {"C05": ["image_id", "margin"]}  # C04 uses store.manifest_content_sha256
# TA-17 item 2.13 (P4, 2026-12-05): recipients may use the verified core TBX11K train and development
# inputs only. ``verify --handoff`` checks every C04, C05 and C06 row against this before any PNG is read.
VARIANTS = {"C04": ("clahe",)}  # optional extra entries of a single contract
HANDOFF_DATASET = "tbx11k"
HANDOFF_SPLITS = ("train", "development")
CORE_OFFICIAL_SPLITS = ("train", "val")  # the 8,400 core images; official "test" is not core
# The P3 detector's reader format (docs/p3_detector_preprocessing_protocol.md). Written next to this
# index until TA-34/35 decides the canonical format; it is derived from this index, never edited.
DETECTOR_INDEX_FORMAT = "tbx11k_release_v1"
DETECTOR_INDEX = f"{RELEASE_DIR}/tbx11k.json"
DETECTOR_KEYS = ("c01", "c04", "c04.clahe", "c05", "c06.train.full", "c06.development.full", "c06.train.m0.10",
                 "c06.development.m0.10")
EXTRACT_MANIFEST = "extract_sha256.json"  # the handoff extract's folder hash manifest (p1_data.handoff)

# --------------------------------------------------------------------------- notice

TBX11K_CITATION = ("Y. Liu, Y.-H. Wu, Y. Ban, H. Wang and M.-M. Cheng, \"Rethinking Computer-aided "
                   "Tuberculosis Diagnosis\", IEEE/CVF Conference on Computer Vision and Pattern "
                   "Recognition (CVPR), 2020.")
NOTICE_REQUIRED = (  # phrases verify looks for; changing them is a reviewed change
    "TBX11K",
    "Media Computing Lab at Nankai University",
    "https://mmcheng.net/tb/",
    "CC BY 4.0",
    "CC BY-NC-SA 2.0",
    "NonCommercial",
    "Changes made",
    "No warranty",
)
NLM_NOTICE = """
## Shenzhen and Montgomery (C02)

Source: National Library of Medicine, National Institutes of Health, Bethesda, MD, USA. Cite S. Jaeger
et al., "Two public chest X-ray datasets for computer-aided screening of pulmonary diseases", Quant
Imaging Med Surg 4(6), 2014. The providers ask that the datasets are not shared outside the research
group and organisation. C02 lists file names, labels and sizes only; no image is part of this release.
"""


def notice_text(release_id: str, contracts: list[str]) -> str:
    """The attribution and licence notice shipped next to the index. Contains no image IDs."""
    listed = ", ".join(sorted(set(contracts)))
    text = f"""# NOTICE for P1 data release `{release_id}`

This release ({listed}) is derived from the **TBX11K** chest X-ray dataset. It is project-internal
research material for the BAI506 mini project. It is not an official TBX11K release.

## Source and attribution

TBX11K belongs to the Media Computing Lab at Nankai University (https://mmcheng.net/tb/). Please cite:

{TBX11K_CITATION}

and the follow-up papers listed on the project page.

## Licence statements (TA-17 / D05, not yet locked)

- The official project page ("Terms of Use") states CC BY 4.0 for the dataset.
- The annotation files in the official archive label every image CC BY-NC-SA 2.0.
- The official code repository is CC BY-NC-SA 4.0. It covers the code.

No official source reconciles the dataset statements. Until TA-17 is decided, the project treats the
stricter terms as binding for everything derived from TBX11K: **attribution, NonCommercial use only,
ShareAlike** (P1 and P2, 2026-12-03). Use is limited to the purposes and devices approved under TA-17
(P4 item 2.13: on-device, noncommercial use of the verified core train and development inputs).
Moving copies is allowed only by an agreed R-7 method.

## Changes made

The P1 pipeline changed the source material. Images are decoded, converted to 8-bit greyscale and
resized to 512x512 (C04). Each image is assigned to a project split, and confirmed duplicates are
excluded (C01). Boxes are converted to COCO format, in full-image and lung-crop frames (C06). Lung
masks are model-generated (C05). Labels and boxes are otherwise as published by the dataset authors.

## No warranty

No warranty is given, as stated in the licences above. Not for clinical use.
"""
    if "C02" in contracts:
        text += NLM_NOTICE
    return text


def notice_problems(text: str) -> list[str]:
    return [phrase for phrase in NOTICE_REQUIRED if phrase not in text]


# --------------------------------------------------------------------------- helpers


class ReleaseError(ValueError):
    """The spec or the files do not make a valid release."""


def contained(root: Path, rel: str) -> Path:
    """Resolve a POSIX path relative to ``root``; reject absolute paths and escapes."""
    pure = PurePosixPath(rel)
    if not rel or "\\" in rel or pure.is_absolute() or ".." in pure.parts or re.match(r"^[A-Za-z]:", rel):
        raise ReleaseError(f"path must be relative POSIX inside the data root: {rel!r}")
    path = (root / pure).resolve()
    if root.resolve() not in path.parents and path != root.resolve():
        raise ReleaseError(f"path escapes the data root: {rel!r}")
    return path


def _content_sha256(frame: pd.DataFrame, keys: list[str]) -> str:
    canonical = frame.sort_values(keys, kind="mergesort").to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def measure(contract: str, path: Path) -> dict[str, object]:
    """Row/box counts and content hashes read from the file itself."""
    out: dict[str, object] = {"sha256": store.file_sha256(path), "content_sha256": None}
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path, keep_default_na=False)
        out["rows"] = int(len(frame))
        if contract == "C01":
            from p1_data.c01_v1 import frozen_rows_sha256, read_c01
            c01 = read_c01(path)
            out["rows_by_split"] = {k: int(v) for k, v in c01.split.value_counts().sort_index().items()}
            out["frozen_rows_sha256"] = frozen_rows_sha256(c01)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
        out["rows"] = int(len(frame))
        if contract == "C04":
            out["content_sha256"] = store.manifest_content_sha256(frame)
        elif contract in CONTENT_KEYS:
            out["content_sha256"] = _content_sha256(frame, CONTENT_KEYS[contract])
    elif suffix == ".json" and contract == "C06":
        doc = json.loads(path.read_text(encoding="utf-8"))
        out["rows"] = len(doc["images"])
        out["boxes"] = len(doc["annotations"])
    else:
        raise ReleaseError(f"{contract}: unsupported file type {path.name}")
    return out


def image_ids(index: dict, root: Path) -> set[str]:
    """Image IDs of the release's C01 file (to check none leaks into the index or notice)."""
    for entry in index.get("entries", []):
        if entry.get("contract") == "C01":
            try:
                frame = pd.read_csv(contained(root, entry["path"]), usecols=["image_id"], dtype=str)
            except (OSError, ValueError, ReleaseError):
                return set()
            return {i for i in frame.image_id if isinstance(i, str) and len(i) >= 4}
    return set()


def _strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def entry_key(entry: dict) -> tuple:
    """Uniqueness key of an entry: the contract (plus variant), or C06 by split and margin."""
    contract = entry.get("contract")
    if contract in SINGLE_CONTRACTS:
        return (contract, entry["variant"]) if entry.get("variant") is not None else (contract,)
    return (contract, entry.get("split"), entry.get("margin"))


def file_key(entry: dict) -> str:
    """The detector's release key for an entry (``c04``, ``c04.clahe``, ``c06.train.m0.10``, ...)."""
    contract = str(entry.get("contract", "")).lower()
    if entry.get("contract") == "C06":
        margin = entry.get("margin")
        view = "full" if margin == "full" else f"m{float(margin):.2f}"
        return f"c06.{entry.get('split')}.{view}"
    return contract + (f".{entry['variant']}" if entry.get("variant") is not None else "")


def release_files(entries: list[dict]) -> dict[str, dict[str, str]]:
    return {file_key(e): {"path": e.get("path"), "sha256": e.get("sha256")} for e in entries}


def _json_bytes(doc: dict) -> bytes:
    return (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def detector_index(index: dict) -> dict:
    """The P3 detector's ``tbx11k_release_v1`` view of a P1 index: the detector keys of ``files`` (as
    available) with the same paths and SHA-256 values, the C04 pixel digest on ``c04``, and
    ``other_files``: the extract's files the detector does not read (this P1 index, the NOTICE, the
    C01 report and the folder hash manifest), which the P3 data gate allows beside the data."""
    files = index.get("files") or {}
    out = {key: dict(files[key]) for key in DETECTOR_KEYS if key in files}
    c04 = next((e for e in index.get("entries") or []
                if e.get("contract") == "C04" and e.get("variant") is None), None)
    if "c04" in out and c04 is not None:
        out["c04"]["pixel_digest"] = {"value": (c04.get("pixel_digest") or {}).get("value")}
    c01 = next((e for e in index.get("entries") or [] if e.get("contract") == "C01"), {})
    other = [f"{RELEASE_DIR}/{index.get('release_id')}.json", (index.get("notice") or {}).get("path"),
             (c01.get("validation_report") or {}).get("path"), EXTRACT_MANIFEST]
    return {"format": DETECTOR_INDEX_FORMAT, "release_id": index.get("release_id"),
            "status": index.get("status"),
            "derived_from": f"{RELEASE_DIR}/{index.get('release_id')}.json",
            "other_files": sorted({path for path in other if path}),
            "note": "generated by p1_data.release from the P1 index; the canonical format is still open "
                    "(TA-34/35)",
            "files": out}


def detector_index_bytes(index: dict) -> bytes:
    return _json_bytes(detector_index(index))


# --------------------------------------------------------------------------- build


def build_index(spec: dict, root: Path, *, created_at: str | None = None,
                git_sha: str | None = None) -> tuple[dict, str]:
    """Return (index, notice text) for ``spec``. Raises ReleaseError on an invalid spec."""
    release_id = spec.get("release_id", "")
    if not RELEASE_ID.match(release_id):
        raise ReleaseError(f"release_id must match {RELEASE_ID.pattern}: {release_id!r}")
    specs = spec.get("entries") or []
    if not specs:
        raise ReleaseError("spec has no entries")
    seen: set[tuple] = set()
    for item in specs:
        contract = item.get("contract")
        if contract not in CONTRACTS:
            raise ReleaseError(f"unknown contract {contract!r}")
        variant = item.get("variant")
        if variant is not None and variant not in VARIANTS.get(contract, ()):
            raise ReleaseError(f"{contract}: unknown variant {variant!r}")
        key = entry_key(item)
        if key in seen:
            raise ReleaseError(f"duplicate entry {key}")
        seen.add(key)
        if contract == "C06" and (item.get("split") is None or item.get("margin") is None):
            raise ReleaseError(f"C06 entry {item.get('path')!r} needs split and margin")
        if contract == "C01" and not item.get("validation_report"):
            raise ReleaseError("C01 needs validation_report: the p1_data.c01_v1 build report for this file")

    measured = {id(item): measure(item["contract"], contained(root, item["path"])) for item in specs}
    sha_of = {item["contract"]: measured[id(item)]["sha256"]
              for item in specs if item["contract"] in SINGLE_CONTRACTS and item.get("variant") is None}

    pixel_of: dict[int, dict] = {}  # C04 entries (standard and variant): their own pixel digest
    for item in specs:
        if item["contract"] != "C04":
            continue
        value = item.get("pixel_digest")
        if value == "compute":
            manifest = pd.read_parquet(contained(root, item["path"]))
            pixel_of[id(item)] = {"value": store.pixel_digest(store.store_pixel_hashes(manifest, root))}
        elif isinstance(value, str) and HEX64.match(value):
            pixel_of[id(item)] = {"value": value}
        elif isinstance(value, dict) and value.get("value") == "unavailable" and value.get("reason"):
            pixel_of[id(item)] = {"value": "unavailable", "reason": str(value["reason"])}
        else:
            raise ReleaseError("C04 pixel_digest must be 64 hex, 'compute' or "
                               "{'value': 'unavailable', 'reason': ...}")
    c04_digest = next((pixel_of[id(item)] for item in specs
                       if item["contract"] == "C04" and item.get("variant") is None), None)

    entries = []
    for item in specs:
        contract = item["contract"]
        m = measured[id(item)]
        built_from = []
        for ref in item.get("built_from") or []:
            if isinstance(ref, str):
                if ref not in sha_of:
                    raise ReleaseError(f"{item['path']}: built_from {ref!r} is not in this release")
                built_from.append({"contract": ref, "sha256": sha_of[ref]})
            elif isinstance(ref, dict) and ref.get("contract") and ref.get("path"):
                built_from.append({"contract": ref["contract"], "path": ref["path"],
                                   "sha256": store.file_sha256(contained(root, ref["path"]))})
            elif isinstance(ref, dict) and ref.get("contract") and HEX64.match(str(ref.get("sha256", ""))):
                built_from.append({"contract": ref["contract"], "sha256": ref["sha256"]})
            else:
                raise ReleaseError(f"{item['path']}: bad built_from item {ref!r}")
        if contract == "C04":
            pixel = pixel_of[id(item)]
        elif contract == "C02":
            pixel = {"value": "not_applicable"}
        else:
            pixel = {"value": "not_applicable",
                     "built_from_c04": c04_digest["value"] if c04_digest else None}
        report = item.get("validation_report")
        entry = {"contract": contract, "path": item["path"], "version": item.get("version"),
                 "split": item.get("split"), "margin": item.get("margin"), "rows": m["rows"],
                 "sha256": m["sha256"], "content_sha256": m["content_sha256"], "pixel_digest": pixel,
                 "built_from": built_from,
                 "validation_report": ({"path": report, "sha256": store.file_sha256(contained(root, report))}
                                       if report else None),
                 "decisions": list(item.get("decisions") or [])}
        for extra in ("boxes", "rows_by_split", "frozen_rows_sha256"):
            if extra in m:
                entry[extra] = m[extra]
        if item.get("variant") is not None:
            entry["variant"] = item["variant"]
        entries.append(entry)

    contracts = [e["contract"] for e in entries]
    notice = notice_text(release_id, contracts)
    notice_path = f"{RELEASE_DIR}/{release_id}.NOTICE.md"
    index = {
        "format": INDEX_FORMAT, "release_id": release_id, "mock": False, "status": "provisional",
        "approved_by": [], "created_at": created_at, "git_sha": git_sha,
        "p1_code_version": git_sha,
        "paths_relative_to": "data root (TB_DATA_ROOT, default: the repository checkout)",
        "limitations": list(spec.get("limitations") or []),
        "notice": {"path": notice_path,
                   "sha256": hashlib.sha256(notice.encode("utf-8")).hexdigest()},
        "entries": entries,
        "files": release_files(entries),
    }
    return index, notice


# --------------------------------------------------------------------------- verify


def is_mock(index: dict) -> bool:
    """The committed synthetic mock index: ``mock: true`` and a ``mock-`` release ID, nothing else."""
    return index.get("mock") is True and str(index.get("release_id", "")).startswith("mock-")


def _tally(frame: pd.DataFrame) -> dict[str, int]:
    """Out-of-scope rows counted by (dataset, split); counts only, never image IDs."""
    if frame.empty:
        return {}
    keys = frame.fillna("missing").astype(str).agg("/".join, axis=1)
    return {k: int(v) for k, v in keys.value_counts().sort_index().items()}


def handoff_scope(index: dict, root: Path) -> list[tuple[str, bool, object]]:
    """TA-17 item 2.13 recipient check, from metadata only (CSV, Parquet and JSON; no PNG is opened).

    Every C04, C05 and C06 row must be a core TBX11K image (official train or val) whose C01 split is
    train or development; C04 rows must also say so themselves, and each C06 file must be a train or
    development file. Details give counts, never image IDs.
    """
    results: list[tuple[str, bool, object]] = []
    entries = index.get("entries") or []
    c01_entry = next((e for e in entries if e.get("contract") == "C01"), None)
    if c01_entry is None:
        return [("handoff: C01 is in the release (needed to resolve each image's split)", False, "")]
    try:
        c01 = pd.read_csv(contained(root, str(c01_entry.get("path", ""))),
                          usecols=["image_id", "official_split", "split"], dtype=str, keep_default_na=False)
    except (OSError, ValueError, ReleaseError) as exc:
        return [("handoff: C01 readable", False, f"{type(exc).__name__}: {exc}")]
    core = c01[c01.official_split.isin(CORE_OFFICIAL_SPLITS) & c01.split.isin(HANDOFF_SPLITS)]
    allowed = set(core.image_id)
    lookup = c01.drop_duplicates("image_id").set_index("image_id")

    def outside(ids: pd.Series) -> dict[str, int]:
        bad = ids[~ids.isin(allowed)]
        rows = lookup.reindex(bad)[["official_split", "split"]]
        return _tally(rows.rename(columns={"official_split": "official"}))

    for e in entries:
        contract, label = e.get("contract"), f"{e.get('contract')} {e.get('path')}"
        if contract not in ("C04", "C05", "C06"):
            continue
        try:
            path = contained(root, str(e.get("path", "")))
            if contract == "C06":
                doc = json.loads(path.read_text(encoding="utf-8"))
                ids = pd.Series([str(img.get("file_name", "")) for img in doc.get("images", [])], dtype=str)
            else:
                frame = pd.read_parquet(path)
                ids = frame.image_id.astype(str)
        except (OSError, ValueError, KeyError, AttributeError, ReleaseError) as exc:
            results.append((f"handoff: {label} readable", False, f"{type(exc).__name__}: {exc}"))
            continue
        if contract == "C06":
            results.append((f"handoff: {label} is a train or development file",
                            e.get("split") in HANDOFF_SPLITS, {"split": e.get("split")}))
        if contract == "C04":
            own = frame[(frame.dataset.astype(str) != HANDOFF_DATASET)
                        | ~frame.split.astype(str).isin(HANDOFF_SPLITS)]
            results.append((f"handoff: {label} rows are TBX11K train or development",
                            own.empty, {"out_of_scope_rows": _tally(own[["dataset", "split"]])}))
        bad = outside(ids)
        results.append((f"handoff: {label} images are core TBX11K train or development in C01",
                        not bad, {"out_of_scope_rows (official/split)": bad}))
    return results


def _deep_pngs(manifest: pd.DataFrame, root: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Pixel hashes of every ``ok`` row's PNG, plus counts of files that are missing or unreadable and
    of files whose bytes differ from ``sha256_img512`` (e.g. an added metadata chunk, same pixels).
    Counts only: a PNG's file name is its image ID."""
    hashes: dict[str, str] = {}
    counts = {"checked": 0, "unreadable": 0, "changed": 0}
    for image_id, status, rel, digest in zip(manifest.image_id, manifest.decode_status, manifest.path_img512,
                                             manifest.sha256_img512):
        if str(status) != "ok":
            continue
        counts["checked"] += 1
        try:
            data = contained(root, str(rel)).read_bytes()
            with Image.open(io.BytesIO(data)) as image:
                hashes[str(image_id)] = store.pixel_sha256(np.asarray(image))
        except (OSError, ValueError):            # ReleaseError is a ValueError; PIL errors are OSError
            counts["unreadable"] += 1
            continue
        if hashlib.sha256(data).hexdigest() != str(digest):
            counts["changed"] += 1
    return hashes, counts


def verify_index(index: dict, root: Path, *, expect: dict[str, str] | None = None,
                 deep: bool = False, notice: str | None = None, handoff: bool = False) -> dict[str, object]:
    """Check an index against the files under ``root``. ``notice`` overrides reading it from disk.

    ``handoff`` adds the TA-17 item 2.13 recipient scope check (``handoff_scope``). It runs first, and
    if it fails no PNG is read: ``deep`` is then skipped and reported as a failure.
    """
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    pixels_allowed = True
    if handoff:
        for name, ok, detail in handoff_scope(index, root):
            check(name, ok, detail)
        pixels_allowed = all(c["pass"] for c in checks)

    missing = [k for k in TOP_KEYS if k not in index]
    check("index has the top-level fields", not missing, missing)
    if index.get("mock") is True and not is_mock(index):
        check("mock: true only on a mock- release", False, {"release_id": index.get("release_id")})
    check("status is provisional, or approved with approvers",
          index.get("status") == "provisional"
          or (index.get("status") == "approved" and bool(index.get("approved_by"))),
          {"status": index.get("status"), "approved_by": index.get("approved_by")})
    entries = index.get("entries") or []
    check("index has entries", bool(entries))

    keys = [entry_key(e) for e in entries]
    dupes = sorted({str(k) for k in keys if keys.count(k) > 1})
    check("each contract once (C06: once per split and margin)", not dupes, dupes)
    bad_variants = [str(k) for k, e in zip(keys, entries)
                    if e.get("variant") is not None and e.get("variant") not in VARIANTS.get(e.get("contract"), ())]
    if bad_variants:
        check("entry variants are known (C04: clahe)", False, bad_variants)
    if "files" in index or not is_mock(index):
        try:
            expected_files = release_files(entries)
        except (TypeError, ValueError, KeyError) as exc:
            expected_files = f"{type(exc).__name__}: {exc}"
        files = index.get("files")
        check("files map lists every entry's path and SHA-256 (the detector's release keys)",
              files == expected_files,
              {"missing": sorted(set(expected_files) - set(files or {})) if isinstance(expected_files, dict) else
               expected_files,
               "extra_or_different": sorted(k for k, v in (files or {}).items()
                                            if not isinstance(expected_files, dict) or expected_files.get(k) != v)})

    by_contract = {e.get("contract"): e for e in entries
                   if e.get("contract") in SINGLE_CONTRACTS and e.get("variant") is None}
    c04 = by_contract.get("C04")
    c04_value = (c04 or {}).get("pixel_digest", {}).get("value")

    for e in entries:
        label = f"{e.get('contract')} {e.get('path')}"
        bad_keys = [k for k in ENTRY_KEYS if k not in e]
        check(f"{label}: entry fields", not bad_keys, bad_keys)
        try:
            path = contained(root, str(e.get("path", "")))
        except ReleaseError as exc:
            check(f"{label}: path inside the data root", False, str(exc))
            continue
        if not path.is_file():
            check(f"{label}: file exists", False, path.as_posix())
            continue
        try:
            m = measure(str(e.get("contract")), path)
        except (ReleaseError, ValueError, KeyError, OSError) as exc:
            check(f"{label}: readable", False, f"{type(exc).__name__}: {exc}")
            continue
        check(f"{label}: SHA-256 matches", m["sha256"] == e.get("sha256"),
              {"index": e.get("sha256"), "file": m["sha256"]})
        check(f"{label}: rows match", m["rows"] == e.get("rows"), {"index": e.get("rows"), "file": m["rows"]})
        if "boxes" in m:
            check(f"{label}: boxes match", m["boxes"] == e.get("boxes"),
                  {"index": e.get("boxes"), "file": m["boxes"]})
        if m["content_sha256"] is not None or e.get("content_sha256") is not None:
            check(f"{label}: content SHA-256 matches", m["content_sha256"] == e.get("content_sha256"),
                  {"index": e.get("content_sha256"), "file": m["content_sha256"]})
        for extra in ("rows_by_split", "frozen_rows_sha256"):
            if extra in e:
                check(f"{label}: {extra} matches", m.get(extra) == e[extra],
                      {"index": e[extra], "file": m.get(extra)})
        for ref in e.get("built_from") or []:
            target = by_contract.get(ref.get("contract"))
            if ref.get("path"):
                try:
                    actual = store.file_sha256(contained(root, ref["path"]))
                except (OSError, ReleaseError) as exc:
                    actual = f"unreadable: {exc}"
                check(f"{label}: built_from {ref.get('contract')} file matches", actual == ref.get("sha256"),
                      {"index": ref.get("sha256"), "file": actual})
            elif target is not None:
                check(f"{label}: built_from {ref['contract']} is this release's file",
                      target.get("sha256") == ref.get("sha256"),
                      {"built_from": ref.get("sha256"), "entry": target.get("sha256")})
            else:
                check(f"{label}: built_from {ref.get('contract')} has a SHA-256",
                      bool(HEX64.match(str(ref.get("sha256", "")))))
        pixel = e.get("pixel_digest") or {}
        if e.get("contract") == "C04":
            value = pixel.get("value")
            check(f"{label}: pixel digest is a hash, or unavailable with a reason",
                  bool(HEX64.match(str(value))) or (value == "unavailable" and bool(pixel.get("reason"))),
                  pixel)
            if deep and HEX64.match(str(value)) and not pixels_allowed:
                check(f"{label}: --deep skipped, handoff scope failed (no PNG read)", False)
            elif deep and HEX64.match(str(value)):
                try:
                    hashes, files = _deep_pngs(pd.read_parquet(path), root)
                except (OSError, ValueError, KeyError, AttributeError) as exc:
                    check(f"{label}: PNG files readable", False, type(exc).__name__)
                else:
                    actual = store.pixel_digest(hashes)
                    check(f"{label}: PNG files present and byte-identical to sha256_img512",
                          not files["unreadable"] and not files["changed"], files)
                    check(f"{label}: pixel digest recomputed from the PNGs",
                          actual == value and not files["unreadable"], {"index": value, "recomputed": actual})
        elif e.get("contract") != "C02" and c04 is not None:
            check(f"{label}: pixel digest links to this release's C04",
                  pixel.get("value") == "not_applicable" and pixel.get("built_from_c04") == c04_value,
                  pixel)
        report = e.get("validation_report")
        if e.get("contract") == "C01" and not is_mock(index):
            check(f"{label}: C01 build report is named (required for a non-mock release)", bool(report),
                  {"validation_report": report})
        if report:
            try:
                rpath = contained(root, report["path"])
                rsha = store.file_sha256(rpath)
            except (OSError, ReleaseError, KeyError, TypeError) as exc:
                check(f"{label}: validation report readable", False, str(exc))
                continue
            check(f"{label}: validation report SHA-256 matches", rsha == report.get("sha256"),
                  {"index": report.get("sha256"), "file": rsha})
            try:
                doc = json.loads(rpath.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                check(f"{label}: validation report is JSON", False, str(exc))
                continue
            if e.get("contract") == "C01":  # must be a p1_data.c01_v1 build report for this file
                doc = doc if isinstance(doc, dict) else {}
                check(f"{label}: C01 build report passed and names this file",
                      doc.get("all_pass") is True and doc.get("sha256") == m["sha256"]
                      and doc.get("frozen_rows_sha256") == m.get("frozen_rows_sha256"),
                      {"all_pass": doc.get("all_pass"), "report_sha256": doc.get("sha256"),
                       "file_sha256": m["sha256"], "report_frozen_rows": doc.get("frozen_rows_sha256"),
                       "file_frozen_rows": m.get("frozen_rows_sha256")})

    for contract, wanted in (expect or {}).items():
        target = by_contract.get(contract)
        check(f"expected {contract} SHA-256 (from the handoff) matches the index",
              target is not None and target.get("sha256") == wanted,
              {"expected": wanted, "index": (target or {}).get("sha256")})

    notice_info = index.get("notice")
    if index.get("mock") is True and not notice_info:
        check("notice (not required for the synthetic mock index)", True)
        notice_body = ""
    else:
        notice_body = notice
        if notice_body is None:
            try:
                notice_body = contained(root, notice_info["path"]).read_text(encoding="utf-8")
            except (OSError, ReleaseError, KeyError, TypeError) as exc:
                notice_body = None
                check("notice file readable", False, str(exc))
        if notice_body is not None:
            digest = hashlib.sha256(notice_body.encode("utf-8")).hexdigest()
            check("notice SHA-256 matches", digest == (notice_info or {}).get("sha256"),
                  {"index": (notice_info or {}).get("sha256"), "file": digest})
            gaps = notice_problems(notice_body)
            check("notice carries the TBX11K attribution and licence statements", not gaps, gaps)

    named = index.get("detector_index")
    if named is not None:
        try:
            raw = contained(root, str((named or {}).get("path", ""))).read_bytes()
        except (OSError, ReleaseError, AttributeError) as exc:
            check("detector index readable", False, f"{type(exc).__name__}: {exc}")
        else:
            digest = hashlib.sha256(raw).hexdigest()
            check("detector index SHA-256 matches", digest == named.get("sha256"),
                  {"index": named.get("sha256"), "file": digest})
            check(f"detector index ({DETECTOR_INDEX_FORMAT}) is derived from this index's files",
                  raw == detector_index_bytes(index), {"path": named.get("path")})

    ids = image_ids(index, root)
    leaked = sorted({s for s in _strings(index) if s in ids}
                    | {i for i in ids if notice_body and re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", notice_body)})
    check("no image ID in the index or the notice", not leaked, {"count": len(leaked)} if leaked else None)

    return {"release_id": index.get("release_id"), "checks": checks,
            "all_pass": all(c["pass"] for c in checks)}


# --------------------------------------------------------------------------- notes


def _md_sha(value: object) -> str:
    return f"`{value}`" if value else "—"


EXPOSURE_SPLITS = ("train", "development", "calibration", "internal_test", "challenge_test", "excluded_duplicate")


def change_rows(changes_bytes: bytes, expected_sha256: str | None) -> list[str]:
    """Section 3: the C01 change list as counts by reason and split move (no image IDs).

    The bytes must be the change list the build report names (``changes_sha256``)."""
    digest = hashlib.sha256(changes_bytes).hexdigest()
    if digest != expected_sha256:
        raise ReleaseError("the change list does not match the C01 build report's changes_sha256")
    frame = pd.read_csv(io.BytesIO(changes_bytes), dtype=str, keep_default_na=False)
    lines = ["## 3. Change list (counts by rule; the IDs stay in the change list file)", "",
             f"Change list SHA-256 {_md_sha(digest)}, {len(frame)} row(s).", "",
             "| Reason | From split | To split | Images |", "|---|---|---|---|"]
    if frame.empty:
        return lines + ["| (no changes) | — | — | 0 |"]
    counts = frame.groupby(["reason", "from_split", "to_split"], sort=True).size()
    lines += [f"| {reason} | {src} | {dst} | {int(n)} |" for (reason, src, dst), n in counts.items()]
    return lines


def exposure_rows(exposure: pd.DataFrame, c01: pd.DataFrame) -> list[str]:
    """Section 4: declared exposure, per member (and kind) and C01 split, plus all members together.

    ``exposure`` has one row per declared image: ``member``, ``image_id`` and optionally ``kind``.
    Each image is counted once per member and kind. Counts only, never image IDs."""
    missing = {"member", "image_id"} - set(exposure.columns)
    if missing:
        raise ReleaseError(f"exposure declarations lack columns {sorted(missing)}")
    frame = exposure.astype(str).copy()
    frame["kind"] = frame["kind"] if "kind" in frame else "declared"
    split_of = dict(zip(c01.image_id.astype(str), c01.split.astype(str)))
    frame["split"] = frame.image_id.map(split_of).fillna("not in C01")
    columns = [*EXPOSURE_SPLITS, "not in C01"]
    lines = ["## 4. Exposure (declared; images per C01 split, counts only)", "",
             "| Member | Kind | " + " | ".join(columns) + " | Total |",
             "|---|---|" + "---|" * (len(columns) + 1)]

    def row(member: str, kind: str, part: pd.DataFrame) -> str:
        part = part.drop_duplicates("image_id")
        by = part.split.value_counts()
        return (f"| {member} | {kind} | " + " | ".join(str(int(by.get(c, 0))) for c in columns)
                + f" | {len(part)} |")

    for (member, kind), part in frame.groupby(["member", "kind"], sort=True):
        lines.append(row(member, kind, part))
    lines.append(row("All members (distinct images)", "any", frame))
    return lines


def release_notes(index: dict, report: dict, *, report_sha256: str, v0_sizes: dict | None = None,
                  changes_bytes: bytes | None = None, exposure: pd.DataFrame | None = None,
                  c01_frame: pd.DataFrame | None = None) -> str:
    """Markdown for the generated sections of the C01 release notes: identity, outcomes and split
    sizes, plus the change list (``changes_bytes``) and the exposure table (``exposure`` with ``c01_frame``)
    when given."""
    c01 = next((e for e in index.get("entries", []) if e.get("contract") == "C01"), None)
    if c01 is None:
        raise ReleaseError("index has no C01 entry")
    if report.get("sha256") != c01.get("sha256") or report.get("all_pass") is not True:
        raise ReleaseError("the C01 build report does not match the index's C01 file, or did not pass")
    inputs = report.get("inputs", {})
    ledgers = ", ".join(f"`{x['path']}` {_md_sha(x['sha256'])}" for x in inputs.get("ledgers", []))
    inventory = ", ".join(f"`{x['path']}` {_md_sha(x['sha256'])}" for x in inputs.get("inventory", []))
    repro = report.get("reproducibility", {})
    lines = [
        f"## 1. Identity (generated by `p1_data.release notes`, release `{index.get('release_id')}`)",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| File | `{c01['path']}` (`split_version = {c01.get('version')}`) |",
        f"| SHA-256 | {_md_sha(c01['sha256'])} |",
        f"| Built from | C01 v0 {_md_sha(inputs.get('v0', {}).get('sha256'))} and the recorded ledgers {ledgers} |",
        f"| Inventory | {inputs.get('inventory_candidates')} candidates: {inventory} |",
        f"| Tool | `p1_data.c01_v1` at commit {_md_sha(repro.get('git_head'))}; "
        f"build report {_md_sha(report_sha256)} |",
        f"| Frozen-rows hash | {_md_sha(report.get('frozen_rows_sha256'))} (v1.1 must reproduce it) |",
        f"| Change list | {_md_sha(report.get('changes_sha256'))} |",
        f"| Release index | `{RELEASE_DIR}/{index.get('release_id')}.json`, status `{index.get('status')}` |",
        "",
        "## 2. Outcomes",
        "",
        "| Outcome | Count |",
        "|---|---|",
        f"| Confirmed duplicates excluded | {report.get('n_excluded')} |",
        f"| Images moved (unresolved groups, R-6 clause 5) | {report.get('n_moved')} |",
    ]
    for verdict, count in sorted((report.get("verdict_counts") or {}).items()):
        lines.append(f"| Ledger rows `{verdict}` | {count} |")
    lines += [f"| Train-only pairs deferred to v1.1 (`PENDING`) | {report.get('pending_train_only')} |", "",
              "| Split | v0 | v1 |", "|---|---|---|"]
    after = report.get("split_sizes") or {}
    before = v0_sizes or {}
    for split in sorted(set(after) | set(before)):
        lines.append(f"| {split} | {before.get(split, '—')} | {after.get(split, 0)} |")
    if changes_bytes is not None:
        lines += ["", *change_rows(changes_bytes, report.get("changes_sha256"))]
    if exposure is not None:
        if c01_frame is None:
            raise ReleaseError("the exposure table needs the release's C01 file")
        lines += ["", *exposure_rows(exposure, c01_frame)]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI


def _expect(values: list[str]) -> dict[str, str]:
    out = {}
    for value in values:
        contract, _, digest = value.partition("=")
        if contract not in SINGLE_CONTRACTS or not HEX64.match(digest.lower()):
            raise SystemExit(f"--expect must be CONTRACT=<64 hex> with CONTRACT in {SINGLE_CONTRACTS}: {value!r}")
        out[contract] = digest.lower()
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write data/releases/<id>.json and its NOTICE")
    b.add_argument("--spec", type=Path, required=True)
    b.add_argument("--data-root", type=Path, default=Path("."))
    b.add_argument("--set-current", action="store_true", help="also point data/releases/CURRENT at it")
    v = sub.add_parser("verify", help="check an index against the files (item 1.4)")
    v.add_argument("--index", type=Path, required=True)
    v.add_argument("--data-root", type=Path, default=Path("."))
    v.add_argument("--expect", action="append", default=[], metavar="CONTRACT=SHA256")
    v.add_argument("--deep", action="store_true",
                   help="recompute the C04 pixel digest from the PNGs and check each PNG against sha256_img512")
    v.add_argument("--handoff", action="store_true",
                   help="recipient check (TA-17 item 2.13): C04/C05/C06 must be core TBX11K train or "
                        "development only; checked before any PNG is read")
    v.add_argument("--report", type=Path, help="write the check results as JSON here")
    n = sub.add_parser("notes", help="render the generated part of the C01 release notes")
    n.add_argument("--index", type=Path, required=True)
    n.add_argument("--c01-report", type=Path, required=True)
    n.add_argument("--v0", type=Path, help="C01 v0, for the 'before' split sizes")
    n.add_argument("--changes", type=Path, help="the C01 v1 change list (adds section 3)")
    n.add_argument("--exposure", type=Path,
                   help="private CSV of declarations: member,image_id[,kind] (adds section 4)")
    n.add_argument("--data-root", type=Path, default=Path("."),
                   help="data root holding the index's C01 file (for --exposure)")
    n.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if args.command == "build":
        root = args.data_root
        try:
            spec = json.loads(args.spec.read_text(encoding="utf-8"))
            index, notice = build_index(
                spec, root, created_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                git_sha=_git("rev-parse", "HEAD"))
        except (ReleaseError, OSError, ValueError, KeyError) as exc:
            say(f"not built: {type(exc).__name__}: {exc}", stream=sys.stderr)
            return 1
        result = verify_index(index, root, notice=notice)
        for item in result["checks"]:
            say(("PASS " if item["pass"] else "FAIL ") + item["check"])
        if not result["all_pass"]:
            say("verification failed; nothing written", stream=sys.stderr)
            return 1
        index_path = root / RELEASE_DIR / f"{index['release_id']}.json"
        notice_path = root / index["notice"]["path"]
        targets = ((index_path, _json_bytes(index)), (notice_path, notice.encode("utf-8")))
        if index_path.exists() and index_path.read_bytes() != targets[0][1]:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            volatile = ("created_at", "git_sha", "p1_code_version")
            same = {k: v for k, v in existing.items() if k not in volatile} == \
                   {k: v for k, v in index.items() if k not in volatile}
            if not same:
                say(f"{index_path.as_posix()} exists with different content; a release is immutable "
                    "(make a new release_id)", stream=sys.stderr)
                return 2
            if args.set_current:
                atomic_write_text(root / RELEASE_DIR / "CURRENT", index["release_id"] + "\n")
            say(f"{index_path.as_posix()} already describes these files; left unchanged")
            return 0
        try:
            for path, data in reversed(targets):  # notice first: an index never points at a missing notice
                publish_bytes(path, data)
        except ArtifactConflict as exc:
            say(str(exc), stream=sys.stderr)
            return 2
        if args.set_current:
            atomic_write_text(root / RELEASE_DIR / "CURRENT", index["release_id"] + "\n")
        say(f"wrote {index_path.as_posix()} and {notice_path.as_posix()}"
            + (" and CURRENT" if args.set_current else ""))
        return 0

    if args.command == "verify":
        if not args.index.is_file():
            say(f"no index at {args.index.as_posix()}: --index is a path from the current folder, not from "
                "--data-root", stream=sys.stderr)
            return 1
        index = json.loads(args.index.read_text(encoding="utf-8"))
        result = verify_index(index, args.data_root, expect=_expect(args.expect), deep=args.deep,
                              handoff=args.handoff)
        result["index_sha256"] = store.file_sha256(args.index)
        result["verified_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for item in result["checks"]:
            say(("PASS " if item["pass"] else "FAIL ") + item["check"])
        if args.report:
            atomic_write_text(args.report, json.dumps(result, indent=2, default=str) + "\n")
        say(f"{'ALL PASS' if result['all_pass'] else 'FAILED'}: {index.get('release_id')} "
            f"(index {result['index_sha256']})")
        return 0 if result["all_pass"] else 1

    index = json.loads(args.index.read_text(encoding="utf-8"))
    report = json.loads(args.c01_report.read_text(encoding="utf-8"))
    v0_sizes = None
    if args.v0:
        from p1_data.c01_v1 import read_c01
        v0_sizes = {k: int(x) for k, x in read_c01(args.v0).split.value_counts().sort_index().items()}
    try:
        c01 = exposure = None
        if args.exposure:
            exposure = pd.read_csv(args.exposure, dtype=str, keep_default_na=False)
            c01_entry = next((e for e in index.get("entries", []) if e.get("contract") == "C01"), {})
            c01 = pd.read_csv(contained(args.data_root, str(c01_entry.get("path", ""))),
                              usecols=["image_id", "split"], dtype=str, keep_default_na=False)
        text = release_notes(index, report, report_sha256=store.file_sha256(args.c01_report), v0_sizes=v0_sizes,
                             changes_bytes=args.changes.read_bytes() if args.changes else None,
                             exposure=exposure, c01_frame=c01)
    except (ReleaseError, OSError, ValueError) as exc:
        say(f"not rendered: {exc}", stream=sys.stderr)
        return 1
    if args.out:
        atomic_write_text(args.out, text)
    else:
        say(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
