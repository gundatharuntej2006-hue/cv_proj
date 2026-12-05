"""P1-04: TBX11K metadata extraction and C01 v0 split generation.

Split policy (work plan P1-04 / C01):
* development = stratified 10% of official train; the rest stays ``train``;
* official val halved (stratified) into ``calibration`` / ``internal_test``;
* stratification by image category; exact per-category counts by largest remainder;
* official test images (when present) become ``challenge_test`` with labels withheld.

Image categories are derived from TBX11K box categories: 1 = ActiveTuberculosis,
2 = ObsoletePulmonaryTuberculosis (latent), 3 = PulmonaryTuberculosis (uncertain).
A TB-folder image with no boxes has no derivable subtype; how it is labelled is a
policy decision, so the caller must pass ``unboxed_tb_policy`` explicitly.

Adapted from the local P1 implementation (``build_split_manifest``).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd

TB_CATEGORIES = {"active_tb", "latent_tb", "active_latent_tb"}
ACTIVE_CATEGORIES = {"active_tb", "active_latent_tb"}
NON_TB_CATEGORIES = {"healthy", "sick_non_tb"}
ALL_CATEGORIES = TB_CATEGORIES | NON_TB_CATEGORIES | {"uncertain_tb", "unknown"}
SPLITS = ("train", "development", "calibration", "internal_test", "challenge_test")
FOLDER_CATEGORY = {"health": "healthy", "sick": "sick_non_tb"}
C01_COLUMNS = ["image_id", "rel_path", "official_split", "split", "category", "tb_label",
               "active_tb_label", "has_boxes", "n_boxes", "dup_of", "split_version", "seed"]

# Handling of a TB-folder image without any box annotation (e.g. TBX11K tb1199).
UNBOXED_TB_POLICIES = {
    # category, tb_label, active_tb_label; None = drop the image from C01.
    "uncertain_withheld": ("uncertain_tb", -1, None),
    "tb_subtype_unknown": ("uncertain_tb", 1, None),
    "exclude": None,
}


class SplitPolicyRequired(ValueError):
    """Raised when the data needs a policy decision that the caller has not made."""


# --------------------------------------------------------------------------- metadata


def _category_from_box_ids(box_categories: set[int]) -> str:
    if 3 in box_categories:
        return "uncertain_tb"
    if box_categories == {1}:
        return "active_tb"
    if box_categories == {2}:
        return "latent_tb"
    if box_categories == {1, 2}:
        return "active_latent_tb"
    raise ValueError(f"unexpected TB box categories: {sorted(box_categories)}")


def load_tbx11k_metadata(root: str | Path) -> pd.DataFrame:
    """Read the official TBX11K lists + COCO JSON into one row per image.

    Columns: image_id, rel_path (relative to the TBX11K root), official_split,
    folder, category (None for unboxed TB images), has_boxes, n_boxes.
    """
    root = Path(root)
    rows: list[dict[str, object]] = []
    for official in ("train", "val"):
        listed = (root / "lists" / f"TBX11K_{official}.txt").read_text().split()
        coco = json.loads((root / "annotations" / "json" / f"TBX11K_{official}.json").read_text())
        by_file = {image["file_name"]: image["id"] for image in coco["images"]}
        boxes: dict[int, list[int]] = {}
        for annotation in coco["annotations"]:
            boxes.setdefault(annotation["image_id"], []).append(int(annotation["category_id"]))
        for entry in listed:
            folder = entry.split("/")[0]
            if entry not in by_file:
                raise ValueError(f"listed image missing from {official} annotations: {entry}")
            box_ids = boxes.get(by_file[entry], [])
            if folder == "tb":
                category = _category_from_box_ids(set(box_ids)) if box_ids else None
            elif folder in FOLDER_CATEGORY:
                if box_ids:
                    raise ValueError(f"non-TB image carries TB boxes: {entry}")
                category = FOLDER_CATEGORY[folder]
            else:
                raise ValueError(f"unexpected image folder: {entry}")
            rows.append({"image_id": Path(entry).stem, "rel_path": f"imgs/{entry}",
                         "official_split": official, "folder": folder, "category": category,
                         "has_boxes": bool(box_ids), "n_boxes": len(box_ids)})
    test_list = root / "lists" / "TBX11K_test.txt"
    if test_list.exists():
        for entry in test_list.read_text().split():
            rows.append({"image_id": Path(entry).stem, "rel_path": f"imgs/{entry}",
                         "official_split": "test", "folder": entry.split("/")[0],
                         "category": "unknown", "has_boxes": False, "n_boxes": 0})
    frame = pd.DataFrame(rows)
    if frame.image_id.duplicated().any():
        dupes = sorted(frame.loc[frame.image_id.duplicated(), "image_id"])[:5]
        raise ValueError(f"image_id collides across lists: {dupes}")
    return frame


def apply_unboxed_tb_policy(metadata: pd.DataFrame, policy: str | None) -> tuple[pd.DataFrame, list[str]]:
    """Resolve TB images without boxes. Returns (metadata, excluded image_ids).

    Raises SplitPolicyRequired if such images exist and no policy was chosen.
    """
    frame = metadata.copy()
    unboxed = frame.category.isna()
    if not unboxed.any():
        return frame, []
    ids = sorted(frame.loc[unboxed, "image_id"])
    if policy is None:
        raise SplitPolicyRequired(f"TB images without boxes need an explicit unboxed_tb_policy: {ids}")
    if policy not in UNBOXED_TB_POLICIES:
        raise ValueError(f"unknown unboxed_tb_policy {policy!r}; choose from {sorted(UNBOXED_TB_POLICIES)}")
    rule = UNBOXED_TB_POLICIES[policy]
    if rule is None:
        return frame.loc[~unboxed].reset_index(drop=True), ids
    frame.loc[unboxed, "category"] = rule[0]
    frame.loc[unboxed, "_tb_override"] = rule[1]
    return frame, []


# --------------------------------------------------------------------------- splitting


def largest_remainder_counts(category_sizes: Mapping[str, int], fraction: float) -> dict[str, int]:
    """Allocate round(total * fraction) across categories; ties broken by category name."""
    total = sum(category_sizes.values())
    target = int(round(total * fraction))
    quotas = {category: size * fraction for category, size in category_sizes.items()}
    counts = {category: floor(quota) for category, quota in quotas.items()}
    remaining = target - sum(counts.values())
    if remaining < 0 or remaining > len(counts):
        raise ValueError("cannot distribute rounding remainder")
    order = sorted(counts, key=lambda c: (-(quotas[c] - counts[c]), c))
    for category in order[:remaining]:
        counts[category] += 1
    return counts


def _labels(category: str, tb_override: object) -> tuple[int, int | None]:
    if category == "unknown":
        return -1, None
    if category == "uncertain_tb":
        tb = int(tb_override) if pd.notna(tb_override) else -1
        return tb, None
    tb_label = 1 if category in TB_CATEGORIES else 0
    active = 1 if category in ACTIVE_CATEGORIES else 0 if category in NON_TB_CATEGORIES else None
    return tb_label, active


def _stratified_assign(frame: pd.DataFrame, official: str, fraction: float,
                       first: str, rest: str, rng: np.random.Generator) -> None:
    subset = frame.official_split.eq(official)
    sizes = {c: int((subset & frame.category.eq(c)).sum()) for c in sorted(frame.loc[subset, "category"].unique())}
    counts = largest_remainder_counts(sizes, fraction)
    for category in sorted(sizes):
        group = frame.loc[subset & frame.category.eq(category)].sort_values("image_id").index.to_numpy(copy=True)
        rng.shuffle(group)
        frame.loc[group[: counts[category]], "split"] = first
        frame.loc[group[counts[category]:], "split"] = rest


def build_split_manifest(metadata: pd.DataFrame, *, seed: int,
                         development_fraction: float = 0.10,
                         split_version: str = "v0") -> pd.DataFrame:
    """Build C01 from resolved metadata (every row must have a category)."""
    required = {"image_id", "rel_path", "official_split", "category"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata is missing required fields: {sorted(missing)}")
    if metadata[list(required)].isna().any().any():
        raise SplitPolicyRequired("metadata has null categories; resolve unboxed TB images first")
    if metadata.image_id.astype(str).duplicated().any():
        raise ValueError("image_id must be unique before split assignment")
    if not set(metadata.category) <= ALL_CATEGORIES:
        raise ValueError(f"unknown categories: {sorted(set(metadata.category) - ALL_CATEGORIES)}")
    if not set(metadata.official_split) <= {"train", "val", "test"}:
        raise ValueError("official_split values must be train, val or test")
    if not np.iinfo(np.int32).min <= seed <= np.iinfo(np.int32).max:
        raise ValueError("seed does not fit the C01 int32 field")

    frame = metadata.copy().sort_values("image_id").reset_index(drop=True)
    if "_tb_override" not in frame:
        frame["_tb_override"] = np.nan
    frame["split"] = ""
    rng = np.random.default_rng(seed)
    _stratified_assign(frame, "train", development_fraction, "development", "train", rng)
    _stratified_assign(frame, "val", 0.5, "calibration", "internal_test", rng)
    challenge = frame.official_split.eq("test")
    frame.loc[challenge, "split"] = "challenge_test"
    frame.loc[challenge, "category"] = "unknown"
    if frame.split.eq("").any():
        raise ValueError("unassigned images remain")

    labels = [_labels(c, o) for c, o in zip(frame.category, frame._tb_override)]
    frame["tb_label"] = pd.Series([lab[0] for lab in labels], dtype="int8")
    frame["active_tb_label"] = pd.array([lab[1] for lab in labels], dtype="Int8")
    frame["has_boxes"] = frame.get("has_boxes", False)
    frame["has_boxes"] = frame["has_boxes"].fillna(False).astype(bool)
    frame["n_boxes"] = pd.to_numeric(frame.get("n_boxes", 0), errors="coerce").fillna(0).astype("int16")
    frame.loc[challenge, ["has_boxes", "n_boxes"]] = [False, 0]
    frame["dup_of"] = pd.Series([None] * len(frame), dtype="object")
    frame["split_version"] = split_version
    frame["seed"] = np.int32(seed)
    return frame[C01_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------- validation


def validate_split_manifest(manifest: pd.DataFrame, metadata: pd.DataFrame, *,
                            excluded_ids: list[str] | None = None,
                            development_fraction: float = 0.10) -> dict[str, object]:
    """Check coverage, leakage and stratification; return a JSON-serialisable report."""
    excluded = set(excluded_ids or [])
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    ids = manifest.image_id.astype(str)
    expected = set(metadata.image_id.astype(str))
    check("image_id unique (each image in exactly one split)", ids.is_unique,
          int(ids.duplicated().sum()))
    check("every expected image accounted for",
          set(ids) | excluded == expected and not (set(ids) & excluded),
          {"expected": len(expected), "in_manifest": len(set(ids)), "excluded": sorted(excluded),
           "missing": sorted(expected - set(ids) - excluded)[:10],
           "unexpected": sorted(set(ids) - expected)[:10]})
    check("splits are from the allowed set", set(manifest.split) <= set(SPLITS),
          sorted(set(manifest.split) - set(SPLITS)))
    allowed = {"train": {"train", "development"}, "val": {"calibration", "internal_test"},
               "test": {"challenge_test"}}
    leak = manifest[[s not in allowed[o] for o, s in zip(manifest.official_split, manifest.split)]]
    check("no cross-official-split leakage", leak.empty, leak.image_id.head(10).tolist())
    meta_cat = dict(zip(metadata.image_id.astype(str), metadata.category))
    rows = manifest[manifest.split.ne("challenge_test")]
    changed = sorted({i for i, c in zip(rows.image_id.astype(str), rows.category)
                      if pd.notna(meta_cat.get(i)) and meta_cat[i] != c})
    check("categories match annotations", not changed, changed[:10])
    sealed = manifest[manifest.split.eq("challenge_test")]
    check("challenge_test labels withheld",
          sealed.tb_label.eq(-1).all() and sealed.active_tb_label.isna().all()
          and sealed.category.eq("unknown").all(), len(sealed))

    counts = (manifest.groupby(["split", "category"]).size().unstack(fill_value=0)
              .reindex(index=[s for s in SPLITS if s in set(manifest.split)]))
    tb = manifest.tb_label.eq(1)
    split_n = manifest.split.value_counts().to_dict()
    split_tb = manifest[tb].split.value_counts().to_dict()

    train_pool = manifest[manifest.official_split.eq("train")]
    val_pool = manifest[manifest.official_split.eq("val")]
    within = []
    for pool, split, frac in ((train_pool, "development", development_fraction),
                              (val_pool, "calibration", 0.5), (val_pool, "internal_test", 0.5)):
        for category, size in pool.category.value_counts().items():
            actual = int((pool.split.eq(split) & pool.category.eq(category)).sum())
            within.append({"split": split, "category": category, "pool": int(size),
                           "exact": round(size * frac, 3), "actual": actual,
                           "ok": abs(actual - size * frac) <= 1})
    check("per-category counts within ±1 of exact proportion", all(w["ok"] for w in within),
          [w for w in within if not w["ok"]])
    n_dev, n_cal, n_int = (int(split_n.get(s, 0)) for s in ("development", "calibration", "internal_test"))
    check("development = 660 ± 1", abs(n_dev - 660) <= 1, n_dev)
    check("development TB = 60", int(split_tb.get("development", 0)) == 60, int(split_tb.get("development", 0)))
    check("calibration = 900 ± 1", abs(n_cal - 900) <= 1, n_cal)
    check("internal_test = 900 ± 1", abs(n_int - 900) <= 1, n_int)
    for split in ("calibration", "internal_test"):
        n = int(split_tb.get(split, 0))
        check(f"{split} TB ≈ 100 (±5)", abs(n - 100) <= 5, n)
    check("tb_label consistent with category",
          all((c in TB_CATEGORIES) == (t == 1) or c == "uncertain_tb"
              for c, t in zip(manifest.category, manifest.tb_label)), "")
    # C01 spec: 1 = active or active+latent, 0 = not TB, NA = latent-only or withheld.
    expected_active = {**{c: 1 for c in ACTIVE_CATEGORIES}, **{c: 0 for c in NON_TB_CATEGORIES}}

    def _active_ok(category: str, value: object) -> bool:
        if category in expected_active:
            return pd.notna(value) and int(value) == expected_active[category]
        return pd.isna(value)  # latent_tb, uncertain_tb, unknown

    bad_active = [i for i, c, a in zip(ids, manifest.category, manifest.active_tb_label)
                  if not _active_ok(c, a)]
    check("active_tb_label consistent with category", not bad_active, bad_active[:10])

    return {
        "n_rows": int(len(manifest)),
        "seed": int(manifest.seed.iloc[0]) if len(manifest) else None,
        "split_version": str(manifest.split_version.iloc[0]) if len(manifest) else None,
        "split_sizes": {k: int(v) for k, v in split_n.items()},
        "split_tb": {k: int(v) for k, v in split_tb.items()},
        "counts_by_split_category": {s: {c: int(v) for c, v in row.items()} for s, row in counts.iterrows()},
        "stratification": within,
        "checks": checks,
        "all_pass": all(c["pass"] for c in checks),
    }


def manifest_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(manifest: pd.DataFrame, path: str | Path) -> str:
    """Write C01 as CSV with LF line endings; return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False, lineterminator="\n")
    return manifest_sha256(path)


def category_summary(metadata: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {o: dict(Counter(metadata.loc[metadata.official_split.eq(o), "category"].fillna("UNRESOLVED")))
            for o in sorted(metadata.official_split.unique())}
