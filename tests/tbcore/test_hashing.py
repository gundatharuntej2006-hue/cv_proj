"""TA-36: canonical hashing rules (tbcore.hashing) with permanent known-answer values.

The frozen values below were computed once from SYNTHETIC arrays with the C04 v0 rule in
docs/p3_detector_preprocessing_protocol.md (TA-36 reference hashes). If any of them changes,
the canonicalisation changed and every recorded C04 digest is invalid: do not update the
constants without a reviewed TA-36 change.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tbcore.hashing import PIXEL_PREFIX, file_sha256, pixel_digest, pixel_sha256
from tbcore.version import compute_decisions_hash, compute_file_sha256

ROOT = Path(__file__).resolve().parents[2]


def synthetic_images():
    i, j = np.indices((512, 512))
    return {
        "syn_a": np.zeros((512, 512), np.uint8),
        "syn_b": np.full((512, 512), 255, np.uint8),
        "syn_c": ((i * 7 + j * 13) % 256).astype(np.uint8),
    }


FROZEN_PIXEL = {
    "syn_a": "2f359bf290be55c0f0ad5524170cb68924c62a3b729acd560b1b74cc370e9b9a",
    "syn_b": "79a79c8cd161e845bcb27b534f3b6c3cf04a03e765e873334e2e0155d232b068",
    "syn_c": "311e8ee76304fc6ea25b0cb8e41cd1ba5901eb48b639b0e0f1150b977a9130a9",
}
FROZEN_DIGEST = "dc35969b4aff35343493feb51dd1db18d8f12b61cf2d11752c7d3f7357999999"


def test_pixel_hashes_match_frozen_reference_values():
    hashes = {k: pixel_sha256(v) for k, v in synthetic_images().items()}
    assert hashes == FROZEN_PIXEL
    assert pixel_digest(hashes) == FROZEN_DIGEST


def test_frozen_values_follow_the_written_rule_independently():
    # Recompute straight from the protocol text, without tbcore.hashing.
    per_image = {k: hashlib.sha256(b"uint8[512,512]:" + v.tobytes()).hexdigest()
                 for k, v in synthetic_images().items()}
    body = "".join(f"{k},{per_image[k]}\n" for k in sorted(per_image)).encode("utf-8")
    assert per_image == FROZEN_PIXEL
    assert hashlib.sha256(body).hexdigest() == FROZEN_DIGEST
    assert PIXEL_PREFIX == b"uint8[512,512]:"


def test_digest_is_order_independent_and_rejects_wrong_arrays():
    items = list(FROZEN_PIXEL.items())
    assert pixel_digest(dict(reversed(items))) == FROZEN_DIGEST
    with pytest.raises(ValueError, match="uint8"):
        pixel_sha256(np.zeros((512, 512), np.uint16))
    with pytest.raises(ValueError, match="uint8"):
        pixel_sha256(np.zeros((256, 512), np.uint8))


def test_store_reexports_the_tbcore_definitions():
    from p1_data import store
    assert store.file_sha256 is file_sha256
    assert store.pixel_sha256 is pixel_sha256
    assert store.pixel_digest is pixel_digest


def test_file_sha256_raises_on_missing_file(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    assert compute_file_sha256(f) == hashlib.sha256(b"abc").hexdigest() == file_sha256(f)
    with pytest.raises(FileNotFoundError):
        compute_file_sha256(tmp_path / "missing.bin")


def test_decisions_hash_is_full_sha256_and_refuses_unreadable_files(tmp_path):
    d = tmp_path / "decisions"
    d.mkdir()
    (d / "a.json").write_text(json.dumps({"decision_id": "D01", "value": {}}), encoding="utf-8")
    digest = compute_decisions_hash(d)
    assert digest.startswith("sha256:") and len(digest) == len("sha256:") + 64
    (d / "b.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="b.json"):
        compute_decisions_hash(d)


def test_decisions_hash_refuses_a_missing_or_empty_folder(tmp_path, monkeypatch):
    # A placeholder digest ("sha256:none"/"sha256:empty") would let serving stamp a versions
    # block, or the gate a token, with provenance for no decisions at all.
    with pytest.raises(ValueError, match="not found"):
        compute_decisions_hash(tmp_path / "absent")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no decision JSON"):
        compute_decisions_hash(tmp_path / "empty")
    import tbcore.version as V
    monkeypatch.setattr(V, "get_decisions_dir", lambda: tmp_path / "absent")
    with pytest.raises(ValueError, match="not found"):
        V.get_version_info()


# Real TA-36 reference digests (docs/p3_detector_preprocessing_protocol.md, TA-36 reference
# hashes). They need the local C01 v0 file and C04 v0 store, so they never run in CI and are
# opt-in: set TB_TA36_REAL_REFERENCES=1 on a machine that holds the data. This is the place
# where the real reference digests are checked.
REAL_C01_V0 = ROOT / "data/splits/tbx11k_splits_v0.csv"
REAL_C04_V0 = ROOT / "data/processed/v0/manifest.parquet"
REAL_REFERENCES = {
    "c01_v0_file": "ef552611d966a1760fd557fc335cbfda515f9096b4e2b1be91e0c187030f0af5",
    "c04_v0_pixel_digest": "5619d04bf3512d7ec7440c9934e3155d6c05548024f7d33c3f8ae534d8598fe1",
    "c04_v0_manifest_file": "c271f7cf6374854375595f88c65b9361e72716005fdffeebccb21344580cf184",
}
real_refs = pytest.mark.skipif(os.environ.get("TB_TA36_REAL_REFERENCES") != "1",
                               reason="opt-in: needs the real C01 v0 / C04 v0 data")


@real_refs
def test_real_c01_v0_file_reference():
    if not REAL_C01_V0.is_file():
        pytest.skip("C01 v0 file not present")
    assert file_sha256(REAL_C01_V0) == REAL_REFERENCES["c01_v0_file"]


@real_refs
def test_real_c04_v0_references():
    if not REAL_C04_V0.is_file():
        pytest.skip("C04 v0 manifest not present")
    import pandas as pd
    from p1_data.store import store_pixel_hashes
    assert file_sha256(REAL_C04_V0) == REAL_REFERENCES["c04_v0_manifest_file"]
    observed = pixel_digest(store_pixel_hashes(pd.read_parquet(REAL_C04_V0), ROOT))
    assert observed == REAL_REFERENCES["c04_v0_pixel_digest"]


def test_version_info_fails_closed_on_a_malformed_decision(tmp_path, monkeypatch):
    """Serving builds its versions block from get_version_info(): one unreadable decision file
    must stop it rather than produce a digest over a different set of decisions."""
    import tbcore.version as V
    d = tmp_path / "decisions"
    d.mkdir()
    (d / "a.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(V, "get_decisions_dir", lambda: d)
    with pytest.raises(ValueError, match="a.json"):
        V.get_version_info()
    assert "fail" in V.get_version_info.__doc__.lower() and "fail" in V.compute_decisions_hash.__doc__.lower()
