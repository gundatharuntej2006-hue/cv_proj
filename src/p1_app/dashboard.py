"""P1 clinician triage dashboard (Streamlit), built on the R4 runtime API.

    streamlit run src/p1_app/dashboard.py

Every case goes through ``p4_pipeline.api.run_case`` (R4), and the dashboard shows the returned
``CaseResult`` (C14) through ``p1_app.view.summarise``. It never calls pipeline internals, and it does not
let the user change thresholds: those come from the locked decisions and are shown read-only.
Results are only as real as the R4 providers behind ``run_case`` (P4 review pending).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from p1_app.view import NOT_REVIEWED_BANNER, PROVIDERS_REVIEWED, summarise
from p4_pipeline.api import run_case
from tbcore.disclaimer import SCOPE_HONESTY_TEXT

ALLOWED = ["png", "jpg", "jpeg", "dcm"]


def analyse(data: bytes, name: str):
    """Write the upload to a private temporary file, run R4 on it and remove the file afterwards."""
    suffix = Path(name).suffix.lower() or ".png"
    fd, tmp = tempfile.mkstemp(suffix=suffix, prefix="p1_dashboard_")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        return run_case(tmp)
    finally:
        Path(tmp).unlink(missing_ok=True)


def main() -> None:
    st.set_page_config(page_title="TB triage decision support", layout="wide")
    st.title("Explainable TB screening and triage")
    st.caption("BAI506 mini project. Decision support only; see the disclaimer below.")

    if not PROVIDERS_REVIEWED:
        st.error(NOT_REVIEWED_BANNER)

    uploaded = st.sidebar.file_uploader("Chest radiograph (PNG, JPEG or DICOM)", type=ALLOWED)
    if uploaded is None:
        st.info("Upload a radiograph in the sidebar.")
        st.caption(SCOPE_HONESTY_TEXT)
        return

    data = uploaded.getvalue()
    with st.spinner("Running the triage pipeline (R4)..."):
        view = summarise(analyse(data, uploaded.name))

    left, right = st.columns(2)
    with left:
        st.subheader("Input")
        if Path(uploaded.name).suffix.lower() != ".dcm":
            st.image(Image.open(uploaded), caption=uploaded.name, use_container_width=True)
        else:
            st.write(uploaded.name)
        if view.overlay_path and Path(view.overlay_path).exists():
            st.subheader("Explanation overlay")
            st.image(view.overlay_path, use_container_width=True)
    with right:
        st.subheader("Triage")
        getattr(st, view.level)(view.headline)
        for line in view.details:
            st.write(line)
        if view.boxes:
            st.write("Detected lesions (box coordinates as returned by the detector):")
            st.table(view.boxes)
        with st.expander("Provenance and timing"):
            st.json({"case_id": view.case_id, "status": view.status, **view.provenance,
                     "timing_ms": view.timing_ms})
    st.warning(view.disclaimer)
    st.caption(SCOPE_HONESTY_TEXT)


if __name__ == "__main__":
    main()
