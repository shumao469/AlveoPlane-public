"""Local research interface for the frozen full-volume predictor."""
import json
import os
import sys
import tempfile
from pathlib import Path
from threading import Lock

import streamlit as st

MODEL_DIR = Path(os.environ.get("ALVEOPLANE_MODEL_DIR", Path(__file__).resolve().parents[1] / "model")).resolve()
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(MODEL_DIR / "src"))

st.set_page_config(page_title="AlveoPlane", layout="wide")
st.title("AlveoPlane")
st.caption("Anatomy-guided CBCT research interface")
st.warning("Research use only. Expert review is required. Missing teeth and incomplete fields of view may produce unreliable outputs.")

@st.cache_resource
def load_predictor(device):
    from predict_full_cbct import ResearchFullCBCTPredictor
    return ResearchFullCBCTPredictor(device), Lock()

upload = st.file_uploader("De-identified 3D CBCT volume", type=["nii", "nii.gz", "nrrd"],
                          help="Use a scalar volume with verified spacing and orientation.")
devices = ["cpu"]
try:
    import torch
    if torch.cuda.is_available():
        devices.extend(f"cuda:{i}" for i in range(torch.cuda.device_count()))
except ImportError:
    pass
device = st.selectbox("Compute device", devices)
fold = st.selectbox("Model pairs", ["Five-fold ensemble", "Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4"])
if st.button("Run inference", disabled=upload is None):
    st.session_state.pop("result", None)
    try:
        suffix = ".nii.gz" if upload.name.lower().endswith(".nii.gz") else Path(upload.name).suffix.lower()
        if suffix not in (".nii.gz", ".nii", ".nrrd"):
            raise ValueError("Unsupported volume format")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("volume" + suffix)
            path.write_bytes(upload.getvalue())
            with st.spinner("Loading models and processing the volume…"):
                predictor, lock = load_predictor(device)
                with lock:
                    result = predictor.predict_file(path, None if fold == "Five-fold ensemble" else int(fold[-1]))
            st.session_state["result"] = result
    except Exception as exc:
        st.error(f"Inference failed: {exc}")
if "result" in st.session_state:
    result = st.session_state["result"]
    st.subheader("Research predictions")
    st.dataframe(result["teeth"], use_container_width=True)
    st.download_button("Download JSON", json.dumps(result, indent=2), "predictions.json", "application/json")
