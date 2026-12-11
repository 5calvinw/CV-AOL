from __future__ import annotations

import hashlib
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from fabrica.custom import calibrate_from_clean, resize_for_work
from fabrica.data import FABRICS, load_image, load_mask, load_split
from fabrica.detector import Detector
from fabrica.viz import heatmap, overlay

ROOT = os.path.dirname(os.path.abspath(__file__))
METHOD_LABELS = {"gabor": "Gabor texture (Approach B)", "canny": "Canny edges (Baseline A)"}

st.set_page_config(page_title="Fabrica", page_icon="🧵", layout="wide")


@st.cache_resource
def load_detector(fabric: str, method: str) -> Detector | None:
    path = os.path.join(ROOT, "models", f"{fabric}_{method}.npz")
    return Detector.load(path) if os.path.exists(path) else None


@st.cache_data
def test_samples():
    try:
        return [s for s in load_split() if s.split == "test"]
    except (FileNotFoundError, OSError):
        return []


def decode(uploaded) -> np.ndarray:
    buf = np.frombuffer(uploaded.getvalue(), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def crop_around(img: np.ndarray, r, pad: int = 40) -> np.ndarray:
    y0, y1 = max(0, r.y - pad), min(img.shape[0], r.y + r.h + pad)
    x0, x1 = max(0, r.x - pad), min(img.shape[1], r.x + r.w + pad)
    return img[y0:y1, x0:x1]


st.sidebar.title("🧵 Fabrica")
st.sidebar.caption("Human-in-the-loop fabric defect inspection with classical computer vision.")

mode = st.sidebar.radio("Fabric reference", ["AITEX fabric (pre-calibrated)", "My fabric (calibrate from clean sample)"])
method = st.sidebar.selectbox("Method", list(METHOD_LABELS), format_func=METHOD_LABELS.get)
sensitivity = st.sidebar.slider("Sensitivity", 0.5, 1.5, 1.0, 0.05,
                                help="Scales the calibrated threshold: >1 flags more, <1 flags less.")

detector: Detector | None = None
if mode.startswith("AITEX"):
    fabric = st.sidebar.selectbox("AITEX fabric type", list(FABRICS))
    detector = load_detector(fabric, method)
    if detector is None:
        st.sidebar.error(f"models/{fabric}_{method}.npz not found - run `uv run python scripts/calibrate.py` first.")
else:
    st.sidebar.markdown("**1. Show a clean (defect-free) piece of your fabric**")
    clean_files = st.sidebar.file_uploader("Clean sample photo(s)", type=["png", "jpg", "jpeg", "bmp"],
                                           accept_multiple_files=True)
    clean_cam = st.sidebar.camera_input("...or take a photo", key="clean_cam")
    margin = st.sidebar.slider("Safety margin", 0.9, 1.6, 1.05, 0.05,
                               help="Threshold = highest score on the clean sample x margin.")
    if st.sidebar.button("Calibrate", type="primary"):
        imgs = [decode(f) for f in clean_files] + ([decode(clean_cam)] if clean_cam else [])
        if not imgs:
            st.sidebar.warning("Add at least one clean photo.")
        else:
            with st.spinner("Learning the normal texture..."):
                st.session_state["custom"] = (method, calibrate_from_clean(imgs, method, margin))
    custom = st.session_state.get("custom")
    if custom and custom[0] == method:
        detector = custom[1]
        st.sidebar.success(f"Calibrated ({METHOD_LABELS[method]}).")
    elif custom:
        st.sidebar.info("Method changed - press Calibrate again.")

st.header("Inspect fabric")
src_tabs = st.tabs(["📁 Upload", "📷 Camera", "🧪 AITEX test image"])
image, gt, name = None, None, None
with src_tabs[0]:
    up = st.file_uploader("Fabric image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if up:
        image, name = decode(up), up.name
with src_tabs[1]:
    cam = st.camera_input("Point the camera at the fabric", key="inspect_cam")
    if cam:
        image, name = decode(cam), "camera.jpg"
with src_tabs[2]:
    samples = test_samples()
    if not samples:
        st.info("AITEX data not found. Run `uv run python scripts/download_data.py`.")
    else:
        if mode.startswith("AITEX"):
            samples = [s for s in samples if s.fabric == fabric]
        labels = [f"{s.name}  ({'defect' if s.is_defect else 'normal'})" for s in samples]
        pick = st.selectbox("Held-out test image", ["-"] + labels)
        show_gt = st.checkbox("Show ground-truth mask (green)", value=True)
        if pick != "-":
            s = samples[labels.index(pick)]
            image, name = load_image(s), s.name
            gt = load_mask(s, image.shape) if show_gt else None

if image is None:
    st.info("Choose an image or take a photo to start.")
    st.stop()
if detector is None:
    st.warning("No detector ready - see the sidebar.")
    st.stop()

if not detector.use_roi:
    image = resize_for_work(image)
    gt = None
base_threshold = detector.threshold
detector.threshold = base_threshold / sensitivity
try:
    result = detector.detect(image)
finally:
    detector.threshold = base_threshold

c1, c2, c3 = st.columns(3)
if result.is_defect:
    c1.error(f"⚠️ Defect suspected - {len(result.regions)} region(s)")
else:
    c1.success("✅ No defect found")
c2.metric("Processing time", f"{result.time_ms:.0f} ms")
c3.metric("Method", METHOD_LABELS[method].split(" (")[0])

annotated = overlay(image, result, gt)
st.image(annotated, channels="BGR", width="stretch",
         caption="Red: suspected regions · Green: ground truth (AITEX only) · Cyan line: start of fabric region")
if result.regions and annotated.shape[1] > 4 * annotated.shape[0]:
    r = result.regions[0]
    span = 4 * annotated.shape[0]
    a = int(np.clip(r.x + r.w // 2 - span // 2, 0, annotated.shape[1] - span))
    st.image(annotated[:, a:a + span], channels="BGR", width="stretch",
             caption=f"Zoom on region 1 (x = {a}-{a + span})")
with st.expander("Anomaly score map"):
    st.image(heatmap(result.score_map), channels="BGR", width="stretch",
             caption="Brighter = texture less like the normal reference")

if result.regions:
    st.subheader("Review suspected regions")
    key = hashlib.md5(image.tobytes()).hexdigest()[:8]
    decisions = []
    cols = st.columns(4)
    for i, r in enumerate(result.regions[:24]):
        with cols[i % 4]:
            st.image(crop_around(image, r), caption=f"#{i + 1} at ({r.x}, {r.y}), {r.area} px, score {r.peak_score:.1f}",
                     width="stretch", clamp=True)
            d = st.radio(f"Region {i + 1}", ["Unreviewed", "Confirm defect", "Dismiss"],
                         key=f"{key}_{i}", horizontal=False, label_visibility="collapsed")
            decisions.append(dict(image=name, region=i + 1, x=r.x, y=r.y, w=r.w, h=r.h, area=r.area,
                                  score=round(r.peak_score, 2), decision=d))
    if len(result.regions) > 24:
        st.caption(f"Showing the 24 strongest of {len(result.regions)} regions.")
    df = pd.DataFrame(decisions)
    n_conf, n_dis = (df.decision == "Confirm defect").sum(), (df.decision == "Dismiss").sum()
    st.write(f"**Confirmed:** {n_conf} · **Dismissed:** {n_dis} · **Unreviewed:** {len(df) - n_conf - n_dis}")
    verdict = "REJECT / mark before cutting" if n_conf else ("ACCEPT" if n_dis == len(df) else "review pending")
    st.write(f"**Verdict:** {verdict}")
    st.download_button("Download review (CSV)", df.to_csv(index=False), file_name=f"review_{name}.csv")
