import sys
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image

# Allow importing from src/
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.preprocessing.enhance import enhance_night_image

st.set_page_config(page_title="Nighttime Traffic Sign Detection", layout="wide")
st.title("Nighttime Traffic Sign Detection")

# Sidebar controls
st.sidebar.header("Pipeline Settings")
use_enhancement = st.sidebar.checkbox("Enable Nighttime Enhancement (Gamma + CLAHE)", value=True)
gamma = st.sidebar.slider("Gamma Value", 0.5, 2.5, 1.4, 0.1)
clip_limit = st.sidebar.slider("CLAHE Clip Limit", 1.0, 5.0, 2.5, 0.5)
conf_threshold = st.sidebar.slider("Detection Confidence", 0.1, 0.9, 0.35, 0.05)

uploaded_file = st.file_uploader("Upload an unseen nighttime road image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    pil_img = Image.open(uploaded_file).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    processed_bgr = (
        enhance_night_image(img_bgr, gamma=gamma, clip_limit=clip_limit)
        if use_enhancement
        else img_bgr
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Nighttime Image")
        st.image(pil_img, use_container_width=True)

    with col2:
        st.subheader("Enhanced Input (Model Ready)")
        st.image(cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    st.info(f"Model inference placeholder (confidence >= {conf_threshold:.2f}). Plug in YOLO weights/best.pt next.")