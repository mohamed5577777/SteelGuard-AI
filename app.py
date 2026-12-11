from pathlib import Path
import json, io, time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from urllib.request import urlretrieve
from torchvision import models, transforms

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
MODEL_PATH = OUT / "best_model.pt"
MODEL_URL = "https://github.com/mohamed5577777/SteelGuard-AI/releases/download/v1.0.0/best_model.pt"
CLASSES_PATH = OUT / "classes.json"
DEVICE = torch.device("cpu")
CLASS_LABELS = {
    "crazing": "Crazing",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted Surface",
    "rolled-in_scale": "Rolled-in Scale",
    "scratches": "Scratches",
}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

st.set_page_config(page_title="SteelGuard AI", page_icon="🏭", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root { color-scheme: dark; }
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1450px;}
[data-testid="stAppViewContainer"] {background: radial-gradient(circle at 85% 0%, #152a3b 0, #0b1220 38%, #080d17 100%);}
[data-testid="stSidebar"] {background: #0b1422; border-right: 1px solid #223247;}
.hero {padding: 1.5rem 1.8rem; border: 1px solid #29445a; border-radius: 18px; background: linear-gradient(115deg, rgba(18,43,61,.96), rgba(14,24,40,.96)); margin-bottom: 1.2rem;}
.hero h1 {margin: 0; letter-spacing: .04em; color: #e8f5ff; font-size: 2.25rem;}
.hero p {color: #9fb7c9; margin: .4rem 0 0 0;}
.metric {padding: 1rem 1.1rem; border: 1px solid #263b50; border-radius: 14px; background: rgba(18,31,48,.8);}
.metric small {color:#91a9bc; text-transform:uppercase; letter-spacing:.08em;}
.metric strong {display:block; color:#e8f5ff; font-size:1.65rem; margin-top:.2rem;}
.section-note {color:#9fb1c3; font-size:.92rem;}
div.stButton > button {border-radius: 10px; border: 1px solid #2b83a6;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading the trained ResNet18 model...")
def load_model():
    if not CLASSES_PATH.exists():
        return None, None, "Class configuration file is missing: outputs/classes.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        try:
            urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:
            return None, None, f"Could not download the trained model from the public GitHub Release: {exc}"
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, classes, None


def preprocess(image):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)


def predict_with_gradcam(model, tensor):
    activations, gradients = [], []
    def forward_hook(_module, _inputs, output):
        activations.append(output)
    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])
    h1 = model.layer4.register_forward_hook(forward_hook)
    h2 = model.layer4.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        predicted = int(torch.argmax(probs).item())
        logits[0, predicted].backward()
        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations[0]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return probs.detach().cpu().numpy(), predicted, cam
    finally:
        h1.remove(); h2.remove()


def display_name(label):
    return CLASS_LABELS.get(label, label.replace("_", " ").title())


def read_report():
    p = OUT / "report.txt"
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8")

model, classes, model_error = load_model()

with st.sidebar:
    st.markdown("## 🏭 STEELGUARD AI")
    st.caption("Industrial Surface Intelligence")
    page = st.radio("NAVIGATION", ["Overview", "Defect Detection", "Model Analytics", "Dataset Guide", "About"], label_visibility="collapsed")
    st.divider()
    st.caption("MODEL STATUS")
    if model is not None:
        st.success("ResNet18 loaded • CPU inference")
    else:
        st.error("Model not configured")
    st.caption("Pattern Recognition Project")

st.markdown('<div class="hero"><h1>STEELGUARD AI</h1><p>Intelligent Industrial Surface Defect Detection · ResNet18 · Explainable AI</p></div>', unsafe_allow_html=True)

if model_error:
    st.warning("The interface is ready, but live inference is unavailable until the trained model is added.")
    with st.expander("Setup details"):
        st.code(model_error)

if page == "Overview":
    st.subheader("Quality inspection at a glance")
    c1, c2, c3, c4 = st.columns(4)
    metrics = [("DEFECT CLASSES", "06"), ("BACKBONE", "ResNet18"), ("INPUT SIZE", "224 × 224"), ("EXPLAINABILITY", "Grad-CAM")]
    for col, (label, value) in zip([c1,c2,c3,c4], metrics):
        with col: st.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("### Supported defect categories")
    descriptions = {
        "Crazing": "Fine network-like cracks on the metal surface.",
        "Inclusion": "Non-metallic material embedded in the surface.",
        "Patches": "Irregular patch-like surface patterns.",
        "Pitted Surface": "Small cavities or pit marks on the surface.",
        "Rolled-in Scale": "Oxide scale pressed into the rolled surface.",
        "Scratches": "Linear marks and surface scratches.",
    }
    cols = st.columns(3)
    for i, (name, desc) in enumerate(descriptions.items()):
        with cols[i % 3]:
            st.markdown(f'<div class="metric" style="min-height:112px"><strong style="font-size:1.08rem">{name}</strong><span class="section-note">{desc}</span></div>', unsafe_allow_html=True)
    st.info("Use Defect Detection to upload a surface image and inspect the model prediction with a Grad-CAM explanation.")

elif page == "Defect Detection":
    st.subheader("Image inspection")
    st.markdown('<p class="section-note">Upload JPG, JPEG, PNG or BMP images. Multiple images can be processed in one batch.</p>', unsafe_allow_html=True)
    files = st.file_uploader("Choose surface image(s)", type=["jpg", "jpeg", "png", "bmp"], accept_multiple_files=True)
    if files and model is not None:
        if st.button("Run defect inspection", type="primary", use_container_width=True):
            results = []
            progress = st.progress(0)
            for idx, file in enumerate(files):
                image = Image.open(file).convert("RGB")
                tensor = preprocess(image)
                start = time.perf_counter()
                probs, pred_idx, cam = predict_with_gradcam(model, tensor)
                elapsed = (time.perf_counter() - start) * 1000
                label = classes[pred_idx]
                results.append({"file": file.name, "label": label, "confidence": float(probs[pred_idx]), "elapsed_ms": elapsed})
                st.markdown(f"#### {file.name}")
                left, right = st.columns(2)
                with left:
                    st.image(image, caption="Original image", use_container_width=True)
                with right:
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.imshow(image.resize((224,224)))
                    ax.imshow(cam, cmap="jet", alpha=0.43)
                    ax.set_title(f"Grad-CAM · {display_name(label)}")
                    ax.axis("off")
                    st.pyplot(fig, clear_figure=True)
                    plt.close(fig)
                st.success(f"Predicted class: **{display_name(label)}** · Confidence: **{probs[pred_idx]:.2%}** · Inference: **{elapsed:.1f} ms**")
                prob_df = pd.DataFrame({"Defect class": [display_name(c) for c in classes], "Probability": probs})
                prob_df = prob_df.sort_values("Probability", ascending=True)
                figp = px.bar(prob_df, x="Probability", y="Defect class", orientation="h", range_x=[0,1], title="Class probabilities")
                figp.update_layout(height=300, margin=dict(l=10,r=10,t=45,b=10))
                st.plotly_chart(figp, use_container_width=True)
                progress.progress((idx + 1) / len(files))
            st.session_state["last_results"] = results
            st.session_state["last_run_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            st.success(f"Inspection complete: {len(results)} image(s) processed.")
    elif files and model is None:
        st.error("The model file must be added before predictions can run.")
    if "last_results" in st.session_state:
        st.markdown("### Current session results")
        df = pd.DataFrame(st.session_state["last_results"])
        df["Predicted defect"] = df["label"].map(display_name)
        st.dataframe(df[["file", "Predicted defect", "confidence", "elapsed_ms"]], use_container_width=True, hide_index=True)
        st.download_button("Download results CSV", df.to_csv(index=False).encode("utf-8-sig"), "steelguard_predictions.csv", "text/csv")

elif page == "Model Analytics":
    st.subheader("Model evaluation")
    report = read_report()
    if report:
        st.markdown("**Training evaluation report supplied with the project**")
        st.code(report, language="text")
    else:
        st.info("Evaluation report will appear here after outputs/report.txt is added.")
    for filename, title in [("confusion_matrix.png", "Confusion Matrix"), ("training_curves.png", "Training Curves")]:
        p = OUT / filename
        if p.exists():
            st.markdown(f"### {title}")
            st.image(str(p), use_container_width=True)
    st.caption("Reported metrics are reproduced from the supplied project report; they have not been independently re-evaluated by this web app.")

elif page == "Dataset Guide":
    st.subheader("Dataset and class reference")
    st.write("The project is configured for six NEU-style steel surface defect categories. The deployment package does not need the full training dataset to perform inference.")
    st.warning("Predictions are limited to the six classes represented during training. Use representative, well-lit surface images; confidence is not a guarantee of defect severity or manufacturing safety.")
    st.markdown("**Class order used by the model**")
    if classes:
        st.dataframe(pd.DataFrame({"Index": range(len(classes)), "Class": [display_name(c) for c in classes]}), hide_index=True, use_container_width=True)

else:
    st.subheader("About SteelGuard AI")
    st.write("SteelGuard AI is an academic Pattern Recognition application for classifying six categories of steel surface defects from images.")
    st.markdown("**Technology stack**")
    st.write("PyTorch · Torchvision · ResNet18 · Streamlit · Plotly · Grad-CAM")
    st.markdown("**Important limitation**")
    st.write("This is an image-classification prototype for educational demonstration. It is not a certified industrial inspection or safety system.")
    st.markdown("**Project workflow**")
    st.write("Upload image → preprocessing → ResNet18 classification → class probabilities → Grad-CAM visualization.")

st.divider()
st.caption("STEELGUARD AI · Academic Pattern Recognition Project · Model: ResNet18")
