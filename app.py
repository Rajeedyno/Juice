import os
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import transforms

# Enable HEIC/HEIF image support.
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    register_heif_opener = None


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "Swin_Tiny_best.pth"

st.set_page_config(
    page_title="Juice AI",
    page_icon="🥤",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@700;800&display=swap');
:root { --forest:#155B3A; --ink:#183128; --muted:#748178; --cream:#F4F6F1; --line:#DEE6DF; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(circle at 8% 10%, #EDF4EC 0, transparent 24%), linear-gradient(135deg,#F8FAF7,#F1F5EF); }
.block-container { max-width:1180px; padding:2.2rem 2rem 3rem; }
[data-testid="stHeader"] { background:transparent; }
.app-shell { background:transparent; border:0; border-radius:0; padding:0; box-shadow:none; }
.brand-row { display:flex; align-items:center; gap:11px; margin-bottom:28px; height:42px; }
.brand-mark { width:42px;height:42px;border-radius:14px;background:#1D5C3B;color:white;display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:800;box-shadow:0 8px 18px rgba(29,92,59,.16); }
.brand-name { font-family:'Manrope',sans-serif;color:#173323;font-size:19px;font-weight:800; }
.hero-kicker { color:#718176;font-size:12px;font-weight:800;letter-spacing:2px;text-transform:uppercase;margin-bottom:12px; }
.hero h1 { color:#172B20;font-family:'Manrope',sans-serif;font-size:50px;line-height:1.04;letter-spacing:-2.4px;margin:0 0 18px; }
.hero p { color:#748178;font-size:16px;line-height:1.7;max-width:410px;margin:0 0 24px; }
.feature-row { display:flex;gap:8px;flex-wrap:wrap; }
.feature-pill { background:#EDF3EE;border:1px solid #DEE8DF;border-radius:99px;padding:8px 11px;color:#53675A;font-size:12px;font-weight:700; }
.workspace { background:rgba(252,253,252,.96);border:1px solid #E2E8E3;border-radius:24px;padding:20px;min-height:520px;box-shadow:0 16px 38px rgba(38,74,48,.055); }
.workspace-header { display:flex;align-items:flex-end;justify-content:space-between;gap:12px;margin-bottom:14px; }
.workspace-title { color:#26382E;font-family:'Manrope',sans-serif;font-size:16px;font-weight:800; }
.workspace-step { color:#87948C;font-size:11px;font-weight:800;letter-spacing:.8px;text-transform:uppercase; }
[data-testid="stFileUploader"] section { background:linear-gradient(145deg,#F7FAF7,#EFF4EF);border:1.5px dashed #AFC0B3;border-radius:14px;min-height:74px;height:74px;padding:8px 12px!important;transition:.2s ease; }
[data-testid="stFileUploader"] section > div { height:56px!important; }
[data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzone"] { min-height:56px!important; }
[data-testid="stFileUploader"] button { border-radius:10px!important;border:1px solid #CBD9CE!important;color:#28583C!important;font-weight:700!important;padding:5px 10px!important;height:36px!important; }
[data-testid="stProgress"] > div > div { background:#FFFFFF; }
[data-testid="stProgress"] { height:6px; }
[data-testid="stProgress"] > div { height:6px;border-radius:99px;background:rgba(255,255,255,.28); }
[data-testid="stButton"] button { border-radius:12px!important;height:46px!important;font-weight:800!important;border:1px solid #C9D6CC!important;color:#28583C!important;background:white!important; }
[data-testid="stButton"] button:hover { border-color:#86A490!important;background:#F4F8F4!important;color:#1D5C3B!important; }
[data-testid="stAlert"] { border-radius:14px; }
footer { visibility:hidden; }
@media (max-width: 900px) { .block-container { padding:1rem; } .hero { padding:8px 4px 22px; } .hero h1 { font-size:38px; } .brand-row { margin-bottom:18px; } }
.result-card { border-radius:20px;padding:20px;border:1px solid #E2E8E3;background:white;box-shadow:0 12px 28px rgba(38,74,48,.06); }
.result-card.natural { border-left:5px solid #278151; }
.result-card.partial { border-left:5px solid #EC9638; }
.result-card.artificial { border-left:5px solid #D9544D; }
.result-card.natural .result-name, .result-card.natural .confidence-value, .result-card.natural .health-box, .result-card.natural .status-badge { color:#278151; }
.result-card.partial .result-name, .result-card.partial .confidence-value, .result-card.partial .health-box, .result-card.partial .status-badge { color:#B86A1C; }
.result-card.artificial .result-name, .result-card.artificial .confidence-value, .result-card.artificial .health-box, .result-card.artificial .status-badge { color:#C44740; }
.result-name { font-family:'Manrope',sans-serif;font-size:25px;line-height:1.18;font-weight:800;margin:7px 0 0; }
.status-badge { white-space:nowrap;border-radius:99px;padding:7px 10px;font-size:11px;font-weight:800;background:#F3F5F3; }
.confidence-value { font-size:15px;font-weight:800; }
.confidence-fill.natural { background:#278151; }.confidence-fill.partial { background:#EC9638; }.confidence-fill.artificial { background:#D9544D; }
.health-box { margin-top:14px;border-radius:14px;padding:13px 14px;font-size:13px;line-height:1.5; }
.health-box.natural { background:#EEF7F1; }.health-box.partial { background:#FFF4E5; }.health-box.artificial { background:#FCEDEC; }
.health-title { display:block;font-size:12px;font-weight:800;text-transform:uppercase;letter-spacing:.8px;margin-bottom:4px; }
.health-copy { display:block; }
</style>
""", unsafe_allow_html=True)


def classify_prediction(class_name):
    normalized = class_name.lower()
    if normalized.startswith("fully_artificial"):
        return "artificial", "Fully artificial", "Red foods and drinks may contain more added sugar, sweeteners, flavouring or preservatives. Limit intake and choose water or fresh juice without added ingredients."
    if normalized.startswith("partially_artificial"):
        return "partial", "Partially artificial", "Contains a mix of natural ingredients and additives. Drink in moderation, check the label for added sugar or preservatives, and prefer freshly prepared juice."
    return "natural", "Natural", "Mostly natural. Choose it as a healthier drink, but keep portions moderate because fruit juice can still contain natural sugar."


DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found")

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    class_names = checkpoint["class_names"]
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=len(class_names),
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(DEVICE).eval()
    return model, class_names


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


left, right = st.columns([0.88, 1.12], gap="large")

with left:
    st.markdown('<div class="brand-row"><div class="brand-mark">J</div><div class="brand-name">Juice AI</div></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">SMART JUICE ANALYSIS</div>
      <h1>Know what is<br>in your glass.</h1>
      <p>Upload a drink image to identify the fruit and whether the juice appears natural, partially artificial or fully artificial.</p>
      <div class="feature-row">
        <span class="feature-pill">Swin-Tiny AI</span>
        <span class="feature-pill">JPG · PNG · HEIC</span>
        <span class="feature-pill">Instant result</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    left_prediction = st.container()

with right:
    st.markdown('<div class="workspace-header"><div class="workspace-title">Upload drink image</div><div class="workspace-step">Step 1 of 1</div></div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a drink image",
        type=["jpg", "jpeg", "png", "heic", "heif"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")

            with st.spinner("Analyzing your drink..."):
                model, class_names = load_model()
                input_tensor = transform(image).unsqueeze(0).to(DEVICE)
                with torch.inference_mode():
                    probabilities = F.softmax(model(input_tensor), dim=1)[0]

            predicted_index = probabilities.argmax().item()
            predicted_class = class_names[predicted_index]
            display_name = predicted_class.replace("_", " ")
            confidence = probabilities[predicted_index].item()
            status, status_text, health_text = classify_prediction(predicted_class)

            st.markdown('<div class="preview-card">', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            confidence_percent = f"{confidence * 100:.2f}%"
            with left_prediction:
                st.markdown(f"""
                <div class="result-card {status}">
                  <div class="result-top">
                    <div>
                      <div class="result-label">Primary prediction</div>
                      <div class="result-name">{display_name}</div>
                    </div>
                    <div class="status-badge {status}">{status_text}</div>
                  </div>
                  <div class="confidence-row"><span>Confidence</span><span class="confidence-value {status}">{confidence_percent}</span></div>
                  <div class="confidence-track"><div class="confidence-fill {status}" style="width:{confidence * 100:.2f}%"></div></div>
                  <div class="health-box {status}">
                    <span class="health-title">Health guidance</span>
                    <span class="health-copy">{health_text}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                top_values, top_indices = torch.topk(probabilities, k=min(3, len(class_names)))
                st.markdown('<div class="result-label" style="margin-top:16px">Top predictions</div>', unsafe_allow_html=True)
                for probability, index in zip(top_values.tolist(), top_indices.tolist()):
                    class_name = class_names[index]
                    category_status, category_text, _ = classify_prediction(class_name)
                    fruit_name = class_name.replace("Fully_Artificial_", "").replace("Partially_Artificial_", "").replace("Pure_", "")
                    fruit_name = fruit_name.replace("_", " ")
                    name = f"{category_text} {fruit_name}".replace("Natural ", "Natural ")
                    category_color = {
                        "natural": "#278151",
                        "partial": "#EC9638",
                        "artificial": "#D9544D",
                    }[category_status]
                    prediction_col, confidence_col = st.columns([4, 1])
                    with prediction_col:
                        st.markdown(f"<div style='color:{category_color};font-size:13px;font-weight:800;margin:7px 0 4px'>{name}</div>", unsafe_allow_html=True)
                        st.markdown(f"<div style='height:6px;border-radius:99px;background:#EDF1ED;overflow:hidden;margin:4px 0 8px'><div style='width:{probability * 100:.2f}%;height:100%;border-radius:99px;background:{category_color}'></div></div>", unsafe_allow_html=True)
                    with confidence_col:
                        st.markdown(f"<div style='color:{category_color};font-size:13px;font-weight:800;text-align:right;margin-top:7px'>{probability * 100:.2f}%</div>", unsafe_allow_html=True)
        except Exception as error:
            st.error(f"Prediction failed: {error}")
