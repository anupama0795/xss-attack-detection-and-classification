import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import sys
import time

# ---------------- 1. PATH RESOLUTION ----------------
FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent 
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from utils.extractor_68 import extract_full_features_from_payload
MODEL_DIR = ROOT / "ml" / "models"

# ---------------- 2. LOAD MODELS ----------------
@st.cache_resource
def load_models():
    rf = joblib.load(MODEL_DIR / "rf_model.pkl")
    svm = joblib.load(MODEL_DIR / "svm_model.pkl")
    xgb = joblib.load(MODEL_DIR / "xgb_model.pkl")
    encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    return rf, svm, xgb, encoder

rf_model, svm_model, xgb_model, label_encoder = load_models()

# ---------------- 3. XSS_DETECTOR THEME ----------------
st.set_page_config(page_title="XSS_DETECTOR", layout="wide")
st.markdown("""
    <style>
    .stApp { background-color: #11171a; color: #ffffff; }
    .splunk-header {
        background-color: #000000;
        padding: 20px;
        border-bottom: 3px solid #ed1c24;
        margin-bottom: 25px;
    }
    .status-online { color: #00ff00; font-size: 0.8rem; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

st.markdown('<div class="splunk-header"><h2 style="margin:0;">> XSS_DETECTOR <span style="color:#ed1c24;">_</span></h2></div>', unsafe_allow_html=True)

# ---------------- 4. MAIN INTERFACE ----------------
col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Payload Analysis")
    payload = st.text_area("input", placeholder="Enter string for validation...", height=150, label_visibility="collapsed")
    analyze_btn = st.button("🔍 Run Multi-Model Search", type="primary")
    
    # Active Status Lights to show participation
    st.markdown("### Model Engine Status")
    st.markdown("🟢 RF Engine: **Active** | 🟢 XGB Engine: **Active** | 🟢 SVM Engine: **Active**")

with col2:
    st.subheader("Neural Consensus")
    if analyze_btn and payload:
        start_time = time.perf_counter()
        features = extract_full_features_from_payload(payload)
        X = pd.DataFrame([features])

        # Get Probabilities
        rf_p = rf_model.predict_proba(X)[0][1]
        xgb_p = xgb_model.predict_proba(X)[0][1]
        svm_p = svm_model.predict_proba(X)[0][1]
        
        latency = (time.perf_counter() - start_time) * 1000
        
        # Classification
        preds = [rf_model.predict(X)[0], xgb_model.predict(X)[0], svm_model.predict(X)[0]]
        final_idx = max(set(preds), key=preds.count)
        attack_label = label_encoder.inverse_transform([final_idx])[0]
        res_color = "#ed1c24" if final_idx != 0 else "#5cb85c"

        st.markdown(f"""
            <div style="background:#1e2528; padding:15px; border-left:10px solid {res_color}; border-radius:4px;">
                <h3 style="color:{res_color}; margin:0;">{attack_label}</h3>
                <p style="color:#94a3b8; font-family:monospace; margin:0;">Latency: {latency:.2f}ms</p>
            </div>
            """, unsafe_allow_html=True)

        # ---------------- 5. THE VISUAL PULSE ----------------
        models = ["RF", "XGB", "SVM"]
        actual_scores = [rf_p, xgb_p, svm_p]
        
        # We add a visual "Pulse" (0.04) so you can see the bar exists, 
        # even if the score is mathematically 0.00%.
        visual_scores = [max(s, 0.04) for s in actual_scores]

        fig, ax = plt.subplots(figsize=(6, 3), facecolor='#11171a')
        ax.set_facecolor('#11171a')
        
        # Use a glowing color effect to show activity
        bars = ax.barh(models, visual_scores, color=["#00ff00" if s < 0.1 else "#ed1c24" for s in actual_scores], alpha=0.8)
        
        ax.set_xlim(0, 1.1)
        ax.set_xlabel("Detection Confidence (Malicious Class)", color='white')
        ax.tick_params(axis='both', colors='white')
        
        for bar, real_s in zip(bars, actual_scores):
            # True Score label
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, 
                    f"{real_s:.2%}", va="center", color='white', fontweight='bold')

        st.pyplot(fig)

        st.session_state.history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Verdict": attack_label,
            "RF": f"{rf_p:.2%}", "XGB": f"{xgb_p:.2%}", "SVM": f"{svm_p:.2%}"
        })

# ---------------- 6. HISTORY ----------------
st.divider()
st.dataframe(pd.DataFrame(st.session_state.history).iloc[::-1], use_container_width=True, hide_index=True)