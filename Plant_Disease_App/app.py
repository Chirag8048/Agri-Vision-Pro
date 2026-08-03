import streamlit as st
import tensorflow as tf
# Explicitly importing Keras modules to bypass the tf.keras attribute bug
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import img_to_array
import numpy as np
import pandas as pd
from PIL import Image
import os
import cv2

from database.database import DiagnosticDB
from utils.treatments import DISEASE_KNOWLEDGE_BASE, analyze_severity
from utils.xai_engine import generate_gradcam_overlay

# 1. Master Level Page Layout
st.set_page_config(page_title="Agri-Vision Master Suite", page_icon="🧬", layout="wide")

# --- MASTER LEVEL CSS DESIGN ("ANTIGRAVITY" DARK THEME) ---
st.markdown("""
    <style>
    /* Premium SaaS Dark Mode CSS */
    .stApp { background-color: #0b0f19; }
    h1, h2, h3, h4, h5 { color: #f8f9fa !important; font-family: 'Inter', sans-serif; }
    
    /* Sleek Floating Cards */
    div[data-testid="stMetricValue"] { color: #00d2ff !important; font-size: 2.5rem !important; font-weight: 700; }
    div[data-testid="stMetricLabel"] { color: #8b9eb5 !important; font-size: 1.1rem !important; }
    
    /* Custom Styling for Top 3 Prediction Bars */
    .prediction-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; color: #cbd5e1; }
    .pred-name { font-weight: 600; width: 45%; }
    .pred-bar-container { width: 40%; background-color: #1e293b; border-radius: 5px; height: 12px; overflow: hidden; margin: 0 10px;}
    .pred-bar { height: 100%; border-radius: 5px; }
    .pred-score { width: 15%; text-align: right; font-weight: 600; color: #00d2ff; }
    
    .xai-title { text-align: center; font-weight: 600; color: #e2e8f0; margin-bottom: 12px; letter-spacing: 1px; }
    hr { border-color: #1e293b; }
    </style>
""", unsafe_allow_html=True)

db = DiagnosticDB()
CLASS_NAMES = list(DISEASE_KNOWLEDGE_BASE.keys())

# 2. Optimized Model Loading
@st.cache_resource
def load_agri_model():
    model_path = 'models/agri_vision_final.keras'
    if not os.path.exists(model_path):
        st.error(f"System Error: Model asset not found at {model_path}.")
        st.stop()
    # Using explicit load_model
    return load_model(model_path)

model = load_agri_model()

# 3. Master Navigation
st.sidebar.markdown("## 🧬 Agri-Vision Pro")
app_mode = st.sidebar.radio("Control Panel", ["Live Diagnostics", "Analytics Matrix", "System Info"])
st.sidebar.markdown("---")
st.sidebar.info("Authorized: Enterprise Master Access")

if app_mode == "Live Diagnostics":
    st.markdown("<h1>🔬 AI Diagnostic Matrix</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #8b9eb5; margin-bottom: 30px;'>Upload a botanical sample to execute Deep Learning inference and severity analysis.</p>", unsafe_allow_html=True)
    
    capture_mode = st.radio("Input Vector:", ["Local Storage", "Live Camera Sensor"], horizontal=True)
    input_file = st.file_uploader("Drop target asset here...", type=["jpg", "png", "jpeg"]) if capture_mode == "Local Storage" else st.camera_input("Initialize Sensor")

    if input_file is not None:
        working_image = Image.open(input_file).convert("RGB")
        col_view, col_analysis = st.columns([1, 1.2]) 
        
        with col_view:
            st.image(working_image, use_container_width=True, caption="Active Scanning Target")
            
        with col_analysis:
            with st.spinner("Executing Convolutional Feature Extraction..."):
                resized_img = working_image.resize((224, 224))
                # Using explicit img_to_array
                img_tensor = img_to_array(resized_img)
                img_batch = np.expand_dims(img_tensor, axis=0)
                
                # --- MODULE 3: TOP-3 PREDICTION ENGINE ---
                predictions = model.predict(img_batch)[0]
                top_3_indices = np.argsort(predictions)[-3:][::-1]
                
                primary_idx = top_3_indices[0]
                detected_class = CLASS_NAMES[primary_idx]
                primary_confidence = predictions[primary_idx]
                
                info_card = DISEASE_KNOWLEDGE_BASE[detected_class]
                severity_rating = "Safe (Nominal)" if "healthy" in detected_class else analyze_severity(img_tensor)
                
                # Log to DB
                db.log_prediction(info_card['crop'], info_card['disease'], primary_confidence, severity_rating)
                
                # Render Primary Metric
                st.metric("Primary Neural Diagnosis", info_card['disease'], f"{primary_confidence * 100:.2f}% Confidence")
                
                # Render Top-3 Secondary Matches UI
                st.markdown("#### 📊 Neural Probability Distribution (Top 3)")
                for idx in top_3_indices:
                    pred_name = CLASS_NAMES[idx].split("___")[1].replace("_", " ")
                    pred_conf = predictions[idx] * 100
                    bar_color = "#00d2ff" if idx == primary_idx else "#475569" 
                    
                    st.markdown(f"""
                        <div class="prediction-row">
                            <div class="pred-name">{pred_name}</div>
                            <div class="pred-bar-container">
                                <div class="pred-bar" style="width: {pred_conf}%; background-color: {bar_color};"></div>
                            </div>
                            <div class="pred-score">{pred_conf:.1f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # Dynamic Danger Level Status
                if info_card['danger_level'] == 'Safe':
                    st.success("✅ Canopy Status: Optimal. No pathogenic markers detected.")
                elif info_card['danger_level'] in ['Moderate', 'High']:
                    st.warning(f"⚠️ Canopy Status: Compromised. Severity: {severity_rating}")
                else:
                    st.error(f"🛑 Canopy Status: CRITICAL. Immediate action required.")
                
                # --- DETAILED BOTANICAL DATA TABS ---
                st.markdown("<br>### 📚 Master Botanical Knowledge Base", unsafe_allow_html=True)
                tab1, tab2, tab3 = st.tabs(["🦠 Pathology", "🌍 Environment & Soil", "💊 Intervention"])
                
                with tab1:
                    st.markdown(f"**Scientific Taxonomy:** *{info_card.get('scientific_name', 'N/A')}*")
                    st.markdown(f"**Pathogen Cause:** {info_card.get('cause', 'N/A')}")
                    st.markdown(f"**Visual Symptoms:** {info_card.get('symptoms', 'N/A')}")
                    
                with tab2:
                    st.markdown(f"**Favorable Weather:** {info_card.get('favorable_conditions', 'N/A')}")
                    st.markdown(f"**Vulnerable Growth Stage:** {info_card.get('affected_plant_stages', 'N/A')}")
                    st.markdown(f"**Soil & Ecosystem Impact:** {info_card.get('soil_impact', 'N/A')}")
                    st.markdown(f"**Spread Vector:** {info_card.get('spread', 'N/A')}")
                    
                with tab3:
                    if info_card['danger_level'] == 'Safe':
                        st.info("Continue standard care. Maintain N-P-K balance.")
                    else:
                        st.success(f"**🌿 Organic Protocol:** {info_card.get('organic_treatment', 'N/A')}")
                        st.error(f"**🧪 Chemical Protocol:** {info_card.get('chemical_treatment', 'N/A')}")
                    st.markdown(f"**Prevention Strategy:** {info_card.get('prevention', 'N/A')}")
                
        # --- EXPLAINABLE AI (GRAD-CAM) ---
        st.markdown("<br><hr>", unsafe_allow_html=True)
        st.markdown("<h3>🧠 Explainable AI (Grad-CAM) Visual Matrix</h3>", unsafe_allow_html=True)
        
        with st.spinner("Extracting attention gradients..."):
            heatmap_img, overlay_img = generate_gradcam_overlay(model, img_batch, intensity=0.5)
            
            if heatmap_img is not None and overlay_img is not None:
                col_orig, col_heat, col_over = st.columns(3)
                with col_orig:
                    st.markdown("<div class='xai-title'>Original Input</div>", unsafe_allow_html=True)
                    st.image(resized_img, use_container_width=True)
                with col_heat:
                    st.markdown("<div class='xai-title'>Thermal Gradients</div>", unsafe_allow_html=True)
                    st.image(heatmap_img, use_container_width=True)
                with col_over:
                    st.markdown(f"<div class='xai-title'>Diagnostic Overlay ({primary_confidence * 100:.1f}%)</div>", unsafe_allow_html=True)
                    st.image(overlay_img, use_container_width=True)
            else:
                st.error("XAI Module Offline.")

        # --- EXPORT REPORT ---
        st.markdown("---")
        report_data = f"""AGRI-VISION ENTERPRISE DIAGNOSTIC FIELD REPORT
======================================================
Target Plant Host Specie  : {info_card['crop']}
Assigned Canopy Diagnosis : {info_card['disease']}
Confidence Calibration    : {primary_confidence * 100:.2f}%
Calculated Severity Index : {severity_rating}

Top 3 Neural Matches:
1. {CLASS_NAMES[top_3_indices[0]].split("___")[1].replace("_", " ")}: {predictions[top_3_indices[0]]*100:.2f}%
2. {CLASS_NAMES[top_3_indices[1]].split("___")[1].replace("_", " ")}: {predictions[top_3_indices[1]]*100:.2f}%
3. {CLASS_NAMES[top_3_indices[2]].split("___")[1].replace("_", " ")}: {predictions[top_3_indices[2]]*100:.2f}%
======================================================
ENVIRONMENTAL & SOIL DATA:
Favorable Conditions: {info_card.get('favorable_conditions', 'N/A')}
Affected Stages: {info_card.get('affected_plant_stages', 'N/A')}
Soil Impact: {info_card.get('soil_impact', 'N/A')}
======================================================
PRESCRIBED TREATMENT ACTION MATRIX:
Organic Protocol: {info_card.get('organic_treatment', 'N/A')}
Chemical Protocol: {info_card.get('chemical_treatment', 'N/A')}
======================================================
Report generated securely via authorized local framework. Verified Token.
"""
        st.download_button(
            label="💾 Download Comprehensive Evaluation Field Report (.txt)",
            data=report_data,
            file_name=f"AgriVision_Report_{info_card['crop']}.txt",
            mime="text/plain"
        )

elif app_mode == "Analytics Matrix":
    st.title("📊 Enterprise Analytics & Telemetry")
    st.markdown("---")
    records = db.fetch_all_records()
    if not records:
        st.info("Telemetry offline. Run a diagnostic scan to initialize database.")
    else:
        df = pd.DataFrame(records, columns=["Timestamp", "Crop", "Diagnosis", "Confidence", "Severity"])
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Pathogen Outbreak Distribution")
            st.bar_chart(df["Diagnosis"].value_counts())
        with c2:
            st.subheader("Model Confidence Trajectory")
            st.line_chart(df["Confidence"])
        st.dataframe(df, use_container_width=True)

elif app_mode == "System Info":
    st.title("ℹ️ Master Architecture Specifications")
    st.markdown("---")
    st.markdown("""
    * **Engine:** EfficientNetV2-B0 Convolutional Neural Network
    * **Analytics:** Thread-Safe SQLite3
    * **UI Protocol:** Master/Antigravity Dark Design Framework
    * **XAI:** Gradient-Weighted Class Activation Mapping
    """)