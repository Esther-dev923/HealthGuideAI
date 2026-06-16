import os
import sys
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
import tempfile

from predict import predict
from orientation_engine import get_orientation

st.set_page_config(
    page_title="HealthGuide AI",
    page_icon="🩺",
    layout="centered"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #F0F7FF 0%, #E8F4FD 40%, #F0FDF4 100%);
    min-height: 100vh;
}

.block-container {
    padding-top: 2rem;
    max-width: 720px;
    background: rgba(255,255,255,0.75);
    backdrop-filter: blur(10px);
    border-radius: 24px;
    border: 1px solid rgba(255,255,255,0.9);
    padding: 2rem 2.5rem;
    box-shadow: 0 8px 32px rgba(46,134,171,0.08);
}

.hg-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 4px;
}
.hg-title {
    font-size: 1.8rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}
.hg-subtitle {
    font-size: 0.9rem;
    color: #64748B;
    margin-bottom: 2rem;
    margin-left: 52px;
}
.hg-section {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
    margin-top: 1.5rem;
}
.result-card {
    background: rgba(255,255,255,0.9);
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 24px;
    margin-top: 1.5rem;
    box-shadow: 0 4px 16px rgba(46,134,171,0.06);
}
.condition-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #EFF6FF;
    color: #1D4ED8;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
    font-size: 1rem;
    margin-bottom: 1rem;
}
.metric-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 12px;
    margin: 1rem 0;
}
.metric-box {
    background: linear-gradient(135deg, #F8FAFC 0%, #F0F7FF 100%);
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px;
    text-align: center;
}
.metric-label {
    font-size: 0.72rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 4px;
}
.metric-value {
    font-size: 1.1rem;
    font-weight: 600;
    color: #0F172A;
}
.urgency-low    { color: #16A34A; }
.urgency-medium { color: #D97706; }
.urgency-high   { color: #DC2626; }

.advice-box {
    background: linear-gradient(135deg, #F0FDF4 0%, #DCFCE7 100%);
    border-left: 3px solid #22C55E;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    font-size: 0.88rem;
    color: #166534;
    margin-top: 1rem;
}
.advice-box.high {
    background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
    border-left-color: #EF4444;
    color: #991B1B;
}
.advice-box.medium {
    background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
    border-left-color: #F59E0B;
    color: #92400E;
}
.warning-box {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 0.85rem;
    color: #92400E;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 1rem;
}
.tech-section {
    margin-top: 3rem;
    padding-top: 2rem;
    border-top: 1px solid #E2E8F0;
}
.model-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.85rem;
    margin-top: 1rem;
}
.model-table th {
    background: #F1F5F9;
    color: #475569;
    padding: 10px 12px;
    text-align: left;
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.model-table td {
    padding: 10px 12px;
    border-bottom: 1px solid #F1F5F9;
    color: #334155;
}
.model-table tr.best td {
    background: #F0FDF4;
    font-weight: 600;
    color: #166534;
}
.disclaimer {
    font-size: 0.75rem;
    color: #94A3B8;
    text-align: center;
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid #F1F5F9;
    line-height: 1.6;
}

/* Bouton Analyser gradient bleu → vert */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2E86AB 0%, #27AE60 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 0.02em !important;
    transition: opacity 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(46,134,171,0.3) !important;
}
.stButton > button[kind="primary"]:hover {
    opacity: 0.9 !important;
    box-shadow: 0 6px 20px rgba(46,134,171,0.4) !important;
}

#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }
            /* Fix titre */
.hg-title {
    color: #0F172A !important;
}

/* Fix labels checkboxes */
.stCheckbox label p {
    color: #0F172A !important;
    font-size: 0.9rem !important;
}

.stCheckbox label {
    color: #0F172A !important;
}

/* Fix file uploader text */
.stFileUploader label {
    color: #0F172A !important;
}

/* Fix tous les textes */
.stMarkdown p {
    color: #334155 !important;
}
</style>
""", unsafe_allow_html=True)

# ── HEADER ───────────────────────────────────────────────────────
st.markdown("""
<div class="hg-header">
    <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
        <defs>
            <linearGradient id="logoGrad" x1="0" y1="0" x2="40" y2="40">
                <stop offset="0%" stop-color="#2E86AB"/>
                <stop offset="100%" stop-color="#27AE60"/>
            </linearGradient>
        </defs>
        <rect width="40" height="40" rx="12" fill="url(#logoGrad)"/>
        <path d="M20 10v20M10 20h20"
              stroke="white" stroke-width="3" stroke-linecap="round"/>
        <circle cx="20" cy="20" r="6" fill="white" opacity="0.15"/>
    </svg>
    <h1 class="hg-title">HealthGuide AI</h1>
</div>
<p class="hg-subtitle">AI-Powered Skin Condition Screening & Healthcare Guidance</p>
""", unsafe_allow_html=True)

# ── UPLOAD ───────────────────────────────────────────────────────
st.markdown('<p class="hg-section">Skin Image</p>', unsafe_allow_html=True)

uploaded = st.file_uploader(
    "Upload a clear photo of the affected skin area",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

if uploaded:
    image = Image.open(uploaded)
    st.image(image, use_container_width=True, caption="")

# ── SYMPTOMS ─────────────────────────────────────────────────────
st.markdown('<p class="hg-section">Symptoms</p>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    itching  = st.checkbox("Itching")
    redness  = st.checkbox("Redness")
    pain     = st.checkbox("Pain")
with col2:
    fever    = st.checkbox("Fever")
    swelling = st.checkbox("Swelling")

symptoms = []
if itching:  symptoms.append("Itching")
if redness:  symptoms.append("Redness")
if pain:     symptoms.append("Pain")
if fever:    symptoms.append("Fever")
if swelling: symptoms.append("Swelling")

# ── ANALYZE BUTTON ───────────────────────────────────────────────
st.markdown("<div style='margin-top:1.5rem'>", unsafe_allow_html=True)
analyze = st.button("Analyze", use_container_width=True, type="primary")
st.markdown("</div>", unsafe_allow_html=True)

# ── RESULT ───────────────────────────────────────────────────────
if analyze:
    if not uploaded:
        st.error("Please upload a skin image before analyzing.")
    else:
        with st.spinner("Analyzing..."):
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".jpg"
            ) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            result      = predict(tmp_path)
            orientation = get_orientation(result["condition"], symptoms)
            os.unlink(tmp_path)

        condition     = result["condition"]
        confidence    = result["confidence"]
        urgency       = orientation["urgency"]
        urgency_class = (
            "urgency-low"    if urgency == "low"
            else "urgency-medium" if urgency == "Medium"
            else "urgency-high"
        )
        advice_class = urgency.lower()

        if confidence < 50:
            st.markdown(f"""
            <div class="warning-box">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
                     stroke="#D97706" stroke-width="2">
                    <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94
                             a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
                    <line x1="12" y1="9" x2="12" y2="13"/>
                    <line x1="12" y1="17" x2="12.01" y2="17"/>
                </svg>
                Low confidence ({confidence}%) — result may not be reliable.
                Please consult a healthcare professional.
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="result-card">
            <p style="font-size:0.78rem;font-weight:600;color:#94A3B8;
                      text-transform:uppercase;letter-spacing:0.08em;
                      margin-bottom:8px;">
                Probable condition detected
            </p>
            <div class="condition-badge">
                {condition}
            </div>
            <div class="metric-row">
                <div class="metric-box">
                    <div class="metric-label">Confidence</div>
                    <div class="metric-value">{confidence}%</div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Urgency</div>
                    <div class="metric-value {urgency_class}">
                        {orientation['urgency_color']} {urgency}
                    </div>
                </div>
                <div class="metric-box">
                    <div class="metric-label">Specialist</div>
                    <div class="metric-value" style="font-size:0.85rem">
                        {orientation['specialist']}
                    </div>
                </div>
            </div>
            <div class="advice-box {advice_class}">
                <strong>Advice —</strong> {orientation['advice']}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            '<p class="hg-section" style="margin-top:1.5rem">'
            'Probability Distribution</p>',
            unsafe_allow_html=True
        )

        probs  = result["all_probs"]
        labels = list(probs.keys())
        values = list(probs.values())
        colors = [
            "#2E86AB" if l != condition else "#27AE60"
            for l in labels
        ]

        fig, ax = plt.subplots(figsize=(6, 2.5))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        bars = ax.barh(labels, values, color=colors, height=0.5, zorder=2)
        ax.set_xlabel("Probability (%)", fontsize=9, color="#64748B")
        ax.set_xlim(0, 105)
        ax.tick_params(colors="#334155", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#E2E8F0")
        ax.xaxis.grid(True, color="#F1F5F9", zorder=0)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_width() + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{val}%", va="center", fontsize=9, color="#334155"
            )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

# ── DISCLAIMER ───────────────────────────────────────────────────
st.markdown("""
<p class="disclaimer">
HealthGuide AI is a decision-support tool only and does not replace
professional medical advice.<br>Always consult a qualified healthcare
provider for diagnosis and treatment.
</p>
""", unsafe_allow_html=True)