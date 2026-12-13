"""
OCR Readiness Evaluation Platform
SNLP Department — Team: Yash (Lead), Vivek, Mansi, Krish, Tanusha
Run: streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
import cv2

from factors import run_all_factors, generate_recommendations, DISPLAY_NAMES, WEIGHTS
from factor_info import FACTOR_INFO
from storage import save_result, load_results, compute_correlations
from report import generate_pdf_report
from descriptions import get_factor_description
from short_descriptions import get_short_description
from api_integration import call_all_team_apis, KNOWN_ISSUES, get_current_urls
from config_manager import load_config, save_config, build_urls, PORTS, ENDPOINTS

try:
    import pytesseract
    import shutil
    # Auto-detect Tesseract executable on Windows
    tess_cmd = shutil.which("tesseract")
    if not tess_cmd:
        for p in [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
            os.path.expanduser(r'~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'),
            os.path.expanduser(r'~\AppData\Local\Tesseract-OCR\tesseract.exe'),
            os.path.expanduser(r'~\Downloads\code (2)\Tesseract-OCR\tesseract.exe'),
            os.path.expanduser(r'~\Downloads\code (2)\cod\Industrial-Knowledge\Tesseract-OCR\tesseract.exe'),
            os.path.expanduser(r'~\Downloads\Tesseract-OCR\tesseract.exe'),
        ]:
            if os.path.exists(p):
                tess_cmd = p
                break
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
    TESSERACT_OK = True
except ImportError:
    TESSERACT_OK = False

from refinement import (
    is_eligible_for_refinement,
    refine_single_factor,
    refine_multiple_factors,
    validate_safety,
    DISPLAY_NAMES as REFINE_DISPLAY_NAMES
)

try:
    from streamlit_cropper import st_cropper
    CROPPER_OK = True
except ImportError:
    CROPPER_OK = False

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="OCR Readiness Platform",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}

[data-testid="stSidebar"]{background:linear-gradient(180deg,#1A2B4A 0%,#0F1E36 100%);}
[data-testid="stSidebar"] *{color:#E8EDF5 !important;}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3{color:#00C4B4 !important;}

.top-banner{background:linear-gradient(90deg,#1A2B4A 0%,#0F3460 50%,#00C4B4 100%);
    padding:18px 24px;border-radius:12px;margin-bottom:20px;color:white;}
.top-banner h1{font-family:'Space Grotesk',sans-serif;font-size:24px;font-weight:700;margin:0;color:white !important;}
.top-banner p{font-size:13px;color:rgba(255,255,255,0.7);margin:4px 0 0 0;}

.metric-card{background:white;border-radius:12px;padding:16px;
    box-shadow:0 2px 8px rgba(0,0,0,0.07);border-top:3px solid #00C4B4;
    text-align:center;margin-bottom:8px;position:relative;}
.metric-card .label{font-size:13px;font-weight:700;color:#374151;
    text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;}
.metric-card .value{font-size:28px;font-weight:700;
    font-family:'Space Grotesk',sans-serif;}
.metric-card .badge{display:inline-block;padding:3px 12px;border-radius:20px;
    font-size:13px;font-weight:600;margin-top:4px;}
.badge-excellent{background:#D1FAE5;color:#065F46;}
.badge-good{background:#DBEAFE;color:#1E40AF;}
.badge-average{background:#FEF3C7;color:#92400E;}
.badge-poor{background:#FEE2E2;color:#991B1B;}
.badge-error{background:#F3F4F6;color:#6B7280;}
.metric-card .short-desc{font-size:13px;color:#4B5563;margin-top:7px;
    font-style:italic;font-weight:500;line-height:1.4;}
.metric-card .weight-src{font-size:11px;color:#9CA3AF;margin-top:5px;}

/* ── Pure CSS toggle — no JS/rerun needed ── */
.toggle-check{display:none;}
.toggle-arrow{
    display:block;margin:10px auto 0 auto;
    width:28px;height:28px;line-height:28px;text-align:center;
    background:#F3F4F6;border-radius:50%;cursor:pointer;
    font-size:14px;color:#6B7280;user-select:none;
    transition:background 0.2s,transform 0.2s;}
.toggle-arrow:hover{background:#E5E7EB;color:#374151;}
.card-info-panel{
    display:none;
    background:#EFF6FF;border-left:3px solid #3B82F6;
    border-radius:8px;padding:10px 12px;margin-top:10px;
    text-align:left;font-size:11px;color:#1E3A5F;line-height:1.7;
    overflow:hidden;word-wrap:break-word;word-break:break-word;
    white-space:normal;max-width:100%;box-sizing:border-box;}
.card-info-panel .info-title{font-weight:700;font-size:12px;
    color:#1A2B4A;margin-bottom:6px;}
.card-info-panel .info-row{margin-bottom:5px;word-wrap:break-word;
    overflow-wrap:break-word;white-space:normal;}
.card-info-panel .info-label{font-weight:600;color:#3B82F6;}
/* When checkbox is checked: show panel and rotate arrow */
.toggle-check:checked ~ .card-info-panel{display:block;}
.toggle-check:checked ~ .toggle-arrow{
    background:#DBEAFE;color:#1D4ED8;transform:rotate(180deg);}

.score-ring-wrap{display:flex;flex-direction:column;align-items:center;
    justify-content:center;padding:20px;
    background:linear-gradient(135deg,#1A2B4A,#0F3460);
    border-radius:16px;color:white;height:100%;}
.score-ring-label{font-size:12px;font-weight:600;letter-spacing:0.1em;
    text-transform:uppercase;color:#00C4B4;margin-bottom:4px;}
.score-ring-number{font-size:52px;font-weight:700;
    font-family:'Space Grotesk',sans-serif;line-height:1;}
.score-ring-status{font-size:16px;font-weight:500;color:#A8B8D0;margin-top:4px;}

.rec-box{background:#F0FDF4;border-left:4px solid #10B981;
    padding:10px 14px;border-radius:0 8px 8px 0;
    margin-bottom:8px;font-size:14px;color:#1F2937;}
.rec-box.warn{background:#FFFBEB;border-left-color:#F59E0B;}

.info-card{background:#F9FAFB;border:1px solid #E5E7EB;
    border-radius:10px;padding:16px;margin-bottom:12px;}
.info-card h4{color:#1A2B4A;margin:0 0 8px 0;
    font-family:'Space Grotesk',sans-serif;}
.owner-tag{display:inline-block;background:#EFF6FF;color:#1D4ED8;
    font-size:11px;font-weight:600;padding:2px 8px;
    border-radius:20px;margin-bottom:8px;}

.api-row{padding:6px 12px;border-radius:6px;margin-bottom:4px;font-size:12px;font-weight:500;}
.api-yash{background:#D1FAE5;color:#065F46;}
.api-mansi{background:#EDE9FE;color:#5B21B6;}
.api-krish{background:#DBEAFE;color:#1E40AF;}
.api-vivek{background:#FFEDD5;color:#9A3412;}
.api-tanusha{background:#FCE7F3;color:#9D174D;}
.api-local{background:#F3F4F6;color:#374151;}

.desc-box{background:#F8FAFC;border-left:3px solid #00C4B4;
    padding:12px 16px;border-radius:0 8px 8px 0;
    font-size:13px;color:#374151;line-height:1.6;margin-top:8px;}

.clear-btn{text-align:right;margin-bottom:8px;}

/* ── Evaluation Scorecard Component ────────────────────────────────────────── */
.scorecard-card {
    background-color: #F8FAFC;
    background-image: radial-gradient(#CBD5E1 1.2px, transparent 1.2px);
    background-size: 18px 18px;
    border: 1.5px solid #E2E8F0;
    border-radius: 18px;
    padding: 28px 36px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.02);
    margin-bottom: 24px;
}

.scorecard-header {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 24px;
}

.scorecard-header-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    background: linear-gradient(135deg, #6366F1, #3B82F6);
    border-radius: 6px;
    color: white;
    font-size: 14px;
    box-shadow: 0 2px 5px rgba(99, 102, 241, 0.3);
}

.scorecard-header-title {
    color: #4F46E5;
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.scorecard-layout {
    display: flex;
    flex-wrap: wrap;
    gap: 36px;
    align-items: center;
}

.scorecard-left {
    flex: 0 0 260px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding-right: 28px;
    border-right: 1.5px solid #E2E8F0;
}

@media (max-width: 768px) {
    .scorecard-left {
        flex: 1 1 100%;
        border-right: none;
        border-bottom: 1.5px solid #E2E8F0;
        padding-right: 0;
        padding-bottom: 20px;
    }
}

.scorecard-big-number {
    font-size: 72px;
    font-weight: 800;
    color: #0F172A;
    font-family: 'Space Grotesk', sans-serif;
    line-height: 1;
    margin-bottom: 14px;
    letter-spacing: -0.02em;
}

.scorecard-big-label {
    font-size: 12px;
    font-weight: 700;
    color: #64748B;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.scorecard-right {
    flex: 1 1 450px;
}

.scorecard-section-title {
    font-size: 18px;
    font-weight: 700;
    color: #1E293B;
    margin-bottom: 18px;
    font-family: 'Space Grotesk', sans-serif;
}

.scorecard-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 12px;
}

.scorecard-pill {
    display: inline-flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 18px;
    border-radius: 9999px;
    font-size: 13px;
    font-weight: 600;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.scorecard-pill:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.08);
}

.scorecard-pill-mint {
    background-color: #ECFDF5;
    border: 1.5px solid #A7F3D0;
    color: #047857;
}

.scorecard-pill-blue {
    background-color: #EFF6FF;
    border: 1.5px solid #BFDBFE;
    color: #1D4ED8;
}

.scorecard-pill-amber {
    background-color: #FEF3C7;
    border: 1.5px solid #FDE68A;
    color: #B45309;
}

.scorecard-pill-red {
    background-color: #FEE2E2;
    border: 1.5px solid #FECACA;
    color: #B91C1C;
}

.scorecard-stars {
    letter-spacing: 2px;
    font-size: 14px;
    margin: 0 6px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
def pil_to_bgr(img):
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def score_color(s):
    if s >= 81: return "#10B981"
    if s >= 61: return "#3B82F6"
    if s >= 41: return "#F59E0B"
    return "#EF4444"

def get_tesseract_languages():
    if not TESSERACT_OK:
        return []
    try:
        available = pytesseract.get_languages()
        return available
    except Exception:
        return ["eng"]

def detect_image_script(img, factor_results=None):
    """
    Accurately classifies document as English, Hindi, or Bilingual.
    Uses fast sample character extraction and counts Unicode codepoints:
    - Latin Alphabet: [A-Za-z]
    - Devanagari Script: [\u0900-\u097F]
    """
    try:
        installed = get_tesseract_languages()
        if "hin" not in installed and "Devanagari" not in installed:
            return "eng", "English (Hindi model not found in Tesseract)"

        if isinstance(img, np.ndarray):
            # Invert dark-mode images (light text on dark background) for accurate OCR
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
            if np.mean(gray) < 100:  # Dark mode document
                gray = cv2.bitwise_not(gray)
        else:
            gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
            if np.mean(gray) < 100:
                gray = cv2.bitwise_not(gray)

        # Quick bilingual sample OCR
        sample_h = min(gray.shape[0], 700)
        sample = gray[:sample_h, :]

        # Test with bilingual model to let characters identify themselves
        sample_txt = pytesseract.image_to_string(sample, lang="hin+eng", config="--psm 3")

        devanagari_count = sum(1 for ch in sample_txt if 0x0900 <= ord(ch) <= 0x097F)
        latin_count = sum(1 for ch in sample_txt if ('A' <= ch <= 'Z' or 'a' <= ch <= 'z'))

        total_letters = devanagari_count + latin_count

        if total_letters == 0:
            # If no letters detected from sample, fallback to English
            return "eng", "English (Default)"

        dev_ratio = devanagari_count / total_letters
        lat_ratio = latin_count / total_letters

        if lat_ratio >= 0.70:
            return "eng", f"English ({latin_count} Latin letters, {devanagari_count} Devanagari glyphs)"
        elif dev_ratio >= 0.60:
            return "hin", f"Hindi / Devanagari ({devanagari_count} Devanagari glyphs, {latin_count} Latin letters)"
        else:
            return "hin+eng", f"Bilingual English + Hindi ({latin_count} Latin, {devanagari_count} Devanagari)"
    except Exception:
        return "eng", "English"

def run_tesseract(img, lang=None, factor_results=None):
    if not TESSERACT_OK:
        return None, None, []
    try:
        # Check available languages
        avail_langs = get_tesseract_languages()
        
        # Determine language
        detected_reason = ""
        if lang:
            selected_lang = lang
        else:
            detected_lang, detected_reason = detect_image_script(img, factor_results)
            selected_lang = detected_lang

        # Verify selected language is supported
        if "+" in selected_lang:
            parts = [p for p in selected_lang.split("+") if p in avail_langs]
            selected_lang = "+".join(parts) if parts else "eng"
        elif selected_lang not in avail_langs:
            selected_lang = "hin" if "hin" in avail_langs else "eng"
            
        config_str = "--psm 3"
        
        # Convert PIL if needed
        if isinstance(img, np.ndarray):
            ocr_input = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
        else:
            ocr_input = img
            
        try:
            data = pytesseract.image_to_data(
                ocr_input,
                lang=selected_lang,
                config=config_str,
                output_type=pytesseract.Output.DICT
            )
        except Exception:
            # Fallback to hin if combined failed and hin is available, else eng
            fallback_lang = "hin" if "hin" in avail_langs else "eng"
            data = pytesseract.image_to_data(
                ocr_input,
                lang=fallback_lang,
                config=config_str,
                output_type=pytesseract.Output.DICT
            )
            selected_lang = fallback_lang
            
        words_info = []
        valid_confs = []
        n_boxes = len(data["text"])
        
        for i in range(n_boxes):
            text = data["text"][i].strip()
            conf = data["conf"][i]
            if text and isinstance(conf, (int, float)) and conf >= 0:
                valid_confs.append(float(conf))
                words_info.append({
                    "text": text,
                    "conf": float(conf),
                    "left": data["left"][i],
                    "top": data["top"][i],
                    "width": data["width"][i],
                    "height": data["height"][i],
                })
                
        avg_conf = round(float(np.mean(valid_confs)), 1) if valid_confs else 0.0
        
        # Full extracted text reconstruction
        try:
            full_text = pytesseract.image_to_string(ocr_input, lang=selected_lang, config=config_str)
        except Exception:
            full_text = " ".join([w["text"] for w in words_info])
            
        return avg_conf, full_text.strip(), words_info, selected_lang, detected_reason
    except Exception:
        return None, None, [], "eng", ""

def make_radar(factor_results):
    keys   = list(DISPLAY_NAMES.keys())
    labels = [DISPLAY_NAMES[k] for k in keys]
    scores = [factor_results.get(k,{}).get("score",0) for k in keys]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=scores+[scores[0]], theta=labels+[labels[0]],
        fill="toself", fillcolor="rgba(0,196,180,0.15)",
        line=dict(color="#00C4B4",width=2), name="Your Image",
        marker=dict(color="#1A2B4A",size=7),
    ))
    fig.add_trace(go.Scatterpolar(
        r=[70]*len(labels)+[70], theta=labels+[labels[0]],
        fill="none",
        line=dict(color="rgba(245,158,11,0.5)",width=1.5,dash="dot"),
        name="Good threshold (70)",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#F9FAFB",
            radialaxis=dict(range=[0,100],tickfont=dict(size=9),
                gridcolor="#E5E7EB",linecolor="#D1D5DB"),
            angularaxis=dict(tickfont=dict(size=11,color="#374151"),
                linecolor="#E5E7EB"),
        ),
        showlegend=True,
        legend=dict(orientation="h",y=-0.15,font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=20,b=20,l=40,r=40),
        height=430,
    )
    return fig

def render_evaluation_scorecard_html(ocr_readiness, final_results):
    pills_html = []
    
    for key, display in DISPLAY_NAMES.items():
        r = final_results.get(key, {})
        sc = float(r.get("score", 0))
        
        # Calculate 5-star rating based on score out of 100
        num_stars = max(1, min(5, int(round(sc / 20.0))))
        stars = "★" * num_stars + "☆" * (5 - num_stars)
        
        # Styling based on score level
        if sc >= 81:
            bg, border, txt, star_col = "#ECFDF5", "#A7F3D0", "#047857", "#059669"
        elif sc >= 61:
            bg, border, txt, star_col = "#EFF6FF", "#BFDBFE", "#1D4ED8", "#2563EB"
        elif sc >= 41:
            bg, border, txt, star_col = "#FEF3C7", "#FDE68A", "#B45309", "#D97706"
        else:
            bg, border, txt, star_col = "#FEE2E2", "#FECACA", "#B91C1C", "#DC2626"
            
        pill_style = f"display:flex;align-items:center;justify-content:space-between;padding:7px 16px;border-radius:9999px;font-size:13px;font-weight:600;background:{bg};border:1.5px solid {border};color:{txt};box-shadow:0 1px 3px rgba(0,0,0,0.03);"
        star_style = f"letter-spacing:2px;font-size:14px;margin:0 6px;color:{star_col};"
        
        pills_html.append(
            f'<div style="{pill_style}">'
            f'<span style="font-weight:600;">{display}:</span>'
            f'<span style="{star_style}">{stars}</span>'
            f'<span style="font-weight:700;">{sc:.0f}/100</span>'
            f'</div>'
        )
    
    grid_content = "".join(pills_html)
    
    card_style = "background-color:#F8FAFC;background-image:radial-gradient(#CBD5E1 1.2px, transparent 1.2px);background-size:18px 18px;border:1.5px solid #E2E8F0;border-radius:18px;padding:24px 30px;box-shadow:0 10px 25px -5px rgba(0,0,0,0.05);margin-bottom:24px;"
    header_style = "display:flex;align-items:center;gap:10px;margin-bottom:20px;"
    icon_style = "display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;background:linear-gradient(135deg,#6366F1,#3B82F6);border-radius:6px;color:white;font-size:14px;"
    title_style = "color:#4F46E5;font-size:14px;font-weight:800;letter-spacing:0.08em;text-transform:uppercase;"
    layout_style = "display:flex;flex-wrap:wrap;gap:32px;align-items:center;"
    left_style = "flex:0 0 240px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding-right:24px;border-right:1.5px solid #E2E8F0;"
    number_style = "font-size:68px;font-weight:800;color:#0F172A;font-family:'Space Grotesk',sans-serif;line-height:1;margin-bottom:10px;letter-spacing:-0.02em;"
    label_style = "font-size:12px;font-weight:700;color:#64748B;letter-spacing:0.08em;text-transform:uppercase;"
    right_style = "flex:1 1 420px;"
    sec_title_style = "font-size:18px;font-weight:700;color:#1E293B;margin-bottom:14px;font-family:'Space Grotesk',sans-serif;"
    grid_style = "display:grid;grid-template-columns:repeat(auto-fill, minmax(210px, 1fr));gap:10px;"
    
    return (
        f'<div style="{card_style}">'
        f'<div style="{header_style}">'
        f'<div style="{icon_style}">📊</div>'
        f'<div style="{title_style}">EVALUATION SCORECARD</div>'
        f'</div>'
        f'<div style="{layout_style}">'
        f'<div style="{left_style}">'
        f'<div style="{number_style}">{ocr_readiness:.1f}</div>'
        f'<div style="{label_style}">SYSTEM QUALITY INDEX (0-100)</div>'
        f'</div>'
        f'<div style="{right_style}">'
        f'<div style="{sec_title_style}">System Quality Dimension Scores</div>'
        f'<div style="{grid_style}">{grid_content}</div>'
        f'</div>'
        f'</div>'
        f'</div>'
    )

# ── Session state init ────────────────────────────────────────────────────────
# This keeps the image and results alive when user switches pages
if "analysis_done"    not in st.session_state: st.session_state.analysis_done    = False
if "final_results"    not in st.session_state: st.session_state.final_results    = {}
if "api_status"       not in st.session_state: st.session_state.api_status       = {}
if "ocr_conf"         not in st.session_state: st.session_state.ocr_conf         = None
if "ocr_text"         not in st.session_state: st.session_state.ocr_text         = ""
if "ocr_words"        not in st.session_state: st.session_state.ocr_words        = []
if "image_name"       not in st.session_state: st.session_state.image_name       = ""
if "raw_pil"          not in st.session_state: st.session_state.raw_pil          = None
if "original_bgr"     not in st.session_state: st.session_state.original_bgr     = None
if "current_bgr"      not in st.session_state: st.session_state.current_bgr      = None
if "analysis_img"     not in st.session_state: st.session_state.analysis_img     = None
if "recs"             not in st.session_state: st.session_state.recs             = []
if "card_info_open"   not in st.session_state: st.session_state.card_info_open   = {}
if "refine_preview"   not in st.session_state: st.session_state.refine_preview   = None
if "refine_history"   not in st.session_state: st.session_state.refine_history   = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 OCR Readiness")
    st.markdown("**SNLP Department**")
    st.markdown("---")

    nav = st.radio("Navigation", [
        "🏠 Analyse Image",
        "📊 History & Correlation",
        "📖 About Factors",
        "🔌 API Status",
        "⚙️ Settings",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Score Scale**")
    for lbl,rng,col in [
        ("Excellent","81–100","#10B981"),
        ("Good","61–80","#3B82F6"),
        ("Average","41–60","#F59E0B"),
        ("Poor","0–40","#EF4444"),
    ]:
        st.markdown(
            f'<span style="color:{col};font-weight:600;">■</span> {lbl} ({rng})',
            unsafe_allow_html=True)

    # Show status of current analysis in sidebar
    if st.session_state.analysis_done:
        st.markdown("---")
        st.markdown("**Last Analysis**")
        sc = st.session_state.final_results.get("ocr_readiness_score", 0)
        st.markdown(
            f'<span style="color:{score_color(sc)};font-size:22px;font-weight:700;">{sc}</span> '
            f'<span style="color:#A8B8D0;font-size:12px;">/ 100</span>',
            unsafe_allow_html=True)
        st.caption(f"📄 {st.session_state.image_name}")
        if st.button("🗑️ Clear Analysis", width="stretch"):
            for key in ["analysis_done","final_results","api_status",
                        "ocr_conf","ocr_text","image_name","raw_pil","analysis_img","recs"]:
                st.session_state[key] = False if key=="analysis_done" else ({} if "results" in key or "status" in key else (None if key in ["ocr_conf","raw_pil","analysis_img"] else ([] if key=="recs" else "")))
            st.rerun()


# ════════════════════════════════════════════════
# PAGE 1 — Analyse Image
# ════════════════════════════════════════════════
if "🏠 Analyse Image" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>🔍 OCR Readiness Evaluation Platform</h1>
      <p>Upload → Crop (optional) → 10 Factor Scores → OCR Readiness Score → Tesseract Validation → PDF Report</p>
    </div>""", unsafe_allow_html=True)

    # ── Upload ──────────────────────────────────
    uploaded = st.file_uploader(
        "Upload a document image",
        type=["png","jpg","jpeg","bmp","tiff","webp"],
    )

    if uploaded is not None:
        raw_pil = Image.open(uploaded).convert("RGB")
        # Only reset if a NEW image is uploaded
        if uploaded.name != st.session_state.image_name:
            st.session_state.raw_pil      = raw_pil
            st.session_state.image_name   = uploaded.name
            st.session_state.analysis_done = False
            st.session_state.final_results = {}
            st.session_state.analysis_img  = raw_pil
    else:
        raw_pil = st.session_state.get("raw_pil")
        
    if raw_pil is None:
        st.info("👆 Upload a document image to begin the analysis.")
        st.stop()

    image_name = st.session_state.get("image_name", "")

    # ── Step 1: Crop ─────────────────────────────
    st.markdown("### Step 1 — Select Region")
    use_crop = st.checkbox("✂️ Crop the image before analysis")

    if use_crop:
        if CROPPER_OK:
            st.markdown("**Drag the handles to select the region you want to analyse:**")
            cropped = st_cropper(
                raw_pil,
                realtime_update=True,
                box_color="#00C4B4",
                aspect_ratio=None,
            )
            col_prev, col_info = st.columns([2,1])
            with col_prev:
                st.image(cropped, caption="Selected crop region", width="stretch")
            with col_info:
                w, h = cropped.size
                st.metric("Width", f"{w} px")
                st.metric("Height", f"{h} px")
            st.session_state.analysis_img = cropped
        else:
            st.warning("streamlit-cropper not installed. Using slider crop instead.")
            c1, c2 = st.columns(2)
            with c1:
                st.image(raw_pil, caption="Original Image", width="stretch")
            with c2:
                w, h = raw_pil.size
                left   = st.slider("Left",   0, w-1, 0)
                top    = st.slider("Top",    0, h-1, 0)
                right  = st.slider("Right",  1, w,   w)
                bottom = st.slider("Bottom", 1, h,   h)
                if right  <= left:  right  = left  + 1
                if bottom <= top:   bottom = top   + 1
                cropped = raw_pil.crop((left, top, right, bottom))
                st.image(cropped, caption="Cropped Region", width="stretch")
            st.session_state.analysis_img = cropped
    else:
        st.image(raw_pil, caption="Full image — will be analysed", width="stretch")
        st.session_state.analysis_img = raw_pil

    analysis_img = st.session_state.analysis_img

    # ── Step 2: Analyse ──────────────────────────
    st.markdown("### Step 2 — Run Analysis")
    use_apis = st.checkbox(
        "🔌 Use team APIs (Vivek · Mansi · Krish · Tanusha) — falls back to local if any API is offline",
        value=True,
    )

    if st.button("🚀 Analyse Image", type="primary", width="stretch"):

        bgr = pil_to_bgr(analysis_img)
        st.session_state.original_bgr = bgr.copy()
        st.session_state.current_bgr  = bgr.copy()
        st.session_state.refine_preview = None

        with st.spinner("⚙️ Computing local factors…"):
            local_results = run_all_factors(bgr)

        final_results = local_results
        api_status    = {}

        if use_apis:
            with st.spinner("🔌 Calling team APIs (Vivek · Mansi · Krish · Tanusha)…"):
                final_results, api_status = call_all_team_apis(bgr, local_results)

        recs = generate_recommendations(final_results)

        with st.spinner("📝 Running Tesseract OCR (Auto Language Detection: Hindi / English)…"):
            ocr_conf, ocr_text, ocr_words, ocr_lang, ocr_reason = run_tesseract(bgr, factor_results=final_results)

        ocr_readiness = final_results["ocr_readiness_score"]

        save_result(image_name, final_results, ocr_readiness, ocr_conf)

        # Store everything in session state
        st.session_state.analysis_done = True
        st.session_state.final_results = final_results
        st.session_state.api_status    = api_status
        st.session_state.ocr_conf      = ocr_conf
        st.session_state.ocr_text      = ocr_text or ""
        st.session_state.ocr_words     = ocr_words or []
        st.session_state.ocr_lang      = ocr_lang
        st.session_state.ocr_reason    = ocr_reason
        st.session_state.recs          = recs

    # ── Show results if analysis has been done ────
    if st.session_state.analysis_done:

        final_results = st.session_state.final_results
        api_status    = st.session_state.api_status
        ocr_conf      = st.session_state.ocr_conf
        ocr_text      = st.session_state.ocr_text
        recs          = st.session_state.recs
        ocr_readiness = final_results["ocr_readiness_score"]
        ocr_stat      = final_results["ocr_readiness_status"]

        # ── API source summary ───────────────────
        if api_status:
            with st.expander("🔌 Data source for each factor"):
                for key, src in api_status.items():
                    disp = DISPLAY_NAMES.get(key, key)
                    if "Yash" in src:       css = "api-yash"
                    elif "Mansi" in src:    css = "api-mansi"
                    elif "Krish" in src:    css = "api-krish"
                    elif "Vivek" in src:    css = "api-vivek"
                    elif "Tanusha" in src:  css = "api-tanusha"
                    else:                   css = "api-local"
                    st.markdown(
                        f'<div class="api-row {css}"><b>{disp}</b>: {src}</div>',
                        unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### Results")

        # ── Primary Evaluation Scorecard Widget ──
        st.markdown(
            render_evaluation_scorecard_html(ocr_readiness, final_results),
            unsafe_allow_html=True
        )

        # ── Tesseract Actual & Gap Metrics (if Tesseract available) ──
        if ocr_conf is not None:
            c1, c2 = st.columns(2)
            with c1:
                c2_col = score_color(ocr_conf)
                st.markdown(f"""
                <div class="score-ring-wrap" style="padding:14px 20px;">
                  <div class="score-ring-label">Tesseract Confidence (Actual OCR)</div>
                  <div class="score-ring-number" style="color:{c2_col};font-size:36px;">{ocr_conf}%</div>
                </div>""", unsafe_allow_html=True)
            with c2:
                diff = ocr_readiness - ocr_conf
                dc   = "#10B981" if abs(diff)<10 else "#F59E0B" if abs(diff)<20 else "#EF4444"
                lbl  = "Predicted ≈ Actual ✓" if abs(diff)<10 else "Small deviation" if abs(diff)<20 else "Large deviation"
                st.markdown(f"""
                <div class="score-ring-wrap" style="padding:14px 20px;">
                  <div class="score-ring-label">Predicted vs Actual Gap</div>
                  <div class="score-ring-number" style="color:{dc};font-size:36px;">{diff:+.1f}</div>
                  <div class="score-ring-status" style="font-size:13px;">{lbl}</div>
                </div>""", unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

        # ── Refinement Actions & Preview Modal/Container ──
        if st.session_state.get("refine_preview") is not None:
            prev = st.session_state.refine_preview
            st.markdown("---")
            st.markdown("### 🛠️ Refinement Candidate & Safety Verification")
            
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.markdown("**Current Active Image**")
                st.image(cv2.cvtColor(prev["original_img"], cv2.COLOR_BGR2RGB), width="stretch")
            with p_col2:
                st.markdown(f"**Refined Candidate Image ({prev.get('target_label', 'Multi-Factor')})**")
                st.image(cv2.cvtColor(prev["candidate_img"], cv2.COLOR_BGR2RGB), width="stretch")
                
            # Score comparisons
            b_sc = prev["before_scores"]
            a_sc = prev["after_scores"]
            b_overall = b_sc.get("ocr_readiness_score", 0)
            a_overall = a_sc.get("ocr_readiness_score", 0)
            overall_delta = round(a_overall - b_overall, 2)
            
            sc_c1, sc_c2, sc_c3 = st.columns(3)
            with sc_c1:
                st.metric("Overall Score Before", f"{b_overall:.1f}")
            with sc_c2:
                st.metric("Overall Score After", f"{a_overall:.1f}", delta=f"{overall_delta:+.1f}")
            with sc_c3:
                safety_ok = prev.get("safety_passed", False)
                if safety_ok:
                    st.success("✅ Mandatory Safety Check: PASSED")
                else:
                    st.error("❌ Mandatory Safety Check: FAILED")
                    
            if not safety_ok:
                reasons = prev.get("safety_details", {}).get("reasons", [])
                st.error("No safe refinement was found for this factor.")
                for r in reasons:
                    st.caption(f"• {r}")
                    
            # 10 Factor Changes Comparison Table
            with st.expander("📊 All 10 Factors Before vs After Comparison"):
                diff_rows = []
                for k, dname in DISPLAY_NAMES.items():
                    bs = float(b_sc.get(k, {}).get("score", 0))
                    as_ = float(a_sc.get(k, {}).get("score", 0))
                    d = round(as_ - bs, 2)
                    diff_rows.append({
                        "Factor": dname,
                        "Before": bs,
                        "After": as_,
                        "Change": f"{d:+.1f}",
                        "Status": "Improved 🟢" if d > 0 else ("Decreased 🔴" if d < 0 else "Unchanged ⚪")
                    })
                st.dataframe(pd.DataFrame(diff_rows), width="stretch")
                
            # Controls: Apply, Cancel, Revert, Download
            ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns(4)
            with ctrl_c1:
                apply_disabled = not prev.get("safety_passed", False)
                if st.button("✅ Apply Refinement", type="primary", disabled=apply_disabled, width="stretch"):
                    st.session_state.current_bgr = prev["candidate_img"].copy()
                    st.session_state.final_results = prev["after_scores"]
                    # Re-run OCR on accepted candidate
                    with st.spinner("Re-evaluating OCR on refined candidate..."):
                        c_conf, c_text, c_words, c_lang, c_reason = run_tesseract(prev["candidate_img"], factor_results=prev["after_scores"])
                        st.session_state.ocr_conf = c_conf
                        st.session_state.ocr_text = c_text
                        st.session_state.ocr_words = c_words
                        st.session_state.ocr_lang = c_lang
                        st.session_state.ocr_reason = c_reason
                    st.session_state.recs = generate_recommendations(prev["after_scores"])
                    st.session_state.refine_preview = None
                    st.success("Accepted refined image as active candidate!")
                    st.rerun()
            with ctrl_c2:
                if st.button("❌ Cancel / Discard", width="stretch"):
                    st.session_state.refine_preview = None
                    st.rerun()
            with ctrl_c3:
                can_revert = st.session_state.original_bgr is not None
                if st.button("⏪ Revert to Original", disabled=not can_revert, width="stretch"):
                    st.session_state.current_bgr = st.session_state.original_bgr.copy()
                    orig_scores = run_all_factors(st.session_state.original_bgr)
                    st.session_state.final_results = orig_scores
                    with st.spinner("Re-running OCR on original image..."):
                        c_conf, c_text, c_words, c_lang, c_reason = run_tesseract(st.session_state.original_bgr, factor_results=orig_scores)
                        st.session_state.ocr_conf = c_conf
                        st.session_state.ocr_text = c_text
                        st.session_state.ocr_words = c_words
                        st.session_state.ocr_lang = c_lang
                        st.session_state.ocr_reason = c_reason
                    st.session_state.recs = generate_recommendations(orig_scores)
                    st.session_state.refine_preview = None
                    st.info("Reverted to original uploaded image.")
                    st.rerun()
            with ctrl_c4:
                # Provide download for current candidate
                _, encoded_buf = cv2.imencode(".png", prev["candidate_img"])
                st.download_button(
                    "⬇️ Download Candidate",
                    data=encoded_buf.tobytes(),
                    file_name="refined_document.png",
                    mime="image/png",
                    width="stretch"
                )

        # ── Tabs (Factor Details · Multi-Factor Refine · OCR Text · Recommendations) ──
        tab1, tab_multi, tab2, tab3 = st.tabs([
            "🔬 Factor Details & Refinement",
            "🎛️ Multi-Factor Refinement",
            "📝 OCR Text & Confidence",
            "💡 Recommendations",
        ])

        with tab1:
            st.markdown("Inspect factor quality and trigger individual refinement:")
            active_bgr = st.session_state.current_bgr if st.session_state.current_bgr is not None else pil_to_bgr(analysis_img)
            
            for key, display in DISPLAY_NAMES.items():
                r      = final_results.get(key, {})
                sc     = float(r.get("score", 0))
                st_txt = r.get("status","—")
                src    = api_status.get(key,"local") if api_status else "local"
                col    = score_color(sc)
                rich_desc = get_factor_description(key, sc)
                
                # Eligibility check
                is_elig, elig_msg = is_eligible_for_refinement(sc)
                
                with st.expander(f"**{display}** — {sc}/100   ({st_txt})"):
                    ca, cb = st.columns([3, 1])
                    with ca:
                        st.markdown(f'<div class="desc-box">{rich_desc}</div>', unsafe_allow_html=True)
                        if r.get("raw_value") is not None:
                            st.caption(f"📊 Raw value: {r['raw_value']}  {r.get('unit','')}")
                        st.caption(f"🔌 Source: {src}")
                        
                        # Refinement Section for this factor
                        st.markdown("---")
                        st.markdown(f"**Refinement Options ({display}):**")
                        if sc < 20.0:
                            st.warning(f"⚠️ {elig_msg}")
                            st.button(f"Refine {display}", key=f"btn_refine_{key}", disabled=True)
                        elif sc > 80.0:
                            st.info(f"✨ {elig_msg}")
                            st.button(f"Refine {display}", key=f"btn_refine_{key}", disabled=True)
                        else:
                            st.success(f"🎯 Score is {sc:.1f} (between 20 and 80) — {elig_msg}")
                            if st.button(f"✨ Refine {display}", key=f"btn_refine_{key}", type="primary"):
                                with st.spinner(f"Refining {display} and running safety validation…"):
                                    res = refine_single_factor(active_bgr, key, final_results)
                                    res["target_label"] = display
                                    st.session_state.refine_preview = res
                                    st.rerun()
                    with cb:
                        st.markdown(f"<div style='text-align:center;font-size:36px;font-weight:700;color:{col};'>{sc}</div>", unsafe_allow_html=True)
                        st.progress(int(min(sc, 100)))
                        st.markdown(f"<div style='text-align:center;font-size:12px;color:#6B7280;'>out of 100</div>", unsafe_allow_html=True)

        with tab_multi:
            st.markdown("### 🎛️ Multi-Factor Sequential Refinement")
            st.markdown(
                "Select multiple eligible factors to refine in a controlled sequence. "
                "Each transformation feeds into the next, and each step strictly enforces mandatory safety checks."
            )
            active_bgr = st.session_state.current_bgr if st.session_state.current_bgr is not None else pil_to_bgr(analysis_img)
            
            # Find all factors in range 20-80
            eligible_factors = []
            for k, dname in DISPLAY_NAMES.items():
                sc_val = float(final_results.get(k, {}).get("score", 0))
                if 20.0 <= sc_val <= 80.0:
                    eligible_factors.append((k, f"{dname} (Score: {sc_val:.1f})"))
                    
            if not eligible_factors:
                st.info("No factors currently qualify for refinement (all scores are either < 20 or > 80).")
            else:
                selected_keys = st.multiselect(
                    "Select factors to refine jointly:",
                    options=[k for k, lbl in eligible_factors],
                    format_func=lambda x: dict(eligible_factors).get(x, x),
                    default=[k for k, _ in eligible_factors[:3]]  # default first 3 eligible
                )
                
                if st.button("🚀 Run Multi-Factor Refinement Workflow", type="primary", disabled=len(selected_keys)==0):
                    with st.spinner("Processing sequential refinement pipeline…"):
                        multi_res = refine_multiple_factors(active_bgr, selected_keys, final_results)
                        
                        st.markdown("#### Sequential Processing Log:")
                        for step in multi_res["step_history"]:
                            fn = step["factor_name"]
                            stt = step["status"]
                            b_sc = step["before_score"]
                            a_sc = step["after_score"]
                            if stt == "ACCEPTED":
                                st.success(f"✅ **{fn}**: Accepted (+{a_sc - b_sc:.1f} factor score, overall increased)")
                            else:
                                st.warning(f"⚠️ **{fn}**: Rejected (Safeguard triggered — step skipped without degrading image)")
                                
                        # Store in preview container
                        st.session_state.refine_preview = {
                            "original_img": multi_res["original_img"],
                            "candidate_img": multi_res["final_img"],
                            "before_scores": multi_res["initial_scores"],
                            "after_scores": multi_res["final_scores"],
                            "safety_passed": multi_res["any_accepted"] and multi_res["overall_improved"],
                            "target_label": f"Multi-Factor: {', '.join([DISPLAY_NAMES.get(k, k) for k in multi_res['accepted_steps']])}",
                            "safety_details": {"reasons": [s.get("message","") for s in multi_res["step_history"] if s["status"]=="REJECTED"]}
                        }
                        st.rerun()

        with tab2:
            st.markdown("### 📝 Extracted Text & Word Confidence Highlighting")
            ocr_words = st.session_state.get("ocr_words", [])
            
            if ocr_conf is not None:
                ocr_lang_used = st.session_state.get("ocr_lang", "eng")
                ocr_lang_reason = st.session_state.get("ocr_reason", "")
                
                lang_display = "🇮🇳 Hindi (Devanagari)" if "hin" in ocr_lang_used and "eng" not in ocr_lang_used else ("🌐 Bilingual (Hindi + English)" if "hin" in ocr_lang_used and "eng" in ocr_lang_used else "🇬🇧 English")
                
                lang_col1, lang_col2 = st.columns([2, 1])
                with lang_col1:
                    st.markdown(f"**Average Tesseract Confidence:** `{ocr_conf}%` | **Language Mode:** `{lang_display}`")
                    if ocr_lang_reason:
                        st.caption(f"🔍 Script Detection: {ocr_lang_reason}")
                with lang_col2:
                    # Allow manual override if user wishes to force another language
                    lang_opts = {"Auto-Detect": None, "Hindi (हिन्दी)": "hin", "English": "eng", "Hindi + English": "hin+eng"}
                    chosen_override = st.selectbox("Force OCR Language:", list(lang_opts.keys()), index=0, key="lang_override_select")
                    if chosen_override != "Auto-Detect":
                        forced = lang_opts[chosen_override]
                        if forced != ocr_lang_used and st.button(f"Re-run with {chosen_override}", key="btn_reocr_lang"):
                            active_bgr = st.session_state.current_bgr if st.session_state.current_bgr is not None else pil_to_bgr(analysis_img)
                            with st.spinner(f"Running OCR with {chosen_override}…"):
                                c_conf, c_text, c_words, c_lang, c_reason = run_tesseract(active_bgr, lang=forced)
                                st.session_state.ocr_conf = c_conf
                                st.session_state.ocr_text = c_text
                                st.session_state.ocr_words = c_words
                                st.session_state.ocr_lang = c_lang
                                st.session_state.ocr_reason = f"Manually selected: {chosen_override}"
                                st.rerun()

                # Interactive confidence highlighting view
                if ocr_words:
                    st.markdown("**Confidence-Colored Word Tokens:**")
                    badges_html = []
                    for w in ocr_words:
                        c = w["conf"]
                        t = w["text"]
                        if c >= 80:
                            bg_c, text_c = "#D1FAE5", "#065F46" # green
                        elif c >= 50:
                            bg_c, text_c = "#FEF3C7", "#92400E" # yellow/orange
                        else:
                            bg_c, text_c = "#FEE2E2", "#991B1B" # red
                        badges_html.append(
                            f'<span style="display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;background-color:{bg_c};color:{text_c};font-size:14px;font-family:monospace;" title="Confidence: {c:.1f}%">{t}</span>'
                        )
                    st.markdown(
                        f'<div style="background-color:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:14px;line-height:2.2;margin-bottom:14px;">{" ".join(badges_html)}</div>',
                        unsafe_allow_html=True
                    )
                    st.caption("🟢 Green: High confidence (≥80%) | 🟡 Yellow: Moderate (50–79%) | 🔴 Red: Low confidence (<50%)")
                    
                st.markdown("**Raw Text Output:**")
                st.text_area("Extracted Text", ocr_text or "", height=200)
            else:
                st.info(
                    "Tesseract OCR is not available or could not extract text.\n\n"
                    "Make sure Tesseract is installed and language models are loaded."
                )

        with tab3:
            for rec in recs:
                is_warn = "🔧" in rec
                box_cls = "rec-box warn" if is_warn else "rec-box"
                clean = rec.replace("**","<b>",1).replace("**","</b>",1)
                st.markdown(f'<div class="{box_cls}">{clean}</div>',
                            unsafe_allow_html=True)

        # ── PDF Export ───────────────────────────
        st.markdown("---")
        st.markdown("#### Export Report")
        pdf_bytes = generate_pdf_report(
            image_name, final_results, ocr_readiness, ocr_conf, recs
        )
        st.download_button(
            "📄 Download PDF Report",
            data=pdf_bytes,
            file_name=f"ocr_report_{image_name.rsplit('.',1)[0]}.pdf",
            mime="application/pdf",
            width="stretch",
        )


# ════════════════════════════════════════════════
# PAGE 2 — History & Correlation
# ════════════════════════════════════════════════
elif "📊 History" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>📊 History & Correlation Analysis</h1>
      <p>All past analyses · CSV download · Factor vs OCR accuracy correlation</p>
    </div>""", unsafe_allow_html=True)

    df = load_results()
    if df is None:
        st.info("No results yet. Analyse some images first!")
        st.stop()

    st.markdown(f"**{len(df)} analyses stored in results.csv**")
    st.dataframe(df, width="stretch")

    csv_bytes = df.to_csv(index=False).encode()
    st.download_button("⬇️ Download CSV", csv_bytes, "results.csv", "text/csv")

    st.markdown("---")
    st.markdown("### Factor ↔ OCR Confidence Correlation")

    corr = compute_correlations()
    if corr is None:
        st.info("Need at least 3 analyses with Tesseract data to compute correlations.")
    else:
        fig = go.Figure(go.Bar(
            x=corr.values,
            y=[DISPLAY_NAMES.get(k,k) for k in corr.index],
            orientation="h",
            marker=dict(color=[score_color(abs(v)*100) for v in corr.values]),
        ))
        fig.update_layout(
            title="Pearson Correlation with OCR Confidence",
            xaxis=dict(range=[-1,1], title="Correlation Coefficient"),
            yaxis=dict(autorange="reversed"),
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Closer to +1.0 means the factor is a stronger positive predictor of OCR accuracy.")

        corr_df = pd.DataFrame({
            "Factor":      [DISPLAY_NAMES.get(k,k) for k in corr.index],
            "Correlation": [round(v,3) for v in corr.values],
            "Strength":    ["Strong" if abs(v)>0.7 else "Moderate" if abs(v)>0.4 else "Weak"
                            for v in corr.values],
        })
        st.dataframe(corr_df, width="stretch", hide_index=True)


# ════════════════════════════════════════════════
# PAGE 3 — About Factors
# ════════════════════════════════════════════════
elif "📖 About" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>📖 About the 10 Quality Factors</h1>
      <p>Definition · Importance · Formula · OCR Impact · Ideal Range</p>
    </div>""", unsafe_allow_html=True)

    selected = st.selectbox(
        "Select a Quality Factor",
        options=list(FACTOR_INFO.keys()),
        format_func=lambda k: FACTOR_INFO[k]["display_name"],
    )
    info = FACTOR_INFO[selected]

    # ── Main info card using native Streamlit ──
    with st.container(border=True):
        st.markdown(f"## 📐 {info['display_name']}")
        st.markdown(
            f'<span style="display:inline-block;background:#EFF6FF;color:#1D4ED8;'
            f'font-size:12px;font-weight:600;padding:3px 10px;border-radius:20px;'
            f'margin-bottom:12px;">👤 Assigned to: {info["owner"]}</span>',
            unsafe_allow_html=True)
        st.markdown(f"**{info['definition']}**")

    st.markdown("")

    # ── 2-column detail section ──
    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown("### 📌 Why This Factor Matters")
            st.markdown(info["importance"])

        with st.container(border=True):
            st.markdown("### 🎯 Effect on OCR")
            st.markdown(info["ocr_impact"])

    with c2:
        with st.container(border=True):
            st.markdown("### 🧮 Calculation Method")
            st.code(info["formula"], language=None)

        with st.container(border=True):
            st.markdown("### ✅ Ideal Score Range")
            st.success(info["ideal_range"])

    st.markdown("---")
    st.markdown("#### All 10 Factors at a Glance")
    rows = [{
        "Factor":      v["display_name"],
        "Owner":       v["owner"],
        "Weight":      f"{int(WEIGHTS[k]*100)}%",
        "Ideal Range": v["ideal_range"].split(".")[0],
    } for k,v in FACTOR_INFO.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# ════════════════════════════════════════════════
# PAGE 4 — API Status
# ════════════════════════════════════════════════
elif "🔌 API Status" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>🔌 Team API Status</h1>
      <p>Configuration · Live ping · Expected request & response formats</p>
    </div>""", unsafe_allow_html=True)

    urls = get_current_urls()
    st.markdown("### API Configuration")
    api_map = pd.DataFrame([
        {"Member":"Vivek",   "Factors":"Stroke Width, Text Density",
         "URL":urls["vivek"],   "Method":"POST", "Field":"file", "Port":"8001"},
        {"Member":"Mansi",   "Factors":"Blur, Contrast",
         "URL":urls["mansi"],   "Method":"POST", "Field":"file", "Port":"8000"},
        {"Member":"Krish",   "Factors":"Matra Continuity, Zone Integrity",
         "URL":urls["krish"],   "Method":"POST", "Field":"file", "Port":"8002"},
        {"Member":"Tanusha", "Factors":"CC Stability, Skew Penalty",
         "URL":urls["tanusha"], "Method":"POST", "Field":"file", "Port":"9001"},
        {"Member":"Yash",    "Factors":"Noise, Resolution",
         "URL":"Local (built-in)", "Method":"—", "Field":"—", "Port":"—"},
    ])
    st.dataframe(api_map, width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### Live Connectivity Check")
    if st.button("🔄 Ping All APIs Now"):
        import requests as req
        tests = [
            ("Vivek",   urls["vivek"]),
            ("Mansi",   urls["mansi"]),
            ("Krish",   urls["krish"]),
            ("Tanusha", urls["tanusha"]),
        ]
        for name, url in tests:
            # Ping the actual API endpoint directly using HEAD/GET
            # Do NOT strip the port — keep full URL including port number
            try:
                r = req.get(url, timeout=5)
                st.success(f"**{name}** ({url}): Server reachable ✅")
            except req.exceptions.ConnectionError:
                st.error(f"**{name}** ({url}): Unreachable ❌ — Server not running")
            except req.exceptions.Timeout:
                st.error(f"**{name}** ({url}): Unreachable ❌ — Connection timed out")
            except Exception as e:
                # 405/422 means server IS running but endpoint needs POST not GET — that's fine!
                if hasattr(e, 'response') and e.response is not None:
                    st.success(f"**{name}** ({url}): Server reachable ✅")
                else:
                    st.error(f"**{name}** ({url}): Unreachable ❌ — {type(e).__name__}")

    st.markdown("---")
    st.markdown("### Expected Response Formats")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Vivek** `POST /analyze-image`")
        st.code('{\n  "filename": "image.png",\n  "stroke_width": 72.5,\n  "text_density": 85.1\n}', language="json")
    with c2:
        st.markdown("**Mansi** `POST /analyze`")
        st.code('{\n  "blur_score": 88.0,\n  "contrast_score": 74.3\n}', language="json")
    with c3:
        st.markdown("**Krish** `POST /scores`")
        st.code('{\n  "matra_continuity_score": 91.2,\n  "zone_integrity_score": 78.5\n}', language="json")
    with c4:
        st.markdown("**Tanusha** `POST /analyze`")
        st.code('{\n  "connected_component_stability_score": 84.0,\n  "skew_penalty_score": 91.5\n}', language="json")

    st.markdown("---")
    st.info("ℹ️ If any API is offline during analysis, the platform automatically falls back to the local algorithm for that factor.")

# ════════════════════════════════════════════════
# PAGE 5 — Settings
# ════════════════════════════════════════════════
elif "⚙️ Settings" in nav:

    st.markdown("""
    <div class="top-banner">
      <h1>⚙️ Settings — Team IP Addresses</h1>
      <p>Update your teammates' IP addresses here — no code editing needed ever again</p>
    </div>""", unsafe_allow_html=True)

    cfg = load_config()

    st.markdown("### How to find a teammate's IP address")
    st.code("ipconfig        # Windows — look for IPv4 Address\nifconfig        # Mac / Linux", language="bash")
    st.info("📌 Ask each teammate to run the command above and send you their **IPv4 Address** (looks like 192.168.x.x)")

    st.markdown("---")
    st.markdown("### Enter IP Addresses")
    st.markdown("Leave as `127.0.0.1` if that person is running on **your laptop**.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**🟢 Vivek** — Port 8001 — Stroke Width & Text Density")
        vivek_ip = st.text_input("Vivek's IP Address", value=cfg["vivek_ip"],
                                  placeholder="e.g. 192.168.1.105")

        st.markdown("**🟡 Mansi** — Port 8000 — Blur & Contrast")
        mansi_ip = st.text_input("Mansi's IP Address", value=cfg["mansi_ip"],
                                  placeholder="e.g. 192.168.1.108")

    with col2:
        st.markdown("**🔵 Krish** — Port 8002 — Matra & Zone Integrity")
        krish_ip = st.text_input("Krish's IP Address", value=cfg["krish_ip"],
                                  placeholder="e.g. 192.168.1.112")

        st.markdown("**🩷 Tanusha** — Port 9001 — CC Stability & Skew")
        tanusha_ip = st.text_input("Tanusha's IP Address", value=cfg["tanusha_ip"],
                                    placeholder="e.g. 192.168.1.115")

    st.markdown("---")
    st.markdown("**Preview — URLs that will be used after saving:**")
    preview = build_urls({
        "vivek_ip": vivek_ip, "mansi_ip": mansi_ip,
        "krish_ip": krish_ip, "tanusha_ip": tanusha_ip
    })
    for name, url in preview.items():
        st.code(f"{name.capitalize()}: {url}")

    if st.button("💾 Save IP Addresses", type="primary", width="stretch"):
        new_cfg = {
            "vivek_ip":   vivek_ip.strip(),
            "mansi_ip":   mansi_ip.strip(),
            "krish_ip":   krish_ip.strip(),
            "tanusha_ip": tanusha_ip.strip(),
        }
        save_config(new_cfg)
        st.success("✅ Saved! The app will now use these IPs automatically — no restart needed.")

    st.markdown("---")
    st.markdown("### Test Connections after Saving")
    if st.button("🔄 Test All Connections Now", width="stretch"):
        import requests as req
        saved_urls = get_current_urls()
        for name, url in saved_urls.items():
            try:
                r = req.get(url, timeout=5)
                st.success(f"**{name.capitalize()}** ({url}): ✅ Reachable")
            except req.exceptions.ConnectionError:
                st.error(f"**{name.capitalize()}** ({url}): ❌ Server not running")
            except req.exceptions.Timeout:
                st.error(f"**{name.capitalize()}** ({url}): ❌ Timed out")
            except Exception as e:
                if hasattr(e, 'response') and e.response is not None:
                    st.success(f"**{name.capitalize()}** ({url}): ✅ Reachable")
                else:
                    st.error(f"**{name.capitalize()}** ({url}): ❌ {type(e).__name__}")