"""Streamlit UI components and pages for DermaCheck AI.

Design goals: clean clinical-product look, consistent cards, accessible
contrast, and unmissable educational-safety messaging on every result screen.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from config import config
from src.app.image_validator import ImageValidationResult, validate_upload
from src.app.inference_service import AnalysisResult, InferenceService
from src.app.privacy import clear_session_state, privacy_statement
from src.llm.fact_sheets import get_fact_sheet

PAGES = (
    "Home",
    "Analyse Image",
    "Results",
    "How It Works",
    "About",
    "Safety & Privacy",
)

PALETTE = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "primary": "#2563EB",
    "navy": "#0F172A",
    "muted": "#64748B",
    "success": "#16A34A",
    "warning": "#D97706",
    "error": "#DC2626",
    "border": "#E2E8F0",
}

FALLBACK_REASONS = {
    "llm_not_configured": (
        "No LLM API key is configured, so the approved static fact-sheet "
        "explanation is shown."
    ),
    "invalid_llm_output": (
        "The LLM response did not pass the safety and grounding checks and was "
        "not displayed. The approved static fact-sheet explanation is shown."
    ),
    "llm_timeout": (
        "The LLM did not respond within the timeout, so the approved static "
        "fact-sheet explanation is shown."
    ),
    "llm_rate_limit": (
        "The LLM provider rate-limited the request, so the approved static "
        "fact-sheet explanation is shown."
    ),
    "llm_api_error": (
        "The LLM API returned an error, so the approved static fact-sheet "
        "explanation is shown."
    ),
    "llm_error": (
        "The LLM could not be used, so the approved static fact-sheet "
        "explanation is shown."
    ),
}


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            --dc-bg: {PALETTE['bg']};
            --dc-card: {PALETTE['card']};
            --dc-primary: {PALETTE['primary']};
            --dc-navy: {PALETTE['navy']};
            --dc-muted: {PALETTE['muted']};
            --dc-success: {PALETTE['success']};
            --dc-warning: {PALETTE['warning']};
            --dc-error: {PALETTE['error']};
            --dc-border: {PALETTE['border']};
        }}
        .stApp {{
            background: var(--dc-bg);
            color: var(--dc-navy);
        }}
        html, body, [class*="css"] {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
                "Helvetica Neue", Arial, sans-serif;
        }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }}
        section[data-testid="stSidebar"] {{
            background: #0F172A;
            border-right: 1px solid #1E293B;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}
        section[data-testid="stSidebar"] .stRadio label {{
            padding: 0.28rem 0;
            font-size: 0.95rem;
        }}
        section[data-testid="stSidebar"] .stButton button {{
            background: #2563EB;
            color: white;
            border: none;
        }}
        div[data-testid="stSidebarNav"] {{ display: none; }}

        .dc-brand {{
            display: flex; align-items: center; gap: 0.65rem;
            padding: 0.25rem 0 0.9rem 0;
        }}
        .dc-logo {{
            width: 40px; height: 40px; border-radius: 12px;
            background: linear-gradient(135deg, #2563EB, #0EA5E9);
            display: flex; align-items: center; justify-content: center;
            color: white; font-weight: 800; font-size: 1.05rem;
            box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
        }}
        .dc-brand-name {{ font-weight: 800; font-size: 1.15rem; letter-spacing: -0.02em; }}
        .dc-brand-sub {{ font-size: 0.72rem; color: #94A3B8; }}

        .dc-hero {{
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #2563EB 100%);
            border-radius: 22px;
            padding: 3.1rem 3rem 2.8rem 3rem;
            color: #F8FAFC;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.18);
            margin-bottom: 1.6rem;
        }}
        .dc-eyebrow {{
            display: inline-block;
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            font-weight: 700;
            color: #93C5FD;
            margin-bottom: 0.9rem;
        }}
        .dc-hero h1 {{
            font-size: 2.55rem; line-height: 1.08; margin: 0 0 0.8rem 0;
            font-weight: 800; letter-spacing: -0.03em; color: #FFFFFF;
        }}
        .dc-hero p {{
            font-size: 1.02rem; color: #CBD5E1; max-width: 720px;
            line-height: 1.65; margin-bottom: 1.3rem;
        }}
        .dc-hero-pills {{ display: flex; flex-wrap: wrap; gap: 0.55rem; }}
        .dc-pill {{
            border: 1px solid rgba(255,255,255,0.18);
            background: rgba(255,255,255,0.07);
            color: #E2E8F0; padding: 0.35rem 0.7rem;
            border-radius: 999px; font-size: 0.78rem; font-weight: 600;
        }}

        .dc-card {{
            background: var(--dc-card);
            border: 1px solid var(--dc-border);
            border-radius: 16px;
            padding: 1.35rem 1.4rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05),
                        0 10px 28px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .dc-card h3 {{
            font-size: 1.02rem; margin: 0.15rem 0 0.45rem 0; color: var(--dc-navy);
        }}
        .dc-card p {{ color: var(--dc-muted); font-size: 0.9rem; line-height: 1.55; margin: 0; }}
        .dc-icon {{
            width: 38px; height: 38px; border-radius: 10px;
            background: #EFF6FF; color: #2563EB;
            display: flex; align-items: center; justify-content: center;
            font-size: 1.1rem; margin-bottom: 0.7rem;
        }}

        .dc-page-header {{ margin: 0.2rem 0 1.25rem 0; }}
        .dc-page-header .eyebrow {{
            color: var(--dc-primary); font-weight: 700; font-size: 0.75rem;
            letter-spacing: 0.1em; text-transform: uppercase;
        }}
        .dc-page-header h1 {{
            font-size: 1.95rem; margin: 0.25rem 0 0.35rem 0;
            letter-spacing: -0.025em; color: var(--dc-navy);
        }}
        .dc-page-header p {{ color: var(--dc-muted); margin: 0; max-width: 860px; }}

        .dc-notice {{
            background: #EFF6FF; border: 1px solid #BFDBFE;
            border-left: 4px solid #2563EB;
            padding: 0.9rem 1.1rem; border-radius: 10px;
            color: #1E3A8A; font-size: 0.9rem; margin: 0.6rem 0 1.2rem 0;
        }}
        .dc-warning {{
            background: #FFFBEB; border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            padding: 0.9rem 1.1rem; border-radius: 10px;
            color: #78350F; font-size: 0.9rem; margin: 0.6rem 0 1.2rem 0;
        }}
        .dc-danger {{
            background: #FEF2F2; border: 1px solid #FECACA;
            border-left: 4px solid #DC2626;
            padding: 0.9rem 1.1rem; border-radius: 10px;
            color: #7F1D1D; font-size: 0.9rem; margin: 0.6rem 0 1.2rem 0;
        }}

        .dc-category-grid {{
            display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.8rem; margin: 1rem 0 0.4rem 0;
        }}
        .dc-category {{
            background: #FFFFFF; border: 1px solid var(--dc-border);
            border-radius: 12px; padding: 0.85rem 0.95rem;
            display: flex; gap: 0.75rem; align-items: flex-start;
        }}
        .dc-code {{
            font-size: 0.7rem; font-weight: 800; letter-spacing: 0.06em;
            color: #1D4ED8; background: #DBEAFE; border-radius: 6px;
            padding: 0.22rem 0.42rem; flex-shrink: 0;
        }}
        .dc-category-name {{ font-weight: 650; font-size: 0.88rem; color: var(--dc-navy); }}
        .dc-category-desc {{ font-size: 0.78rem; color: var(--dc-muted); margin-top: 0.15rem; line-height: 1.4; }}

        .dc-result-card {{
            background: #FFFFFF; border: 1px solid var(--dc-border);
            border-radius: 18px; padding: 1.7rem 1.8rem;
            box-shadow: 0 10px 32px rgba(15, 23, 42, 0.07);
            margin-bottom: 1rem;
        }}
        .dc-result-label {{
            text-transform: uppercase; letter-spacing: 0.11em;
            font-size: 0.7rem; font-weight: 800; color: var(--dc-muted);
        }}
        .dc-result-category {{
            font-size: 2rem; font-weight: 800; letter-spacing: -0.03em;
            color: var(--dc-navy); margin: 0.2rem 0 0.1rem 0;
        }}
        .dc-score-row {{ display: flex; align-items: baseline; gap: 0.5rem; margin-top: 0.9rem; }}
        .dc-score {{ font-size: 1.55rem; font-weight: 800; color: var(--dc-primary); }}
        .dc-score-note {{ font-size: 0.78rem; color: var(--dc-muted); }}

        .dc-meter {{ background: #E2E8F0; height: 9px; border-radius: 999px; overflow: hidden; margin-top: 0.45rem; }}
        .dc-meter-fill {{ height: 100%; background: linear-gradient(90deg, #2563EB, #0EA5E9); border-radius: 999px; }}

        .dc-uncertain {{
            background: #FFFBEB; border: 1px solid #FCD34D;
            border-radius: 18px; padding: 1.6rem 1.8rem; margin-bottom: 1rem;
        }}
        .dc-uncertain h2 {{ color: #92400E; margin: 0 0 0.4rem 0; font-size: 1.55rem; }}
        .dc-uncertain p {{ color: #78350F; margin: 0.2rem 0; line-height: 1.55; }}

        .dc-badge {{
            display: inline-block; padding: 0.26rem 0.55rem; border-radius: 999px;
            font-size: 0.7rem; font-weight: 700; letter-spacing: 0.02em;
            margin-bottom: 0.7rem;
        }}
        .dc-badge-llm {{ background: #DCFCE7; color: #166534; }}
        .dc-badge-static {{ background: #DBEAFE; color: #1E40AF; }}

        .dc-fact {{
            border-left: 3px solid #BFDBFE; padding: 0.3rem 0 0.3rem 0.85rem;
            margin: 0.55rem 0; color: #334155; font-size: 0.92rem; line-height: 1.55;
        }}
        .dc-fact-id {{ font-weight: 800; color: #1D4ED8; font-size: 0.72rem; letter-spacing: 0.05em; }}

        .dc-disclaimer {{
            background: #0F172A; color: #CBD5E1; border-radius: 14px;
            padding: 1.05rem 1.2rem; font-size: 0.82rem; line-height: 1.6;
            margin-top: 1.3rem;
        }}
        .dc-disclaimer strong {{ color: #F8FAFC; }}

        .dc-top3-row {{ display: flex; align-items: center; gap: 0.7rem; margin: 0.3rem 0; }}
        .dc-top3-code {{ width: 58px; font-weight: 700; font-size: 0.8rem; color: var(--dc-navy); }}
        .dc-top3-bar {{ flex: 1; background: #E2E8F0; height: 7px; border-radius: 999px; overflow: hidden; }}
        .dc-top3-value {{ width: 52px; text-align: right; font-size: 0.78rem; color: var(--dc-muted); font-variant-numeric: tabular-nums; }}

        .dc-steps {{ margin: 0.4rem 0 0 0; }}
        .dc-step {{
            display: flex; gap: 0.9rem; align-items: flex-start;
            padding: 0.65rem 0; border-bottom: 1px dashed #E2E8F0;
        }}
        .dc-step:last-child {{ border-bottom: none; }}
        .dc-step-num {{
            width: 30px; height: 30px; border-radius: 999px; flex-shrink: 0;
            background: #EFF6FF; color: #1D4ED8; font-weight: 800; font-size: 0.8rem;
            display: flex; align-items: center; justify-content: center;
        }}
        .dc-step-title {{ font-weight: 650; font-size: 0.9rem; color: var(--dc-navy); }}
        .dc-step-desc {{ font-size: 0.82rem; color: var(--dc-muted); line-height: 1.5; }}

        .dc-footer {{
            margin-top: 2.4rem; padding-top: 1.1rem; border-top: 1px solid var(--dc-border);
            color: var(--dc-muted); font-size: 0.76rem; line-height: 1.6;
        }}

        @media (max-width: 640px) {{
            .dc-hero {{ padding: 2rem 1.35rem; border-radius: 16px; }}
            .dc-hero h1 {{ font-size: 1.9rem; }}
            .dc-result-category {{ font-size: 1.55rem; }}
            .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(has_result: bool) -> str:
    # ``page`` is the single source of truth and the radio widget key. Normalise
    # any stale value (for example from an older version of the app) before the
    # widget is created so the radio never receives an invalid option.
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = PAGES[0]

    with st.sidebar:
        st.markdown(
            """
            <div class="dc-brand">
              <div class="dc-logo">DC</div>
              <div>
                <div class="dc-brand-name">DermaCheck AI</div>
                <div class="dc-brand-sub">Educational lesion assistant</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Navigation",
            list(PAGES),
            key="page",
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            "<div style='font-size:0.75rem;color:#94A3B8;line-height:1.6'>"
            "<strong style='color:#E2E8F0'>Educational use only.</strong><br>"
            "Not a medical device.<br>"
            "Only dermatoscopic skin lesion images are supported.</div>",
            unsafe_allow_html=True,
        )
        if has_result:
            if st.button("View last result", use_container_width=True):
                st.session_state["pending_page"] = "Results"
                st.rerun()
    return page


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="dc-page-header">
          <div class="eyebrow">{html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer() -> None:
    st.markdown(
        f"""
        <div class="dc-disclaimer">
          <strong>Educational use only — not a diagnosis.</strong><br>
          {html.escape(config.DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="dc-footer">
          <strong>DermaCheck AI</strong> — an educational dermatoscopic lesion
          assistant.<br>
          Educational use only. Not a medical device. Only dermatoscopic skin
          lesion images are supported.<br>
          This application does not provide a diagnosis and does not replace
          professional medical assessment.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _model_available() -> bool:
    return config.MODEL_PATH.exists()


def go_to(page: str) -> None:
    st.session_state["pending_page"] = page
    st.rerun()


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
def home_page() -> None:
    st.markdown(
        """
        <div class="dc-hero">
          <div class="dc-eyebrow">Educational dermatoscopic lesion assistant</div>
          <h1>Understand a dermatoscopic lesion category,<br>without mistaking AI for a diagnosis.</h1>
          <p>
            DermaCheck AI classifies a dermatoscopic skin lesion image into one of
            seven HAM10000 categories using a MobileNetV2 transfer-learning
            classifier, then explains the predicted category with validated,
            fact-sheet-grounded language. It is an educational tool, not a medical
            diagnostic system.
          </p>
          <div class="dc-hero-pills">
            <span class="dc-pill">7 lesion categories</span>
            <span class="dc-pill">MobileNetV2 transfer learning</span>
            <span class="dc-pill">Uncertainty threshold</span>
            <span class="dc-pill">Validated LLM explanations</span>
            <span class="dc-pill">Dermatoscopic images only</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, middle, right = st.columns([1.15, 1, 1])
    with left:
        if st.button("Start an analysis", type="primary", use_container_width=True):
            go_to("Analyse Image")
    with middle:
        if st.button("How it works", use_container_width=True):
            go_to("How It Works")
    with right:
        if st.button("Safety & privacy", use_container_width=True):
            go_to("Safety & Privacy")

    if not _model_available():
        if config.MODEL_URL:
            st.markdown(
                """
                <div class="dc-notice">
                  <strong>The trained model will be downloaded on first use.</strong>
                  A model URL is configured for this deployment. Opening the
                  Analyse page downloads it once; this can take a moment on the
                  first run.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="dc-warning">
                  <strong>The trained model is not available in this deployment.</strong>
                  The interface, upload validation, uncertainty logic and explanation
                  pipeline are fully functional, but real predictions require the
                  trained model file. Add it at
                  <code>models/final/dermacheck_mobilenetv2.keras</code>, commit it with
                  Git LFS, or set <code>DERMACHECK_MODEL_URL</code> in the deployment
                  secrets so it is downloaded at startup. No random or simulated
                  predictions are ever shown.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### What it does")
    columns = st.columns(3)
    cards = [
        (
            "01",
            "Validates the upload",
            "Checks the real file signature, decodes the image, enforces the 5 MB "
            "and dimension limits, and flags obviously unsuitable content.",
        ),
        (
            "02",
            "Classifies with a CNN",
            "Runs MobileNetV2 on a 224×224 image scaled with ImageNet "
            "preprocessing, returning a seven-class model score and a top-three "
            "ranking.",
        ),
        (
            "03",
            "Explains, with guardrails",
            "A category-specific explanation is generated from an approved fact "
            "sheet by an LLM, strictly validated, or replaced by the static "
            "approved explanation.",
        ),
    ]
    for column, (number, title, description) in zip(columns, cards):
        with column:
            st.markdown(
                f"""
                <div class="dc-card">
                  <div class="dc-icon">{number}</div>
                  <h3>{html.escape(title)}</h3>
                  <p>{html.escape(description)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Seven supported categories")
    tiles = []
    for code in config.LABEL_ORDER:
        info = config.LABEL_INFO[code]
        tiles.append(
            f"""
            <div class="dc-category">
              <span class="dc-code">{code}</span>
              <div>
                <div class="dc-category-name">{html.escape(info['name'])}</div>
                <div class="dc-category-desc">{html.escape(info['short'])}</div>
              </div>
            </div>
            """
        )
    st.markdown(
        f"<div class='dc-category-grid'>{''.join(tiles)}</div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Important scope")
    st.markdown(
        f"""
        <div class="dc-notice">
          <strong>Only dermatoscopic skin lesion images are supported.</strong>
          Ordinary mobile phone photographs are not supported. The model was
          trained on dermatoscopic images from two collection sites, and its
          performance on other image types or populations is not established.
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_disclaimer()


# ---------------------------------------------------------------------------
# Analyse
# ---------------------------------------------------------------------------
def _upload_requirements() -> None:
    st.markdown(
        f"""
        <div class="dc-notice">
          <strong>Upload guidance.</strong> {html.escape(config.UPLOAD_SCOPE_NOTICE)}<br>
          Accepted formats: JPG, JPEG, PNG. Maximum size: 5 MB. Minimum edge:
          {config.MIN_IMAGE_SIDE} px. The image is processed in memory and never
          sent to the LLM.
        </div>
        """,
        unsafe_allow_html=True,
    )


def analyse_page(service: Optional[InferenceService], service_error: Optional[str]) -> None:
    page_header(
        "Image analysis",
        "Analyse a dermatoscopic image",
        "Upload one dermatoscopic skin lesion image. The result is an educational "
        "model output, not a diagnosis.",
    )
    _upload_requirements()

    if service is None:
        st.markdown(
            f"""
            <div class="dc-danger">
              <strong>The trained model is not available in this deployment.</strong><br>
              {html.escape(service_error or 'Unknown model loading error.')}
              <br><br>
              Upload validation and the interface still work, but a real
              prediction requires the trained model file. Add it at
              <code>models/final/dermacheck_mobilenetv2.keras</code>, commit it
              with Git LFS, or set <code>DERMACHECK_MODEL_URL</code> in the
              deployment secrets. The application never produces placeholder or
              random predictions.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Retry loading the model"):
            st.cache_resource.clear()
            st.rerun()
        render_disclaimer()
        return

    uploaded = st.file_uploader(
        "Upload a dermatoscopic image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        help="Only dermatoscopic skin lesion images. Ordinary phone photographs "
        "are not supported.",
    )

    if uploaded is None:
        st.markdown(
            "<div class='dc-notice'>Choose a JPG or PNG image to begin. "
            "No image is saved to disk.</div>",
            unsafe_allow_html=True,
        )
        render_disclaimer()
        return

    data = uploaded.getvalue()
    validation: ImageValidationResult = validate_upload(
        uploaded.name, data, getattr(uploaded, "type", None)
    )

    if not validation.ok:
        st.error(validation.message)
        st.caption(f"Validation code: {validation.code}")
        if validation.code == "unsupported_format":
            st.info("Convert the file to JPG or PNG and try again.")
        elif validation.code == "file_too_large":
            st.info("Resize the image below 5 MB and try again.")
        elif validation.code == "too_small":
            st.info(f"The minimum supported edge is {config.MIN_IMAGE_SIDE} px.")
        elif validation.code == "corrupted_image":
            st.info("The file may be truncated or not a real image. Try re-exporting it.")
        elif validation.code == "blank_image":
            st.info("Upload an image that actually shows a skin lesion.")
        render_disclaimer()
        return

    preview_column, detail_column = st.columns([1.1, 1])
    with preview_column:
        st.image(validation.image, caption="Uploaded image (in memory only)", use_container_width=True)
    with detail_column:
        st.markdown("#### Upload check")
        st.success(validation.message)
        st.write(f"**Dimensions:** {validation.width} × {validation.height} px")
        st.write(f"**File size:** {len(data) / 1024:.0f} KB")
        st.write(f"**Content check:** {validation.plausibility}")
        for warning in validation.warnings:
            st.warning(warning)

    proceed = True
    if validation.plausibility == "uncertain":
        st.markdown(
            """
            <div class="dc-warning">
              <strong>This does not look like a typical dermatoscopic image.</strong>
              The heuristic cannot reliably detect out-of-domain images, and a
              seven-class CNN plus a softmax threshold is not a validated
              out-of-domain detector. Continuing may produce a meaningless result.
            </div>
            """,
            unsafe_allow_html=True,
        )
        proceed = st.checkbox(
            "I understand this may not be a dermatoscopic image and want to continue anyway."
        )

    if st.button("Analyse image", type="primary", disabled=not proceed):
        with st.spinner("Validating, running the CNN and preparing the explanation…"):
            try:
                result = service.analyse(validation)
            except Exception as exc:  # noqa: BLE001 - displayed, not swallowed
                st.error(f"Analysis failed: {exc}")
                render_disclaimer()
                return
        st.session_state["last_analysis"] = result
        st.session_state["pending_page"] = "Results"
        st.rerun()

    render_disclaimer()


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
def _top3_html(top3: List[Dict[str, object]]) -> str:
    rows = []
    for item in top3:
        score = float(item["score"])
        rows.append(
            f"""
            <div class="dc-top3-row">
              <div class="dc-top3-code">{html.escape(str(item['label']))}</div>
              <div class="dc-top3-bar">
                <div style="width:{score * 100:.1f}%;height:100%;background:#93C5FD;border-radius:999px"></div>
              </div>
              <div class="dc-top3-value">{score * 100:.1f}%</div>
            </div>
            """
        )
    return "".join(rows)


def _render_explanation(result: AnalysisResult) -> None:
    explanation = result.explanation
    if explanation is None:
        return
    data: Dict[str, object] = explanation.explanation
    if explanation.source == "llm":
        badge = "<span class='dc-badge dc-badge-llm'>LLM explanation · validated</span>"
        source_note = (
            "Generated by an LLM from the approved fact sheet and passed all "
            "structured output checks."
        )
    else:
        reason = FALLBACK_REASONS.get(
            explanation.fallback_reason or "",
            "The LLM explanation was unavailable, so the approved static "
            "fact-sheet explanation is shown.",
        )
        badge = (
            "<span class='dc-badge dc-badge-static'>Approved fact sheet · "
            "static fallback</span>"
        )
        source_note = reason

    st.markdown(
        f"""
        <div class="dc-result-card">
          {badge}
          <div style="color:{PALETTE['muted']};font-size:0.82rem;margin-bottom:0.9rem">
            {html.escape(source_note)}
          </div>
          <h3 style="margin-top:0">What this category means</h3>
          <p style="line-height:1.65;color:#334155">{html.escape(str(data.get('summary', '')))}</p>
          <h3>Approved educational facts</h3>
          {''.join(
              f"<div class='dc-fact'><span class='dc-fact-id'>{html.escape(str(fact.get('fact_id', '')))}</span> "
              f"{html.escape(str(fact.get('text', '')))}</div>"
              for fact in data.get('key_facts', [])
              if isinstance(fact, dict)
          )}
          <h3>Important limits</h3>
          <p style="line-height:1.65;color:#334155">{html.escape(str(data.get('limits', '')))}</p>
          <h3>Professional assessment</h3>
          <p style="line-height:1.65;color:#334155">{html.escape(str(data.get('see_a_professional', '')))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.fact_sheet:
        with st.expander("Approved fact sheet, characteristics and sources"):
            st.markdown(f"**{result.category} — {html.escape(result.category_name)}**")
            st.write(str(result.fact_sheet.get("overview", "")))
            for item in result.fact_sheet.get("characteristics", []):
                st.markdown(f"- {item}")
            st.markdown("**References**")
            for reference in result.fact_sheet.get("references", []):
                st.markdown(f"- {reference}")


def _render_technical_details(result: AnalysisResult) -> None:
    with st.expander("Technical details"):
        st.write(
            {
                "category": result.category,
                "model_score": round(result.model_score, 4),
                "tau": round(result.tau, 4),
                "tau_source": result.tau_source,
                "uncertain": result.is_uncertain,
                "explanation_source": result.explanation_source,
                "inference_ms": round(result.timings.get("inference_ms", 0), 1),
                "explanation_ms": round(result.timings.get("explanation_ms", 0), 1),
                "total_ms": round(result.timings.get("total_ms", 0), 1),
            }
        )
        if result.explanation is not None:
            st.caption(
                f"Prompt version: {result.explanation.prompt_version} · "
                f"Fact-sheet version: {result.explanation.fact_sheet_version} · "
                f"LLM attempts: {result.explanation.attempts} · "
                f"LLM latency: {result.explanation.latency_ms:.0f} ms"
            )
            if result.explanation.source == "llm":
                st.caption(
                    f"Tokens: {result.explanation.prompt_tokens} prompt / "
                    f"{result.explanation.completion_tokens} completion · "
                    f"estimated cost: {result.explanation.estimated_cost_usd}"
                )
        st.caption(
            "Model scores are softmax outputs and are not calibrated medical "
            "probabilities."
        )


def render_result(result: AnalysisResult) -> None:
    page_header(
        "Prediction result",
        "Educational result",
        "Read the model score as a model output, not as a medical probability, "
        "and never as a diagnosis.",
    )

    if result.is_uncertain:
        st.markdown(
            f"""
            <div class="dc-uncertain">
              <h2>Uncertain prediction</h2>
              <p>{html.escape(result.uncertain_message or '')}</p>
              <p style="margin-top:0.8rem">
                <strong>Top model score:</strong> {result.model_score * 100:.1f}%
                &nbsp;·&nbsp; <strong>Uncertainty threshold τ:</strong>
                {result.tau * 100:.1f}%
                &nbsp;·&nbsp; <strong>Status:</strong> below threshold
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="dc-warning">
              <strong>No category-specific explanation is shown.</strong>
              When the model is uncertain, an explanation of a particular category
              could mislead you. Please seek professional assessment for any skin
              concern.
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Raw model ranking (not a reliable classification)"):
            st.markdown(_top3_html(result.top3), unsafe_allow_html=True)
            st.caption(
                "These raw scores are shown for transparency only. They are not a "
                "classification result and must not be interpreted medically."
            )
    else:
        st.markdown(
            f"""
            <div class="dc-result-card">
              <div class="dc-result-label">Predicted category</div>
              <div style="display:flex;align-items:center;gap:0.7rem;flex-wrap:wrap">
                <span class="dc-code" style="font-size:0.85rem;padding:0.32rem 0.55rem">
                  {result.category}
                </span>
                <span class="dc-result-category">{html.escape(result.category_name)}</span>
              </div>
              <div class="dc-score-row">
                <span class="dc-score">{result.model_score * 100:.1f}%</span>
                <span class="dc-score-note">model score (not a probability of cancer)</span>
              </div>
              <div class="dc-meter">
                <div class="dc-meter-fill" style="width:{result.model_score * 100:.1f}%"></div>
              </div>
              <div style="margin-top:1.1rem">
                <div class="dc-result-label" style="margin-bottom:0.35rem">Top three model scores</div>
                {_top3_html(result.top3)}
              </div>
              <div style="margin-top:0.9rem;font-size:0.8rem;color:{PALETTE['muted']}">
                Decision threshold τ = {result.tau * 100:.1f}%
                ({'selected on validation data' if result.tau_source == 'validated' else 'untuned default — see configuration'}).
                Softmax scores are not calibrated medical probabilities.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_explanation(result)

    st.markdown(
        """
        <div class="dc-warning">
          <strong>Do not use this result for medical decisions.</strong>
          A model score — even a high one — cannot confirm or exclude a skin
          condition. Consult a qualified healthcare professional about any skin
          concern.
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_technical_details(result)

    columns = st.columns([1, 1])
    with columns[0]:
        if st.button("Analyse another image", type="primary", use_container_width=True):
            go_to("Analyse Image")
    with columns[1]:
        if st.button("Clear this result", use_container_width=True):
            clear_session_state(st.session_state)
            st.session_state.pop("last_analysis", None)
            go_to("Analyse Image")

    render_disclaimer()


def results_page() -> None:
    result = st.session_state.get("last_analysis")
    if result is None:
        page_header(
            "Results",
            "No result yet",
            "Analyse a dermatoscopic image first; the result will appear here.",
        )
        if st.button("Go to image analysis", type="primary"):
            go_to("Analyse Image")
        render_disclaimer()
        return
    render_result(result)


# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
def about_page() -> None:
    page_header(
        "About",
        "About DermaCheck AI",
        "An educational dermatoscopic lesion assistant that combines transfer "
        "learning, uncertainty handling and constrained language generation in a "
        "safety-first design.",
    )
    st.markdown(
        """
### Purpose

DermaCheck AI explores a narrow, safety-first question: can a small
ImageNet-pretrained CNN classify dermatoscopic images into the seven HAM10000
categories well enough to support *education*, while an LLM explains the
predicted category in plain language without drifting into diagnosis or
treatment advice?

It is explicitly **not** a diagnostic product, not a replacement for a
dermatologist, and not validated for clinical use. It supports dermatoscopic
images only, not ordinary phone photographs.
"""
    )

    st.markdown("### Intended use")
    st.markdown(
        """
- **Educational use only.**
- **Not a medical device.**
- **Only dermatoscopic skin lesion images are supported.**

DermaCheck AI must never be presented or used as a diagnostic tool, and it does
not replace professional medical assessment.
"""
    )

    st.markdown("### Technology")
    st.markdown(
        """
- **Machine learning:** Python, TensorFlow/Keras, MobileNetV2 (ImageNet
  transfer learning), NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, Pillow,
  Joblib.
- **Application:** Streamlit with Python backend logic and session state.
- **LLM:** provider-independent, OpenAI-compatible Chat Completions interface;
  model and credentials are configured through environment variables.
- **Testing:** Pytest unit, integration and functional tests.
- **Deployment:** Streamlit Community Cloud (see README), with a local demo as
  the fallback.
"""
    )

    st.markdown("### Dataset")
    st.markdown(
        f"""
HAM10000 ("Human Against Machine with 10000 training images"), from Harvard
Dataverse (DOI: 10.7910/DVN/DBW86T), version 4.0. The record's terms are
**CC BY-NC 4.0**; the project uses the data for non-commercial purposes only,
with attribution. The paper describing the dataset is T. Schopf et al.,
"Human-computer collaboration for skin cancer recognition," *Nature Medicine*,
2020 (dataset descriptor: P. Tschandl et al., *Scientific Data*, 2018).

Metrics shown anywhere in this application must come from the real held-out
test evaluation. The repository never bundles HAM10000 images.
"""
    )

    st.markdown("### Model and system")
    st.markdown(
        """
- Input: 224 × 224 × 3 dermatoscopic image, MobileNetV2 preprocessing to [-1, 1].
- Architecture: frozen MobileNetV2 base → global average pooling → dropout →
  7-way softmax; stage 2 fine-tunes the top base layers with BatchNorm frozen.
- Class imbalance: class-weighted categorical cross-entropy.
- Splitting: two-stage `StratifiedGroupKFold` grouped by `lesion_id`, with an
  assertion that no lesion appears in two partitions.
- Uncertainty: top softmax below τ is shown as "Uncertain prediction"; τ is
  selected on validation data under a pre-registered coverage/error window.
- Explanations: LLM output must be valid JSON, quote approved facts verbatim,
  contain no unsupported numbers, no diagnosis and no treatment advice; one
  retry, then the static fact-sheet fallback.
"""
    )

    st.markdown("### Limitations")
    st.markdown(
        """
1. Trained only on HAM10000, from specific sites in Austria and Australia.
2. Skin-type coverage of the dataset is not fully documented; performance may
   vary across populations.
3. Ordinary phone photographs and non-lesion images are out of scope; the
   plausibility heuristic is not a validated out-of-domain detector.
4. Patient identifiers are unavailable, so patient-level leakage between
   partitions cannot be excluded even though lesions are grouped.
5. Softmax scores are not necessarily calibrated and are labelled "model score".
6. CNN predictions and LLM explanations can still be wrong.
7. Hosting and LLM providers may have their own logging and retention policies.
"""
    )
    render_disclaimer()


# ---------------------------------------------------------------------------
# How it works
# ---------------------------------------------------------------------------
def how_it_works_page() -> None:
    page_header(
        "Method",
        "How DermaCheck AI works",
        "Every step is implemented in code; the test partition is never used for "
        "tuning, thresholds, prompts or model selection.",
    )
    steps = [
        ("Image upload", "The user uploads one JPG or PNG dermatoscopic image (maximum 5 MB)."),
        ("Image validation", "Real file signature, Pillow decoding, dimension limits, blank-image and plausibility checks."),
        ("Preprocessing", "RGB conversion, 224×224 resize, MobileNetV2 scaling to [-1, 1]."),
        ("MobileNetV2", "The frozen transfer-learning model outputs seven softmax scores."),
        ("Category prediction", "Top-1 category and top-3 ranking are produced; scores are model scores, not medical probabilities."),
        ("Uncertainty check", "If the top score is below the validation-selected τ, the result is shown as uncertain and no category explanation is shown."),
        ("LLM explanation / static fallback", "For confident results, only the category, score and approved fact sheet are sent to the LLM. Without an API, the approved static explanation is used."),
        ("Output validation", "Strict JSON schema, verbatim approved facts, numeric grounding, diagnosis/treatment checks, mandatory professional reminder."),
        ("Final educational result", "The validated explanation, limits and professional-assessment reminder are displayed with the mandatory disclaimer."),
    ]
    st.markdown(
        "<div class='dc-card'><div class='dc-steps'>"
        + "".join(
            f"""
            <div class="dc-step">
              <div class="dc-step-num">{index:02d}</div>
              <div>
                <div class="dc-step-title">{html.escape(title)}</div>
                <div class="dc-step-desc">{html.escape(description)}</div>
              </div>
            </div>
            """
            for index, (title, description) in enumerate(steps, start=1)
        )
        + "</div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Training pipeline")
    st.markdown(
        """
1. Metadata are cleaned and validated; image files are matched to image IDs.
2. A two-stage lesion-grouped split produces train (~72%), validation (~14%)
   and test (~14%) partitions, with duplicate-lesion overlap asserted to zero.
3. A majority-class baseline is evaluated on validation and test.
4. **Stage 1:** the ImageNet MobileNetV2 base is frozen and the new head is
   trained with class-weighted loss and training-only augmentation.
5. **Stage 2:** the top base layers are unfrozen at a low learning rate;
   BatchNorm remains frozen; early stopping monitors validation macro-F1.
6. The frozen model is evaluated once on the test partition. τ is selected from
   validation only; test uncertainty frequency is reported afterwards.
7. Error analysis, per-class metrics, confusion matrices and training curves
   are saved under `evaluation/`.

See `docs/methodology.md` and `docs/report.md` for the full protocol.
"""
    )
    render_disclaimer()


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------
def safety_page() -> None:
    page_header(
        "Safety & privacy",
        "Safety, privacy and responsible use",
        "The design assumes the model can be wrong and that language models can "
        "produce unsupported claims. Controls are layered accordingly.",
    )
    st.markdown(
        f"""
<div class="dc-notice"><strong>Scope.</strong> {html.escape(config.UPLOAD_SCOPE_NOTICE)}
DermaCheck AI does not diagnose skin cancer, does not replace a dermatologist,
and does not recommend medicines, prescriptions, dosages or treatments.</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown("### What the application does and does not claim")
    st.markdown(
        """
**It does:** classify a dermatoscopic image into one of seven HAM10000
categories with a real CNN, show model scores and a top-three ranking, flag
uncertain predictions, and explain the category from approved educational
material.

**It does not:** provide a diagnosis, rule out disease, judge whether a lesion
is benign or malignant for an individual, recommend treatment, or replace
professional assessment. A high model score is not a probability of cancer.
"""
    )
    st.markdown("### Image privacy")
    st.markdown(privacy_statement())
    st.markdown("### Uncertainty")
    st.markdown(
        f"""
The top softmax score is compared with τ. If the score is below τ the app shows
**Uncertain prediction**, explains that no reliable category result is
available, advises professional assessment, and deliberately does **not**
display a category-specific explanation. τ is selected on validation data under
a pre-registered rule (minimum coverage
{config.UNCERTAINTY_CONFIG.min_coverage:.0%}, maximum selective error
{config.UNCERTAINTY_CONFIG.max_error:.0%}); the test partition is never used to
select it.
"""
    )
    st.markdown("### LLM safety")
    st.markdown(
        """
- The LLM never receives the uploaded image, image bytes or filename.
- It receives only the category code/name, the model score and the approved fact
  sheet.
- Responses must match a strict JSON schema with exactly four fields.
- Key facts must quote approved fact text verbatim; unknown fact IDs and
  unsupported numbers are rejected.
- Diagnostic statements and treatment, prescription or dosage language are
  rejected.
- A mandatory educational limitation and professional-assessment reminder must
  be present.
- Invalid output gets one retry, then a static approved explanation is shown.
  Rejected LLM text is never displayed.
- This validation reduces but cannot eliminate factual risk in free text.
"""
    )
    st.markdown("### Known limitations")
    st.markdown(
        """
1. Trained only on HAM10000 (specific Austrian and Australian collection sites).
2. Skin-type coverage is not fully documented; performance may vary.
3. Ordinary phone photographs are unsupported.
4. Non-lesion detection is heuristic and not guaranteed; a softmax threshold is
   not a validated OOD detector.
5. Patient-level leakage cannot be excluded when patient IDs are unavailable.
6. Softmax scores are not necessarily calibrated.
7. CNN predictions can be wrong; LLM explanations can still contain residual
   factual risk.
8. Hosting and LLM providers may log or retain data under their own policies.
"""
    )
    render_disclaimer()
