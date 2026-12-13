"""DermaCheck AI — Streamlit entry point.

Run locally:
    streamlit run app.py

Deployment (Streamlit Community Cloud):
    Main file path = app.py

The trained model is loaded once per server process and cached. The app never
trains a model and never fabricates predictions when the model file is missing.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ``st.set_page_config`` must be the first Streamlit call in the script. Keeping
# it here ensures the app always renders as a Streamlit application rather than
# being interpreted as a plain script.
st.set_page_config(
    page_title="DermaCheck AI — Educational Skin Lesion Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load local .env for development if python-dotenv is installed. In deployment,
# use the platform's secrets/environment configuration instead.
try:  # pragma: no cover - optional convenience
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001
    pass


# Configuration keys that may be supplied through Streamlit secrets. They are
# copied into the environment *before* ``config`` is imported so that the
# central configuration picks them up on Streamlit Community Cloud.
_SECRET_KEYS = (
    "DERMACHECK_MODEL_PATH",
    "DERMACHECK_MODEL_URL",
    "DERMACHECK_MODEL_SHA256",
    "LLM_PROVIDER",
    "LLM_API_KEY",
    "LLM_MODEL",
    "LLM_BASE_URL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_MAX_OUTPUT_TOKENS",
    "LLM_TEMPERATURE",
    "LLM_MAX_RETRIES",
    "LLM_INPUT_COST_PER_1K_TOKENS",
    "LLM_OUTPUT_COST_PER_1K_TOKENS",
)


def _bridge_streamlit_secrets() -> None:
    """Expose known Streamlit secrets as environment variables when missing."""

    try:  # accessing st.secrets raises when no secrets file is configured
        secrets = st.secrets
    except Exception:  # noqa: BLE001 - no secrets configured
        return

    for key in _SECRET_KEYS:
        try:
            value = secrets[key]
        except Exception:  # noqa: BLE001 - key not present
            continue
        if value is None:
            continue
        if not os.environ.get(key):
            os.environ[key] = str(value)


_bridge_streamlit_secrets()

from config import config  # noqa: E402
from src.app import ui  # noqa: E402
from src.app.inference_service import InferenceService, create_default_service  # noqa: E402

ui.inject_css()


@st.cache_resource(show_spinner=False)
def load_inference_service() -> Tuple[Optional[InferenceService], Optional[str]]:
    """Load the frozen model once per process; return a clear error otherwise."""

    try:
        return create_default_service(), None
    except Exception as exc:  # noqa: BLE001 - surfaced in the UI
        return None, str(exc)


def _apply_pending_navigation() -> None:
    """Apply a queued navigation request before the sidebar radio is built.

    The sidebar radio uses ``key="page"`` as the single source of truth. A
    queued value must be written to session state *before* the widget is
    instantiated; otherwise the widget would keep its previous value and
    programmatic navigation (the home-page and result-page buttons) would appear
    to do nothing.
    """

    pending = st.session_state.pop("pending_page", None)
    if pending in ui.PAGES:
        st.session_state["page"] = pending


def main() -> None:
    _apply_pending_navigation()
    has_result = st.session_state.get("last_analysis") is not None
    page = ui.render_sidebar(has_result)

    if page == "Home":
        ui.home_page()
    elif page == "Analyse Image":
        service, error = load_inference_service()
        ui.analyse_page(service, error)
    elif page == "Results":
        ui.results_page()
    elif page == "How It Works":
        ui.how_it_works_page()
    elif page == "About":
        ui.about_page()
    elif page == "Safety & Privacy":
        ui.safety_page()
    else:  # pragma: no cover - defensive
        ui.home_page()

    ui.render_footer()


main()
