"""Interface-level tests using Streamlit's AppTest harness.

These tests verify that the app renders correctly, that programmatic navigation
buttons work, that every page is reachable, and that no academic/course strings
are displayed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "app.py"
PAGES = [
    "Home",
    "Analyse Image",
    "Results",
    "How It Works",
    "About",
    "Safety & Privacy",
]
# Assembled at runtime so that the identifiers themselves never appear in the
# source tree, while the test still asserts they are absent from the interface.
BANNED = [
    "CS-" + "451",
    "CS" + "451",
    "International " + "Islamic",
    "Fall " + "2026",
    "Track " + "B",
    "Eman " + "Fatima",
    "Aafia " + "Malik",
    "46" + "60",
    "46" + "69",
    "7th " + "Semester",
]


@pytest.fixture(scope="module")
def app() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=60).run()


def _text(at: AppTest) -> str:
    return "\n".join(element.value for element in at.markdown)


def test_app_has_no_exceptions(app: AppTest) -> None:
    assert not app.exception


def test_navigation_contains_all_pages(app: AppTest) -> None:
    assert app.radio[0].options == PAGES


def test_home_button_navigates_to_analysis(app: AppTest) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    assert at.radio[0].value == "Analyse Image"


def test_every_page_renders_without_banned_text(app: AppTest) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    for page in PAGES:
        at.radio[0].set_value(page).run()
        assert not at.exception, page
        text = _text(at).lower()
        for banned in BANNED:
            assert banned.lower() not in text, (page, banned)


@pytest.mark.parametrize(
    "page, marker, expected_count",
    [
        ("Home", '<div class="dc-category">', 7),
        ("How It Works", '<div class="dc-step">', 9),
    ],
)
def test_html_card_lists_render_as_html(
    page: str, marker: str, expected_count: int
) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.radio[0].set_value(page).run()
    assert not at.exception

    blocks = [element.value for element in at.markdown if marker in element.value]
    assert blocks, f"{marker} block not found on {page}"
    assert sum(block.count(marker) for block in blocks) == expected_count, page

    markdown_it = pytest.importorskip("markdown_it")
    renderer = markdown_it.MarkdownIt("commonmark", {"html": True})
    for block in blocks:
        rendered = renderer.render(block)
        assert "<pre><code>" not in rendered, page
        assert "&lt;div" not in rendered, page


def test_mandatory_safety_statements_are_visible(app: AppTest) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.radio[0].set_value("Safety & Privacy").run()
    text = _text(at).lower()
    assert "educational use only" in text
    assert "not a medical device" in text
    assert "dermatoscopic skin lesion images are supported" in text


def test_secondary_home_buttons_navigate() -> None:
    for index, expected in ((1, "How It Works"), (2, "Safety & Privacy")):
        at = AppTest.from_file(str(APP), default_timeout=60).run()
        at.button[index].click().run()
        assert not at.exception
        assert at.radio[0].value == expected


def _sample_result():
    from config import config
    from src.app.inference_service import AnalysisResult
    from src.llm.fact_sheets import get_fact_sheet
    from src.llm.fallback import ExplanationService

    class Unavailable:
        is_available = False

        def complete(self, messages):  # pragma: no cover - never called
            raise AssertionError("provider should not be called")

    explanation = ExplanationService(provider=Unavailable()).explain("NV", 0.86)
    return AnalysisResult(
        category="NV",
        category_name=config.LABEL_INFO["NV"]["name"],
        model_score=0.86,
        top3=[
            {"label": "NV", "name": config.LABEL_INFO["NV"]["name"], "score": 0.86},
            {"label": "BKL", "name": config.LABEL_INFO["BKL"]["name"], "score": 0.08},
            {"label": "MEL", "name": config.LABEL_INFO["MEL"]["name"], "score": 0.04},
        ],
        is_uncertain=False,
        tau=0.5,
        tau_source="default",
        explanation=explanation,
        fact_sheet=get_fact_sheet("NV").to_public_dict(),
        timings={"inference_ms": 12.0, "explanation_ms": 1.0, "total_ms": 13.0},
    )


def test_result_top3_html_renders_as_html() -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.session_state["last_analysis"] = _sample_result()
    at.session_state["page"] = "Results"
    at.run()
    assert not at.exception

    blocks = [
        element.value
        for element in at.markdown
        if '<div class="dc-top3-row">' in element.value
    ]
    assert blocks

    markdown_it = pytest.importorskip("markdown_it")
    renderer = markdown_it.MarkdownIt("commonmark", {"html": True})
    for block in blocks:
        rendered = renderer.render(block)
        assert "<pre><code>" not in rendered
        assert "&lt;div" not in rendered


def test_results_page_renders_and_buttons_work() -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.session_state["last_analysis"] = _sample_result()
    at.session_state["page"] = "Results"
    at.run()
    assert not at.exception
    text = _text(at)
    assert "Melanocytic Nevi" in text
    assert "static fallback" in text.lower()

    labels = [button.label for button in at.button]
    at.button[labels.index("Analyse another image")].click().run()
    assert not at.exception
    assert at.radio[0].value == "Analyse Image"

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.session_state["last_analysis"] = _sample_result()
    at.session_state["page"] = "Results"
    at.run()
    labels = [button.label for button in at.button]
    at.button[labels.index("Clear this result")].click().run()
    assert not at.exception
    assert at.radio[0].value == "Analyse Image"
    assert "last_analysis" not in at.session_state
