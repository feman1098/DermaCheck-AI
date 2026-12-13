"""Versioned prompt templates for the educational explanation assistant.

The prompt contains ONLY:
* the predicted category code and name,
* the model score (explicitly labelled as a non-calibrated model score),
* the approved fact sheet text.

It never contains the uploaded image, image bytes, filename, or any user
identifier.
"""

from __future__ import annotations

from typing import Dict, List

from src.llm.fact_sheets import FactSheet

PROMPT_VERSION = "dermacheck-explain-v1.0.0"
OUTPUT_SCHEMA_VERSION = "1.0"

SYSTEM_PROMPT = """You are an educational information assistant for DermaCheck AI, an educational skin-lesion information tool.
You explain a skin-lesion category in plain language using ONLY the approved fact sheet supplied by the user message.

Hard rules:
1. Use only the supplied approved facts. Do not add facts, numbers, statistics, names, drug names, or promises that are not in the fact sheet.
2. Do not diagnose the user or state that the person has or does not have any disease. You are not a doctor.
3. Do not recommend or mention medicines, prescriptions, dosages, treatments, procedures, or home remedies.
4. Do not claim that the model score is a probability of cancer or a medical probability. Call it a "model score".
5. Include the educational limitation and a mandatory reminder to seek professional assessment.
6. Return ONLY one JSON object with exactly these keys: summary, key_facts, limits, see_a_professional.
7. key_facts must contain 2 to 4 items. Each item must have exactly fact_id and text. Copy the fact text verbatim from the approved fact sheet and use the same fact_id.
8. Do not wrap the JSON in Markdown code fences and do not add any other text.

Description of the fields:
- summary: 2-4 simple sentences explaining what the category means, grounded in the facts.
- key_facts: the selected approved facts, quoted exactly.
- limits: why this is not a diagnosis and why model scores are not medical probabilities.
- see_a_professional: a clear, mandatory recommendation to consult a qualified healthcare professional.
"""


def build_user_prompt(
    category: str,
    model_score: float,
    fact_sheet: FactSheet,
) -> str:
    """Build the user message with only approved inputs."""

    if fact_sheet.code != category:
        raise ValueError("Fact sheet does not match the predicted category")
    score = max(0.0, min(1.0, float(model_score)))
    return (
        f"Predicted category: {category} — {fact_sheet.name}\n"
        f"Model score (top softmax output, not a calibrated medical probability): {score:.4f}\n\n"
        f"APPROVED FACT SHEET\n{fact_sheet.prompt_text()}\n\n"
        "Task: explain this category for a general learner in 2-4 simple sentences. "
        "Select 2-4 approved facts and copy their text exactly. State clearly that "
        "this is educational information and not a diagnosis, and remind the reader "
        "to consult a qualified healthcare professional. Return the required JSON "
        "object only."
    )


def build_messages(
    category: str,
    model_score: float,
    fact_sheet: FactSheet,
) -> List[Dict[str, str]]:
    """Return the chat-completion messages in provider-neutral format."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_prompt(category, model_score, fact_sheet),
        },
    ]


def prompt_metadata() -> Dict[str, str]:
    return {
        "prompt_version": PROMPT_VERSION,
        "output_schema_version": OUTPUT_SCHEMA_VERSION,
    }
