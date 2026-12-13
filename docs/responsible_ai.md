# Responsible AI

## 1. Purpose and scope

DermaCheck AI is an educational project that demonstrates a safety-first pattern for
combining a CNN with an LLM. It is **not** a medical device and must not be used
for diagnosis, triage, screening or treatment decisions. The supported input is
a dermatoscopic skin-lesion image; ordinary phone photographs are out of scope.

## 2. Foreseeable harms and mitigations

| Harm | Mitigation | Residual risk |
|---|---|---|
| User treats a model score as a cancer probability | "Model score" wording everywhere; explicit "not a probability of cancer"; disclaimer on every result | Users may still over-trust a percentage |
| False reassurance from a benign-looking prediction | Mandatory professional-assessment message; no "you do not have cancer" language accepted from the LLM | Model can be wrong, especially out of distribution |
| False alarm / anxiety | Category explanations are educational, not diagnostic; uncertainty screen avoids naming a category | A confident wrong prediction can still alarm |
| LLM invents diagnosis or treatment | Strict schema, verbatim fact grounding, numeric grounding, diagnosis/treatment filters, retry then static fallback | Rule-based filters cannot catch every paraphrase |
| Image privacy breach | In-memory processing, no image logging, no image in LLM payload, session clearing, no accounts | Hosting/LLM provider policies are outside the app's control |
| Bias across skin tones | Limitation stated prominently; no fairness claim | Dataset does not allow robust subgroup analysis here |
| Automation bias in education | "How It Works" explains abstention, fallback and limits | Educational framing may still imply authority |

## 3. Privacy-by-design

- Uploads are decoded and used in memory only. The app does not call
  `save`, write uploads to `data/`, or log image content.
- Logs contain category, score, latency, source and error codes — never image
  bytes, base64, filenames or lesion metadata.
- Filenames are replaced by a short digest label before any logging.
- The LLM request contains only `(category, score, approved fact sheet)`.
- `src/app/privacy.py` provides testable guards:
  `contains_image_data`, `assert_no_image_data`, `scrub_filename`,
  `clear_session_state`.
- No account, profile, advertising or analytics are used.
- The app cannot control the hosting platform's request logs or an external
  provider's retention. The Safety & Privacy page says so explicitly.

## 4. Transparency

- The result screen states whether the explanation is LLM-generated (validated)
  or the static approved fallback, and why a fallback occurred.
- Technical details show τ, τ source, timings, prompt version, fact-sheet
  version, attempts, token counts and estimated cost when available.
- The repository distinguishes implemented features from completed experiments
  in `DEVELOPMENT_STATUS.md`.
- No metric, deployment, API result or participant feedback is fabricated.

## 5. Human oversight

The system is designed to route uncertainty to a human: low-confidence results
abstain from category explanation and recommend professional assessment.
Clinicians are not replaced, and the UI never suggests that a professional visit
is unnecessary.

## 6. Dataset ethics

HAM10000 is public research data licensed CC BY-NC 4.0. Use is non-commercial
with attribution. The project does not re-identify individuals or attempt to
link images to people. Because the dataset is public, the privacy analysis here
concerns *user uploads*, not the training images.

## 7. LLM-specific controls

- Provider/model configurable by environment; no vendor lock-in.
- Temperature 0; JSON mode where supported; 6 s timeout; one retry.
- Prompt version and fact-sheet hash recorded for audit.
- Rejected output is never displayed.
- Static fallback is itself validated against the same schema.
- Without credentials the app still works, using approved static content.

## 8. What this project does not claim

- It does not claim clinical accuracy, safety or efficacy.
- It does not claim fairness across skin tones or populations.
- It does not claim that the LLM is factually correct in all cases.
- It does not claim a live deployment or user-tested usability.
- It does not provide medical advice.

## 9. Reporting a concern

For an issue with this application, contact the maintainers. For a medical
concern, contact a qualified healthcare professional; do not rely on this
application.
