# Architecture

## 1. Design goals

DermaCheck AI separates four concerns that are often entangled in
machine-learning systems: **data integrity**, **model honesty**, **language safety** and
**privacy**. Each concern has an explicit boundary and a failure mode that is
visible rather than hidden.

```
Browser
  │  JPG/PNG ≤ 5 MB
  ▼
Streamlit app.py
  │
  ├─ src/app/image_validator.py     signature + decode + size + plausibility
  │        │  in-memory PIL image
  │        ▼
  ├─ src/app/inference_service.py   orchestration + timings
  │        │
  │        ├─ src/model/predict.py  MobileNetV2 → 7 softmax scores
  │        │        │
  │        │        └─ src/model/uncertainty.py   τ comparison → abstain?
  │        │
  │        └─ src/llm/fallback.py   explanation service
  │                 ├─ src/llm/prompts.py    approved fact sheet only
  │                 ├─ src/llm/provider.py   OpenAI-compatible HTTP, text only
  │                 └─ src/llm/validator.py  strict JSON + grounding checks
  │
  └─ src/app/ui.py                  result rendering + disclaimer
```

The image object is dropped after inference. The explanation service receives
only `(category, model_score)` and loads the approved fact sheet itself.

## 2. Module responsibilities

| Module | Responsibility | Fails how? |
|---|---|---|
| `config/config.py` | paths, label order, upload limits, τ window, LLM env | import-time error on invalid paths |
| `src/data/download.py` | Dataverse download, checksums, extraction | refuses without licence flag |
| `src/data/metadata.py` | cleaning, label mapping, validation | reports issues; raises on unknown labels |
| `src/data/splitting.py` | two-stage lesion-grouped split | `AssertionError` on leakage |
| `src/data/preprocessing.py` | deterministic 224×224 input pipeline | raises on missing files |
| `src/data/augmentation.py` | training-only standard/strong augmentation | never used for val/test |
| `src/model/architecture.py` | MobileNetV2 + head, fine-tuning, compile | raises without TF |
| `src/model/train.py` | two-stage training, checkpoints, run record | writes no final model on smoke test |
| `src/model/evaluate.py` | baseline, metrics, τ, single test gate | refuses a second test run |
| `src/model/predict.py` | frozen model loading and inference | `ModelUnavailable` |
| `src/model/uncertainty.py` | τ curve/selection, top-k, abstention | validates score count |
| `src/llm/fact_sheets.py` | parse/validate seven Markdown sheets | raises if any sheet is missing |
| `src/llm/prompts.py` | versioned prompt construction | text-only by construction |
| `src/llm/provider.py` | HTTP client, timeouts, 429/error mapping | typed exceptions |
| `src/llm/validator.py` | schema + grounding + safety filters | returns structured errors |
| `src/llm/fallback.py` | retry once, then static fallback | rejected text never returned |
| `src/app/image_validator.py` | upload validation | six distinct rejection codes |
| `src/app/privacy.py` | filename scrubbing, payload audit, session clearing | raises on image data |
| `src/app/inference_service.py` | end-to-end orchestration | raises on invalid image |
| `src/app/ui.py` | pages, cards, disclaimers | no prediction logic |

## 3. Data flow and state

- The split manifest is the **only** source of train/val/test membership.
- The trained model is loaded once per server process
  (`st.cache_resource`) and never re-trained by the app.
- Streamlit session state holds the last `AnalysisResult` and the current page.
  "Clear this result" removes transient keys.
- No database, no user accounts, no cookies beyond the Streamlit session.

## 4. Failure behaviour

| Condition | Behaviour |
|---|---|
| Model file missing | `ModelUnavailable`; UI explains how to train; no prediction |
| Image invalid | specific message + code; no inference |
| Image looks non-dermatoscopic | warning + explicit opt-in; not a guaranteed OOD detector |
| Top score < τ | uncertain result; no category explanation |
| LLM unconfigured | static approved fact sheet, labelled fallback |
| LLM timeout/rate limit/API error | static fallback, reason shown |
| LLM invalid output | one retry, then static fallback; raw output discarded |
| Static fallback fails validation | `RuntimeError` (indicates a fact-sheet bug) |

## 5. Configuration and secrets

All paths and safety constants live in `config/config.py`. LLM credentials are
read from environment variables only; `.env` is git-ignored and `.env.example`
contains placeholders. The app starts without any key.

## 6. Deployment shape

The intended deployment is Streamlit Community Cloud. The final model is 9.3 MB,
so it can be committed directly or downloaded from a release asset at startup;
it is below GitHub's standard per-file limit. The repository does not claim a
live deployment; see `DEVELOPMENT_STATUS.md`.
