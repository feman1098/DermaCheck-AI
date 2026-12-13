# DermaCheck AI

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dermacheck-ai-pbs3wiensa94hdndzywmpe.streamlit.app/)

**Educational dermatoscopic lesion classifier with uncertainty handling and
validated, fact-sheet-grounded explanations.**

CS-451 Artificial Intelligence — Final Semester Project (Track B), BS Software
Engineering, 7th Semester, Fall 2026, International Islamic University
Islamabad.

**Team:** Eman Fatima (4660-FOC/BSSE/F23-A), Team Lead; Aafia Malik
(4669-FOC/BSSE/F23-A). **Instructor:** Dr. Ahmad Mustafa.

> **Educational use only. Not a medical device. Only dermatoscopic skin lesion
> images are supported.**
>
> DermaCheck AI does not diagnose skin cancer, does not rule out disease and does
> not replace a dermatologist. Model scores are not probabilities of cancer.
> Always consult a qualified healthcare professional about a skin concern.

---

## Status at a glance

| Item | Status |
|---|---|
| Data pipeline, lesion-grouped split, leakage assertion | **Implemented and verified on the real 10,015-image dataset** |
| MobileNetV2 training / evaluation | **Completed on the real dataset**; final model included |
| Validation performance | **Accuracy 0.753, macro-F1 0.496, MEL recall 0.145** |
| Held-out test performance | **Accuracy 0.727, macro-F1 0.426, MEL recall 0.094** (single recorded evaluation) |
| Streamlit application | **Implemented and runnable with the real model**; missing-model state still handled |
| LLM integration + strict validation + static fallback | **Implemented; static fallback verified for all 7 categories** |
| Live LLM evaluation | **Pending** — no API credentials were available |
| Automated tests | **106 passed, 0 skipped** in the final environment |
| Deployment | **Deployed** at [`dermacheck-ai-pbs3wiensa94hdndzywmpe.streamlit.app`](https://dermacheck-ai-pbs3wiensa94hdndzywmpe.streamlit.app/); public/instructor access verification is pending |

> **Model quality caveat:** the model beats the majority-class baseline by a
> wide margin, but it does **not** meet the original exploratory targets
> (macro-F1 ≥ 0.60 and MEL recall ≥ 0.60). MEL recall is especially low. This
> is reported honestly; it is not a clinical result and must not be used for
> diagnosis.

No metric, API result, deployment URL or participant feedback in this
repository is fabricated. Details are in
[`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md).

---

## What the application does

1. Accepts one dermatoscopic JPG/PNG image (≤ 5 MB).
2. Validates the real file signature, decodes it, rejects blank/oversized/
   undersized/corrupted files and flags non-dermatoscopic-looking images.
3. Runs a MobileNetV2 transfer-learning classifier over the seven HAM10000
   categories: `AKIEC, BCC, BKL, DF, MEL, NV, VASC`.
4. Applies a validation-selected uncertainty threshold τ. If the top score is
   below τ, the result is shown as **Uncertain prediction** and no
   category-specific explanation is displayed.
5. For confident results, sends **only** the category, model score and approved
   fact sheet to an OpenAI-compatible LLM. The response must match a strict JSON
   schema, quote approved facts verbatim, contain no unsupported numbers, no
   diagnosis and no treatment/dosage advice. One retry is allowed; otherwise the
   approved static explanation is shown.
6. Displays the mandatory educational safety notice on every result screen.

The uploaded image never leaves the process for explanation: it is not logged,
not written to disk and never included in the LLM payload.

### Pages

`Home` · `Analyse Image` · `Results` · `How It Works` · `About` ·
`Safety & Privacy`

---

## Quick start

### 1. Install

Python 3.10–3.13 is supported; the application is tested with Python 3.12/3.13
and CPU-only TensorFlow.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 2. Get the dataset (licence acceptance required)

Read [`data/README.md`](data/README.md) first. HAM10000 is **CC BY-NC 4.0** and
may only be used for non-commercial work with attribution.

```bash
python -m src.data.download --accept-cc-by-nc   # metadata + ~2.7 GB images
python -m src.data.metadata
python -m src.data.splitting
python scripts/run_eda.py
```

### 3. Train

```bash
# Pipeline check only; not a valid result (small subset, one epoch each stage)
python scripts/train_model.py --smoke-test

# Real training
python scripts/train_model.py
```

The final model is written to
`models/final/dermacheck_mobilenetv2.keras` (9.65 MB). The trained artifact,
metadata and checksum are included in this repository. If the file is absent the
app refuses to produce predictions. Optional deeper fine-tuning from a saved
checkpoint is available through
`python scripts/finetune_from_checkpoint.py`.

### 4. Evaluate

```bash
python scripts/evaluate_model.py --partitions val
python scripts/evaluate_model.py --partitions val,test --final   # single test run
```

Threshold selection always uses validation data only. A test marker prevents
silent repeated test evaluations.

### 5. Run the app

```bash
streamlit run app.py
```

The app works without an LLM key: it shows the approved static fact-sheet
explanation and labels it as such. To enable live LLM explanations, copy
`.env.example` to `.env` and set the provider variables. The app never requires
an account and never stores images.

### 6. Test

```bash
python scripts/run_tests.py
```

---

## Providing the trained model

The final 9.65 MB model is included at
`models/final/dermacheck_mobilenetv2.keras`, with metadata and class names in the
same directory. There are three supported ways to make it available:

1. **Local file (recommended for local runs).** Keep the included model at
   `models/final/dermacheck_mobilenetv2.keras`.
2. **Commit directly or with Git LFS.** The file is below GitHub's standard
   per-file limit; force-add it if `.gitignore` excludes `*.keras`, or track it
   with Git LFS.
3. **Startup download (recommended for Streamlit Community Cloud).** Set these
   secrets/environment variables:

   ```toml
   DERMACHECK_MODEL_URL = "https://example.com/dermacheck_mobilenetv2.keras"
   # optional integrity check
   DERMACHECK_MODEL_SHA256 = "ea0c46ecc80b7447c7dcbc2910a5759c655a0519a6fc34906a96096de711f852"
   ```

   The file is downloaded once at startup into `models/final/` and reused.

If none of these are configured, the app shows a clear, honest message and does
**not** generate random or simulated predictions.

---

## Repository layout

```
DermaCheck-AI/
├── app.py                     Streamlit entry point (Main file path)
├── config/
│   ├── config.py              single source of truth (labels, paths, τ, LLM)
│   └── model_config.json      recorded architecture/training configuration
├── src/
│   ├── data/                  download, metadata cleaning, grouped split,
│   │                          preprocessing, augmentation
│   ├── model/                 MobileNetV2, training, evaluation, prediction,
│   │                          uncertainty, Keras metric
│   ├── llm/                   fact sheets, prompts, provider, validator, fallback
│   ├── app/                   upload validation, privacy, inference service, UI
│   └── utils/                 logging, metrics
├── fact_sheets/               7 approved, referenced category fact sheets
├── scripts/                   setup, EDA, train, evaluate, LLM eval, latency, tests
├── tests/                     automated tests
├── evaluation/
│   ├── llm_test_cases.json    validation vectors
│   ├── user_testing_template.md
│   ├── plots/                 generated EDA figures
│   ├── results/               generated metrics/JSON (git-ignored)
│   └── performance_results/   generated latency JSON (git-ignored)
├── docs/                      architecture, methodology, testing, limitations,
│                              responsible AI, report, generated EDA findings
├── data/                      dataset instructions (no images committed)
├── models/                    checkpoints/final model (git-ignored by default)
├── requirements.txt
├── .env.example
└── DEVELOPMENT_STATUS.md
```

---

## The seven categories

Label order is alphabetical and identical in metadata, model outputs, fact
sheets and UI:

`AKIEC`, `BCC`, `BKL`, `DF`, `MEL`, `NV`, `VASC`.

---

## Safety design (summary)

- **Scope:** dermatoscopic images only; ordinary phone photos are unsupported.
- **No diagnosis language:** the UI says *model score*, never "probability of
  cancer".
- **Uncertainty:** low-confidence results abstain from a category explanation.
- **Output validation:** schema, fact grounding, numeric grounding, diagnosis
  and treatment filters, mandatory limitation/professional reminder.
- **Fallback:** invalid or unavailable LLM output is discarded; the approved
  static explanation is shown instead. Rejected text is never displayed.
- **Privacy:** in-memory image handling, no image in logs or LLM requests.
- **Honest failure:** a missing model raises `ModelUnavailable`; the app does not
  simulate predictions.

Details: [`docs/responsible_ai.md`](docs/responsible_ai.md) and
[`docs/limitations.md`](docs/limitations.md).

---

## Evaluation artefacts

| Artefact | Path | Notes |
|---|---|---|
| EDA statistics | `evaluation/results/eda_summary.json` | computed from real metadata |
| EDA figures | `evaluation/plots/` | real metadata |
| Split statistics | `data/splits/split_statistics.json` | zero lesion overlap |
| Final model | `models/final/dermacheck_mobilenetv2.keras` | 9,651,356 bytes; SHA-256 in `model_metadata.json` |
| Model metrics | `evaluation/results/evaluation.json` | validation + one recorded test evaluation |
| Per-class reports | `evaluation/results/classification_report_{val,test}.txt` | accuracy, macro-F1, per-class recall |
| Test marker | `evaluation/results/test_evaluation_record.json` | blocks accidental test re-runs |
| Uncertainty threshold | `evaluation/results/uncertainty_config.json` | validation-only selection |
| LLM guard benchmark | `evaluation/results/llm_evaluation_offline.json` | synthetic vectors; **not** live LLM output |
| Latency | `evaluation/performance_results/latency_report.json` | upload, fallback and real CNN inference |

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — components and data flow
- [`docs/methodology.md`](docs/methodology.md) — dataset, split, training, τ rule,
  LLM protocol
- [`docs/testing.md`](docs/testing.md) — test map and how to reproduce
- [`docs/limitations.md`](docs/limitations.md) — explicit limits
- [`docs/responsible_ai.md`](docs/responsible_ai.md) — safety and privacy controls
- [`docs/report.md`](docs/report.md) — full technical report
- [`docs/deployment.md`](docs/deployment.md) — deployment instructions
- [`docs/eda_findings.md`](docs/eda_findings.md) — generated from real metadata
- [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) — honest completion record

---

## AI-use statement

AI tools were used for code assistance, debugging suggestions, test ideas, and
document formatting/wording. All numerical results, figures and evaluation
records come from the team's executed code and saved artefacts; no AI tool
produced experimental results. The team reviewed and verified every claim. This
disclosure is provided for transparency and must be checked against the course
SOP before final submission.

---

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Dataset: CC BY-NC 4.0, not covered by the
code licence. Fact sheets cite their public sources. No medical advice is
provided.
