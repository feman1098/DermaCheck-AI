# DermaCheck AI

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=feman1098/DermaCheck-AI&branch=main&mainModule=app.py)

**Educational dermatoscopic lesion classifier with uncertainty handling and
validated language explanations.**

CS-451 Artificial Intelligence — Final Semester Project (Track B), BS Software
Engineering, 7th Semester, Fall 2026, International Islamic University
Islamabad.

> **DermaCheck AI is an educational student project, not a medical device.**
> It does not diagnose skin cancer, does not rule out disease and does not
> replace a dermatologist. Model scores are not probabilities of cancer.
> Always consult a qualified healthcare professional about a skin concern.

---

## Status at a glance (read this first)

| Item | Status |
|---|---|
| Data pipeline, lesion-grouped split, leakage assertion | **Implemented and verified on the real 10,015-image metadata** |
| MobileNetV2 training / evaluation code | **Implemented** |
| Final trained model | **Not included** — full HAM10000 image download did not finish in the build environment; the app therefore shows *model unavailable* instead of inventing predictions |
| Streamlit application | **Implemented** (runs; real predictions require the trained model) |
| LLM integration + strict validation + static fallback | **Implemented; static fallback verified for all 7 categories** |
| Live LLM evaluation | **Pending** — no API credentials were available |
| Automated tests | **91 passed, 1 skipped** on Python 3.13 / TensorFlow 2.22 CPU (the skipped test needs a trained model) |
| Deployment | **Code pushed to GitHub; Streamlit Cloud app not yet created** (needs the owner's Streamlit login — see [`docs/deployment.md`](docs/deployment.md)) |
| User testing | **Not conducted** — blank protocol/template provided |

Details and exact evidence are in [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md).
No metric, API result, deployment URL or participant feedback in this
repository is fabricated.

---

## What the project does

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
6. Displays a mandatory educational disclaimer on every result screen.

The uploaded image never leaves the process for explanation: it is not logged,
not written to disk and never included in the LLM payload.

---

## Quick start

### 1. Install

Python 3.10–3.13 is supported; the project was built and tested with Python
3.13 and CPU-only TensorFlow 2.22.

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
`models/final/dermacheck_mobilenetv2.keras`. If it is absent the app refuses to
produce predictions.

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

## Repository layout

```
DermaCheck-AI/
├── app.py                     Streamlit entry point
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
├── tests/                     91 automated tests
├── evaluation/
│   ├── llm_test_cases.json    21 prompts / validator vectors
│   ├── user_testing_template.md
│   ├── plots/                 generated EDA figures
│   ├── results/               generated metrics/JSON (git-ignored)
│   └── performance_results/   generated latency JSON (git-ignored)
├── docs/                      architecture, methodology, testing, limitations,
│                              responsible AI, IEEE report, generated EDA findings
├── data/                      dataset instructions (no images committed)
├── models/                    checkpoints/final model (git-ignored)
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
| Model metrics | `evaluation/results/test_metrics.json` | only after real training/evaluation |
| Uncertainty threshold | `evaluation/results/uncertainty_config.json` | validation-only selection |
| LLM guard benchmark | `evaluation/results/llm_evaluation_offline.json` | synthetic vectors, 21/21 decisions correct; **not** live LLM output |
| Latency | `evaluation/performance_results/latency_report.json` | model inference omitted until a model exists |

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — components and data flow
- [`docs/methodology.md`](docs/methodology.md) — dataset, split, training, τ rule,
  LLM protocol
- [`docs/testing.md`](docs/testing.md) — test map and how to reproduce
- [`docs/limitations.md`](docs/limitations.md) — explicit limits
- [`docs/responsible_ai.md`](docs/responsible_ai.md) — safety and privacy controls
- [`docs/report.md`](docs/report.md) — full IEEE-style report
- [`docs/eda_findings.md`](docs/eda_findings.md) — generated from real metadata
- [`DEVELOPMENT_STATUS.md`](DEVELOPMENT_STATUS.md) — honest completion record

---

## Team

| Member | Registration | Role |
|---|---|---|
| Eman Fatima | 4660-FOC/BSSE/F23-A | Data & modelling: EDA, grouped split, baseline, MobileNetV2 training/tuning, evaluation, error analysis |
| Aafia Malik | 4669-FOC/BSSE/F23-A | Application & evaluation: Streamlit app, UI/UX, LLM integration/validation, uncertainty integration, user testing, LLM and latency evaluation |

Instructor: Dr. Ahmad Mustafa.

---

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). Dataset: CC BY-NC 4.0, not covered by the
code licence. Fact sheets cite their public sources. No medical advice is
provided.
