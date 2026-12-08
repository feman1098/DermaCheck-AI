# Development status

**Last updated:** 2026-12-08 (UTC)
**Authoritative for what is done, what is not, and why.**

This file exists so that no reader has to guess whether a number or URL in the
repository is real. If an item is not listed as completed with evidence, it was
not done.

---

## 1. Summary

| Area | Status | Evidence |
|---|---|---|
| Repository structure and configuration | ✅ Complete | `config/config.py`, `requirements.txt`, `.env.example`, `.gitignore` |
| Dataset download and licence record | ⚠️ Partial | Metadata downloaded and cleaned (10,015 rows). Image archives ~19% downloaded when the build window ended; download is resumable |
| Metadata cleaning | ✅ Complete | 10,015 rows retained, 0 unknown labels, 7,470 lesions |
| Lesion-grouped split | ✅ Complete and verified | 7,153 / 1,431 / 1,431 images; `lesion_overlap: 0` |
| EDA | ✅ Complete on real metadata | `evaluation/results/eda_summary.json`, `evaluation/plots/*.png`, `docs/eda_findings.md` |
| MobileNetV2 architecture/training code | ✅ Complete | `src/model/architecture.py`, `src/model/train.py` |
| Real model training | ❌ Not run | Image corpus incomplete; no final model exists |
| Model evaluation / metrics | ❌ Not run | Requires trained model; no metrics are reported anywhere |
| Uncertainty implementation | ✅ Complete | `src/model/uncertainty.py`, tests |
| Streamlit application | ✅ Complete (real predictions require model) | `app.py`, `src/app/*`; model-unavailable state verified |
| LLM provider, prompts, validator, fallback | ✅ Complete | `src/llm/*`; fallback validates for all 7 categories |
| Offline LLM guard benchmark | ✅ Complete | 21/21 decisions correct; 14/14 expected error codes |
| Live LLM evaluation | ❌ Not run | No API credentials available |
| Automated tests | ✅ 91 passed, 1 skipped | `python3 -m pytest tests -q` |
| Latency measurement | ⚠️ Partial | Upload validation + static fallback measured; CNN latency not measured (no model) |
| User testing | ❌ Not conducted | Blank protocol/template at `evaluation/user_testing_template.md` |
| Deployment | ⚠️ GitHub pushed; Streamlit app not created | Primary repo: github.com/feman1098/DermaCheck-AI (mirror: github.com/UmmeAiman614/DermaCheck-AI). No live URL claimed; creation needs the owner's Streamlit login (`docs/deployment.md`) |
| Documentation | ✅ Complete | README, architecture, methodology, testing, limitations, responsible AI, IEEE report |
| Submission ZIP | ✅ Created | See `DEVELOPMENT_STATUS.md` note at bottom |

---

## 2. What was actually executed

### 2.1 Environment

- Python 3.13.12, pip-installed TensorFlow 2.22.0 (CPU), Streamlit 1.68.0,
  scikit-learn 1.9.1, NumPy 2.5.5, Pandas 3.1.2, Pillow 13.0.0.
- 8 CPU cores, ~3.7 GB RAM, no GPU. Installation log retained during the build;
  not part of the repository.

### 2.2 Dataset

- Licence verified from the Harvard Dataverse record: **CC BY-NC 4.0**,
  version 4.0 RELEASED, DOI `10.7910/DVN/DBW86T`.
- `HAM10000_metadata.tab` downloaded (10,015 rows + header).
- Image archives (`HAM10000_images_part_1.zip`,
  `HAM10000_images_part_2.zip`) were still downloading at the end of the build
  window (~0.5 GB of ~2.7 GB). They are **not** in the ZIP.
- Cleaning produced `data/processed/metadata_clean.csv` with 10,015 rows,
  7,470 lesions and all seven classes.

### 2.3 Split

Executed on the real metadata:

| Partition | Images | Lesions | % images |
|---|---:|---:|---:|
| Train | 7,153 | 5,336 | 71.42 |
| Validation | 1,431 | 1,067 | 14.29 |
| Test | 1,431 | 1,067 | 14.29 |

- `lesion_overlap = 0`
- `images_assigned_once = true`
- all 7 classes present in every partition
- patient-level leakage possible because patient IDs are unavailable (stated).

### 2.4 Tests

Command: `cd /home/umme/DermaCheck-AI && python3 -m pytest tests -q`

Result: **91 passed, 1 skipped in 64.66 s**.

Skip reason: `test_real_model_predicts_valid_label_if_available` requires
`models/final/dermacheck_mobilenetv2.keras`, which does not exist.

### 2.5 Explanations

- All seven fact sheets parse and version to `c2ccac9825d8`.
- Static fallback passes the production validator for every category.
- Offline guard benchmark (`scripts/evaluate_llm.py`): 21 cases, 7 accept / 14
  reject, **21/21 decisions correct**, **14/14 expected error codes present**.
- This is a validator benchmark on synthetic candidate outputs, **not** live LLM
  output. The report file says so in its `mode` and `note` fields.

### 2.6 Timing

`scripts/performance_test.py --runs 5` on this machine:

- Upload validation + decode: median 149.3 ms, p95 180.0 ms.
- Static explanation: median 3.1 ms, p95 13.5 ms.
- CNN inference: **null — not measured**, because the model is absent.

These are engineering timings on synthetic images, not accuracy or clinical
performance.

---

## 3. Why training was not completed

The two HAM10000 image archives total ~2.7 GB. The Dataverse download ran for
the available build window at roughly 0.3 MB/s and reached ~0.5 GB. Training
requires all 10,015 extracted images; the pipeline correctly raises
`FileNotFoundError` instead of training on a partial corpus.

Options that were rejected:

- **Train on the partial ZIP:** invalid subset, unknown missing classes/lesions,
  would produce a misleading "final" model.
- **Use a Kaggle mirror:** the dataset licence and provenance would be unclear,
  and Kaggle requires authentication not available here.
- **Report plausible metrics from memory or a smoke test:** fabrication; the
  smoke test is explicitly labelled invalid and writes only to
  `models/checkpoints/smoke_test.keras`.
- **Substitute a random/untrained model:** would violate the no-fake-results
  requirement and endanger users.

The application therefore shows:

> The trained model is not available. … The app will not produce placeholder
> predictions.

## 4. What is needed to finish

1. Resume the download (the downloader writes to a temporary file and can be
   re-run):
   ```bash
   python -m src.data.download --accept-cc-by-nc
   ```
2. Extract images and verify 10,015 files in `data/raw/ham10000/images/`.
3. Run real training:
   ```bash
   python scripts/train_model.py
   ```
   With ~3.7 GB RAM and no GPU, batch size 16 may be slow; reduce batch size or
   epochs only with the deviation documented.
4. Evaluate validation, inspect τ, then run the single final test evaluation:
   ```bash
   python scripts/evaluate_model.py --partitions val
   python scripts/evaluate_model.py --partitions val,test --final
   ```
5. Configure an LLM key and run `python scripts/evaluate_llm.py --live`.
6. Deploy to Streamlit Community Cloud and record the URL **only after it works**.
7. Run the user-testing protocol with real participants and fill the template.
8. Re-run the test suite; the real-model test should then pass instead of skip.

## 5. Integrity statement

No model accuracy, AUC, confusion matrix, deployment URL, API response, latency
for CNN inference, or user feedback is invented in this repository. Where a value
is unknown, the code returns "unavailable"/`null`, the UI shows an explicit
message, and the documents say "pending". The only numeric evaluation results
present are the real metadata/split statistics, the real test-suite result, the
offline validator benchmark on synthetic vectors, and the real measured timings
of components that did not need the missing model.

## 6. Submission ZIP contents

The ZIP contains source, tests, docs, fact sheets, evaluation prompts/templates
and generated metadata/EDA artefacts, but **excludes**:

- `data/raw/` (dataset and image archives),
- `models/` (no trained model exists),
- `.env` / secrets,
- large caches.

Generated EDA JSON/plots are included because they are genuine outputs from the
real metadata; generated model metrics do not exist.
