# Development status

**Last updated:** 2026-12-13 (UTC)
**Authoritative for what is done, what is not, and why.**

This file exists so that no reader has to guess whether a number or URL in the
repository is real. If an item is not listed as completed with evidence, it was
not done.

---

## 1. Summary

| Area | Status | Evidence |
|---|---|---|
| Repository structure and configuration | ✅ Complete | `config/config.py`, `requirements.txt`, `.env.example`, `.gitignore` |
| Dataset download and licence record | ✅ Complete | HAM10000 images and metadata downloaded from Harvard Dataverse; 10,015 images verified |
| Metadata cleaning | ✅ Complete | 10,015 rows retained, 0 unknown labels, 7,470 lesions |
| Lesion-grouped split | ✅ Complete and verified | 7,153 / 1,431 / 1,431 images; `lesion_overlap: 0` |
| EDA | ✅ Complete on real metadata | `evaluation/results/eda_summary.json`, `evaluation/plots/*.png`, `docs/eda_findings.md` |
| MobileNetV2 architecture/training code | ✅ Complete | `src/model/architecture.py`, `src/model/train.py`, `scripts/finetune_from_checkpoint.py` |
| Real model training | ✅ Complete | Warm-start final model at `models/final/dermacheck_mobilenetv2.keras` |
| Model evaluation / metrics | ✅ Complete | Validation and one recorded test evaluation in `evaluation/results/evaluation.json` |
| Uncertainty implementation | ✅ Complete | τ = 0.6167 selected on validation; coverage 0.8505, selective error 0.1824 |
| Streamlit application | ✅ Complete with real model | `app.py`, `src/app/*`; real inference verified; missing-model state still handled |
| LLM provider, prompts, validator, fallback | ✅ Complete | `src/llm/*`; fallback validates for all 7 categories |
| Offline LLM guard benchmark | ✅ Complete | 21/21 decisions correct; 14/14 expected error codes |
| Live LLM evaluation | ❌ Not run | No API credentials available |
| Automated tests | ✅ Passing | `103 passed, 0 skipped` in the final environment |
| Latency measurement | ✅ Complete for upload, fallback and CNN inference | `evaluation/performance_results/latency_report.json` |
| User testing | ❌ Not conducted | Blank protocol/template at `evaluation/user_testing_template.md` |
| Deployment | ⚠️ GitHub repo exists; Streamlit app not created | Primary: github.com/feman1098/DermaCheck-AI (mirror: github.com/UmmeAiman614/DermaCheck-AI). No live URL claimed; see `docs/deployment.md` |
| Documentation | ✅ Complete and updated with real results | README, architecture, methodology, testing, limitations, responsible AI, report |

---

## 2. Final model and results

The final model is a MobileNetV2 transfer-learning classifier trained on the
lesion-grouped HAM10000 split. The best result came from warm-start fine-tuning
of the run-2 model (13 trainable base layers, standard augmentation, learning
rate 1e-5, best epoch 5 of 8 completed epochs).

| Metric | Validation | Held-out test |
|---|---:|---:|
| Accuracy | 0.7533 | 0.7275 |
| Macro-F1 | 0.4961 | 0.4261 |
| Weighted-F1 | 0.6971 | 0.6584 |
| Top-3 accuracy | 0.9427 | 0.9378 |
| MEL recall | 0.1447 | 0.0943 |
| Majority-class baseline macro-F1 | 0.1146 | 0.1146 |

Per-class test recall: AKIEC 0.174, BCC 0.311, BKL 0.166, DF 0.294, MEL 0.094,
NV 0.991, VASC 0.750. The model is therefore useful as an educational
demonstrator, but it is **not** a reliable melanoma detector and does **not**
meet the original exploratory targets (macro-F1 ≥ 0.60, MEL recall ≥ 0.60).

The single protected test evaluation is recorded in
`evaluation/results/test_evaluation_record.json`. No further test tuning is
permitted. Validation was used for checkpoint and threshold selection; the test
partition was not used during training or tuning.

### Training progression

| Run | Configuration | Best validation macro-F1 |
|---|---|---:|
| Run 1 | Two-stage, balanced class weights | 0.3563 |
| Run 2 | Two-stage, class-weight power 0.5, label smoothing 0.05 | 0.4241 |
| Final | Warm-start from run 2, 13 trainable base layers, LR 1e-5 | **0.4961** |

Run 1 collapsed rare predictions onto AKIEC (MEL recall 0.0). Run 2 improved
calibration and MEL recall. Warm-start fine-tuning produced the most balanced
per-class behaviour and the best validation/test macro-F1. Training remains
CPU-bound and overfits: the final epoch had train macro-F1 0.874 vs validation
macro-F1 0.495.

### Artifact integrity

- Model: `models/final/dermacheck_mobilenetv2.keras`
- Size: 9,651,356 bytes (9.3 MB)
- SHA-256: `ea0c46ecc80b7447c7dcbc2910a5759c655a0519a6fc34906a96096de711f852`
- Metadata: `models/final/model_metadata.json`
- Class names/order: `models/final/class_names.json`

---

## 3. Dataset and split

- Licence verified: Harvard Dataverse, DOI `10.7910/DVN/DBW86T`, **CC BY-NC 4.0**.
- `HAM10000_metadata.tab` downloaded (10,015 rows + header).
- Both image archives downloaded, checksum-verified and extracted.
- `data/raw/ham10000/images/` contains **10,015** JPEG images.
- Cleaning produced `data/processed/metadata_clean.csv` with 10,015 rows,
  7,470 lesions and all seven classes.
- Images are 600×450 RGB JPEGs; 0 missing and 0 unreadable.
- Exact duplicates: 2 groups / 2 extra files, all within the same split;
  0 cross-split duplicate groups.

| Partition | Images | Lesions | % images |
|---|---:|---:|---:|
| Train | 7,153 | 5,336 | 71.42 |
| Validation | 1,431 | 1,067 | 14.29 |
| Test | 1,431 | 1,067 | 14.29 |

- `lesion_overlap = 0`
- `images_assigned_once = true`
- all 7 classes present in every partition
- patient-level leakage possible because patient IDs are unavailable (stated).

---

## 4. Uncertainty and selective prediction

The threshold was selected on validation only, using the pre-registered rule:
highest τ with coverage ≥ 0.85 and selective error ≤ 0.25, otherwise the lowest
error among τ values with coverage ≥ 0.85.

| Quantity | Validation | Test (at τ = 0.6167) |
|---|---:|---:|
| τ | 0.6167 | 0.6167 |
| Coverage | 0.8505 | 0.8519 |
| Selective error among covered | 0.1824 | 0.2002 |
| Uncertain fraction | 0.1495 | 0.1481 |

The validation constraint is met. This is a validation-selected operating point,
not a guarantee of safety or out-of-distribution detection.

---

## 5. Application verification

The application was started with `streamlit run app.py` and checked:

- The entry point renders the designed interface (not raw Python source).
- All six pages render: Home, Analyse Image, Results, How It Works, About,
  Safety & Privacy.
- Sidebar navigation and the Home/Results buttons move to the correct page.
- The required safety statements are visible: **educational use only**, **not a
  medical device**, **only dermatoscopic skin lesion images are supported**.
- The missing-model state shows a clear, user-friendly message and does not
  produce a prediction.
- With the final model present, `DermaCheckPredictor` loaded it and returned a
  real prediction using the validation-selected τ (`tau_source = validated`).
- No academic or course information is displayed anywhere in the interface.

---

## 6. Explanations and LLM status

- All seven fact sheets parse and version consistently.
- Static fallback passes the production validator for every category.
- Offline guard benchmark (`scripts/evaluate_llm.py`): 21 cases, 7 accept / 14
  reject, **21/21 decisions correct**, **14/14 expected error codes present**.
- This is a validator benchmark on synthetic candidate outputs, **not** live LLM
  output. The report file says so in its `mode` and `note` fields.
- Live LLM evaluation remains pending because no API credentials were provided.
  Live latency, cost and refusal behaviour are therefore unknown.

---

## 7. Timing

Measured with `scripts/performance_test.py --runs 10` on 12 CPU cores:

| Stage | Median | p95 |
|---|---:|---:|
| Upload validation + decode | 46.7 ms | 53.0 ms |
| Static explanation fallback | 0.9 ms | 2.9 ms |
| CNN inference | 85.4 ms | 1253.8 ms |

The CNN p95 includes a cold-start outlier; the median is the more representative
steady-state value. These are engineering timings on synthetic images, not
clinical performance.

---

## 8. Tests

```
103 passed, 0 skipped
```

The final environment includes TensorFlow and the trained model, so the
previously skipped model tests now run. The full suite covers upload validation,
grouped splitting, real CNN output shape/save-load, real-model smoke inference,
uncertainty, LLM validation/fallback, privacy, provider failures, model
download, and Streamlit navigation.

---

## 9. What remains pending

1. **Live LLM evaluation** — requires provider credentials; no live API result is
   claimed.
2. **Public deployment URL** — the app is runnable locally and prepared for
   Streamlit Community Cloud, but no URL is claimed.
3. **User testing** — protocol/template exists; no participants were recruited.
4. **Clinical validation** — no dermatologist review, no clinical trial and no
   regulatory approval.
5. **Model improvement** — MEL recall and macro-F1 remain below the exploratory
   targets. Further work could use stronger lesion-aware augmentation, balanced
   sampling, calibration, or a larger model, but none of those results are
   claimed here.

---

## 10. Integrity statement

No model accuracy, AUC, confusion matrix, deployment URL, API response, user
feedback or clinical claim is invented in this repository. The reported metrics
come from `scripts/evaluate_model.py` and the recorded artefacts. Where a value
is unknown, the code returns "unavailable"/`null`, the UI shows an explicit
message, and the documents say "pending". The model is an educational
demonstrator, not a medical device.
