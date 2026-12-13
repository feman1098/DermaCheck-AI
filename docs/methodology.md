# Methodology

## 1. Dataset

HAM10000 (Harvard Dataverse, DOI 10.7910/DVN/DBW86T, version 4.0) contains
10,015 dermatoscopic images from 7,470 lesions across seven diagnostic
categories. The record's terms are CC BY-NC 4.0; use is limited to
non-commercial purposes with attribution. The metadata file used here has
10,015 rows and the expected seven `dx` codes; no rows were dropped during
cleaning (0 duplicate image IDs, 0 unknown diagnoses, 0 missing lesion IDs).

| Category | Images | Lesions |
|---|---|---|
| AKIEC | 327 | 228 |
| BCC | 514 | 327 |
| BKL | 1,099 | 727 |
| DF | 115 | 73 |
| MEL | 1,113 | 614 |
| NV | 6,705 | 5,403 |
| VASC | 142 | 98 |

The severe imbalance (NV 67% of images) motivates class-weighted loss and
macro-F1 reporting. Exact generated values are in
`evaluation/results/eda_summary.json` and `docs/eda_findings.md`.

## 2. Splitting: lesion-grouped, stratified, two stage

Random image-level splitting leaks lesions because 2,545 lesions contribute
more than one image (mean 1.341, max 6). The protocol is:

1. `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` over all
   10,015 images grouped by `lesion_id`, stratified by label. Fold 0 becomes
   **test** (~1/7).
2. On the remaining 6/7, `StratifiedGroupKFold(n_splits=6, shuffle=True,
   random_state=42)`. Fold 0 becomes **validation** (~1/6 of the remainder).
3. The rest is **training**.

Result: 7,153 train / 1,431 validation / 1,431 test images; 5,336 / 1,067 /
1,067 lesions. `assert_no_lesion_overlap` verifies zero intersection of
`lesion_id` sets, and every image appears exactly once. All seven classes are
present in every partition. Patient identifiers are not published, so
patient-level leakage cannot be excluded; this is stated in the limitations.

The split is produced once and frozen in `data/splits/split_manifest.csv`.
Training and evaluation read that manifest rather than re-splitting.

## 3. Preprocessing and augmentation

- Decode with Pillow, convert to RGB (handles RGBA/grayscale), resize to
  224×224 bilinear.
- Apply `keras.applications.mobilenet_v2.preprocess_input`, which scales pixels
  to [-1, 1]. The same function is used in training, evaluation and the app.
- Training-only augmentation: random horizontal and vertical flip, rotation
  ±0.05 (≈±18°), brightness ±0.08. Validation/test are deterministic.
- A stronger augmentation option (zoom, translation, contrast and larger
  rotation) is available through `build_augmentation(strength="strong")` for
  experiments, but the final model used the standard pipeline above.
- No augmentation of the minority classes beyond the class-weighted loss.

## 4. Model and training

- Base: MobileNetV2 with ImageNet weights, initially frozen.
- Head: GlobalAveragePooling2D → Dropout(0.3) → Dense(7, softmax). No extra
  dense layer by default, which keeps the parameter count and overfitting risk
  low for a 3 GB CPU environment.
- Loss: categorical cross-entropy with label smoothing 0.05 and softened class
  weights computed from the training partition only. The weight power 0.5
  reduces the risk of collapse onto a single rare class.
- **Run 1 (baseline recipe):** two-stage training with balanced class weights.
  Best validation macro-F1 0.3563; MEL recall 0.0.
- **Run 2:** stage 1 head only (Adam 1e-3, 10 epochs), then stage 2 unfreezing
  the top 20 base layers (13 trainable after BatchNorm exclusion, Adam 2e-5,
  8 epochs). Best validation macro-F1 0.4241.
- **Final warm-start:** from the run-2 model, unfreeze the top 20 base layers,
  Adam 1e-5, standard augmentation, batch 8, up to 10 epochs. Early stopping
  selected epoch 5 with validation macro-F1 **0.4961**.
- Callbacks: model checkpoint on `val_macro_f1`, early stopping (patience 4),
  reduce-LR on plateau (patience 2), `TerminateOnNaN`.
- Determinism: Python/NumPy/TF seeds fixed at 42; CPU execution. Full
  bit-for-bit reproducibility is not guaranteed by TensorFlow, so the run record
  stores versions and configuration.
- A majority-class baseline is evaluated on validation and test for context.

Smoke-test mode uses one epoch, 8 images per class and writes only
`models/checkpoints/smoke_test.keras`. It is never reported as a performance
result.

## 5. Evaluation

- Metrics: accuracy, macro precision/recall/F1, per-class precision/recall/F1,
  one-vs-rest ROC-AUC where defined, top-3 accuracy, confusion matrix.
- Model selection and threshold selection use **validation only**.
- The test partition is evaluated once after freezing. A marker file
  (`evaluation/results/test_evaluation_record.json`) blocks accidental re-runs;
  `--force` requires a documented reason.
- Training curves, confusion matrices and classification reports are written
  under `evaluation/`.

## 6. Uncertainty threshold τ

The rule was fixed before looking at validation results:

1. Candidate thresholds are the observed validation top-softmax scores.
2. Keep candidates with coverage ≥ 0.85 and selective error ≤ 0.25.
3. Choose the highest eligible τ (lowest error); tie-break on coverage.
4. If no candidate satisfies both, choose the candidate with coverage ≥ 0.85
   that minimises error and record `constraint_met = false`. The window is not
   silently relaxed.
5. If no threshold is available at all, use τ = 0.50 and label it
   `untuned default` in the UI and reports.

Coverage = fraction of validation images with top score ≥ τ. Selective error =
error rate among covered images. Test uncertainty frequency is reported after
the test evaluation, never used to tune τ.

## 7. LLM explanation protocol

**Inputs.** Category code/name, model score (4 decimals) and the approved fact
sheet. No image, filename, metadata or free-form user text.

**Prompt.** Version `dermacheck-explain-v1.0.0`, temperature 0, JSON mode where
supported, 6 s timeout, 700 max output tokens, one retry.

**Required schema.**

```json
{
  "summary": "string",
  "key_facts": [
    {"fact_id": "F1", "text": "verbatim approved fact text"}
  ],
  "limits": "string",
  "see_a_professional": "string"
}
```

Exactly these four keys; 2–4 key facts; each `fact_id` must exist in the
category's fact sheet and `text` must match the approved text after case/
whitespace/terminal-punctuation normalisation.

**Rejection rules.**

- malformed JSON / wrong types / missing or extra keys;
- unknown fact ID, paraphrased or invented fact text;
- numbers in narrative fields not present in the fact sheet (the model score is
  allowed in its documented forms);
- diagnostic phrasing ("you have …", "this confirms …", "your lesion is …");
- treatment, prescription, dosage, procedure or drug names not in the sheet;
- URLs;
- missing educational limitation or professional-assessment reminder;
- raw response over 8,000 characters.

**Fallback.** A rejected response is logged with error codes but never shown.
After one retry the static approved explanation is rendered and labelled
"Approved fact sheet · static fallback". Without an API key the static path is
used immediately.

**Residual risk.** Rule-based validation cannot prove that arbitrary free text
is true. Grounding constraints and the static fallback reduce, but do not
eliminate, this risk. Live LLM evaluation is pending because no credentials were
available.

## 8. Reproducibility record

- `config/model_config.json` records the architecture and hyper-parameters.
- Training writes a run record with TensorFlow version, seeds, dataset sizes,
  class weights, history file paths and checkpoint paths.
- Evaluation writes JSON, CSV classification reports and PNG figures.
- The LLM report records prompt version, output-schema version and a fact-sheet
  hash, so a changed fact sheet invalidates earlier comparisons.
