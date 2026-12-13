# Limitations

These limitations are part of the project's result, not a disclaimer added at
the end.

## Data and population

1. **Single dataset.** HAM10000 comes from specific collection sites in Austria
   and Australia. Performance on other scanners, lighting, skin tones or
   populations is not established.
2. **Skin-type documentation is incomplete.** The dataset does not provide a
   fully reliable Fitzpatrick distribution, so fairness across skin types cannot
   be quantified here.
3. **No patient identifiers.** Splitting groups by `lesion_id`, which prevents
   lesion leakage. Patient-level leakage (same person, different lesion) cannot
   be excluded.
4. **Label noise.** HAM10000 labels combine histopathology, follow-up,
   consensus and confocal confirmation; not every label is histologically
   verified.
5. **Class imbalance.** NV is 67% of images. Macro-F1 and per-class recall are
   reported, but rare-class estimates have wide uncertainty (DF test n = 17,
   VASC n = 20).

## Model

6. **Modest model performance.** The final model reached validation accuracy
   0.753, macro-F1 0.496 and MEL recall 0.145; the single held-out test
   evaluation reached accuracy 0.727, macro-F1 0.426 and MEL recall 0.094. The
   model beats the majority-class baseline (macro-F1 0.115) but does **not**
   meet the exploratory targets (macro-F1 ≥ 0.60, MEL recall ≥ 0.60). MEL recall
   is especially low, so the model must not be interpreted as a melanoma
   detector.
7. **Overfitting.** The final training epoch reached train macro-F1 0.874 while
   validation macro-F1 was 0.495. The model has limited capacity to generalise
   across lesions and classes on this CPU-constrained recipe.
8. **Softmax scores are not calibrated probabilities.** They are labelled
   "model score". A high score is not a probability of cancer and does not
   establish malignancy.
9. **Uncertainty is not OOD detection.** A top-score threshold can flag
   low-confidence in-distribution images, but it cannot reliably reject
   non-lesion or non-dermatoscopic images. The plausibility heuristic is a
   coarse screen only.
10. **Image-only input.** Age, sex, location and clinical history are not used,
   although clinicians use them.
11. **CPU-constrained training.** The intended environment has ~3 GB RAM and no
    GPU, which limits batch size, epochs and hyper-parameter search.

## LLM explanations

12. **Rule-based validation is not proof of truth.** It enforces schema, fact
    quotation, numeric grounding and banned categories, but free-text phrasing
    can still be misleading in ways the rules miss.
13. **English only.** The fact sheets and prompts are English.
14. **Fact-sheet scope.** Explanations cannot exceed the seven approved fact
    sheets; they omit much clinically relevant nuance by design.
15. **Live LLM behaviour is unevaluated.** No API credentials were available, so
    the recorded LLM benchmark uses synthetic validator vectors, not live
    generations. Live latency, cost and refusal behaviour remain unknown.
16. **Provider variability.** Different OpenAI-compatible providers may ignore
    JSON mode, truncate output or behave differently under rate limits. The
    fallback covers failures but not content differences.

## Application and evaluation

17. **No deployment.** No public URL is claimed; only local execution is
    verified.
18. **No user testing.** The protocol and blank template exist, but no
    participants were recruited and no feedback is reported.
19. **No clinical evaluation.** No dermatologist reviewed the outputs, and no
    diagnostic accuracy claim is made.
20. **Hosting/privacy dependency.** The app does not persist images, but a
    hosting platform or LLM provider may log requests under its own policy.
21. **Browser upload caveat.** Validation checks file content, but the browser
    and operating system may cache the selected file outside the app's control.

## What would be needed before any real-world use

- External multi-site validation with skin-tone stratification.
- Calibration (temperature scaling or similar) and a validated OOD detector.
- Clinician review of explanations and a regulated quality-management system.
- Prospective clinical trials and regulatory approval.
- A privacy impact assessment and documented data-retention agreements.

None of these are claimed.
