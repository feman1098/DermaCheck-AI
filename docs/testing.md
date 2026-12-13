# Testing

## 1. How to run

```bash
python scripts/run_tests.py           # full suite
python scripts/run_tests.py -k llm    # subset
python -m pytest tests -q             # equivalent
```

The suite needs no network, API keys or trained model. Tests that require a
trained model skip cleanly when it is absent.

## 2. Recorded result (final build)

```
103 passed, 0 skipped
```

The final environment includes TensorFlow and the trained model at
`models/final/dermacheck_mobilenetv2.keras`, so the real-model tests run instead
of skipping. The suite includes a real CNN output-shape/save-load test and a
real-model inference smoke test.

## 3. Interface verification

`tests/test_ui_navigation.py` uses Streamlit's `AppTest` harness and verifies:

- the app renders without exceptions;
- all six pages are present and render: Home, Analyse Image, Results,
  How It Works, About, Safety & Privacy;
- the Home buttons navigate correctly;
- the Results page renders a result and its buttons navigate correctly;
- the three mandatory safety statements are visible;
- no academic/course strings are displayed on any page.

The server was also started with `streamlit run app.py`: the health endpoint
returned `ok` and the browser shell was served, confirming a Streamlit runtime
rather than raw Python source.

## 4. Requirement-to-test map

| Requirement | Test file | Representative tests |
|---|---|---|
| Upload JPG/PNG ≤ 5 MB | `test_image_validation.py` | valid JPEG/PNG, ten valid images, oversized file, unsupported extension/MIME |
| Six validation cases | `test_image_validation.py` | empty, extension, size, corrupt, too small, blank; plus wrong signature and truncated PNG |
| Seven-class consistency | `test_preprocessing.py`, `test_llm_validation.py` | distribution covers all labels; seven fact sheets match `LABEL_ORDER` |
| Grouped split, no leakage | `test_splitting.py` | lesion-disjoint split, reproducible, rare classes present, injected leak raises |
| Real CNN prediction | `test_model.py`, `test_integration.py` | output shape/softmax, save/load, real-model smoke test (skip if absent) |
| Uncertainty handling | `test_uncertainty.py`, `test_integration.py` | τ selection window, untuned default, uncertain result has no explanation |
| Strict LLM validation | `test_llm_validation.py`, `test_fallback.py` | malformed JSON, unknown fact, paraphrase, unsupported number, diagnosis/treatment rejection, retry then fallback |
| Privacy | `test_privacy.py`, `test_integration.py` | no image data in prompts, filename scrubbing, session clearing, disabled debug encoder |
| Prompt/provider behaviour | `test_provider.py` | success parsing, timeout, 429, 5xx, JSON-mode fallback, text-only guard |
| End-to-end pipeline | `test_integration.py` | confident → explanation, uncertain → abstain, no image leakage, missing model error |
| Model download helper | `test_model_download.py` | no-URL path, bad extension, valid download, HTML-page rejection |
| Interface and navigation | `test_ui_navigation.py` | all pages, Home/Results buttons, safety text, no academic text |

## 5. Test design notes

- **No fabricated model.** Pipeline tests use a clearly named `FakePredictor`
  that returns controlled probabilities. The only real-model test skips when the
  artefact is absent.
- **No real API calls.** `FakeSession` returns canned HTTP responses, including
  timeout, 429, 500 and JSON-mode rejection. This tests the client contract, not
  a provider's content.
- **Static fallback is validated.** Every category's fallback is passed through
  the same validator used in production; a fact-sheet regression fails tests.
- **Privacy is asserted structurally.** `assert_no_image_data` inspects the full
  prompt payload for bytes, data URLs and `.jpg/.png` references.
- **Leakage test injects a fault.** The split test deliberately moves one image
  of a lesion into another partition and asserts the leakage check raises.

## 6. Coverage gaps (known and intentional)

- No live LLM provider test (no credentials). Offline guard benchmark:
  `scripts/evaluate_llm.py` → 21/21 decisions correct on synthetic vectors.
- Real inference is tested with the trained model, but the model's accuracy is
  modest (validation macro-F1 0.496; test macro-F1 0.426; test MEL recall 0.094).
- No clinical validation, no user study, no production-URL test.
- No claim of clinical or diagnostic performance.

## 7. What could not be tested here

- **Real model inference** — the archive contains no `.keras`/`.h5` model.
- **Live LLM explanations** — no API credentials were provided.
- **Deployed Streamlit Community Cloud instance** — deployment requires the
  owner's GitHub and Streamlit accounts.

These are limitations of the inputs, not silent failures. The app shows clear
messages rather than inventing results.
