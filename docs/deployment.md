# Deployment

## Current status

- Primary GitHub repository: **https://github.com/feman1098/DermaCheck-AI**
- Mirror: **https://github.com/UmmeAiman614/DermaCheck-AI**
- Streamlit Community Cloud: **not deployed**. Creating an app on Community
  Cloud requires an interactive login to the Streamlit workspace and the
  Streamlit GitHub App; no account session or API token is available in the
  build environment. No URL is claimed that does not exist.
- The app is known to start locally (`streamlit run app.py`) and all six pages
  render without exceptions.
- The repository does **not** contain a trained model. A deployed instance will
  show the explicit "trained model is not available" message on the Analyse
  page instead of producing predictions.

## Deploy on Streamlit Community Cloud (about 2 minutes)

1. Sign in at <https://share.streamlit.io/> with the GitHub account
   `feman1098` (the primary repository owner).
2. Authorise the Streamlit GitHub app for the `DermaCheck-AI` repository when
   prompted.
3. In the workspace, choose **Create app** and select **Deploy a public app from
   GitHub**.
4. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `feman1098/DermaCheck-AI` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL | `dermacheck-ai` (or any available slug) |
   | Advanced settings → Python version | 3.13 (or the platform default) |

5. Click **Deploy**. The first build installs `requirements.txt`, including
   `tensorflow-cpu`, so it can take several minutes.
6. After the build, open the generated `https://<slug>.streamlit.app` URL and
   check the Home, Analyse, About, How It Works and Safety & Privacy pages.
7. Copy the real URL into `README.md` and `DEVELOPMENT_STATUS.md` only after it
   loads successfully.

## Optional secrets

Live LLM explanations require the values from `.env.example`. In Streamlit
Community Cloud open **App settings → Secrets** and add:

```toml
LLM_PROVIDER = "openai-compatible"
LLM_API_KEY = "..."
LLM_MODEL = "..."
LLM_BASE_URL = "https://api.openai.com/v1"
LLM_TIMEOUT_SECONDS = "6"
LLM_MAX_OUTPUT_TOKENS = "700"
LLM_TEMPERATURE = "0.0"
LLM_MAX_RETRIES = "1"
```

Without these, the deployed app uses the approved static fact-sheet fallback.
Never commit `.env` or `secrets.toml`.

## Model artefact

Streamlit Community Cloud cannot pull a model that is not in the repository.
After training locally:

```bash
python scripts/train_model.py
python scripts/evaluate_model.py --partitions val
python scripts/evaluate_model.py --partitions val,test --final
```

Then either:

- store `models/final/dermacheck_mobilenetv2.keras` with Git LFS and point
  `DERMACHECK_MODEL_PATH` at it, or
- host the model externally and download it at startup into
  `models/final/`.

The current `.gitignore` excludes `*.keras`, so LFS or external hosting is
required. Do not deploy a smoke-test model as the final model.

## Local demo

```bash
streamlit run app.py
```

This is the verified fallback while Community Cloud login is pending.
