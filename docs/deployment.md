# Deployment on Streamlit Community Cloud

## Repository

- Primary GitHub repository: **https://github.com/feman1098/DermaCheck-AI**
- Mirror: **https://github.com/UmmeAiman614/DermaCheck-AI**
- Live Streamlit URL: **not deployed yet** — no URL is claimed that does not
  exist. The steps below create it.

This guide assumes the repository root contains `app.py` directly (not inside an
extra sub-folder). That is the single most important requirement: if Streamlit
cannot find `app.py` at the path you configure, the app will not render.

## 1. What is required

| Requirement | Value |
|---|---|
| Main file path | `app.py` |
| Python version | **3.12** (recommended; TensorFlow CPU wheels are available) |
| Requirements file | `requirements.txt` (repository root) |
| Streamlit config | `.streamlit/config.toml` (repository root) |
| Trained model | Included at `models/final/dermacheck_mobilenetv2.keras` (9.3 MB); optional for UI-only runs |

The interface and upload validation work **without** a model file. Real
predictions require the trained model.

## 2. Push the project to GitHub

You can use either the GitHub website or Git on the command line. The important
part is that `app.py` ends up at the **root** of the repository.

### Option A — GitHub website (no Git required)

1. Create a new **public** repository, for example `DermaCheck-AI`.
2. Extract the corrected ZIP on your computer.
3. Open the extracted folder so you can see `app.py`, `requirements.txt`,
   `src/`, etc.
4. On the repository page choose **Add file → Upload files**.
5. Drag the **contents** of the extracted folder (not the outer folder and not
   the ZIP itself) into the upload area. Make sure `app.py` is at the top level.
6. Commit the files.

### Option B — Git command line

```bash
# from the extracted project folder
git init
git add .
git commit -m "DermaCheck AI working application"
git branch -M main
git remote add origin https://github.com/feman1098/DermaCheck-AI.git
git push -u origin main
```

Do not commit `.env`, `secrets.toml`, datasets or (unless using LFS) large model
binaries. The included `.gitignore` already excludes them.

## 3. Create the Streamlit app

1. Sign in at <https://share.streamlit.io/> with the GitHub account that owns the
   repository.
2. Authorise the Streamlit GitHub app for the repository when prompted.
3. Choose **Create app** → **Deploy a public app from GitHub**.
4. Fill in:

   | Field | Value |
   |---|---|
   | Repository | `feman1098/DermaCheck-AI` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL | any available slug, e.g. `dermacheck-ai` |
   | Advanced settings → Python version | **3.12** |

5. Click **Deploy**. The first build installs `requirements.txt`, including
   TensorFlow CPU, so it can take several minutes.
6. Open the generated `https://<slug>.streamlit.app` URL.

## 4. Provide the trained model

The final model is 9,651,356 bytes (9.3 MB), which is small enough to commit
directly if your repository policy allows it. Choose one of the following.

### Option A — Startup download (recommended)

Host the model file somewhere reachable over HTTPS (for example a GitHub Release
asset) and add the URL to the app's secrets.

In **App settings → Secrets**:

```toml
DERMACHECK_MODEL_URL = "https://github.com/<owner>/<repo>/releases/download/v1.0/dermacheck_mobilenetv2.keras"
# optional but recommended
DERMACHECK_MODEL_SHA256 = "ea0c46ecc80b7447c7dcbc2910a5759c655a0519a6fc34906a96096de711f852"
```

At startup the app downloads the file into `models/final/` and reuses it for the
life of the container. If the download fails or the checksum does not match, the
app shows the model-unavailable message rather than guessing.

### Option B — Commit directly (or with Git LFS)

The 9.3 MB model is below GitHub's standard per-file limit. If your repository
policy permits binaries:

```bash
git add -f models/final/dermacheck_mobilenetv2.keras
git add models/final/class_names.json models/final/model_metadata.json
git commit -m "Add trained model and metadata"
git push
```

Because `.gitignore` excludes `*.keras` by default, force-add the file or remove
the model ignore rule for that path. Git LFS is also supported if you prefer it.

### Option C — Custom path

If the model lives elsewhere in the repository, set:

```toml
DERMACHECK_MODEL_PATH = "path/inside/repo/model.keras"
```

Paths are resolved relative to the project root unless absolute.

## 5. Optional live LLM explanations

Without these values the app uses the approved static fact-sheet explanations
and labels them as such. Add to **App settings → Secrets** to enable live,
validated LLM explanations:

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

Never commit `.env` or `secrets.toml`.

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| **Raw Python code is shown instead of the app** | You opened the GitHub file, or deployed as a static site, or the app was created without a Streamlit runtime | Open the generated `*.streamlit.app` URL (not a GitHub raw URL). Re-create the app with Main file path `app.py` on Streamlit Community Cloud. |
| **"Main module does not exist"** | `app.py` is not at the repository root | Move `app.py` to the root or set the main file path to its real location. |
| **App builds but shows model unavailable** | No model file and no `DERMACHECK_MODEL_URL` | Follow section 4. |
| **TensorFlow install fails** | Python version has no TensorFlow wheel | Set Python 3.12 in advanced settings and redeploy. |
| **Navigation or buttons do nothing** | Browser served a cached old build | Hard-refresh, then use **Manage app → Reboot**. |
| **Upload rejected** | File is not a real JPG/PNG, is > 5 MB, < 64 px, blank, or corrupted | Use a genuine dermatoscopic JPG/PNG within the limits. |

## 7. Verify after deployment

1. Home page loads with the DermaCheck AI hero section.
2. Sidebar navigation moves between **Home**, **Analyse Image**, **Results**,
   **How It Works**, **About**, **Safety & Privacy**.
3. The three safety statements are visible: educational use only, not a medical
   device, dermatoscopic skin lesion images only.
4. Upload a JPG/PNG and confirm validation feedback.
5. If a model is configured, run one analysis and confirm a result appears on
   the Results page. If no model is configured, confirm the clear
   model-unavailable message appears and no fake prediction is shown.
6. Confirm no academic or course information is visible anywhere in the app.
