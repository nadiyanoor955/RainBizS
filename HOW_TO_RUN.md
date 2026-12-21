# RainBiz - How to install, run and use (step by step)

This guide assumes you received the project as a ZIP file and have never run it before. It takes about 10 minutes (mostly the package download).

> All data in the app are **synthetic demonstration data**. That is intentional - see README.md.

---

## Step 0 - What you need
* A computer with **Windows 10/11, macOS or Linux**, about **2 GB free disk space** and an internet connection (for the install; the app itself also works offline).
* **Python 3.11 or 3.12** (3.12 recommended). Python 3.13+ may not have every package ready yet; Python 3.9/3.10 is too old.

Check whether you already have it - open a terminal (Windows: *Command Prompt* or *PowerShell*; macOS: *Terminal*) and type:

```bash
python --version        # Windows
python3 --version       # macOS / Linux
```
If it shows `Python 3.11.x` or `3.12.x`, continue. Otherwise install Python 3.12 from https://www.python.org/downloads/
(**Windows: tick "Add python.exe to PATH" on the first installer screen**, then open a *new* terminal window).

## Step 1 - Unzip
Unzip `RainBiz.zip` somewhere simple, e.g. `Documents`. You get a folder named `RainBiz` containing `app.py`, `README.md`, `pages/`, `src/`, `dataset/` and so on.

## Step 2 - Open a terminal inside the folder

| System | How |
|---|---|
| Windows | Open the `RainBiz` folder in Explorer, click the address bar, type `cmd`, press Enter |
| macOS | Right-click the `RainBiz` folder → *New Terminal at Folder* (or `cd ~/Documents/RainBiz`) |
| Linux | `cd` to the folder |

Check you are in the right place: `dir` (Windows) or `ls` (macOS/Linux) must list `app.py`.

## Step 3 - Create a virtual environment (a private package space; do this once)

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```
(PowerShell: if activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` first, or use Command Prompt.)

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```
Your prompt now starts with `(.venv)`. **Every time you open a new terminal you must activate it again** (the second line above) before running the app.

> If the folder you received already contains a `.venv` directory, delete it first - virtual environments are not portable between computers.

## Step 4 - Install the packages (once)
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```
This downloads about 600 MB and takes a few minutes. If it fails with a version problem, try the exact tested versions instead: `pip install -r requirements-lock.txt`.

*Optional* (skip it unless you want the deep ResNet-18 image encoder; +200 MB): `pip install -r requirements-optional.txt`

## Step 5 - Start the app
```bash
streamlit run app.py
```
A browser tab opens at **http://localhost:8501**. (If not, open that address yourself. If Streamlit asks for an email on first start, just press Enter.)
To stop the app press `Ctrl+C` in the terminal. To start it again later: open a terminal in the folder, activate the environment (Step 3, second command), run `streamlit run app.py`.

Port already used? `streamlit run app.py --server.port 8502`

## Step 6 - First look
The ZIP already includes a ready-made dataset, database and trained models, so the app should show data immediately. If you instead see **"No dataset found"**, either:
* click **Dataset Studio → Generate dataset** (about 1 min), then **Research & Model Evaluation → Run experiments** (about 1 min); or
* stop the app and run `python scripts/build_all.py` (about 2 min), then start the app again.

## Step 7 - How to use the app (short tour; details in `docs/USER_GUIDE.md`)
The left sidebar has 12 pages in 4 groups:

1. **Home Dashboard** - overall sales, revenue, rain effect; use the filters on top.
2. **Dataset Studio** - browse tables, data-quality checks, regenerate data, import your own CSV files.
3. **Existing Business** (Operation 1) - product performance and the weather–demand relationship.
4. **Demand Forecasting** - pick a product, 7/14/30 days, model (A/B/C, Linear Regression/Random Forest) and a weather assumption → forecast with uncertainty and accuracy.
5. **Inventory & Purchasing** - how many units to order (set budget and service level).
6. **Supplier Price Analysis** - is today's wholesale price favourable compared with history?
7. **Competitor & Market Analysis** (Operation 2) - add competitors manually or by CSV; each has source and date.
8. **New Brand Launch** - create a brand + product (with image upload), then run the feasibility assessment → *Launch Recommended / Launch with Caution / Not Recommended Under Current Assumptions*, with scenarios and charts.
9. **Multimodal Analysis Lab** - image gallery, image similarity, and upload your own umbrella picture to compare.
10. **AI Business Assistant** - ask questions in plain English (works offline; smarter with an OpenAI key, Step 8).
11. **Research & Model Evaluation** - model comparison tables/charts, cold-start experiment, research reports.
12. **Settings & Data Management** - thresholds, weather location, backup/export, reset.

Suggested 5-minute demo: Dashboard → Demand Forecasting (product SHP-01, 14 days) → Inventory & Purchasing → New Brand Launch → *Feasibility assessment* (pick NEW-01) → AI Business Assistant ("Is NEW-01 feasible?") → Research & Model Evaluation.

## Step 8 - Optional extras

### OpenAI chat assistant (optional - needs your own OpenAI API key and billing)
1. Copy `.env.example` to a new file named `.env` (same folder).
   Windows: `copy .env.example .env` - macOS/Linux: `cp .env.example .env`
2. Open `.env` in a text editor and write your key after `OPENAI_API_KEY=` (no quotes, no spaces).
3. Restart the app. The assistant page says *OpenAI assistant is active*.

**Never share your `.env` file or put it in a ZIP you send to others.** Without a key the assistant still works in offline mode.

### Live weather (Open-Meteo, free, no key)
Settings & Data Management → *Weather*: set the latitude/longitude, press *Test connection*. Then choose *Live Open-Meteo forecast* in Demand Forecasting. With no internet the app falls back to local data and tells you so.

### Use your own pictures instead of the synthetic ones
Copy your image over the file with the same name in `dataset/images/<group>/<product_id>/`, then *Multimodal Analysis Lab → Re-scan images*. Prompts for AI image tools are in `docs/IMAGE_GENERATION_PROMPTS.md`.

## Step 9 - Check everything works (optional)
```bash
python -m pytest
```
Expected: `97 passed` with the optional torch package, or about `95 passed, 2 skipped` without it - both are fine.

## Troubleshooting

| Problem | Solution |
|---|---|
| `python` / `pip` / `streamlit` "is not recognized" or "command not found" | Python is not on PATH (reinstall with "Add to PATH") or the environment is not activated (Step 3, second command). `python -m streamlit run app.py` also works. |
| `ModuleNotFoundError: No module named ...` | Environment not activated, or Step 4 did not finish - repeat Step 4. |
| `pip install` fails building a package | You probably have Python 3.13+ or 3.9/3.10. Install Python 3.12 and redo Steps 3-4 in a fresh `.venv`. |
| The page shows "No dataset found" | Step 6. |
| "Forecasting models have not been trained" / "different dataset version" | *Research & Model Evaluation → Run experiments*. |
| `database is locked` | Only run one copy of the app at a time; close other terminals running it. |
| Browser shows an old page | Press `R` in the app or refresh; if needed stop with Ctrl+C and restart. |
| Assistant says "offline mode" | No/invalid key in `.env` (Step 8) or you did not restart. |
| Want to start completely fresh | Stop the app, delete `rainbiz.db*`, the `models/*.joblib` files and `dataset/processed/*.npz`, then `python scripts/build_all.py`. |

## Where to read more
`README.md` (overview, results, design decisions) · `docs/USER_GUIDE.md` (every page) · `docs/DATABASE_SCHEMA.md` · `docs/IMAGE_GENERATION_PROMPTS.md` · `research/*.md` (methodology, results, limitations).
