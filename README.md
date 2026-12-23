---
title: Paris 2024 Olympics Analytics & ML
emoji: 🏅
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
---

# Paris 2024 Olympic Summer Games — Analytics & ML

An end-to-end interactive **Gradio + Plotly** analytics dashboard, **Machine Learning** inference interface, and **Weights & Biases (W&B)** MLOps pipeline built on the Kaggle *Paris 2024 Olympic Summer Games* dataset (`piterfm/paris-2024-olympic-summer-games`).

## Features

- **Global Filtering**: Shared top-bar filters for **NOC (Country Code)**, **Sport / Discipline**, and **Medal Type** propagated across all analytic tabs.
- **Descriptive Analytics Dashboard (Gradio + Plotly)**:
  - **Overview**: Executive KPIs (total medals, G/S/B breakdown, athletes, active NOCs, medal sports), medal-type donut chart, and Top 10 NOCs stacked bar chart.
  - **Global Analysis**: Filter-aware scaffold for world choropleth, sport/NOC hierarchy (sunburst/treemap), and grouped comparison bars.
  - **Athletes**: Filter-aware scaffold for athlete profile cards, age violin/box plots, and gender distribution.
  - **Competition**: Filter-aware scaffold for schedule timeline/Gantt and venue map.
- **AI Prediction Tab**: Interactive inference UI returning prediction, confidence score, feature explanation, and user feedback capture.
- **MLOps with Weights & Biases**: Experiment tracking, dataset & model artifact logging (`src/ml/train.py`), Bayesian hyperparameter sweep config (`src/ml/sweep.py`), and fail-safe live inference logging (`src/monitoring/wandb_logger.py`).

## Architecture

```text
paris2024-olympics-ml/
├── app.py                      # Gradio entry point (HF Spaces compatible)
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
├── data/
│   ├── raw/                    # Kaggle CSVs (gitignored)
│   └── processed/              # Processed snapshots & fallback logs
├── scripts/
│   └── download_data.py        # Kaggle dataset downloader
├── src/
│   ├── data_loader.py          # Cached CSV loaders & cleaning helpers
│   ├── filters.py              # Global filter state & DataFrame filtering
│   ├── tabs/
│   │   ├── overview.py         # KPIs, donut chart, Top 10 NOC bar chart
│   │   ├── global_analysis.py  # Choropleth, hierarchy, grouped bars
│   │   ├── athletes.py         # Profile card, age distribution, gender split
│   │   ├── competition.py      # Schedule timeline/Gantt, venue map
│   │   └── ml_tab.py           # Interactive inference UI
│   ├── ml/
│   │   ├── config.py           # Generic ML problem definition
│   │   ├── features.py         # Feature engineering utilities
│   │   ├── train.py            # Training pipeline with W&B tracking
│   │   ├── sweep.py            # W&B sweep registration
│   │   └── predict.py          # Prediction + confidence + explanation
│   └── monitoring/
│       └── wandb_logger.py     # Fail-safe W&B + local JSONL query logger
├── notebooks/                  # Exploratory data analysis
├── models/                     # Trained model artifacts (gitignored)
├── tests/
│   └── test_smoke.py           # Smoke tests for loaders, filters, tabs, ML & logger
└── docs/
    ├── data_dictionary.md      # Inspected CSV schemas and join keys
    └── decisions.md            # Proposed KPI definitions and unresolved questions
```

## Setup (Windows PowerShell)

1. **Clone the repository and enter the project directory:**
   ```powershell
   git clone <YOUR_GITHUB_REPO_URL>
   cd paris2024-olympics-ml
   ```

2. **Create and activate the virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
   ```powershell
   Copy-Item .env.example .env
   ```
   Required variables in `.env`:
   - `KAGGLE_API_TOKEN`
   - `WANDB_API_KEY`
   - `WANDB_ENTITY`
   - `WANDB_PROJECT`

4. **Download the dataset from Kaggle:**
   ```powershell
   python scripts/download_data.py
   ```

## How to Run

Start the Gradio web application locally:
```powershell
python app.py
```

Run the smoke test suite:
```powershell
pytest -v
```

## Data Exploration

The `notebooks/` directory contains the Stage 1 exploratory data analysis notebooks (using the `seds-project` kernel). Run them in order:

1. `notebooks/01_data_overview.ipynb` — Inventory all 13 raw CSVs, shapes, dtypes, memory usage, and sample rows.
2. `notebooks/02_data_quality.ipynb` — Audit missing values (`missingno` + Plotly), duplicates, mixed types, date ranges, numeric outliers, and text consistency.
3. `notebooks/03_keys_and_relationships.ipynb` — Detect primary/foreign keys, test join match rates/orphans, and map the schema diagram.
4. `notebooks/04_first_exploration.ipynb` — Explore headline counts, 9 Plotly charts, 5 data-backed facts, and candidate ML questions.

To launch Jupyter or execute all notebooks non-interactively from a fresh kernel:
```powershell
.\.venv\Scripts\jupyter.exe lab
# or execute top-to-bottom:
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=seds-project notebooks\01_data_overview.ipynb
```

## How to Train

Run the training pipeline (logs config, metrics, dataset artifact, and model artifact to W&B):
```powershell
python -m src.ml.train
```

## How to Launch a W&B Sweep

Register the sweep defined in `src/ml/sweep.py` and start an agent:
```powershell
python -m src.ml.sweep
wandb agent <ENTITY>/<PROJECT>/<SWEEP_ID>
```

## Hugging Face Spaces Deployment

1. Create a new **Gradio** Space on Hugging Face (`sdk: gradio`).
2. Add your secrets in **Space Settings → Variables and secrets** (e.g., `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`, and `KAGGLE_API_TOKEN` if fetching data at startup; never commit `.env`).
3. Ensure the dataset CSVs are available (either downloaded at startup when `data/raw/` is empty or stored via HF Dataset/Space storage).
4. Push the `main` branch to the Hugging Face Space Git remote:
   ```powershell
   git remote add hf https://huggingface.co/spaces/<HF_USER>/<SPACE_NAME>
   git push hf main
   ```

## Contribution Rules & Ownership

- **Branches**:
  - `main`: stable, deployable branch (protected; merge only via reviewed PRs).
  - `dev`: integration branch for active development.
  - Feature branches: `feat/<topic>` or `fix/<topic>` branched from `dev`.
- **Commits**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`). Never commit `.env`, `data/raw/`, `models/`, or `wandb/`.
- **Pull Requests**: Every PR into `dev` or `main` must pass `pytest` and launch cleanly via `python app.py`.
- **Module Ownership (Suggested Split)**:
  - **Member 1**: `src/data_loader.py`, `src/filters.py`, `src/tabs/overview.py`, `app.py`
  - **Member 2**: `src/tabs/global_analysis.py`, `src/tabs/competition.py`
  - **Member 3**: `src/tabs/athletes.py`, `notebooks/` (EDA)
  - **Member 4**: `src/ml/*`, `src/tabs/ml_tab.py`, `src/monitoring/wandb_logger.py`

## Team Members

- **Member 1** — *Role / GitHub handle (placeholder)*
- **Member 2** — *Role / GitHub handle (placeholder)*
- **Member 3** — *Role / GitHub handle (placeholder)*
- **Member 4** — *Role / GitHub handle (placeholder)*

## Screenshots

- *Overview Tab* — `[Placeholder: docs/screenshots/overview.png]`
- *Global Analysis Tab* — `[Placeholder: docs/screenshots/global_analysis.png]`
- *Athletes & Competition Tabs* — `[Placeholder: docs/screenshots/athletes_competition.png]`
- *AI Prediction & W&B Dashboard* — `[Placeholder: docs/screenshots/ml_wandb.png]`
