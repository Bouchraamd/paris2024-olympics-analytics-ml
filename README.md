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
  - **Overview**: 5 KPIs (`Total Athletes`, `Countries`, `Sports`, `Events`, `Medals` with transparent `INA` note), medal-type donut chart, and Gold-first Top 10 NOCs stacked bar chart.
  - **Global Analysis**: Interactive ISO-3 world choropleth (with metric selector & zero-medal NOCs), Continental grouped bar comparison, Top-12 country side-by-side grouped Gold/Silver/Bronze chart, `Continent → Country → Sport` treemap, Sport × Gender breakdown, explicit `AIN`/`EOR`/`KOS` unmapped handling, the **Head-to-Head NOC "Sports DNA" & Conformal Surprise Index** (5-axis delegation radar, OOF over/under-performer & efficiency leaderboards, 206-NOC league table), and **Unsupervised KMeans + 2D PCA NOC Strategy Clusters** (`k = 3–5`, `91.5%` 2D PCA variance explained).
  - **Athletes**: Name/code search (keyed by unique `code`), gender & alternate-athlete filters, initials-avatar profile card (explicit missing height/weight handling, `current=False` badge, `medallists.csv` records with `is_medallist=False` labeling), age violin+box plot, and gender-by-sport distribution.
  - **Competition**: Daily sessions & medals timelines, session Gantt (`px.timeline`), date/venue/cancelled/ceremony filters, preliminary UTC schedule view, verified Paris/France/Tahiti venue map with unmapped fallback, and **Path to the Podium** tournament stage-depth analytics computed across all `45` sport-specific `data/raw/results/*.csv` files (`21,316` rows, quarantined from pre-Games ML).
- **AI Prediction Tab**: Interactive `NOC × Sport` delegation medal probability classifier (`DummyClassifier`, regularized `LogisticRegression` selected on 5-fold country-grouped CV PR-AUC, calibrated `HistGradientBoostingClassifier`) using `10` leak-free pre-Games features (including `sport_n_events` from `events.csv`), paired with a count regressor (`DummyRegressor`, `PoissonRegressor`, `HistGradientBoostingRegressor(loss="poisson")` selected on 5-fold country-grouped CV Poisson deviance, two-stage `HurdlePoissonRegressor`) estimating expected medal count (`n_medals`). Outputs include **cross-fold epistemic probability ranges**, **80% Mondrian split-conformal prediction intervals**, **delegation-size (`n_athletes`) sensitivity curves**, local log-odds / TreeSHAP factor charts, **OOF subgroup slice audits** (continent & sport medal pool), and **OOF overperformer/underperformer residual tables**. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).
- **MLOps with Weights & Biases**: Reproducible country-grouped experiment tracking and dataset/model artifact logging (`src/ml/train.py`, `src/ml/regression.py`), per-family bounded sweep configs (`src/ml/sweep.py`), and fail-safe live inference logging (`src/monitoring/wandb_logger.py`).

## Architecture

```text
paris2024-olympics-analytics-ml/
├── app.py                      # Gradio entry point (Render & HF Spaces compatible)
├── assets/                     # Editorial SVG banner, medal icons, and tab badges
├── requirements.txt
├── requirements-render.txt     # Slim deployment dependencies for Render
├── README.md
├── .gitignore
├── .env.example
├── data/
│   ├── raw/                    # 13 Kaggle core CSVs + results/ (45 sport CSVs, gitignored)
│   ├── processed/              # Processed snapshots & fallback logs
│   └── reference/              # Static verified NOC->ISO3/continent & venue coordinate CSVs
├── scripts/
│   ├── download_data.py        # Kaggle dataset downloader
│   └── generate_report.py      # Generates docs/Paris2024_SEDS_Technical_Report.pdf
├── src/
│   ├── data_loader.py          # Cached CSV loaders & cleaning helpers
│   ├── filters.py              # Global filter state & DataFrame filtering
│   ├── tabs/
│   │   ├── overview.py         # 5 KPIs, donut chart, Gold-first Top 10 bar chart
│   │   ├── global_analysis.py  # Choropleth, continent/country bars, treemap, Sports DNA & KMeans PCA clusters
│   │   ├── athletes.py         # Search, profile card, age violin, gender distribution
│   │   ├── competition.py      # Timelines, Gantt, Path to Podium results, Paris/France/Tahiti map
│   │   ├── ml_tab.py           # NOC x Sport calibrated inference, conformal intervals & metrics UI
│   │   ├── ui_theme.py         # Shared editorial light theme tokens, CSS & Plotly layout helpers
│   │   ├── visual_assets.py    # 202 ISO-3 SVG country flags, 45 sport icons & asset loaders
│   │   └── flag_recipes.py     # Declarative geometric SVG flag recipes for 133 additional NOCs
│   ├── ml/
│   │   ├── config.py           # Approved NOC x Sport problem spec & leakage exclusion lists
│   │   ├── clustering.py       # Unsupervised KMeans (k=2..6) + 2D PCA NOC strategy clustering
│   │   ├── features.py         # Delegation validation (2,059 rows) & group-split helpers
│   │   ├── evaluate.py         # Leakage-safe pipelines, CV, calibration, SHAP & perm importance
│   │   ├── regression.py       # Count regression (Poisson / HGB Poisson / Hurdle) for n_medals
│   │   ├── train.py            # Reproducible training, holdout, stress test & W&B tracking
│   │   ├── sweep.py            # W&B per-family country-grouped hyperparameter sweep config
│   │   └── predict.py          # Calibrated inference & local feature explanations
│   └── monitoring/
│       └── wandb_logger.py     # Fail-safe W&B + local JSONL query logger
├── notebooks/                  # CRISP-DM EDA, Cleaning & ML Prep notebooks (01-06)
├── models/                     # Trained model bundle artifacts (gitignored)
├── tests/
│   ├── test_smoke.py           # Smoke tests for loaders, filters, Overview, logger, app
│   ├── test_milestone2.py      # Unit tests for reference lookups, results/, and Tabs 2-4
│   └── test_ml_pipeline.py     # Target, leakage guard, split isolation, conformal & offline tests
├── .github/
│   └── workflows/ci.yml        # Automated compileall + offline / Kaggle-backed pytest CI
└── docs/
    ├── ASSET_ATTRIBUTION.md    # Licensing & provenance for static SVG assets and flag/icon renderers
    ├── MODEL_CARD.md           # Classification, regression, conformal coverage, subgroup & residual audit card
    ├── Paris2024_SEDS_Technical_Report.pdf  # 7-page automated SEDS technical & ML audit PDF report
    ├── data_dictionary.md      # Inspected schemas (13 core + 45 results CSVs) & join keys
    ├── data_quality_report.md  # Full 13-table + 45-file audit & ML preprocessing report
    ├── decisions.md            # Data/KPI/ML decisions and open questions
    ├── ml_feasibility.md       # Milestone 3A/3B ML feasibility, validation & results report
    └── screenshots/            # Verified desktop captures of the running Gradio dashboard
```

## Setup (Windows PowerShell)

1. **Clone the repository and enter the project directory:**
   ```powershell
   git clone https://github.com/Bouchraamd/paris2024-olympics-analytics-ml.git
   cd paris2024-olympics-analytics-ml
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

Run the full test suite (`39` tests across loaders, tabs, ML pipeline, KMeans clustering, conformal checks, and SVG visual coverage):
```powershell
pytest -v
```

Run the offline CI guard suite (when `data/raw/` has not been downloaded yet):
```powershell
pytest -v -k "test_ci_offline_guards_and_conformal_math"
```

## Data Exploration & Cleaning Workflow

The `notebooks/` directory implements CRISP-DM Steps 2–4 using the `seds-project` Jupyter kernel (`Python 3.11.9`). Notice that `data/raw/` contains both the **13 core CSVs** and **`data/raw/results/` (45 sport-specific stage-result CSVs, 21,316 rows across 22 schema variants)**. Run the notebooks in order:

1. `notebooks/01_data_overview.ipynb` — Inventory all 13 core CSVs and all 45 sport results CSVs, shapes, dtypes, memory usage, and sample rows.
2. `notebooks/02_data_quality.ipynb` — Audit missing values (`missingno` + Plotly), duplicates, constant/mixed cols, date ranges, outliers, text/venue consistency, `INA` discrepancy, and `is_medallist=False` rows.
3. `notebooks/03_keys_and_relationships.ipynb` — Audit primary/foreign/polymorphic keys (including `results/*.csv`), join cardinalities, orphan records, Mermaid ER diagram, and verified venue mappings.
4. `notebooks/04_first_exploration.ipynb` — Compute headline KPIs via `src.data_loader`, 9 Plotly charts, 5 data-backed facts, and ML candidate feasibility analysis.
5. `notebooks/05_data_cleaning.ipynb` — Demonstrate and validate every cleaning operation in `src/data_loader.py` with before/after evidence and automated assertions.
6. `notebooks/06_ml_data_preparation.ipynb` — End-to-end Milestone 3B.1 ML data preparation, MNAR/outlier/correlation audit, and leakage-safe preprocessing verification.

Register the kernel and launch or execute all notebooks top-to-bottom from a fresh kernel:
```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name seds-project --display-name "Python (seds_project)"
.\.venv\Scripts\jupyter.exe lab
# or execute all 6 non-interactively:
foreach ($nb in @("01_data_overview.ipynb","02_data_quality.ipynb","03_keys_and_relationships.ipynb","04_first_exploration.ipynb","05_data_cleaning.ipynb","06_ml_data_preparation.ipynb")) {
    .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=seds-project "notebooks\$nb"
}
```

## How to Train

Run both training pipelines (log configs, metrics, dataset artifacts, and model artifacts to W&B):
```powershell
python -m src.ml.train
python -m src.ml.regression
```

## How to Launch a W&B Sweep

Register a per-family sweep defined in `src/ml/sweep.py` (`--family hist_gradient_boosting` or `logistic_regression`) and start an agent:
```powershell
python -m src.ml.sweep --family hist_gradient_boosting
wandb agent <ENTITY>/<PROJECT>/<SWEEP_ID>
```

## Live Deployment (Render) & Hugging Face Spaces

- **Live Render App:** [https://paris2024-olympics-analytics-ml.onrender.com/](https://paris2024-olympics-analytics-ml.onrender.com/) (deployed from `main` using `requirements-render.txt` and `python app.py`)

### Hugging Face Spaces Deployment

1. Create a new **Gradio** Space on Hugging Face (`sdk: gradio`).
2. Add your secrets in **Space Settings → Variables and secrets** (e.g., `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT`, and `KAGGLE_API_TOKEN` if fetching data at startup; never commit `.env`).
3. Ensure the dataset CSVs are available (either downloaded at startup when `data/raw/` is empty or stored via HF Dataset/Space storage).
4. Push the `main` branch to the Hugging Face Space Git remote:
   ```powershell
   git remote add hf https://huggingface.co/spaces/<HF_USER>/<SPACE_NAME>
   git push hf main
   ```

## Contribution Rules

- **Branches**:
  - `main`: stable, deployable branch.
  - `dev`: integration branch for active development.
  - Feature/fix branches: `feat/<topic>` or `fix/<topic>`.
- **Commits**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `test:`). Never commit `.env`, `data/raw/`, `models/`, or `wandb/`.
- **Validation**: Every change into `dev` or `main` must pass `pytest -v`, pass `python -m compileall -q app.py src tests scripts`, and launch cleanly via `python app.py`.

## Contributors

Verified from repository Git history:

- **Bouchra Madani** (`b.madani@esi-sba.dz`)
- **Sarah Cheikh** (`s.cheikh@esi-sba.dz`)

## Screenshots

### Overview Tab
![Overview Tab](docs/screenshots/overview.png)

### Global Analysis Tab
![Global Analysis Tab](docs/screenshots/global_analysis.png)

### Global Analysis — Head-to-Head NOC "Sports DNA" & Conformal Surprise
![Head-to-Head NOC Sports DNA](docs/screenshots/sports_dna.png)

### Competition Tab — Path to the Podium
![Competition Path to the Podium](docs/screenshots/athletes_competition.png)

### AI Prediction Tab (Uncertainty, Explanations & Sensitivity Curve)
![AI Prediction Tab](docs/screenshots/ml_wandb.png)
