# SEDS 2026 — Teammate Technical Handoff & Complete Work Recap

**Date:** 2026-12-23  
**Project:** Paris 2024 Olympics Analytics & ML Platform (SEDS 2026)  
**Active Branch:** `feat/ml-pipeline` (branched from `dev` @ `c978953`; **`main` untouched @ `9ae4eb1`**)  
**Audience:** Co-developer / teammate stepping in to perform the **independent Milestone 3B audit** and subsequent integration.

> **Important Status Notice:** All Milestone 3A, 3B, and 3B.1 work currently lives as **uncommitted working-tree changes** on `feat/ml-pipeline` (zero staged files, zero commits since `c978953`). Do **not** switch branches with destructive commands, reset, clean untracked files, commit, or merge before the independent audit (`docs/ml_audit.md`) is completed and reviewed.

---

## 1. Executive Summary of Today's Progress

Today we completed four major project phases cleanly in sequence:

1. **Completed & Merged Analytics Dashboard + Notebooks (Milestones 2 & 2.5 -> `dev` @ `c978953`):**
   - Integrated curated static reference datasets (`noc_country_continent.csv`, `venue_coordinates.csv`), audited all `45` sport-specific `data/raw/results/*.csv` files (`21,316` rows), completed Notebooks `01`–`05` (`seds-project` kernel), hardened Tabs 1–4 (`Overview`, `Global Analysis`, `Athletes`, `Competition`), and merged `feat/analytics-dashboard` (`320a47d`) cleanly into `dev` (`c978953`).
2. **Completed ML Feasibility Study (Milestone 3A -> `docs/ml_feasibility.md`):**
   - Audited 5 candidate ML problem formulations empirically on the Paris 2024 dataset (`10,924` actual athletes, `1,698` teams, `2,935` paired matches, `4,876` multi-stage entries, `2,059` `NOC × Sport` delegations).
   - Identified severe clustering (`71.3%` of athlete winners win in `281` team squads), MNAR missingness (`height` `54.28%` / `weight` `97.11%` / `coach` `26.01%`), and team administrative leakage (`teams.current=False` & `teams.events=NaN` having `0%` medals), leading to team approval of **Candidate 4 (`NOC × Sport` Delegation Medal Classification)** for Milestone 3B.
3. **Implemented & Tracked the Authorized ML Pipeline (Milestone 3B -> `feat/ml-pipeline`):**
   - Built `src/ml/{config,features,evaluate,train,sweep,predict}.py`, updated `src/tabs/ml_tab.py` and `tests/test_ml_pipeline.py`, trained and compared `DummyClassifier(prior)` vs regularized `LogisticRegression` vs group-calibrated `HistGradientBoostingClassifier` under an 80/20 country-grouped holdout + 5-fold `StratifiedGroupKFold(groups=country_code)`, ran the `+ n_unique_events_entered` ablation and `discipline`-grouped stress test, computed LogReg odds ratios + `shap 0.51.0` TreeSHAP + grouped permutation importance, and synced experiment runs & dataset/model artifacts to Weights & Biases (`paris2024-olympics-ml`).
4. **Completed Data Cleaning & ML Readiness Hardening (Milestone 3B.1 -> `feat/ml-pipeline`):**
   - Audited all `13` core CSVs + `45` results CSVs, fixed malformed bracket-list parsing (`[Athletics]`/`[Equestrian]`) and `schedules_preliminary` sport aliases (`Basketball 3x3`, `Trampoline`) in `src/data_loader.py`, corrected `technical_officials` join documentation in `docs/data_dictionary.md`, hardened categorical `SimpleImputer` pipelines and `_validate_and_frame_inputs()` for inference, refreshed the local model bundle (`models/noc_sport_model.joblib`), created & executed `notebooks/06_ml_data_preparation.ipynb`, authored `docs/data_quality_report.md`, and expanded the suite to `26` passing `pytest` tests + `HTTP 200` app startup check.

---

## 2. Project & Architecture Overview

### 2.1 Objective & Stack
- **Goal:** A Paris 2024 Olympic Summer Games web platform built with **Gradio (`5.50.0`)** + **Plotly**, **scikit-learn (`1.9.1`)**, **SHAP (`0.51.0`)**, **Weights & Biases (`0.32.0`)**, and **Python `3.11.9`** (`.venv`, Jupyter kernel `seds-project`), planned for final **Hugging Face Spaces** deployment.
- **Dataset (`data/raw/`, gitignored, Kaggle `piterfm/paris-2024-olympic-summer-games`):**
  - **13 core CSVs:** `athletes.csv` (`11,113`), `coaches.csv` (`974`), `events.csv` (`329`), `medallists.csv` (`2,315`), `medals.csv` (`1,044`), `medals_total.csv` (`92`), `nocs.csv` (`224`), `schedules.csv` (`3,895`), `schedules_preliminary.csv` (`2,298`), `teams.csv` (`1,698`), `technical_officials.csv` (`1,021`), `torch_route.csv` (`73`), `venues.csv` (`35`).
  - **45 sport-specific results CSVs (`data/raw/results/*.csv`):** `21,316` rows (`16,814` `Person`, `4,502` `Team`, `22` schema variants). Excluded from dashboard aggregations and ML features because they record stage/match outcomes (`result_WLT`, `rank`, `result`, `qualification_mark`).
- **Static Reference Data (`data/reference/`, version-controlled):**
  - `noc_country_continent.csv`: Verified IOC `noc_code` -> `iso3` + 6 continents (`203/206` mapped to ISO-3; `AIN`, `EOR`, `KOS` explicitly preserved as unmapped ISO-3).
  - `venue_coordinates.csv`: Verified coordinates & zones (`Paris Region`, `All France`, `Tahiti`) for all `35/35` venues in `venues.csv`.

### 2.2 End-to-End Data Flow
```text
data/raw/*.csv (immutable) + data/reference/*.csv
   │
   ▼  src/data_loader.py (LRU-cached loaders, cleaning, canonical maps)
   ├─► src/filters.py (GlobalFilters) ─► Tabs 1–4 (Overview, Global Analysis, Athletes, Competition)
   │
   ▼  src/ml/features.py (build_noc_sport_dataset -> 2,059 rows; validate_participating_delegations)
   ▼  src/ml/evaluate.py (country-grouped 80/20 split, StratifiedGroupKFold, Pipeline + Platt calibration)
   ▼  src/ml/train.py    (CV + holdout + ablation + stress test + TreeSHAP/perm importance + W&B logging)
   │
   ▼  models/noc_sport_model.joblib + data/processed/{noc_sport_dataset.parquet, ml_evaluation_report.json}
   ▼  src/ml/predict.py  (_validate_and_frame_inputs + calibrated inference + aggregated explanations)
   ▼  src/tabs/ml_tab.py + src/monitoring/wandb_logger.py (Tab 5 Gradio UI + W&B/JSONL inference logs)
```

### 2.3 Key Commands & Entry Points (Windows PowerShell, from repo root)
```powershell
# 1. Run full test suite (26 tests; runs offline without W&B credentials)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Launch Gradio web app (http://127.0.0.1:7860/)
.\.venv\Scripts\python.exe app.py

# 3. Re-run ML training & evaluation offline (or omit offline=True in Python for W&B online)
.\.venv\Scripts\python.exe -m src.ml.train

# 4. Execute notebooks 01-06 top-to-bottom on kernel seds-project
foreach ($nb in @("01_data_overview.ipynb","02_data_quality.ipynb","03_keys_and_relationships.ipynb","04_first_exploration.ipynb","05_data_cleaning.ipynb","06_ml_data_preparation.ipynb")) {
    .\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=seds-project "notebooks\$nb"
}
```
> **Note:** Never inspect, print, or commit `.env` (`.env` holds `KAGGLE_API_TOKEN`, `WANDB_API_KEY`, `WANDB_ENTITY`, `WANDB_PROJECT=paris2024-olympics-ml` and is gitignored). Do **not** launch `src/ml/sweep.py` until authorized after the audit.

---

## 3. Comprehensive Cleaning & Data-Quality Recap

All transformations preserve original raw CSVs in `data/raw/` and keep raw columns alongside normalized analytical columns where appropriate.

### 3.1 Existing Cleaning (Milestones 1–2.5, Retained & Verified in `src/data_loader.py`)

| Operation | Original Issue | Implemented Solution (`src/data_loader.py`) | Before -> After | Raw Preserved? | Limitations / Notes |
|---|---|---|---|---|---|
| **Height/weight zero sentinels** | `height == 0.0` (`6,032` = `54.28%`) & `weight == 0.0` (`10,792` = `97.11%`); only `Rugby Sevens` has non-zero weights (`316`) | `height_cm = height.replace(0.0, np.nan)`, `weight_kg = weight.replace(0.0, np.nan)` in `load_athletes()` | `5,078` valid heights (`3` raw NaN + `6,032` zeros -> NaN); `316` valid weights | Yes (`height`, `weight` intact) | MNAR across sports (`0%` height in `30/45` sports) -> excluded from ML |
| **Athletes vs alternates** | `11,113` rows mix `10,924` `Athlete` and `189` `Alternate Athlete` | `is_alternate = (function == "Alternate Athlete")` + `include_alternates` param in `load_athletes()` | `10,924` main KPI / ML vs `11,113` searchable roster | Yes (`function` intact) | `6` alternates still received `is_medallist=True` in `medallists.csv` (documented decision) |
| **Age reference date** | Raw file only has `birth_date` (`YYYY-MM-DD`, `0` NaN in athletes) | `OLYMPICS_REFERENCE_DATE = Timestamp("2024-07-26")` -> `age = ((ref - birth_date_dt).dt.days / 365.25).round(1)` | `12.0` (`ZHENG Haohao`) to `69.7` (`HANNA Mary`, alt.) yrs | Yes (`birth_date` intact) | Note minor discrepancy: `build_noc_sport_dataset()` uses `2024 - birth_date.dt.year` (`int`) rather than `OLYMPICS_REFERENCE_DATE` (flagged in Section 7) |
| **`CAF` country normalization** | `athletes.csv` uses `'Centr Afric Re'` while `nocs.csv` uses `'Centr Afric Rep'` | `_apply_canonical_country_labels()` maps `country_code` via `nocs.csv`, keeping `country_raw` | `Centr Afric Re` -> `Centr Afric Rep` across tables | Yes (`country_raw`) | None |
| **Gender normalization** | `athletes` uses `Male`/`Female`; `medals`/`medallists` use `M`/`W`/`X`/`O` | `GENDER_NORMALIZATION_MAP` + `normalize_gender_value()`: `M->Male`, `W->Female`, `X->X`, `O->O` | Consistent `gender_normalized` without forcing `X`/`O` into binary | Yes (`gender` intact) | `X` (Mixed) and `O` (Open) stay distinct |
| **Schedule deduplication** | `8` exact duplicate cancelled Sailing rows in `schedules.csv`; `292` exact duplicates in `schedules_preliminary.csv` | `deduplicate=True` (`drop_duplicates(keep="first")`) in `load_schedules()` & `load_preliminary_schedules()` | `3,895` -> `3,887`; `2,298` -> `2,006` | Yes (`deduplicate=False` returns raw) | Assumed duplicates are export artifacts |
| **Sport whitespace & flags** | `77` whitespace-padded `sport` values in `schedules_preliminary.csv`; `62` `CANCELLED` & `2` ceremony rows (`NaN` end_date/venue) in `schedules.csv` | `sport_clean = sport.str.strip()`; explicit `is_cancelled`, `is_ceremony` boolean flags | `77 -> 0` whitespace issues; toggleable statuses in Tab 4 | Yes (`sport`, `status`, `discipline`) | Ceremonies have `NaN` venue/end_date by design |
| **Venue canonicalization** | `17` of `40` `schedules.venue` values differ from `venues.csv` (`35`) | Exact `VERIFIED_VENUE_MAP` in `load_schedules()` producing `venue_canonical` | `35/35` non-null venues matched (verified via `location_description`/`tag`) | Yes (`venue_raw`) | `17` sub-venue names also appear in `results/*.csv` |
| **NOC & medal discrepancy audit** | `nocs.csv` has `224` rows (`206` `P`, `15` `H`, `3` `NP`); `medals.csv` sums to `1,044` vs `medals_total.csv` `1,043` | `load_nocs(represented_only=True)` filters to `206` active NOCs; `get_medal_tally_discrepancies()` exposes `INA` | `206` active filter options; `INA` discrepancy surfaced, not hidden | Yes (`represented_only=False` gives `224`) | `INA` Bronze root cause & `47` `is_medallist=False` semantics remain unresolved |

### 3.2 New Milestone 3B.1 Cleaning & Hardening Work (Uncommitted on `feat/ml-pipeline`)

| Operation | Original Issue | Implemented Solution | Before -> After | Raw Preserved? | Limitations / Notes |
|---|---|---|---|---|---|
| **Malformed bracket lists** | `3` `current=False` athlete rows (`1972077`, `1899865`, `1924402`) store unquoted `[Athletics]` / `[Equestrian]` / `[Jumping Team]` that fail `ast.literal_eval()` | Fallback inside `_parse_list_column()` (`src/data_loader.py`) strips `[...]` and parses comma-separated strings | `primary_sport` count `47 -> 45` (exact match to `events.sport`) | Yes (`disciplines`, `events` untouched) | Safe because none of the `3` fallback items contain internal commas; `ast.literal_eval` handles quoted lists first |
| **Preliminary sport aliases** | Even after `.str.strip()`, `72` rows in `schedules_preliminary.csv` use `'Basketball 3x3'` and `'Trampoline'` vs `'3x3 Basketball'` / `'Trampoline Gymnastics'` in `events.csv` | `PRELIMINARY_SPORT_ALIAS_MAP` applied to `sport_clean` in `load_preliminary_schedules()` (`src/data_loader.py`) | `2 -> 0` mismatches vs `events.sport` | Yes (`df["sport"]` intact) | Checked via `test_cleaning_immutability_brackets_and_preliminary_aliases` |
| **Categorical `SimpleImputer` in ML pipelines** | `build_linear_preprocessor()` and `build_tree_preprocessor()` lacked categorical imputation before `OneHotEncoder`, risking failure if `None`/`NaN` categories enter inference | Wrapped `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` in `Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")), ("ohe", ...)])` (`src/ml/evaluate.py`) | `0` changes on `2,059` training rows (`0%` missing); safe handling of `None`/`NaN` categories inside CV & inference | N/A | Fit statistics belong strictly to each training fold |
| **Numeric scaling & fit isolation** | Count features (`n_athletes`, `noc_total_athletes`, `noc_n_sports`) are heavily right-skewed (`n_athletes` max `120`, IQR high fence `13.5` flags `187` legitimate rows) | Linear pipeline applies `SimpleImputer(median) -> np.log1p -> StandardScaler()` strictly inside `ColumnTransformer` per fold; Tree pipeline uses `SimpleImputer(median)` + dense OHE (`(1656, 59)` train, `(403, 59)` holdout) | Verified zero holdout contamination (`test_preprocessing_fit_isolation_from_holdout_outliers`) | Original dataset retained | `np.log1p` assumes positive delegation counts `>= 0` (validated `>= 1`) |
| **Inference input validation** | Previous `_validate_and_frame_inputs()` in `src/ml/predict.py` silently clipped out-of-range values and crashed on `None` | Rewrote `_validate_and_frame_inputs()` + `_parse_optional_number()` (`src/ml/predict.py`) + error banner in `src/tabs/ml_tab.py` | Preserves `None`/`NaN` for pipeline imputation; rejects non-finite, unparseable, `n_athletes < 1`, `n_athletes > noc_total_athletes`, `pct_female ∉ [0,1]`, `std_age < 0`, `mean_age ∉ [10,80]`, leakage cols | N/A | Assumes user counterfactual scenarios respect `n_athletes <= noc_total_athletes` |
| **Data dictionary & report corrections** | `docs/data_dictionary.md` falsely reported `1,021/1,021` `technical_officials` matching `nocs.code` and omitted `12` historical NOC rows in `teams.csv` | Audited all `13` core + `45` results tables (`docs/data_quality_report.md`) and fixed `docs/data_dictionary.md` | Documented `547/1,021` NOC match + `474` International Federations (`14` IF codes) and `12` historical `teams.csv` rows (`EUN/FRG/GDR/RUS/URS`) | Yes | `3` orphan `Person` codes in `results/*.csv` remain unresolved |
| **Offline model bundle refresh** | Updating `src/ml/evaluate.py` with categorical `SimpleImputer` left the Milestone 3B `.joblib` stale relative to source code | Re-ran `train_and_evaluate(offline=True, save_artifacts=True)` (no W&B sweeps/online runs) | Local `models/noc_sport_model.joblib` synced with hardened preprocessors; CV PR-AUC identical (`0.6463 ± 0.0420`) | Yes | See Section 7 #8 for local vs remote W&B artifact timestamp divergence |

---

## 4. Detailed Recap of the Milestone 3B ML Implementation

### 4.1 Problem Formulation
- **Task:** Binary medal classification at the **`NOC × Sport` delegation level** (`won_medal ∈ {0, 1}`).
- **Observation & Target:** Each row is one participating country's delegation in one sport at Paris 2024 derived from `athletes.csv` (`function != "Alternate Athlete"`). Target `1` = won `>= 1` medal in that `(country_code, discipline)` according to **`medals.csv`** (`1,044` event-level rows, inclusive of `INA` Women's Singles Badminton Bronze); `0` = participated in that sport with `0` medals.
- **Counts Verified by `validate_participating_delegations()` (`src/ml/features.py`):** **`2,059`** observations across **`206`** NOCs and **`45`** sports — **`490`** positives (`23.80%`) and **`1,569`** negatives (`76.20%`), covering **`1,044 / 1,044`** medals (`0` alternate-only delegations, `0` unmatched medal pairs).
- **Why Selected Over Alternatives (`docs/ml_feasibility.md`):**
  1. **Athlete-level (`10,924`, `18.37%` pos):** `71.3%` (`1,432/2,007`) of medal winners win in `281` shared team/pair squads (severe row duplication/leakage under standard splits), plus severe `54.3%–97.1%` MNAR missingness in `height`/`weight`/`coach`.
  2. **Team-level (`teams.csv`, `1,698`, `16.73%` pos):** Covers only `28/45` sports & `27.2%` of medals; `current=False` (`356`) and `events=NaN` (`321`) both yield `0.0%` medals (administrative leakage).
  3. **`results/*.csv` Match Outcome (`2,935` pairs) / Stage Advancement (`4,876` entries):** Match prediction has zero pre-match rankings/seeds; stage advancement uses mid-tournament outcomes across `16+` incompatible `result_type` units and excludes `45` single-stage events.

### 4.2 Feature Engineering & Leakage Rules (`src/ml/config.py`, `src/ml/features.py`)
- **Primary Allow-List (`PRIMARY_FEATURES`, `9` features, `0.00%` missing):**
  - *Categorical (`2`):* `discipline` (`45` sports), `continent` (`6` continents + `'Unmapped'` for `AIN`/`EOR`/`KOS`).
  - *Numeric (`7`):* `is_host` (`1` for `FRA`), `n_athletes` (entered athletes in sport), `noc_total_athletes`, `noc_n_sports` (`1–45`), `pct_female` (`[0, 1]`), `mean_age`, `std_age` (`ddof=0`, `0.0` if `n_athletes == 1`).
- **Strictly Excluded (`FORBIDDEN_LEAKAGE_COLUMNS` enforced via `assert_no_leakage_columns()`):**
  - `country_code` / `country` / `noc_code` / `iso3` (never enters `X`—used **only** as the grouping key for splits and as an optional UI preset lookup).
  - `n_unique_events_entered`: excluded from `PRIMARY_FEATURES` (used **only** in the documented ablation run because `12` actual `Triathlon Mixed Relay` medallists omit `Mixed Relay` in `athletes.events`).
  - All medal outcomes (`won_medal`, `n_medals`, `is_medallist`), MNAR fields (`height`, `weight`, `coach`), administrative flags (`current`), and post-event `results/*` fields (`rank`, `result`, `result_WLT`, `qualification_mark`).

### 4.3 Models, Evaluation Methodology & Reported Results *(Pending Independent Audit)*
- **Validation Protocol (`src/ml/features.py`, `src/ml/evaluate.py`, `src/ml/train.py`):**
  1. **Country-grouped 80/20 Holdout (`make_country_grouped_holdout`):** Fold `0` of 5-fold `StratifiedGroupKFold(groups=country_code)` gives `1,656` train rows (`167` NOCs, `394` pos = `23.79%`) and `403` unseen-country holdout rows (`39` NOCs, `96` pos = `23.82%`), enforced by `assert_group_isolation()`.
  2. **Primary 5-Fold CV (`run_grouped_cv`):** `StratifiedGroupKFold(groups=country_code)` inside the `1,656`-row training portion (`29–38` validation NOCs and `76–82` positives per fold). Preprocessing and group-aware Platt scaling (`CalibratedClassifierCV(method="sigmoid", cv=list(StratifiedGroupKFold(3).split(...)))`) run strictly inside each training fold. Threshold (`0.26`) is tuned strictly on OOF CV predictions.
  3. **Separate Evaluations:** `+ n_unique_events_entered` ablation on identical 80/20 country splits, plus a `discipline`-grouped 5-fold stress test across all `2,059` rows (`8–10` unseen sports and `86–113` positives per fold—testing cross-sport generalization, explicitly **not** substituting for primary CV).

| Model | Primary 5-Fold Country CV PR-AUC | Primary CV ROC-AUC | CV Brier / Log-Loss | Holdout PR-AUC (`n=403`) | Holdout ROC-AUC | Holdout F1 (`thr=0.26` / `0.50`) | Holdout Brier / Log-Loss | Holdout CM (`TN/FP/FN/TP`) | Ablation CV PR-AUC | Discipline Stress PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| `dummy_prior` | `0.2379 ± 0.0051` | `0.5000` | `0.1813 / 0.5487` | `0.2382` | `0.5000` | `0.0000` (`0.50`) | `0.1815 / 0.5490` | `307/0/96/0` | `0.2379` | `0.2379 ± 0.0184` |
| **`logistic_regression` (Selected)** | **`0.6463 ± 0.0420`** | **`0.8570 ± 0.0264`** | **`0.1274 / 0.3895`** | `0.7270` | `0.8934` | `0.6784` (`0.26`) | `0.1100 / 0.3434` | `253/54/19/77` | `0.6677` | `0.6051 ± 0.0608` |
| `hist_gradient_boosting` (Calibrated) | `0.6022 ± 0.0659` | `0.8457 ± 0.0280` | `0.1311 / 0.4017` | `0.7393` | `0.9046` | `0.6774` (`0.26`) | `0.1065 / 0.3367` | `239/68/12/84` | `0.6509` | `0.6214 ± 0.0467` |

- **Why `logistic_regression` was selected (`_select_best_model`):** Selected automatically on primary 5-fold country CV PR-AUC (`0.6463` vs `0.6022`), lower variance (`±0.0420` vs `±0.0659`), and lower CV Brier (`0.1274` vs `0.1311`), without peeking at the holdout split (where `HGB` scored slightly higher on that single 39-NOC draw).
- **Explainability Findings (`compute_explainability_summary`):**
  - *LogReg (`C=0.5`):* `log1p(n_athletes)` increases odds (`coef = +1.3513`, `OR = 3.86` in serving fit), offset by negative coefficients on large-roster single-medal team sports (`Football` `-1.5739`, `Basketball` `-1.3896`, `Volleyball` `-1.2825` in 80% fit) and positive coefficients on multi-bracket weight-class sports (`Weightlifting` `+1.5634`, `Taekwondo` `+1.5269`, `Boxing` `+1.4606`).
  - *HistGradientBoosting (`shap 0.51.0` TreeSHAP & 20-repeat Holdout Permutation):* Top `mean(|SHAP|)` = `n_athletes` (`1.0784`), `discipline` (`0.2990`), `noc_total_athletes` (`0.2959`), `std_age` (`0.2571`), `continent` (`0.2109`), `pct_female` (`0.1251`). Permuting the **correlated delegation-size block** (`{n_athletes, noc_total_athletes, noc_n_sports}`) jointly drops holdout PR-AUC from `0.7393` by **`0.4079 ± 0.0261`** (vs individual `n_athletes` drop `0.3221`), demonstrating shared collinear attribution (non-causal!).
- **MLOps (`src/ml/train.py`, `src/monitoring/wandb_logger.py`, `src/ml/sweep.py`):**
  - Earlier Milestone 3B run synced 3 online runs (`dummy_prior-primary`, `logistic_regression-primary`, `hist_gradient_boosting-primary`) + calibration tables + `paris2024-noc-sport-dataset` + `paris2024-noc-sport-model` to W&B `paris2024-olympics-ml`.
  - Offline fallback (`offline=True` or missing `WANDB_API_KEY`) sets `mode="disabled"` cleanly; `WandbInferenceLogger` writes offline JSONL to `data/processed/inference_logs.jsonl` without crashing.
  - `src/ml/sweep.py` defines a grid sweep optimizing `cv/pr_auc_mean` but has **not** been executed.
- **Dashboard Tab 5 (`src/tabs/ml_tab.py` & `src/ml/predict.py`):**
  - Provides an optional `(Preset NOC, Preset Sport)` loader (`country_code` explicitly excluded from estimator inputs), 9 feature inputs, model radio (`logistic_regression` vs `hist_gradient_boosting` with TreeSHAP), summary badge + `P(>=1 Medal)` + threshold (`0.26`) + explicit cross-sectional scope disclaimer banner, local explanation bar plot + JSON, and an expandable evaluation/calibration/permutation-importance accordion.

---

## 5. Complete Inventory of Files Created, Modified & Relevant Artifacts

| File Path | Status vs `dev` | Category | Responsibility & Summary of Today's Changes |
|---|---|---|---|
| `src/data_loader.py` | Modified (unstaged) | Prod Code | Existing cached cleaning loaders + **new** 3B.1 bracket-list fallback in `_parse_list_column()` (`47 -> 45` sports) and `PRELIMINARY_SPORT_ALIAS_MAP` in `load_preliminary_schedules()` |
| `src/ml/config.py` | Modified (unstaged) | Prod Code | Replaced generic placeholder config with Milestone 3B `NOC × Sport` constants, `PRIMARY_FEATURES` (`9`), `ABLATION_EXTRA_FEATURE`, `FORBIDDEN_LEAKAGE_COLUMNS`, `FEATURE_SPECIFICATIONS`, `SCOPE_DISCLAIMER`, and `MLConfig` |
| `src/ml/features.py` | Modified (unstaged) | Prod Code | Replaced synthetic generator with `validate_participating_delegations()`, `build_noc_sport_dataset()`, `assert_no_leakage_columns()`, `prepare_features()`, `make_country_grouped_holdout()`, `assert_group_isolation()`, `build_ui_lookup_tables()` |
| `src/ml/evaluate.py` | **New** (`??`) | Prod Code | Leakage-safe `ColumnTransformer` preprocessors (with categorical `SimpleImputer`), `run_grouped_cv()`, `evaluate_holdout()`, `find_optimal_f1_threshold()`, `compute_classification_metrics()`, `compute_explainability_summary()` (LogReg OR, TreeSHAP, block permutation) |
| `src/ml/train.py` | Modified (unstaged) | Prod Code | End-to-end orchestration (`train_and_evaluate`): dataset validation, 80/20 split, CV, holdout, ablation, discipline stress test, explainability, `.joblib`/JSON persistence, online/offline W&B logging & artifact registration |
| `src/ml/sweep.py` | Modified (unstaged) | Prod Code | Updated W&B sweep schema (`cv/pr_auc_mean`) for `LogisticRegression` & `HistGradientBoostingClassifier` using country-grouped CV (**not yet run**) |
| `src/ml/predict.py` | Modified (unstaged) | Prod Code | Replaced stub heuristic with `load_model_bundle()`, hardened `_validate_and_frame_inputs()` / `_parse_optional_number()`, calibrated `predict_with_explanation()`, linear log-odds & TreeSHAP aggregated local explanations |
| `src/tabs/ml_tab.py` | Modified (unstaged) | Prod UI | Replaced 3-slider stub with full Paris 2024 `NOC × Sport` UI: delegation preset loader, 9 feature controls, `ValueError` validation banner, local explanation Plotly chart, evaluation/calibration/permutation accordion, and `WandbInferenceLogger` wiring |
| `src/monitoring/wandb_logger.py` | Unchanged today | Prod Code | Existing Milestone 1 fail-safe W&B + JSONL inference logger (retained as-is) |
| `src/filters.py`, `app.py`, `src/tabs/{overview,global_analysis,athletes,competition}.py` | Unchanged in 3B/3B.1 | Prod Code | Already hardened/merged into `dev` (`c978953`); preserved intact |
| `tests/test_smoke.py` | Modified (unstaged) | Tests | Updated Tab 5 inference & logger smoke test (`test_all_tabs_update_and_logger_offline`) to pass real `9`-feature schema instead of removed stub features |
| `tests/test_ml_pipeline.py` | **New** (`??`) | Tests | 9 Milestone 3B & 3B.1 tests covering target validation (`2,059`), leakage guards, split isolation, offline train/inference, stress test, raw immutability, brackets/aliases, officials/historical teams integrity, scaler fit isolation, and invalid/missing/unseen inference inputs |
| `tests/test_milestone2.py` | Unchanged in 3B/3B.1 | Tests | Merged in `c978953` (7 tests covering reference maps, results CSVs, Tabs 2–4) |
| `notebooks/06_ml_data_preparation.ipynb` | **New** (`??`) | Notebook | Executed top-to-bottom on `seds-project` kernel (`351,943` bytes); demonstrates raw audit, MNAR check, before/after cleaning, distribution/outlier/correlation plots, leakage assertions, and `(1656, 59)` in-fold preprocessing |
| `docs/ml_feasibility.md` | **New** (`??`) | Docs | Milestone 3A empirical comparison of 5 candidates + Milestone 3B implementation & verified results summary |
| `docs/data_quality_report.md` | **New** (`??`) | Docs | Full 13-core + 45-results data quality audit, disposition table, before/after counts, and ML preprocessing methodology (3B.1) |
| `docs/data_dictionary.md` | Modified (unstaged) | Docs | Fixed `technical_officials` join row (`547/1,021` NOC + `474` IFs) and documented `12` historical NOC rows in `teams.csv` |
| `docs/decisions.md` | Modified (unstaged) | Docs | Recorded Milestone 3B approval/results, Milestone 3B.1 bracket/alias cleaning fixes, and remaining unresolved issues |
| `README.md` | Modified (unstaged) | Docs | Updated Tab 5 AI Prediction, architecture tree, 6-notebook workflow, `tests/test_ml_pipeline.py`, and ML documentation |
| `docs/TEAMMATE_HANDOFF_2026-12-23.md` | **New** (this file) | Docs | Complete Milestone 3A/3B/3B.1 teammate handoff & audit guide |
| `data/processed/ml_evaluation_report.json` | **New** (`??`, not gitignored) | Artifact | Reproducible JSON report (`98,286` bytes) generated at `2026-12-23T22:37:52Z` (`wandb_mode: "disabled"` from 3B.1 offline refresh); contains CV, holdout, ablation, stress test, and explainability metrics |
| `data/processed/noc_sport_dataset.parquet` | Gitignored runtime artifact | Artifact | Clean `2,059`-row Parquet snapshot (`37,408` bytes, generated `23:37:31`) |
| `models/noc_sport_model.joblib` | Gitignored runtime artifact | Artifact | Serialized model bundle (`534,688` bytes, `23:37:52`); contains `selected_model` (`Pipeline` with `SimpleImputer`), `serving_hgb_for_shap`, `serving_logreg`, `holdout_hgb_for_shap`, `noc_meta`, `pair_defaults`, `report`, `threshold=0.26` |
| `models/baseline_model.joblib`, `data/processed/placeholder_dataset.parquet` | Pre-existing gitignored artifacts | Legacy Artifact | Unused Milestone 1 stub files from `2026-12-18` still on disk locally |

---

## 6. Testing & Verification Status

### 6.1 Executed & Passing Checks (Verified After Final Source/Notebook/Doc Edits)
- **Unit & Integration Test Suite (`pytest -v`):** **`26 passed, 0 failed`** in `62.45s`:
  - `tests/test_milestone2.py`: `7 passed` (IOC->ISO mapping, continent aggregation, missing athlete heights/weights, `is_medallist=False` labeling, deduplication/venue fallback, empty filters, `45` results CSVs & joins).
  - `tests/test_smoke.py`: `10 passed` (`11,113`/`10,924` athletes, `CAF` normalization, `206`/`224` NOCs, `INA` discrepancy, `2,315`/`2,268` medallists, schedule deduplication, gender `X`/`O`, filters, Gold-first Overview, Tab 5 & offline logger, `create_app()`).
  - `tests/test_ml_pipeline.py`: `9 passed` (`test_target_construction_and_delegation_validation`, `test_feature_exclusions_and_leakage_guards`, `test_country_and_discipline_split_isolation`, `test_offline_training_and_inference_workflow`, `test_ablation_and_stress_cv_surfaces_expected_keys`, `test_cleaning_immutability_brackets_and_preliminary_aliases`, `test_identifier_integrity_officials_and_historical_teams`, `test_preprocessing_fit_isolation_from_holdout_outliers`, `test_inference_schema_missing_unseen_and_invalid_inputs`).
- **Notebook Execution (`06_ml_data_preparation.ipynb`):** Executed top-to-bottom via `nbconvert --execute --ExecutePreprocessor.kernel_name=seds-project` cleanly (`0` errors, outputs & charts saved, `351,943` bytes).
- **Live Gradio App Startup (`app.py`):** Spawned locally and probed at `http://127.0.0.1:7860/` -> **`APP_HTTP_STATUS: 200` (`OK: True`)**.
- **Offline Bundle Refresh:** Re-ran `train_and_evaluate(offline=True, save_artifacts=True)` after 3B.1 `evaluate.py` updates; verified serialized `serving_logreg` includes `SimpleImputer(fill_value='Unknown')`, `feature_names_in_ == PRIMARY_FEATURES`, and `predict_with_explanation` handles missing/unseen inputs (`prob=0.0836`).

### 6.2 Manually Inspected vs Requires Independent Audit
- **Manually inspected in scripts/code:** W&B online sync logs (during pre-3B.1 Milestone 3B run), `ml_evaluation_report.json` metrics, `models/noc_sport_model.joblib` keys, and Gradio HTTP 200 launch.
- **Requires independent verification in next audit (Section 9):**
  1. Line-by-line review of leakage isolation inside `src/ml/evaluate.py` (`CalibratedClassifierCV`, `find_optimal_f1_threshold`, `n_athletes`/`noc_total_athletes` roster aggregation), `src/ml/features.py`, and `src/ml/predict.py`.
  2. Interactive UI click-through verification of Tab 5 (`AI Prediction`) inside a live browser after the 3B.1 UI error-handling update (automated tests verified `create_app()` and underlying `predict_with_explanation()`, not interactive Gradio JS button events on Tab 5).
  3. Online W&B re-sync after the 3B.1 `SimpleImputer` update (currently only local artifacts were refreshed offline).

---

## 7. Unresolved Issues, Technical Risks & Discrepancies Found

Do **not** silently alter or hide these items:

1. **`INA` Bronze Medal Discrepancy (`1,044` vs `1,043`):** `medals.csv` includes Gregoria Mariska TUNJUNG's Badminton Women's Singles Bronze (`medal_code=NaN`), whereas `medals_total.csv` records `0` Bronze for `INA`. In the `2,059` ML dataset, **only 1 row (`(INA, Badminton)`)** flips label if `medals_total.csv` were used instead of `medals.csv`.
2. **`47` `is_medallist=False` Team Entries (`medallists.csv`):** All `47` occur in `TEAM` (`45`) / `HTEAM` (`2`), and `6` belong to athletes who won a `True` medal elsewhere. Unused by `NOC × Sport` ML (which uses `medals.csv`), still unresolved semantically for Athlete profiles.
3. **`3` Orphan `Person` Codes in `results/*.csv` (`1980524`, `1878325`, `1918038`):** Present in `results/*.csv` (`16,814` Person rows) but absent from `athletes.csv`; `results/*.csv` remains excluded from dashboard and ML.
4. **Validity of `2,059` `NOC × Sport` Observations & Negative Rows:** `validate_participating_delegations()` proves `0` `(country_code, discipline)` pairs exist exclusively via alternates and `0` `medals.csv` pairs are missing from `athletes_actual`. However, **`3` `current=False` athlete rows** (`1972077` NED Athletics, `1899865` FRA Equestrian, `1924402` GBR Athletics) are counted inside those `2,059` delegations; check during the audit whether keeping those `3` withdrawn/inactive athletes affects any delegation row (`0` new rows created since `NED Athletics`, `FRA Equestrian`, `GBR Athletics` already have active teammates). Also note `12` historical NOC rows in `teams.csv` (`EUN`, `FRG`, `GDR`, `RUS`, `URS`, `current=False`) are absent from `2,059`—worth verifying they represent non-competing historical records rather than missed delegations.
5. **Minor Age-Formula Divergence (`data_loader.py` vs `features.py`) & Potential Feature Leakage:**
   - `src/data_loader.py` computes `age` using exact `OLYMPICS_REFERENCE_DATE = 2024-07-26` (`365.25` divisor), whereas `src/ml/features.py` computes `2024 - birth_date.dt.year` for `mean_age`/`std_age`. Audit should check whether aligning both on `OLYMPICS_REFERENCE_DATE` is preferable.
   - `noc_total_athletes` and `noc_n_sports` are computed over `athletes_actual` across all sports and shared across every sport row of an NOC (`Pearson r = 0.923` between them)—audit should verify these strictly pre-Games entry counts do not leak tournament outcomes (note `12` `Triathlon Mixed Relay` medallists missed `athletes.events`, confirming why `n_unique_events_entered` was excluded).
6. **Holdout Independence & Calibration Scope:** Holdout fold `0` (`39` NOCs, `n=403`) is small enough that `HGB` scored `0.7393` PR-AUC on holdout despite lower 5-fold CV PR-AUC (`0.6022 ± 0.0659`). Note also `train.py` computes final `uncal_hgb` TreeSHAP summaries on train/holdout (`80/20`) while Tab 5 serves `serving_logreg` / `serving_hgb_for_shap` fitted on **100% (`2,059`)** of rows with `threshold=0.26` copied from 80% CV OOF—audit should confirm whether refitting on 100% after freezing evaluation is acceptable for Tab 5 exploration (and clearly labeled) vs serving the 80%-fitted model.
7. **Reproducibility & Metadata Gaps in Local Artifacts (Discrepancy Found During Inspection):**
   - **W&B vs Local Desync:** Because Milestone 3B logged online to W&B *before* Milestone 3B.1 added categorical `SimpleImputer` in `src/ml/evaluate.py` and re-ran `offline=True`, local `models/noc_sport_model.joblib` (`23:37:52`) is newer than the remote W&B `paris2024-noc-sport-model` artifact (`22:20:30`), and `data/processed/ml_evaluation_report.json` currently records `"wandb_mode": "disabled"` (overwriting the earlier `"online"` report).
   - **Bundle Metadata & Git Tracking:** `models/noc_sport_model.joblib` stores `bundle["report"]`, `noc_meta`, `pair_defaults`, and estimators, but lacks an explicit top-level `metadata` dict (Git commit SHA, `sklearn`/`shap` versions, dataset SHA-256). Additionally, `.gitignore` ignores `data/processed/*.parquet`/`*.csv`/`*.jsonl` and `models/`, **not** `data/processed/*.json`, leaving `data/processed/ml_evaluation_report.json` untracked (`??`) in `git status`. Legacy Milestone 1 files (`models/baseline_model.joblib`, `data/processed/placeholder_dataset.parquet`) also still sit on disk.

---

## 8. Current Git State & Collaboration Rules

### 8.1 Exact Git Snapshot (Inspected Directly)
- **Current branch:** `feat/ml-pipeline` (local HEAD `c978953`, matching `dev` @ `c978953` and `origin/dev`)
- **`main`:** `9ae4eb1` (untouched; matches `origin/main`)
- **Staged changes (`git diff --cached --stat`):** **None (`0` files)**
- **Modified unstaged (`11` files):** `README.md`, `docs/data_dictionary.md`, `docs/decisions.md`, `src/data_loader.py`, `src/ml/config.py`, `src/ml/features.py`, `src/ml/predict.py`, `src/ml/sweep.py`, `src/ml/train.py`, `src/tabs/ml_tab.py`, `tests/test_smoke.py` (`1,514 insertions(+), 264 deletions(-)` vs `HEAD`)
- **Untracked (`6` files):** `data/processed/ml_evaluation_report.json`, `docs/data_quality_report.md`, `docs/ml_feasibility.md`, `notebooks/06_ml_data_preparation.ipynb`, `src/ml/evaluate.py`, `tests/test_ml_pipeline.py` (plus today's `docs/TEAMMATE_HANDOFF_2026-12-23.md`)
- *Note:* Git reports standard LF->CRLF warnings on Windows working-copy edits across `src/ml/*` and `src/tabs/ml_tab.py`.

### 8.2 Strict Rules for Teammate
- Do **not** `git checkout main`, `git reset`, `git clean -fd`, or `git stash` while uncommitted work sits on `feat/ml-pipeline`.
- Do **not** commit or merge into `dev` until the independent audit (`docs/ml_audit.md`) completes and fixes are agreed.
- Do **not** modify `data/raw/*` or expose `.env` / API tokens.
- Do **not** rewrite existing loaders/tabs or start new model families (e.g., XGBoost) before auditing the current pipeline.

---

## 9. Next Steps & Recommended Work Order

### Immediate Next Task: Independent Milestone 3B Code & Methodology Audit
Milestone 3B.1 is complete and awaiting review. The next developer/agent should run an **inspection-only audit** on `feat/ml-pipeline` producing **`docs/ml_audit.md`** covering:
1. Target construction & the `2,059` participating delegations (`3` `current=False` athletes, `INA` rule).
2. Feature leakage (`noc_total_athletes`, `noc_n_sports`, age computation consistency, `assert_no_leakage_columns`).
3. Grouped validation isolation (`80/20` holdout, 5-fold CV, internal Platt `StratifiedGroupKFold` calibration, discipline stress test).
4. Calibration curves, threshold selection (`0.26` OOF F1 vs `0.50`), and model selection justification (`LogisticRegression` vs `HistGradientBoostingClassifier`).
5. Explainability validity (LogReg `log1p` odds ratios, TreeSHAP vs `CalibratedClassifierCV`, collinear delegation-size block permutation).
6. W&B reproducibility, offline artifact parity vs W&B registry (`wandb_mode: disabled` overwrite & missing git/env metadata), and `.gitignore` coverage for `ml_evaluation_report.json`.
7. Gradio Tab 5 live inference consistency & all Milestone 3B.1 changes (`_parse_list_column`, `PRELIMINARY_SPORT_ALIAS_MAP`, categorical `SimpleImputer`, `_validate_and_frame_inputs`).

The audit report (`docs/ml_audit.md`) must classify every finding by severity (**Critical / High / Medium / Low**) and issue a formal verdict — **`APPROVE`**, **`APPROVE AFTER FIXES`**, or **`REJECT`** — without automatically editing code, committing, or merging.

### Subsequent Sequence (After `docs/ml_audit.md`)
1. Review audit findings together and agree on required fixes.
2. Implement **only approved fixes** (e.g., bundle metadata, age-date alignment if desired, optional cleanup of `ml_evaluation_report.json` git tracking vs `.gitignore`, re-running online `python -m src.ml.train` once finalized so W&B artifacts match the exact final code!).
3. Re-run `pytest -v`, `notebooks/06_ml_data_preparation.ipynb`, and interactive Tab 1–5 browser smoke test.
4. Review final diff, make clean conventional commits on `feat/ml-pipeline`, and merge (`--no-ff`) into `dev`.
5. **Later planned milestones (NOT yet started):** Optional bounded W&B hyperparameter sweep (`src/ml/sweep.py` review), final UI/README polish with screenshots, merge `dev -> main`, **Hugging Face Spaces** deployment, and demo video recording.

---

## 10. Checklist for the Next Developer
- [ ] Confirm you are on `feat/ml-pipeline` (`git branch --show-current`) and `git status` shows the `11` modified + `7` untracked files above untouched.
- [ ] Run `.\.venv\Scripts\python.exe -m pytest -v` locally to verify `26 passed` in your environment.
- [ ] Read `docs/decisions.md`, `docs/ml_feasibility.md`, and `docs/data_quality_report.md` before inspecting `src/ml/*`.
- [ ] Perform the independent audit (inspection-only) and write `docs/ml_audit.md` with severity ratings and verdict (`APPROVE` / `APPROVE AFTER FIXES` / `REJECT`).
- [ ] Wait for team review before applying fixes, re-running online W&B tracking, committing, or merging into `dev`.
