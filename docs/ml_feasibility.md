# Milestone 3A — Machine Learning Feasibility Study & Strategy Proposal

**Project:** Paris 2024 Olympics Analytics & ML Platform (SEDS 2026)  
**Scope:** CRISP-DM Modeling Feasibility Assessment (Pre-Implementation Gate)  
**Status:** **PROPOSED — AWAITING TEAM & PROFESSOR APPROVAL** (No models trained yet)

---

## Executive Summary

An empirical audit of all 13 core CSV tables, 45 sport-specific results CSVs (`data/raw/results/*.csv`, 21,316 rows), and curated NOC reference mappings (`data/reference/noc_country_continent.csv`) shows that **Paris 2024 is a single completed Olympic edition** with zero historical editions, world rankings, Elo ratings, or macroeconomic priors. Consequently, any supervised ML model built solely on this dataset learns **cross-sectional pre-Games structural and demographic associations within Paris 2024**, not longitudinal forecasts for future Olympic Games (e.g., Los Angeles 2028).

Across five empirically evaluated problem formulations:

- **Strongest methodologically sound primary task:** **Candidate 4 — `NOC × Sport` Delegation Medal Classification** (`n = 2,059` country–sport delegations covering all 206 NOCs, all 45 sports, and all 1,044 event medals; positive rate `23.80%`). It avoids the severe `71.3%` team-teammate duplication and `54.2%`–`97.1%` MNAR physical-measurement bias present at the individual-athlete level, joins cleanly to event-level `medals.csv`, and validates cleanly via `StratifiedGroupKFold(groups=country_code)`.
- **Viable alternative if individual-athlete UI inference is preferred:** **Candidate 1 — Athlete-Level Medal Classification** (`n = 10,924` actual athletes; positive rate `18.37%`), provided strict anti-leakage exclusions, MNAR drops (`height`, `weight`, `coach`, profile bio fields), and team-cluster/NOC group splitting are enforced.
- **Not recommended as primary tasks:** **Candidate 2 (Team-Level, `teams.csv`)** due to `n = 1,698` covering only 28/45 sports and severe post-hoc leakage in `current`/`events`; **Candidate 3A (Match Outcome in `results/*.csv`)** due to absence of pre-match rankings/seeds across 2,935 matches; and **Candidate 3B (Within-Tournament Stage Advancement)** because preliminary stage results are mid-tournament rather than pre-event predictors and exclude 45 single-stage events.

---

## 1. Candidate-Task Comparison Table

| Dimension | Candidate 1: Athlete Medal Classification | Candidate 2: Team Medal Classification | Candidate 3A: Match Outcome (`results/*.csv`) | Candidate 3B: Stage-to-Final / Medal (`results/*.csv`) | **Candidate 4 (Recommended): `NOC × Sport` Delegation Medal** |
|---|---|---|---|---|---|
| **Prediction Unit** | Individual actual athlete (`athletes.csv`, `function != "Alternate Athlete"`) | Registered squad/pair (`teams.csv`) | Paired 2-sided match `(Side A vs Side B)` in `result_WLT ∈ {W, L}` | Participant–event entry with preliminary stage (`results/*.csv`) | National delegation in one sport `(country_code, discipline)` |
| **Sample Size (`N`)** | `10,924` (`11,113` if alternates kept) | `1,698` across `28` sports (`104` NOCs) | `2,935` matches (`5,870` rows) across `21` sports | `4,876` multi-date participant–events (`284` events; `45` single-stage excluded) | **`2,059`** across **`45` sports** & **`206` NOCs** |
| **Target Definition** | `1` if `code` in `medallists.csv` with `is_medallist == True` | `1` if `teams.code` matches `medals.code` | `1` if arbitrarily ordered Side A has `result_WLT == "W"` | `1` if reaches Final or wins medal after Stage 1 | **`1` if `(country_code, discipline)` has `>= 1` medal in `medals.csv`** |
| **Positive Class Rate** | `2,007 / 10,924` (`18.37%`) | `284 / 1,698` (`16.73%`) | `50.0%` (symmetric pairing; `26` ties excluded) | Sport-dependent; heterogeneous criteria | **`490 / 2,059` (`23.80%`)** |
| **Dummy / Prior Baselines** | Maj Acc `81.63%` · PR-AUC `0.1837` · LogLoss `0.4770` · Brier `0.1500` | Maj Acc `83.27%` · PR-AUC `0.1673` · LogLoss `0.4515` · Brier `0.1393` | Maj Acc `50.00%` · LogLoss `0.6931` · Brier `0.2500` | Varies by event draw | **Maj Acc `76.20%` · PR-AUC `0.2380` · LogLoss `0.5487` · Brier `0.1813`** |
| **Olympic Coverage** | 100% of athletes (`2,007` medallists; excludes `6` alternate medallists) | `27.2%` of medals (`284/1,044`), `28/45` sports | Only `21/45` head-to-head sports (`1,826` athletes, `517` teams) | Excludes `45` single-stage events (`329` total) | **100% of NOCs (`206`), 100% of sports (`45`), 100% of medals (`1,044`)** |
| **Dominant Risk / Weakness** | `71.3%` of medallists win in `281` team squads (teammate clustering); `54.2%`/`97.1%` height/weight missingness (MNAR) | `current=False` (`356`) & `events=NaN` (`321`) both have `0.0%` medals (leakage); `85.5%` missing coaches; tiny `N` | **Zero pre-match strength features** (no seeds, rankings, Elo); `start_order`/`bib` missing in most combat/racket sports | **Mid-tournament, not pre-event**; heterogeneous units (`TIME`, `POINTS`, `DISTANCE`, `SETS`); `qualification_mark` leaks rules | Smaller `N` (`2,059`) than Athlete-level; `1` row (`INA × Badminton`) depends on `medals.csv` vs `medals_total.csv`; cross-sectional Paris-2024 scope |
| **Feasibility Verdict** | **Secondary / Conditional** (requires strict grouping & feature pruning) | **Rejected** (too small + administrative leakage + incomplete coverage) | **Infeasible** (no pre-match skill signal) | **Rejected as primary task** (mid-tournament leakage risk & incompatible units) | **Primary Recommended Task** |

*(Note: A 5th formulation — `Athlete × Event` exploded entries, `14,672` rows — was also tested and rejected because `12` actual `Triathlon Mixed Relay` medallists lack that event in `athletes.events`, `14` event names spanning `55` rows collide across sports unless keyed by `(discipline, event)`, and exploding creates severe multi-level athlete + team clustering without event-level performance features.)*

---

## 2. Target and Prediction-Unit Analysis

### Candidate 1 — Athlete-Level Medal Classification
- **Population choice:** Using `10,924` actual athletes (`function != "Alternate Athlete"`) rather than `11,113` matches Milestone 1/2 decisions, though `medallists.csv` records **`6` Alternate Athletes with `is_medallist == True`** (`1` Equestrian Eventing Team, `1` Cycling Track Women's Team Pursuit, `4` Volleyball) and `20` alternates with `is_medallist == False`.
- **Target construction nuance:** In `medallists.csv` (`2,315` rows: `2,268` `True`, `47` `False`), all `47` `is_medallist == False` rows occur in `TEAM` (`45`) or `HTEAM` (`2`) events, and `6` of those `47` athletes won a `True` medal in another entry (`41` pure `False`). Positive target must strictly require `is_medallist == True`.
- **Unit dependence (Critical):** Of the `2,007` medal-winning actual athletes (plus `6` alternates = `2,013` unique `code_athlete`), **`1,305` (`65.0%`) won exclusively in team/pair events** (`TEAM`, `HTEAM`, `COUP`, `HCOUP`), `127` won in both individual and team/pair events, and only `581` (`28.9%`) won exclusively in individual events (`ATH`, `HATH`). Overall, `281` team/pair medal squads account for `1,508` medallist entries (median `4`, max `22` athletes per squad). Because teammates share identical `country_code`, `discipline`, `events`, and outcome, treating athletes as i.i.d. observations inflates effective sample size and leaks squad outcomes under random CV.

### Candidate 2 — Team-Level Medal Classification
- **Population:** `1,698` unique `teams.code` rows across `28` disciplines and `104` NOCs (`team_gender`: `W=665`, `M=647`, `X=325`, `O=61`).
- **Target alignment:** Exactly `284 / 284` team-type medals (`TEAM=147`, `HTEAM=100`, `HCOUP=21`, `COUP=16`) match `teams.code` (`16.73%` positive rate).
- **Structural defects:** Aside from covering only `27.2%` of Paris 2024 medals, `356` teams have `current == False` (`0 / 356` medals = `0.0%`), and `321` teams have missing `events` (`0 / 321` medals = `0.0%`; `320` overlap with `current == False`, predominantly `Swimming=259` and `Athletics=37` relay squads).

### Candidate 3A & 3B — Sport Results (`results/*.csv`, `21,316` rows)
- **3A (Match outcomes):** Filtering `result_WLT ∈ {'W', 'L'}` yields `5,870` rows across `21` sports (`26` `T` ties excluded), which group with 100% precision (`2,935` exact pairs) on `(_sport_file, event_name, stage_code, date)`. Every match has one `W` (`1,826` unique `Person` codes, `517` unique `Team` codes) and one `L`. However, **no pre-match skill/form features exist**, so pairing yields a `50/50` task with near-zero predictable signal beyond NOC macro-strength.
- **3B (Stage advancement):** Across `329` events in `results/*.csv`, `284` are multi-stage and `45` are single-stage finals; `4,876` of `8,520` unique `(sport, event, participant)` pairs have `>= 2` distinct timestamps. Scoring uses `16+` incompatible `result_type` units (`POINTS`, `TIME`, `DISTANCE`, `STROKES`, `SCORE`, `SETS`, etc.), and `rank` is missing in `32.62%` of rows (including `0%` in `SCORE`/`SETS` sports).

### Candidate 4 — `NOC × Sport` Delegation Medal Classification *(Recommended)*
- **Population construction:** Grouping actual athletes (`10,924` rows) by `(country_code, discipline)` after normalizing the `3` bracketed discipline strings (`[Athletics]` × 2, `[Equestrian]` × 1 — all `current == False`) produces **`2,059` unique NOC–sport delegations** across all `206` NOCs (median `5`, mean `10.0`, max `45` disciplines per NOC) and all `45` sports.
- **Target alignment:** Joining to `medals.csv` yields `490` positive (`>= 1` medal, `23.80%`) and `1,569` negative delegations, accounting for **`1,044 / 1,044` (`100%`)** of event-level medals (`0` unmatched `(country_code, discipline)` medals).
- **Sensitivity to `INA` discrepancy:** Indonesia's `medals.csv` Bronze medal (`Badminton — Women's Singles`, `1926315`) is absent from `medals_total.csv`, while its `2` Golds are in `Sport Climbing` and `Weightlifting`. Thus only **`1` row out of `2,059` (`0.049%`)** — `(INA, Badminton)` — depends on the unresolved `1,044` vs `1,043` rule (`docs/decisions.md` #1).

---

## 3. Leakage Analysis

Strict pre-event prediction requires removing both **direct outcome columns** and **post-hoc administrative / Missingness-Not-At-Random (MNAR) proxies**:

| Feature / Field | Dataset | Empirical Leakage / Artifact Evidence | Action |
|---|---|---|---|
| `medals` / `medallists` / `medals_total` aggregates | Core | Direct target construction | **Strictly excluded from X** |
| `result`, `result_diff`, `result_WLT`, `rank`, `result_IRM`, `qualification_mark` | `results/*.csv` | Direct competition outcome or post-round qualification badge (`Q=1,124`, `q=219`, etc.) | **Strictly excluded** |
| `teams.current` & `teams.events.isna()` | `teams.csv` | `current=False` (`356` rows) has **`0.0%` medals**; `events=NaN` (`321` rows) has **`0.0%` medals** (`100%` of `284` medals have `current=True` & non-null `events`) | **Target leakage — excluded** |
| `athletes.current` | `athletes.csv` | Only `3` rows (`1972077`, `1899865`, `1924402`) have `current=False` (`0` medals, missing bio/nationality, unparsed `[Sport]` brackets) | **Administrative flag — excluded** |
| `athletes.height` (`54.23%` zero/NaN) | `athletes.csv` | `0%` recorded in `30/45` sports vs `>95%` in `14/45` sports (`Judo = 0.5%`); missingness acts as a sport identifier, and medal rate differs (`19.54%` missing vs `16.99%` present) | **Drop in Candidate 4; exclude/ablate in Candidate 1** |
| `athletes.weight` (`97.06%` zero/NaN) | `athletes.csv` | Only `316` non-zero athletes (`24.68%` medal rate vs `18.18%` when missing) | **Drop everywhere** |
| `athletes.coach` / `birth_country` / bio text (`hobbies`, `reason`, `ritual`, etc.) | `athletes.csv` | Strong federation/reporting MNAR: `has_coach=True` (`8,158`) has `20.59%` medal rate vs `11.82%` for `False` (`2,766`); `has_birth_country=True` has `19.24%` vs `12.98%` | **Drop (administrative MNAR bias)** |
| `athletes.events` count (`n_events`) | `athletes.csv` | Generally entry roster, but `12` actual `Triathlon Mixed Relay` medallists lack `Mixed Relay` in `athletes.events`; relay participation can reflect final roster selection | **Include only with sensitivity ablation (`with` vs `without` event-count feature)** |
| `bib` / `start_order` | `results/*.csv` | Missing in `55.56%` / `34.09%` of results; absent in key W/L sports (`Boxing`, `Judo`, `Badminton`, `Tennis`, `Table Tennis`) and sometimes seeded from prior rounds | **Excluded** |
| Raw `country_code` one-hot / target encoding under NOC CV | `athletes.csv` / `nocs.csv` | Memorizes Paris 2024 country labels; generalizes poorly when unseen NOCs are held out in GroupKFold | **Replace with `continent`, `is_host`, & delegation-structure features** |

---

## 4. Feature Availability at Prediction Time

### For Primary Recommended Task (`Candidate 4: NOC × Sport`, `n = 2,059`)
All proposed predictors exist pre-competition from the official Olympic entry roster and verified static reference data (`noc_country_continent.csv`), with **near-zero missingness**:

1. **`discipline` (categorical, `45` levels):** Sport entered (captures event structure, e.g., multi-medal pools like `Swimming`/`Athletics` vs single-tournament team sports).
2. **`continent` (categorical, `6` continents + `Unmapped` for `AIN`/`EOR`/`KOS`):** From `noc_country_continent.csv` (`Africa` `7.27%`, `South America` `13.77%`, `Oceania` `24.59%`, `Asia` `24.79%`, `North America` `28.03%`, `Europe` `30.45%`, `Unmapped` `21.74%`).
3. **`is_host` (binary):** `1` for `FRA` (`45` sport delegations), `0` otherwise.
4. **`n_athletes` (integer, `1`–`120`, median `2`, mean `5.32`):** Number of actual athletes sent by the NOC in that sport (`r = +0.3916` with `won_medal`).
5. **`noc_total_athletes` (integer) & `noc_n_sports` (integer, `1`–`45`):** Overall NOC delegation breadth/scale (available from the full NOC entry roster prior to competition).
6. **`pct_female` (float, `[0, 1]`, mean `0.478`):** Share of female athletes in that NOC–sport delegation (`0%` missing).
7. **`mean_age` (float) & `std_age` (float, `0` when `n_athletes == 1`):** Computed from `load_athletes()['age']` at `OLYMPICS_REFERENCE_DATE = 2024-07-26` (`(ref - birth_date).days / 365.25`, rounded to 1 decimal; `0%` missing birth dates).
8. **`n_unique_events_entered` (integer, `1`–`45`, `r = +0.4283`):** Optional feature computed from `athletes.events`, tested via explicit ablation because `12` actual relay medallists omit `Mixed Relay` in `athletes.events`.

### If Secondary Task (`Candidate 1: Athlete-Level`, `n = 10,924`) is Selected Instead
Usable leak-free pre-event features shrink to: `discipline` (`45` sports), `gender` (`Male`/`Female`, `0%` missing), `age_2024` (`12`–`65`, `0%` missing), `continent` + `is_host`, `noc_total_athletes` (`r = +0.2089`), `noc_sport_athletes` (`r = +0.0802`), and `n_events` (`1`–`9`, `r = +0.0917`, with ablation). **No athletic performance history exists to separate two teammates of the same NOC, sport, gender, and age.**

---

## 5. Recommended Validation Strategy

### Why Random Row Splitting Fails
- In **Candidate 4 (`NOC × Sport`)**, the same country appears across up to `45` sports. A random split leaks a country's macro Olympic funding/strength (`USA`, `CHN`, `GBR` in 40+ rows) across train and test folds.
- In **Candidate 1 (`Athlete-Level`)**, random splitting is far worse: **`71.3%` of medallists belong to `281` team/pair squads**, so teammates from the exact same winning squad (`USA` Basketball, `FRA` Handball) appear in both training and test sets, artificially inflating CV metrics.

### Recommended CV Design
- **For Candidate 4 (`NOC × Sport`):** Use **5-fold `StratifiedGroupKFold(groups=country_code)`** as the primary validation protocol. Each fold evaluates generalization to **completely unseen NOCs** (`~41` NOCs per fold) while preserving the `~23.8%` positive rate. No `country_code` identifier or target-encoded NOC feature is allowed inside the feature pipeline.
  - *Complementary stress check:* Also report a secondary 5-fold `StratifiedGroupKFold(groups=discipline)` run during evaluation to test whether size/demographic patterns generalize across unseen sports.
- **If Candidate 1 (`Athlete-Level`) is approved instead:** Use 5-fold `StratifiedGroupKFold` grouped by **`country_code`** (strict NOC generalization) *and* report a comparison split grouped by **`squad_or_athlete_group = (country_code, discipline)`** to show how much accuracy comes from teammate clustering versus individual traits.
- **Holdout discipline:** Split `80/20` *grouped* by `country_code` (`~165` NOCs train/CV, `~41` NOCs final untouched holdout) before running any W&B sweep, so threshold tuning and hyperparameter search never touch the final `20%` test NOCs.

---

## 6. Recommended Model Lineup (2-Person Team Scope)

Keep the comparison concise, reproducible, and disciplined — **exactly 3 models** evaluated under identical `StratifiedGroupKFold` folds:

1. **Baseline — `DummyClassifier(strategy="prior")`:** Predicts the training-fold positive prevalence (`~0.238`). Establishes non-informative PR-AUC (`~0.238`), ROC-AUC (`0.500`), Log-Loss (`0.5487`), and Brier Score (`0.1813`).
2. **Interpretable Linear Model — Regularized `LogisticRegression` (L2, `OneHotEncoder` + `StandardScaler`):** Directly inspects log-odds coefficients across `continent`, `discipline`, `is_host`, `log(n_athletes)`, `log(noc_total_athletes)`, `mean_age`, and `pct_female`. Compare unweighted vs balanced weighting (`class_weight="balanced"`) on discrimination vs calibration.
3. **Non-Linear Tree Model (Justified) — `HistGradientBoostingClassifier` (or `XGBClassifier`):** Justified specifically because **team size effects are non-linear and sport-dependent** (e.g., `n_athletes = 12` in `Basketball` means 1 squad contesting 1 medal, whereas `n_athletes = 12` in `Swimming` or `Athletics` represents multiple individual medal contenders across `~30+` events). Constrain depth (`max_depth ∈ {2, 3, 4}`) and leaf size (`min_samples_leaf ∈ {15, 20, 40}`) to prevent overfitting on `n = 2,059`.

### Metrics, Calibration & Explainability
- **Primary metrics:** **PR-AUC (`average_precision_score`)** and **ROC-AUC** (rank quality under `23.8%` imbalance; never select models by raw accuracy).
- **Thresholded & calibration metrics:** **F1** / **Balanced Accuracy** (threshold chosen on out-of-fold CV predictions only), **Brier Score**, **Log-Loss**, and **calibration reliability curve**.
- **Probability calibration:** Apply **Platt scaling (`CalibratedClassifierCV(method="sigmoid", cv=5)` with internal `GroupKFold` / out-of-fold calibration)** — preferring sigmoid over isotonic at `n ≈ 1,650` training rows to avoid step-function overfitting. In the Gradio UI, display calibrated probabilities with explicit scope text: *"In-sample Paris 2024 cross-validated delegation estimate — not a forecast for future Olympic Games."*
- **Explainability:** Standardized coefficients/odds ratios for Logistic Regression; **TreeSHAP (`shap.TreeExplainer`)** for the final tree model, supplemented by **grouped permutation importance** because size features (`n_athletes`, `noc_total_athletes`, `noc_n_sports`) are collinear and SHAP splits credit across correlated predictors.

### W&B Experiment-Tracking Design
- **Dataset Artifact:** Versioned `paris2024-ml-dataset` (`data/processed/...` Parquet/CSV) with metadata logging row count, positive rate, group key (`country_code`), and dropped leakage columns.
- **Experiment Runs & Bounded Sweep:** Log every CV fold's mean/std PR-AUC, ROC-AUC, Brier, Log-Loss, and confusion matrix/PR curve plots; cap the W&B sweep in `src/ml/sweep.py` to `12–15` Bayesian/grid trials optimizing `cv_pr_auc` (tuning `C` for LogReg; `max_depth`, `learning_rate`, `min_samples_leaf`, `l2_regularization` for tree).
- **Model Artifact & Inference Monitoring:** Register the best calibrated pipeline (`joblib`) as a W&B `model` artifact, and wire `src/monitoring/wandb_logger.py` to log inputs, calibrated probability, latency, artifact version, and optional user feedback (with graceful offline no-op when `WANDB_API_KEY` is absent).

---

## 7. Final Recommendation & Limitations

**Recommendation:** Adopt **Candidate 4 (`NOC × Sport` Delegation Medal Classification, `n = 2,059`)** as the Milestone 3B ML task, evaluated with **5-fold `StratifiedGroupKFold(groups=country_code)`** across **Dummy Prior → Logistic Regression → Calibrated HistGradientBoosting/XGBoost**, optimizing **PR-AUC** and **Brier Score**. Keep **Candidate 1 (`Athlete-Level`)** as the documented fallback *only* if the team/professor explicitly prefers per-athlete UI predictions despite teammate clustering (`71.3%`) and sparse pre-event individual predictors.

### Explicit Methodological Limitations
1. **Single-edition cross-sectional data:** Paris 2024 only; cannot measure temporal drift or predict LA 2028 performance.
2. **Missing external domain priors:** No pre-2024 world rankings, qualification marks, NOC Olympic funding, GDP, or population exist in `data/raw/`.
3. **Unresolved `INA` edge case:** `(INA, Badminton)` flips label depending on whether `medals.csv` (`1,044`) or `medals_total.csv` (`1,043`) is adopted (`1/2,059 = 0.049%`).
4. **Class-balance & small-sample variance:** `490` positive `NOC × Sport` delegations across `45` sports means per-sport rare-event stability requires strong regularization and shallow trees.

---

## 8. Questions Requiring Team / Professor Approval

Before writing any feature engineering, training script, sweep, SHAP, or UI prediction code in Milestone 3B:

1. **Primary ML Task Choice:** Approve **Candidate 4 (`NOC × Sport` Delegation Medal Classification, `n = 2,059`)** as the primary task, OR instruct us to use **Candidate 1 (Athlete-Level Medal Classification, `n = 10,924`)** under NOC/squad group-CV rules?
2. **Tree Model Choice:** Within our 3-model comparison, do you prefer scikit-learn's `HistGradientBoostingClassifier` (zero extra dependency variance, native missing support) or `XGBClassifier` (`xgboost` is already in `requirements.txt`)?
3. **`n_unique_events_entered` Feature Rule:** Include event-entry count from `athletes.events` (noting `12` Triathlon Mixed Relay actual medallists omit `Mixed Relay` there), or exclude `athletes.events` in the primary feature set and report it only as an ablation?
4. **Milestone 1 Open Decisions (`docs/decisions.md`):** Confirm whether `medals.csv` (`1,044`, keeping `INA` Bronze) is the official medal target source for ML (`INA × Badminton`).

---

## 9. Milestone 3B — Authorized Implementation & Empirical Results

**Status:** **IMPLEMENTED ON `feat/ml-pipeline` (AWAITING TEAM REVIEW BEFORE MERGE / DEPLOYMENT)**

### 9.1 Approved Target & Delegation Validation (`n = 2,059`)
- `validate_participating_delegations()` (`src/ml/features.py`) verified that all **`2,059`** `(country_code, discipline)` observations across **`206`** NOCs and **`45`** sports originate from actual participating athletes (`function != "Alternate Athlete"`), with **`490`** medal-winning delegations (`23.80%`) and **`1,569`** non-medalling participating delegations (`76.20%`), covering all **`1,044`** medals in `medals.csv` (including `(INA, Badminton) = 1`).
- Verification checks confirmed **`0`** delegations entered solely by alternates and **`0`** unmatched `(country_code, discipline)` medals. (Non-participating historical NOC codes appearing in `teams.csv`—`GDR`, `EUN`, `FRG`, `RUS`, `URS`—are excluded by construction because they have no Paris 2024 athletes.)

### 9.2 Frozen Primary Feature Set (`9` Pre-Event Features, `0.00%` Missing)
All `country_code` identifiers, `n_unique_events_entered` (ablation-only), medal counts, MNAR athlete fields (`height`, `weight`, `coach`), and `results/*.csv` post-event fields are strictly barred via `assert_no_leakage_columns()` in `src/ml/features.py`:
- Categorical (`2`): `discipline` (`45` sports), `continent` (`6` continents + `'Unmapped'` for `AIN`/`EOR`/`KOS`).
- Numeric (`7`): `is_host` (`1` for `FRA`), `n_athletes`, `noc_total_athletes`, `noc_n_sports` (`log1p` + `StandardScaler` inside Linear `ColumnTransformer`), `pct_female`, `mean_age`, `std_age` (`ddof=0`, `0.0` when `n_athletes == 1`).

### 9.3 Primary Country-Grouped CV (`80%`, `n = 1,656`, `167` NOCs, `394` Positives) & Untouched Holdout (`20%`, `n = 403`, `39` NOCs, `96` Positives)

| Model | 5-Fold Country CV PR-AUC (Mean ± SD) | 5-Fold Country CV ROC-AUC | Holdout PR-AUC | Holdout ROC-AUC | Holdout Precision / Recall / F1 (Threshold) | Holdout Brier / Log-Loss | Holdout Confusion Matrix (`TN/FP/FN/TP`) |
|---|---|---|---|---|---|---|---|
| `dummy_prior` | `0.2379 ± 0.0051` | `0.5000 ± 0.0000` | `0.2382` | `0.5000` | `0.0000 / 0.0000 / 0.0000` (`0.50`) | `0.1815 / 0.5490` | `307 / 0 / 96 / 0` |
| **`logistic_regression` (Selected)** | **`0.6463 ± 0.0420`** | **`0.8570 ± 0.0264`** | `0.7270` | `0.8934` | `0.5878 / 0.8021 / 0.6784` (`0.26`) | `0.1100 / 0.3434` | `253 / 54 / 19 / 77` |
| `hist_gradient_boosting` (Calibrated) | `0.6022 ± 0.0659` | `0.8457 ± 0.0280` | `0.7393` | `0.9046` | `0.5526 / 0.8750 / 0.6774` (`0.26`) | `0.1065 / 0.3367` | `239 / 68 / 12 / 84` |

- **Model Selection Discipline:** `logistic_regression` outperformed `hist_gradient_boosting` on the 5-fold country-grouped CV primary metric (**`0.6463`** vs **`0.6022`** PR-AUC, lower variance `±0.0420` vs `±0.0659`, and lower CV Brier **`0.1274`** vs **`0.1311`**), so it was selected automatically by CV without peeking at the holdout split.

### 9.4 Ablation (`+ n_unique_events_entered`) & Discipline-Grouped Stress Test (Reported Separately)
- **Ablation (`+ n_unique_events_entered`, same 80/20 splits):** Raises 5-fold CV PR-AUC to **`0.6677 ± 0.0450`** (`LogisticRegression`, holdout `0.7496`) and **`0.6509 ± 0.0573`** (`HistGradientBoosting`, holdout `0.7821`). Excluded from the primary model because `12` actual `Triathlon Mixed Relay` medallists lack that event in `athletes.events`.
- **Discipline-Grouped Stress Test (`StratifiedGroupKFold(groups=discipline)` across all `2,059` rows, `8–10` unseen sports and `86–113` positives per fold):**
  - `dummy_prior`: PR-AUC `0.2379 ± 0.0184`, ROC-AUC `0.5000`, Brier `0.1815`
  - `logistic_regression`: PR-AUC `0.6051 ± 0.0608`, ROC-AUC `0.8382 ± 0.0280`, Brier `0.1395 ± 0.0160`
  - `hist_gradient_boosting`: PR-AUC `0.6214 ± 0.0467`, ROC-AUC `0.8440 ± 0.0197`, Brier `0.1303 ± 0.0113`
  - Demonstrates that delegation scale and continent patterns retain strong cross-sport transfer even on unseen disciplines, while `LogisticRegression` loses its discipline-specific roster offsets.

### 9.5 Explainability & Collinearity Findings
- **Logistic Regression Standardized Log-Odds & Odds Ratios (`C=0.5`, `log1p` counts + `StandardScaler`):**
  - Large sport-delegation size increases odds (`log1p(n_athletes)`: `coef = +1.3513`, `OR = 3.86` per 1 SD in the serving fit), paired with negative offsets for large-squad team sports (`Football` `coef = -1.5739` / `OR = 0.21`, `Basketball` `-1.3896`, `Volleyball` `-1.2825` on the 80% fit) and positive offsets for weight-class/multi-bracket individual sports (`Weightlifting` `+1.5634` / `OR = 4.78`, `Taekwondo` `+1.5269`, `Boxing` `+1.4606`). Larger overall NOC scale (`noc_total_athletes`: `coef = +0.5932`, `OR = 1.81`) and Asian/North American/European delegations show higher medal odds than African delegations (`-0.6921` / `OR = 0.50`) *within Paris 2024* (associative, non-causal).
- **HistGradientBoosting TreeSHAP (`shap 0.51.0`) & Grouped Permutation Importance (20 repeats on `n = 403` holdout):**
  - Top holdout `mean(|SHAP|)`: `n_athletes` (`1.0784`), `discipline` (`0.2990`), `noc_total_athletes` (`0.2959`), `std_age` (`0.2571`), `continent` (`0.2109`), `pct_female` (`0.1251`). (`is_host` = `0.0` on holdout because `FRA` fell inside the 80% training NOCs.)
  - Single-feature PR-AUC drop: `n_athletes` (`0.3221 ± 0.0346`), `pct_female` (`0.0862 ± 0.0233`), `noc_total_athletes` (`0.0564 ± 0.0144`), `discipline` (`0.0384 ± 0.0272`), `noc_n_sports` (`0.0072`).
  - **Correlated delegation-size block permutation (`{n_athletes, noc_total_athletes, noc_n_sports}` shuffled jointly):** drops holdout PR-AUC from `0.7393` by **`0.4079 ± 0.0261`**, confirming strong collinearity across size features where individual SHAP/permutation values split shared importance.

### 9.6 W&B & Gradio Integration
- `python -m src.ml.train` executed online against project `paris2024-olympics-ml`, logging dataset artifact `paris2024-noc-sport-dataset` (`data/processed/noc_sport_dataset.parquet`), fold-level & holdout/ablation/stress-test metrics, calibration tables, and model artifact `paris2024-noc-sport-model` (`models/noc_sport_model.joblib`), with automatic offline fallback when credentials are absent.
- `src/tabs/ml_tab.py` and `src/ml/predict.py` now provide interactive `NOC × Sport` pre-event inference, optional Paris 2024 delegation preset loading (strictly excluding `country_code` from model features), local explanation charts (`LogisticRegression` log-odds & `HistGradientBoosting` TreeSHAP), holdout comparison/calibration/permutation charts, and offline-safe telemetry via `WandbInferenceLogger`.
