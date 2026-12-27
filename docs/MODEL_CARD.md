# Model Card — Paris 2024 NOC × Sport Medal Prediction Suite

## 1. Model Overview & Scope

This repository trains two paired, leak-free pre-Games tabular models on the Kaggle **Paris 2024 Olympic Summer Games** dataset (`2,059` observed `(country_code, discipline)` delegation rows across `206` NOCs and `45` Olympic disciplines):

1. **Binary Medal Classifier (`models/noc_sport_model.joblib`)** — estimates $P(\text{won\_medal} = 1 \mid \mathbf{x})$ (whether an NOC delegation wins at least one medal in a given discipline). Selected model by 5-fold GroupKFold CV PR-AUC: **`logistic_regression`** (with tuned operating threshold `0.26`).
2. **Expected Medal-Count Regressor (`models/noc_sport_regressor.joblib`)** — estimates $E[\text{total\_medals} \mid \mathbf{x}]$ alongside an **80% Mondrian split-conformal prediction interval**. Selected model by 5-fold GroupKFold CV Poisson deviance / MAE: **`hist_gradient_boosting_poisson`** (outperforming `dummy_mean`, `poisson_regressor`, and `hurdle_poisson`).

> **Scope Disclaimer:** Both models are **cross-sectional pre-Games delegation models** evaluated on unseen countries via NOC-grouped cross-validation (`GroupKFold(country_code)`). They capture structural delegation-size, host-status, sport-pool, and demographic patterns observed in Paris 2024, **not** multi-edition historical team strength or athlete-level odds. In-progress tournament feeds (`results/*.csv`) are strictly excluded from all ML features and quarantined to Tab 4 (*Competition & Results*) analytics.

---

## 2. Dataset & Leakage-Free Feature Set

- **Unit of observation:** One row per observed `(country_code, discipline)` pair in Paris 2024 (`2,059` rows; `490` medal-winning positive rows, `23.80%` positive rate; `1,569` zero-medal rows, `76.20%` zero fraction; `1,044` total event medals covered; `0` alternate-only or unmatched delegations).
- **Split protocol (zero NOC overlap):**
  - Primary 5-fold `StratifiedGroupKFold(group=country_code)` development / holdout split: `1,656` dev rows (`167` NOCs, `394` positives) and `403` locked holdout rows (`39` NOCs, `96` positives, `23.82%` positive rate).
  - Inner 5-fold `StratifiedGroupKFold(group=country_code)` CV on the dev split for hyperparameter tuning (`src/ml/sweep.py`), threshold tuning, and out-of-fold (OOF) residual & subgroup audits.
  - Secondary discipline-grouped stress test (`GroupKFold(group=discipline)`) to measure transfer to unseen sports.
- **Primary 10 pre-Games features:**
  - Categorical (`2`): `discipline`, `continent`
  - Numeric (`8`): `is_host`, `sport_n_events`, `n_athletes`, `noc_total_athletes`, `noc_n_sports`, `pct_female`, `mean_age`, `std_age`
- **Why `n_unique_events_entered` stays an ablation only:** Event-entry roster richness correlates strongly with delegation size and medal opportunity, so `train.py` reports it as a separate ablation (`PR-AUC 0.6675 ± 0.0461` for Logistic Regression vs. `0.6499 ± 0.0420` primary) rather than baking sparse per-event roster artifacts into the core 10-feature serving pipeline.
- **Forbidden post-outcome columns (never used in ML):** `results/*.csv` stage placements, `medals.csv`, `medals_total.csv`, `medallists.csv`, rankings, and podium flags.

---

## 3. Quantitative Performance

### 3.1 Binary Classification (`won_medal`)

| Model | Dev 5-Fold CV PR-AUC | Dev 5-Fold CV ROC-AUC | Dev 5-Fold CV Brier | Holdout PR-AUC | Holdout ROC-AUC | Holdout F1 @ `0.50` | Holdout F1 @ CV Thr | Holdout Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy_prior` | `0.2379 ± 0.0051` | `0.5000 ± 0.0000` | `0.1813 ± 0.0027` | `0.2382` | `0.5000` | `0.0000` | `0.0000` | `0.1815` |
| **`logistic_regression` (selected)** | **`0.6499 ± 0.0420`** | **`0.8574 ± 0.0255`** | `0.1272 ± 0.0083` | `0.7326` | `0.8945` | `0.5806` | `0.6812` (@ `0.26`) | `0.1093` |
| `hist_gradient_boosting` | `0.6487 ± 0.0543` | `0.8541 ± 0.0268` | **`0.1271 ± 0.0087`** | `0.7844` | `0.9112` | `0.6386` | `0.7013` (@ `0.30`) | `0.1024` |

- **Tuned operating threshold (`0.26` on `logistic_regression`):** Holdout Precision `0.5865`, Recall `0.8125`, Accuracy `0.8189` (`TN=252, FP=55, FN=18, TP=78`).
- **Unseen-Sport (`GroupKFold(discipline)`) stress test:** `logistic_regression` CV PR-AUC `0.6129 ± 0.0622` (ROC-AUC `0.8333 ± 0.0291`); `hist_gradient_boosting` CV PR-AUC `0.6494 ± 0.0437` (ROC-AUC `0.8486 ± 0.0178`).

### 3.2 Expected Medal Count Regression (`total_medals`)

| Model | Dev CV MAE | Dev CV Poisson Deviance | Dev CV Spearman $\rho$ | Holdout MAE | Holdout Poisson Deviance | Holdout RMSE | Holdout Spearman $\rho$ | Holdout Zero / Positive MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy_mean` | `0.7288 ± 0.0658` | `1.6707 ± 0.3406` | `0.0000` | `0.8779` | `2.6867` | `2.5688` | `0.0000` | `0.4777 / 2.1578` |
| `poisson_regressor` | `0.6160 ± 0.0732` | `1.1999 ± 0.2530` | `0.4800` | `0.7137` | `1.5957` | `2.3721` | `0.5866` | `0.3553 / 1.8598` |
| **`hist_gradient_boosting_poisson` (selected)** | **`0.4722 ± 0.0792`** | **`0.8262 ± 0.1235`** | `0.5399` | **`0.5412`** | **`0.8976`** | `2.0756` | **`0.6305`** | **`0.1834 / 1.6856`** |
| `hurdle_poisson` | `0.4758 ± 0.0761` | `0.8292 ± 0.1313` | **`0.5475`** | `0.5558` | `0.9221` | **`2.0481`** | `0.6062` | `0.1888 / 1.7296` |

---

## 4. Uncertainty Quantification

Every interactive prediction in Tab 5 pairs point estimates with two non-parametric uncertainty bands:

1. **Cross-Fold Epistemic Probability Range (`prob_low` – `prob_high`):** Minimum–maximum predicted probability across the 5 cross-validation fold models (`bundle["cv_fold_models"]`), quantifying sensitivity to which subset of training NOCs was held out.
2. **80% Mondrian Split-Conformal Medal Count Intervals (`[interval_low, interval_high]`):** Residual conformal quantiles $|y - \hat{y}|$ are calibrated from OOF residuals stratified across three prediction magnitude bins (`low`, `mid`, `high`).
   - Selected model (`hist_gradient_boosting_poisson`) bin quantiles: `low = 0.1567` (`n=956`), `mid = 0.7424` (`n=496`), `high = 2.6659` (`n=204`), `global_q = 0.6955`.
   - **Locked holdout empirical coverage (target `80.0%`):**
     - `hist_gradient_boosting_poisson`: **`81.64%`** (`mean_interval_width = 1.0269`, `n=403`)
     - `hurdle_poisson`: **`81.64%`** (`mean_interval_width = 0.9984`, `n=403`)
     - `poisson_regressor`: **`82.38%`** (`mean_interval_width = 1.1917`, `n=403`)
     - `dummy_mean`: `76.18%` (`mean_interval_width = 0.9900`, `n=403`)

---

## 5. Subgroup Error Analysis (OOF & Holdout)

Slice metrics below come from 5-fold `StratifiedGroupKFold(country_code)` out-of-fold predictions across all `2,059` `(country_code, discipline)` rows (`logistic_regression` at tuned threshold `0.26`):

### 5.1 OOF Slices — `logistic_regression`

**By Continent:**

| Continent | Rows | Positives | Pos Rate | PR-AUC | ROC-AUC | Brier | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Europe | `739` | `225` | `30.45%` | `0.6500` | `0.8130` | `0.1598` | `0.6314` |
| Asia | `480` | `119` | `24.79%` | `0.6987` | `0.8880` | `0.1167` | `0.6712` |
| Africa | `289` | `21` | `7.27%` | `0.4897` | `0.8925` | `0.0508` | `0.4762` |
| North America | `239` | `67` | `28.03%` | `0.7118` | `0.8601` | `0.1311` | `0.6829` |
| South America | `167` | `23` | `13.77%` | `0.5766` | `0.8753` | `0.0851` | `0.5600` |
| Oceania | `122` | `30` | `24.59%` | `0.7412` | `0.9025` | `0.1094` | `0.6571` |
| Unmapped (`AIN`, `EOR`, etc.) | `23` | `5` | `21.74%` | `0.2905` | `0.5778` | `0.1813` | `0.2000` |

**By Sport Medal-Pool Size:**

| Sport Pool | Rows | Positives | Pos Rate | PR-AUC | ROC-AUC | Brier | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Large Pool (`>10` events) | `928` | `223` | `24.03%` | `0.7627` | `0.9028` | `0.1037` | `0.6874` |
| Medium Pool (`3–10` events) | `707` | `162` | `22.91%` | `0.6365` | `0.8853` | `0.1174` | `0.6584` |
| Small Pool (`1–2` events) | `424` | `105` | `24.76%` | `0.4163` | `0.7335` | `0.1714` | `0.5161` |

**Diagnostic insight:** Discrimination is strongest in high-volume multi-event sports (`Large Pool PR-AUC 0.7627`, `ROC-AUC 0.9028`) and drops sharply in 1–2 event team/bracket sports (`Small Pool PR-AUC 0.4163`) and `Unmapped` NOCs (`PR-AUC 0.2905`), where single-elimination variance dominates pre-Games delegation headcount. On the locked holdout (`n=403`), `South America` had `22` rows with `0` positive medals (`PR-AUC/ROC-AUC` undefined, Brier `0.0293`).

---

## 6. OOF Residual Audit — Overperformers & Underperformers

Using OOF regression residuals (`actual_medals - oof_expected_medals`) from `hist_gradient_boosting_poisson`:

- **Top NOC-level overperformers (actual vs. OOF expected):**
  - `USA` (`North America`, 44 sports): `126` vs. `60.95` (`+65.05`) — boosted by `Athletics` (`34` vs. `4.97`, `+29.03`) and `Swimming` (`28` vs. `5.45`, `+22.55`), where headcount caps mask elite star concentration.
  - `CHN` (`Asia`, 42 sports): `91` vs. `50.32` (`+40.68`) — specialization in `Diving` (`11` vs. `2.56`, `+8.44`), `Swimming` (`+8.27`), `Shooting` (`+7.07`), `Artistic Gymnastics` (`+5.96`).
  - `GBR` (`Europe`, 32 sports): `65` vs. `34.02` (`+30.98`).
  - `KEN` (`Africa`, 6 sports): `11` vs. `2.62` (`+8.38`) — intense concentration in `Athletics` (`11` vs. `2.11`, `+8.89`).
- **Top NOC-level underperformers relative to delegation scale / host flag:**
  - `FRA` (`Europe`, 45 sports): `64` vs. `85.54` (`-21.54`) — the host-nation (`is_host=1`) universality quota places large delegations in sports without top-3 conversion (`Athletics`: `1` vs. `9.76`, `-8.76`; `Cycling Track`: `1` vs. `5.49`; `Rowing`: `0` vs. `4.20`).
  - `ESP` (`-17.26`), `POL` (`-14.34`), `JPN` (`-12.84`), `EGY` (`3` vs. `14.11`, `-11.11`).

These residuals directly illustrate the model's core inductive bias: **pre-Games delegation size alone under-predicts elite superpower conversion ceilings (USA/CHN/KEN) and over-predicts broad host/universality rosters (`is_host=1` on `FRA`).**

---

## 7. Intended Use, Limitations & Ethical Considerations

- **Intended Use:** Course demonstration (SEDS), pre-Games scenario exploration (*"what happens to predicted medal probability and interval if delegation size increases from 2 to 15?"*), and transparent error analysis of demographic/delegation predictors.
- **Out-of-Scope / Misuse:** Do **not** use for sports betting, athlete funding cuts, or causal claims (sending more athletes does not cause medals without competitive qualification).
- **Fairness & Coverage Notes:** Smaller NOCs and African/Unmapped delegations have lower positive rates and higher relative uncertainty (`Brier 0.0508` with `F1 0.4762` in Africa; `PR-AUC 0.2905` for `Unmapped`). Always inspect both `n_athletes` sensitivity and conformal intervals rather than thresholding point estimates in isolation.
