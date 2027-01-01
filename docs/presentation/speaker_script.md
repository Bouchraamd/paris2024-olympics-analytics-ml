# Timed Video Recording Script & Demo Guide (`~8m 30s`)

Use this script alongside [`docs/presentation/index.html`](index.html) opened in fullscreen (`F`) plus your live running app (`http://127.0.0.1:7860/`), W&B dashboard, and terminal.

**Recording Checklist Before Pressing Record:**
- Launch the app first: `.\.venv\Scripts\python.exe app.py` and keep `http://127.0.0.1:7860/` open in a clean browser tab at `110%` zoom (light theme).
- Open your W&B workspace (`paris2024-olympics-ml`) zoomed cleanly on the artifact lineage / run comparison tab (hide cluttered or constant charts).
- Open `docs/presentation/index.html` in fullscreen (`F`). Keep `Notes (N)` **off** while recording so the screen stays spotless.
- Audio target: normalize final voiceover to **`-14` to `-16 LUFS`**, trim silence > `0.5s`, and keep total length around **`8–9 minutes`**.

---

## Part 1 — Bouchra (Slides 1–4 + Slide 7 & Live Demo Part 1) | `~4m 15s`

### Slide 1 — Cover (`0:00 – 0:25`)
> "Hello everyone. Today we present **Beyond the Podium**, our end-to-end Paris 2024 Olympic Summer Games Analytics and Machine Learning platform for SEDS 2026.
> Rather than stopping at exploratory notebooks, we built an audit-verified data pipeline across `10,924` actual athletes, `206` NOCs, `45` sports, and `1,044` medals — culminating in a leak-free `NOC × Sport` medal predictor, Weights & Biases MLOps tracking, and a live 5-tab Gradio application."

### Slide 2 — Architecture (`0:25 – 1:10`)
> "Here is how the platform is engineered. All `13` core Kaggle tables, `45` per-sport results CSVs (`21,316` rows), and two curated static reference tables pass through a single deterministic layer, `src/data_loader.py`, without ever mutating raw files.
> From there, we separate two disciplined tracks: descriptive analytics powering Tabs 1 to 4, and a strictly pre-Games ML pipeline trained on `2,059` `NOC × Sport` delegations, tracked in W&B, guarded by `39` automated `pytest` tests and GitHub Actions CI."

### Slide 3 — Data Audit & Cleaning Rigor (`1:10 – 2:05`)
> "Auditing every raw CSV caught real data traps that blind preprocessing would miss.
> First, `height` and `weight` encode missing measurements as `0.0` — `54.28%` and `97.11%` respectively — with strong Missing-Not-At-Random bias tied to federation reporting.
> Second, `3` athlete records contained unparsed brackets like `[Athletics]` that inflated `45` sports to `47`, preliminary schedules had `72` sport-name aliases and `292` duplicate exports, and `474` technical officials belong to `14` International Federations rather than NOCs.
> We also exposed and preserved two domain edge cases instead of hiding them: the `1,044` vs `1,043` Indonesia Badminton Bronze discrepancy between `medals.csv` and `medals_total.csv`, and `47` `is_medallist=False` team rows — while keeping authentic extremes like 12-year-old Zheng Haohao and Victor Wembanyama intact."

### Slide 4 — Problem Framing & Anti-Leakage Boundary (`2:05 – 3:00`)
> "Next, we tested five ML problem formulations empirically before choosing one:
> - Athlete-level (`10,924` rows) suffers from severe teammate clustering: `71.3%` of medallists win inside `281` shared squads.
> - Team-level (`1,698` rows) covers only `28` of `45` sports and contains `0.0%` medal rates wherever `current=False` or `events` is missing — pure administrative leakage.
> - Head-to-head match prediction lacks pre-match seeds or Elo ratings, and stage-advancement tables in `results/*.csv` are mid-tournament data, so we quarantined them strictly to Tab 4 analytics.
> That led us to **Candidate 4: `NOC × Sport` delegation prediction** (`n = 2,059`, `490` positive = `23.80%`, `0.00%` missingness) using `10` strict pre-Games features — explicitly dropping `country_code` so the model can never memorize countries."

### Slide 7 — OOF Residual Discovery (`3:00 – 3:35`)
> "Before switching to Sarah for modeling details, look at what error analysis revealed across all `206` NOCs. Comparing actual medals to out-of-fold expected medals highlights superpower conversion — **USA (`+65.05`)**, **China (`+40.68`)**, and distance-running specialist **Kenya (`+8.38`)** — versus host nation **France (`-21.54`)**, where universality entries place large squads across all `45` sports. This discovery directly inspired our live Sports DNA comparator."

### Slide 8 — LIVE DEMO PART 1 (`3:35 – 4:45`)
*(Switch screen to `http://127.0.0.1:7860/`)*
> "Let's see this live in our app.
> 1. On **Overview**, global filters update all five KPIs and Gold-first rankings instantaneously, backed by `202` offline SVG country flags across every country dropdown.
> 2. On **Global Analysis**, we explore the ISO-3 world choropleth, continental breakdowns, and our custom **Head-to-Head NOC 'Sports DNA' Comparator**. Let's compare **France (`FRA`)** and **Kenya (`KEN`)**: the 5-axis radar shows France's broad universality profile versus Kenya's hyper-specialized podium efficiency, alongside the 206-NOC Conformal Surprise table. Right below, **Unsupervised KMeans + 2D PCA** (`91.5%` variance retained) groups all `206` delegations purely from pre-Games structure into four archetypes — showing `14` Multi-Sport Powerhouses accounting for `646` of `1,044` medals.
> 3. Quickly checking **Athletes**, searching shows clean initials avatars, explicit missing-measurement flags, and medal status. And in **Competition**, our geocoded Paris/France/Tahiti map pairs with **Path to the Podium** stage funnels built from all `45` `results/*.csv` files."

---

## Part 2 — Sarah (Slides 5–6, Slide 9 Live Demo Part 2, Slide 10–11) | `~4m 00s`

### Slide 5 — Country-Grouped Validation & Benchmarks (`4:45 – 5:45`)
*(Switch back to Slides 5 & 6)*
> "Now let's examine how we validated our models without country leakage.
> We split `2,059` rows by `country_code` into `80%` development (`167` NOCs, `1,656` rows) for 5-fold `StratifiedGroupKFold` cross-validation and a locked `20%` holdout of `39` completely unseen NOCs (`403` rows), plus an unseen-sport `GroupKFold(discipline)` stress test.
> On binary medal classification (`won_medal`), regularized **Logistic Regression** won primary CV PR-AUC (**`0.6499 ± 0.0420`**, Holdout `0.7326`, ROC-AUC `0.8945`), while Platt-calibrated **HistGradientBoosting** achieved `0.6487` CV PR-AUC and `0.7844` holdout PR-AUC — both holding strong even on unseen sports (`0.6129` / `0.6494`).
> For expected medal count (`total_medals`), **HGB Poisson** won CV Poisson deviance (`0.8262`, Holdout MAE `0.5412`), beating dummy, standard Poisson, and two-stage Hurdle Poisson baselines."

### Slide 6 — Conformal Uncertainty, SHAP & Subgroup Audits (`5:45 – 6:35`)
> "A core requirement of honest ML is knowing when your model is uncertain. Every count prediction includes an **80% Mondrian split-conformal interval** calibrated across magnitude bins, achieving **`81.64%` empirical coverage** on the locked holdout (`mean width 1.0269`).
> Explainability combines LogReg log-odds and TreeSHAP (`n_athletes` `0.970`, `std_age` `0.533`), while **grouped block permutation** proves our delegation-size features are strongly collinear (`r = 0.923`, jointly dropping holdout PR-AUC by `0.4483`).
> Finally, our subgroup slice audit exposes failure modes transparently: discrimination is strong in multi-event pools like Swimming (`0.7627` PR-AUC), but drops to `0.4163` in 1–2 event knockout sports where bracket luck dominates."

### Slide 9 — LIVE DEMO PART 2 (`6:35 – 7:35`)
*(Switch screen to `http://127.0.0.1:7860/` → `AI Prediction` tab)*
> "Let's test **Tab 5: AI Prediction** live. Remember `country_code` is strictly excluded from model inputs — presets only populate the `10` pre-Games delegation features.
> Let's load **`USA × Swimming`** and click Predict: we see both the calibrated medal probability (`[prob_low, prob_high]` across 5 folds) and expected medal count with its **80% conformal interval**, plus local SHAP / log-odds bars.
> Now watch what happens when we vary `n_athletes` as a counterfactual: the **delegation-size sensitivity curve** shifts live, while the diagnostics accordion exposes the full subgroup slice audit and over/under-performer tables inside the UI."

### Slide 10 & Slide 11 — MLOps, Testing & Conclusion (`7:35 – 8:30`)
*(Flash W&B workspace + `pytest` terminal or Slide 10–11)*
> "In **Weights & Biases** (`paris2024-olympics-ml`), every run versions the dataset Parquet snapshot, bounded sweep trials, classifier and Poisson regressor artifacts, and fail-safe inference telemetry.
> In GitHub, the platform is governed by `MODEL_CARD.md`, an automated 7-page `Paris2024_SEDS_Technical_Report.pdf`, GitHub Actions CI, and **`39 / 39` passing `pytest` tests** covering data invariants, split isolation, conformal calibration, KMeans clustering, and all `202` SVG flags.
> Overall, *Beyond the Podium* pairs rigorous CRISP-DM auditing with uncertainty-aware ML inside a polished interactive app — transparently documenting its cross-sectional Paris 2024 limits. All code, notebooks, and tests are public on GitHub. Thank you!"
