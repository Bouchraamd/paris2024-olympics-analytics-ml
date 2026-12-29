# Comprehensive Data Quality & ML Readiness Report (Milestone 3B.1)

**Project:** Paris 2024 Olympics Analytics & ML Platform (SEDS 2026)  
**Scope:** Full audit of all `13` core CSVs in `data/raw/`, `45` sport results CSVs in `data/raw/results/`, `2` curated reference tables in `data/reference/`, and the Milestone 3B `NOC × Sport` ML pipeline (`n = 2,059`).  
**Immutability Rule:** Zero raw CSV files in `data/raw/` were altered; all transformations create analytical columns or cached Views via `src/data_loader.py` and `src/ml/features.py`.

---

## 1. Dataset Inventory

| Source | Tables | Total Rows | Columns | Exact Row Duplicates | Numeric Negatives | Join / Structural Role |
|---|---|---:|---:|---:|---:|---|
| Core Athletes | `athletes.csv` | `11,113` | `36` | `0` | `0` | Central participant registry (`10,924` Athletes + `189` Alternates) |
| Core Teams | `teams.csv` | `1,698` | `16` | `0` | `0` | Squad/pair entries (`1,686` participating + `12` historical NOCs) |
| Core Medals | `medals.csv` | `1,044` | `13` | `0` | `0` | Event-level medals (`760` athlete + `284` team/pair; authoritative target) |
| Core Medallists | `medallists.csv` | `2,315` | `21` | `0` | `0` | Athlete-level medals (`2,268` `True` + `47` `False` team entries) |
| Core Medal Tally | `medals_total.csv` | `92` | `7` | `0` | `0` | NOC medal tally summing to `1,043` (`INA` missing 1 Bronze) |
| Core NOCs | `nocs.csv` | `224` | `5` | `0` | `0` | NOC catalogue (`206` `P`, `15` `H`, `3` `NP`) |
| Core Events | `events.csv` | `329` | `5` | `0` | `0` | Canonical `329` `(sport, event)` pairs across `45` sports (`288` unique strings) |
| Core Schedules | `schedules.csv` | `3,895` | `16` | `8` | `0` | Session calendar (`3,887` deduplicated; `62` `CANCELLED`; `2` ceremonies) |
| Preliminary Schedules | `schedules_preliminary.csv` | `2,298` | `18` | `292` | `0` | Early UTC schedule (`2,006` deduplicated; `77` whitespace + `72` alias sports) |
| Core Venues | `venues.csv` | `35` | `6` | `0` | `0` | Official venues (`35/35` geocoded in `data/reference/venue_coordinates.csv`) |
| Coaches | `coaches.csv` | `974` | `12` | `0` | `0` | Coach directory (`57.08%` missing `events`, `3.90%` missing `birth_date`) |
| Technical Officials | `technical_officials.csv` | `1,021` | `11` | `0` | `0` | Referees/judges (`98.14%` missing `birth_date`; `474` IF federation codes) |
| Torch Route | `torch_route.csv` | `73` | `7` | `0` | `0` | Standalone Paris 2024 torch relay stages (`2024-04-15` to `2024-07-26`) |
| Sport Results | `data/raw/results/*.csv` (`45`) | `21,316` | `18–23` | `0` | `0` | Stage/match competition outcomes (`16,814` `Person`, `4,502` `Team`) |

---

## 2. Missingness Findings

- **Sentinel zeros in `athletes.csv` (Critical):** Raw `NaN` counts appear tiny (`height`: `0.03%`, `weight`: `0.04%`), yet `height == 0.0` occurs in **`6,032`** rows (`54.28%` overall; `5,924` in actual athletes; `0%` reported in `30/45` sports vs `>95%` in `14/45` sports, `Judo` `0.5%`), and `weight == 0.0` occurs in **`10,792`** rows (`97.11%` overall; only `Rugby Sevens` reports `316` non-zero weights!). Both exhibit **MNAR bias** (`coach` present = `20.59%` medal rate vs missing = `11.82%` on actual athletes).
- **Optional / high-missingness columns (>=20%):** `athletes.csv` biography fields (`ritual` `92.29%`, `other_sports` `90.46%`, `influence` `80.61%`, `sporting_relatives` `77.34%`, `philosophy` `74.96%`, `nickname` `73.31%`, `hero` `70.17%`, `hobbies` `62.14%`, `education` `50.17%`, `family` `49.96%`, `reason` `47.39%`, `residence_place` `38.77%`, `coach` `26.01%`, `residence_country` `25.42%`, `birth_place` `21.47%`); `technical_officials.birth_date` (`98.14%`); `teams.coaches`/`num_coaches` (`85.51%`); `coaches.events` (`57.08%`).
- **Structural missingness:** `medallists.team`/`team_gender`/`code_team` (`32.83%` missing, solely on individual `ATH`/`HATH` medals); `schedules.csv` (`0.05%` missing `end_date`/`venue` solely on the `2` Opening/Closing Ceremony rows); `schedules_preliminary.csv` sparse columns (`start_text` `99.91%`, `venue_code_other`/`discription_other` `96.43%`, `team_1`/`team_2` `90.77%` outside team matchups, `medal` `78.68%`).
- **Problematic missingness:** `teams.events` (`18.90%` / `321` rows missing — `320` overlap `teams.current == False`, yielding `0.0%` team medals); `medals.medal_code` (`1` missing row = `INA` Badminton Bronze); `athletes.current == False` (`3` rows missing `name_short`, `name_tv`, `nationality*`, `height`, `weight`).
- **ML Analytical Dataset (`n = 2,059`):** **`0.00%` missingness** across all `10` primary features (including `sport_n_events`) and target.

---

## 3. Duplicate Findings

| Table | Exact Duplicates | Business-Key Duplicates & Explanation |
|---|---:|---|
| `schedules.csv` | `8` | All `8` are exact copies of `CANCELLED` `Sailing` sessions at `Marseille Marina` (legitimate export duplication -> corrected by `deduplicate=True` -> `3,887` rows). |
| `schedules_preliminary.csv` | `292` | Duplicate preliminary schedule export slots (`2,298` -> `2,006` unique rows via `deduplicate=True`). |
| `athletes.csv` | `0` | `code` is 100% unique (`11,113`); `name` has `20` duplicate-name rows (`10` distinct names) representing distinct individuals with different `code`, NOC, and `birth_date`. |
| `coaches.csv` / `technical_officials.csv` | `0` | Both `code` (`974`, `1,021`) and `name` have `0` duplicates. |
| `teams.csv` | `0` | `code` is 100% unique (`1,698`); `(team, discipline, team_gender)` repeats across `786` rows legitimately because multiple distinct events (`e.g., 4x100m`, `4x400m` relays or historical entries) share a country team name. |
| `events.csv` | `0` | `(sport, event)` is 100% unique (`329`); `14` generic event names (`Men`, `Women`, `Men's Doubles`, etc.) legitimately span `55` rows across different sports. |
| `results/*.csv` (`45` files) | `0` | `0` exact row duplicates across all `21,316` rows. |

---

## 4. Invalid, Suspicious & Inconsistent Values

- **Negative numeric checks:** `0` negative numeric values across all `13` core tables and all `45` `results/*.csv` tables.
- **Birth dates & sporting extremes (Preserved intentionally):** All `birth_date` fields parse cleanly (`0` parse failures). Observed extremes reflect real Olympians: youngest `ZHENG Haohao` (`12.0` yrs, CHN Skateboarding); oldest actual athlete `JIMENEZ COBO Juan Antonio` (`65.2` yrs, ESP Equestrian) and alternate `HANNA Mary` (`69.7` yrs, AUS Equestrian); shortest `CHITUNDU Avell` (`140.0` cm, ZAM Football); tallest `WEMBANYAMA Victor` (`222.0` cm, FRA Basketball).
- **Competition dates:** `schedules.day` spans `2024-07-24` to `2024-08-11`; `medals.medal_date` spans `2024-07-27` to `2024-08-11`; `torch_route` spans `2024-04-15` to `2024-07-26`.
- **Gender encodings:** `athletes` uses `Male`/`Female`; `medals` uses `M`/`W`/`X` (Mixed)/`O` (Open). `X` and `O` are preserved unforced.
- **Whitespace & formatting inconsistencies:**
  - `athletes.csv`: `3` `current == False` rows (`1972077`, `1899865`, `1924402`) store unquoted strings `[Athletics]` / `[Equestrian]`, previously causing `47` `primary_sport` strings instead of `45`; plus `21` minor bio free-text whitespace cells (`nickname`: `7`, `name_short`: `4`, `education`: `3`, `family`: `3`, `ritual`: `2`, `coach`: `1`, `reason`: `1`).
  - `schedules_preliminary.csv`: `77` padded `sport` rows and `72` sport-name alias mismatches (`Basketball 3x3`, `Trampoline` vs canonical `3x3 Basketball`, `Trampoline Gymnastics`).
  - `results/*.csv`: `2` `stage` whitespace rows.
  - `CAF` country label: `'Centr Afric Re'` in `athletes.csv` vs `'Centr Afric Rep'` in `nocs.csv`.
  - Venues: `17` sub-venue strings in `schedules.csv` and `results/*.csv` do not match `venues.csv` verbatim, all resolved deterministically via `VERIFIED_VENUE_MAP`.

---

## 5. Relationship & Integrity Findings

- **`athletes -> nocs`:** `11,113 / 11,113` match `nocs.code` (`206` represented `note='P'` codes; `0` orphans).
- **`teams -> nocs`:** `1,698 / 1,698` match `nocs.code (224)`, **but `12` `current=False` rows belong to `5` historical NOCs (`EUN`, `FRG`, `GDR`, `RUS`, `URS`, `note='H'`)** rather than the `206` participating NOCs.
- **`technical_officials -> nocs`:** Corrected documentation error — **`547 / 1,021`** rows match `nocs.code`, while **`474 / 1,021`** rows use **`14` International Federations** (`FIBA`, `FIG`, `FIVB`, `IHF`, `IJF`, `ISA`, `PBU`, `UCI`, `UWW`, `WAQU`, `WR`, `WS`, `WSK`, `WT`) outside `nocs.csv`.
- **`medallists -> athletes/teams`:** `2,315 / 2,315` match `athletes.code`; `1,555` non-null `code_team` match `teams.code`; `47` `is_medallist == False` rows occur in `TEAM`/`HTEAM` (`6` of those `47` athletes won a `True` medal in another event).
- **`medals -> athletes/teams/medals_total`:** `760` match `athletes.code` + `284` match `teams.code` = `1,044 / 1,044`. `INA` Women's Singles Badminton Bronze (`medal_code = NaN`) accounts for `1,044` vs `1,043` in `medals_total.csv`.
- **`results/*.csv -> core tables`:** `4,502 / 4,502` `Team` rows match `teams.code`; `16,811 / 16,814` `Person` rows match `athletes.code` (**`3` unresolved orphan codes**: `1980524`, `1878325`, `1918038`); all `(discipline_name, event_name)` match `events.csv (329)`.
- **Reference mappings (`data/reference/`):** `203 / 206` NOCs map to ISO-3 (`AIN`, `EOR`, `KOS` kept unmapped); `35 / 35` venues in `venues.csv` map to verified coordinates.

---

## 6. Classification of Cleaning Decisions

| Issue | Disposition | Where Handled | Raw Preserved? |
|---|---|---|---|
| Athlete `height`/`weight == 0.0` sentinels | **Corrected** (`0.0 -> NaN` in `height_cm`/`weight_kg`) | `src/data_loader.py:load_athletes()` | Yes |
| Bracketed `disciplines` (`[Athletics]`, `[Equestrian]`) | **Corrected** (parsed into `45` canonical sports) | `src/data_loader.py:_parse_list_column()` | Yes |
| `CAF` label mismatch (`Centr Afric Re`) | **Corrected** (`country` normalized, `country_raw` kept) | `src/data_loader.py:_apply_canonical_country_labels()` | Yes |
| `schedules.csv` (`8`) & `schedules_preliminary` (`292`) exact dups | **Corrected** (optional `deduplicate=True`) | `src/data_loader.py:load_*_schedules()` | Yes |
| `schedules_preliminary.sport` whitespace (`77`) & aliases (`72`) | **Corrected** (`sport_clean` stripped + mapped to `events.sport`) | `src/data_loader.py:load_preliminary_schedules()` | Yes |
| `17` sub-venue naming mismatches | **Corrected** (exact `VERIFIED_VENUE_MAP` -> `venue_canonical`) | `src/data_loader.py:load_schedules()` | Yes |
| Sporting age/height/delegation extremes (`12–69.7` yrs, `222` cm, `120` athletes) | **Preserved intentionally** (genuine Olympic traits) | `src/data_loader.py` & `src/ml/features.py` | Yes |
| Gender codes `X` (Mixed) & `O` (Open) | **Preserved intentionally** (`M->Male`, `W->Female`, `X/O` unforced) | `src/data_loader.py:normalize_gender_value()` | Yes |
| Cancelled schedule rows & Opening/Closing Ceremonies | **Preserved intentionally** (`is_cancelled`, `is_ceremony` flags) | `src/data_loader.py:load_schedules()` | Yes |
| `189` Alternates & `18` `H`/`NP` NOCs (`224` vs `206`) | **Excluded with justification** from default Overview KPI / ML | `load_athletes(False)`, `load_nocs(True)` | Yes |
| MNAR/leakage columns (`height`, `weight`, `coach`, `current`, `results/*`, `n_unique_events_entered`) | **Excluded with justification** from primary ML feature matrix | `src/ml/config.py`, `src/ml/features.py` | Yes |
| `INA` `1,044` vs `1,043` medal discrepancy | **Unresolved pending verification** (`1,044` preserved & exposed) | `get_medal_tally_discrepancies()`, `docs/decisions.md` | Yes |
| `47` `is_medallist=False` team rows | **Unresolved pending verification** (explicitly labeled) | `load_medallists()`, `src/tabs/athletes.py` | Yes |
| `3` orphan `Person` codes in `results/*.csv` (`1980524`, `1878325`, `1918038`) | **Quarantined from ML** (`results/` surfaced in Tab 4 *Path to the Podium* only) | `docs/data_dictionary.md`, `docs/decisions.md` | Yes |
| `21` bio whitespace cells in `athletes.csv` & `2` `stage` whitespace in `results/` | **Preserved intentionally** (free-text display / raw `results/`) | Raw CSVs untouched | Yes |

---

## 7. Before / After Summary

| Dataset / Stage | Before | After |
|---|---|---|
| `load_athletes(include_alternates=False)` | `11,113` rows mixed; `0.0` height/weight; `CAF` shortened; `47` `primary_sport` | `10,924` actual athletes; `5,078`/`316` valid `height_cm`/`weight_kg`; `CAF` canonical; `45` `primary_sport` |
| `load_schedules(deduplicate=True)` | `3,895` rows; `17` unmapped sub-venues | `3,887` unique rows; `venue_canonical` 100% matched to `venues.csv` (`35`) |
| `load_preliminary_schedules(deduplicate=True)` | `2,298` rows; `77` whitespace + `72` alias `sport` mismatches | `2,006` unique rows; `0` whitespace and `0` mismatches vs `events.sport` |
| Milestone 3B `NOC × Sport` table | `2,062` rows if `[Athletics]`/`[Equestrian]` uncleaned | **`2,059`** clean `(country_code, discipline)` rows (`490` positive, `1,569` negative, `0.00%` missing) |

---

## 8. ML Preprocessing Methodology & Hardening (`Phase 4`)

Verified end-to-end across training (`src/ml/evaluate.py`, `src/ml/train.py`) and inference (`src/ml/predict.py`, verified in `notebooks/06_ml_data_preparation.ipynb`):
- **Target stability:** Preserved exact `2,059` observations (`490` positive = `23.80%`, `1,569` negative = `76.20%`, `1,044` medals covered).
- **Split isolation:** 80/20 `StratifiedGroupKFold(groups=country_code)` holdout (`167` train NOCs / `39` holdout NOCs) + 5-fold `StratifiedGroupKFold` CV + group-aware Platt calibration (`CalibratedClassifierCV` using internal `StratifiedGroupKFold` folds).
- **In-fold `Pipeline` preprocessing (trained ONLY on training folds, identical at inference):**
  - Categorical (`discipline`, `continent`): `SimpleImputer(strategy="constant", fill_value="Unknown")` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
  - Skewed count features (`n_athletes`, `noc_total_athletes`, `noc_n_sports`): `SimpleImputer(strategy="median")` -> `np.log1p` -> `StandardScaler` (Linear pipeline) / `SimpleImputer(strategy="median")` (Tree pipeline).
  - Remaining numeric (`is_host`, `pct_female`, `mean_age`, `std_age`): `SimpleImputer(strategy="median")` -> `StandardScaler` (Linear) / `SimpleImputer(strategy="median")` (Tree).
- **Inference input hardening (`_validate_and_frame_inputs`):** Rejects leakage columns (`country_code`, `n_unique_events_entered`, `n_medals`, etc.) and out-of-range/non-finite inputs (`n_athletes < 1`, `n_athletes > noc_total_athletes`, `pct_female ∉ [0, 1]`, `std_age < 0`, non-numeric strings), while safely routing `None`/`NaN` partial inputs and unseen categories through the training-fitted `Pipeline`.

---

## 9. Remaining Unresolved Issues, Limitations & Recommendations

1. **Unresolved source-feed anomalies:** `INA` Bronze discrepancy (`1,044` vs `1,043`), domain meaning of the `47` `is_medallist=False` team rows, and `3` orphan athlete IDs (`1980524`, `1878325`, `1918038`) in `results/*.csv` remain documented as unverified Kaggle/OBS export artifacts.
2. **Collinearity (`noc_total_athletes` vs `noc_n_sports` Pearson `r = 0.923`):** All correlations and model explanations (coefficients, TreeSHAP, permutation importance) measure statistical association within Paris 2024 and **must never be interpreted causally**.
3. **Verification status:** End-to-end validation, regression intervals, model card audit (`docs/MODEL_CARD.md`), and full test checks (`pytest -v`, `38` tests) are integrated and passing on `main`.
