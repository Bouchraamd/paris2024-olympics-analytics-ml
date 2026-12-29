# Project Data & Modelling Decisions

> **Last updated:** 2026-12-29 (Merged onto `main` — Full Analytics Dashboard, Conformal ML Prediction Suite, Sports DNA Comparator & Full ISO-3 Flag Coverage). Verified facts are separated from working analytical decisions, approved ML rules, and remaining open questions.

---

## 1. Verified Facts vs. Adopted Analytical Decisions

| Topic | Verified Fact from `data/raw/` | Adopted Analytical Rule (Dashboard) | Status |
|---|---|---|---|
| **Actual vs Alternate Athletes** | `athletes.csv` has `11,113` rows: `10,924` `function == 'Athlete'`, `189` `function == 'Alternate Athlete'`, and `3` `current == False`. `code` is unique across all `11,113` rows; `name` has `10` duplicates. | Overview KPI counts **`10,924`** (`include_alternates=False`). Athletes Explorer searches all `11,113` records keyed by unique `code` and explicitly displays `function` (`Athlete` vs `Alternate Athlete`). | **Adopted for dashboard (team sign-off pending)** |
| **Represented vs Reference NOCs** | `nocs.csv` has `224` rows: `206` have `note == 'P'` (exact match to distinct `country_code` in `athletes.csv`), `18` are historical/non-participating (`H`/`NP`). | Global country dropdown and Overview `Countries` KPI use the **`206`** represented NOCs (`represented_only=True`). `CAF` label `'Centr Afric Re'` in `athletes.csv` is normalized to `'Centr Afric Rep'`. | **Adopted for dashboard (team sign-off pending)** |
| **Event Medals vs Medallists** | `medals.csv` has `1,044` event-level rows (`329` Gold, `330` Silver, `385` Bronze). `medallists.csv` has `2,315` athlete-level rows (`2,268` `is_medallist=True`, `47` `is_medallist=False`). | Event-level tabs (Overview, Global Analysis, Competition) use `medals.csv` (`1,044`). Athlete-level profiles use `medallists.csv` keyed by `code_athlete`, never summing `medallists.csv` as event totals. | **Adopted for dashboard** |
| **Indonesia (`INA`) Bronze Discrepancy** | `medals.csv` has `1,044` rows (`INA` has `2` Gold + `1` Bronze in Badminton Women's Singles, where `medal_code` is `NaN`), whereas `medals_total.csv` sums to `1,043` (`INA`: `2` Gold, `0` Bronze). | Preserve `1,044` from `medals.csv` without altering source files, and expose the `INA` discrepancy explicitly in UI captions and `get_medal_tally_discrepancies()`. | **Fact verified; root cause unresolved** |
| **`47` `is_medallist=False` Rows** | All `47` rows in `medallists.csv` occur in `TEAM` (`45`) or `HTEAM` (`2`) events (relays, team pursuit, artistic swimming) with non-null `code_team`. | Preserve all `2,315` rows in `load_medallists(medallists_only=False)`. Athlete profile displays both confirmed medals (`is_medallist=True`) and `is_medallist=False` team-entry records explicitly labeled. | **Fact verified; source semantics unresolved** |
| **Sports & Events** | `events.csv` has `329` events across `45` sports; `medals.csv` shares the exact `45` disciplines and `329` `(discipline, event)` pairs. | Overview `Sports` = `45`, `Events` = `329`. | **Adopted for dashboard** |
| **Schedules: Duplicates, Cancelled, Ceremonies** | `schedules.csv` has `3,895` rows: `8` exact duplicates (all `Sailing` `CANCELLED` at `Marseille Marina`), leaving `3,887` unique rows (`3,824` `FINISHED`, `62` `CANCELLED`, `1` `SCHEDULED`; `2` ceremony rows with null `end_date`/`venue`). | `load_schedules(deduplicate=True)` drops the `8` exact duplicates (`3,887` rows) while preserving `is_cancelled` and `is_ceremony` flags so Tab 4 distinguishes statuses and lets users toggle cancelled/ceremony rows. | **Adopted for dashboard** |
| **Venue Name Inconsistencies** | `17` of `40` `schedules.venue` names do not match `venues.csv` (`35` rows) verbatim. All `17` resolve unambiguously via `schedules.location_description` and `venues.tag`. | Apply the verified `17`-entry `VERIFIED_VENUE_MAP` in `load_schedules()` (`venue_canonical`) while preserving `venue_raw`; no fuzzy guessing. | **Verified & implemented** |
| **Missing Height & Weight** | `height == 0.0` in `6,032` rows (`54.3%`, plus `3` `NaN`); `weight == 0.0` in `10,792` rows (`97.1%`, plus `5` `NaN`). | Convert `0.0` to `NaN` in `height_cm` and `weight_kg`, retain all `11,113` athlete rows, and display `"Not reported"` in UI profiles (never `"0 cm"` / `"0 kg"`). | **Verified & implemented** |
| **Gender Encodings** | `athletes.csv` uses `Male`/`Female`; `medals.csv` uses `M`/`W`/`X`/`O`. | Map only `M -> Male`, `W -> Female`; keep `X` (Mixed) and `O` (Open) explicit and unforced. | **Verified & implemented** |
| **Sport Results CSVs (`results/*.csv`)** | `45` per-sport files (`21,316` rows, `22` column schemas) record stage/match performances (`Person`: `16,814`; `Team`: `4,502`) with `3` orphan `Person` codes (`1980524`, `1878325`, `1918038`) absent from `athletes.csv` and final-round `rank`/`result_WLT` outcomes. | Documented in `docs/data_dictionary.md`, `01_data_overview.ipynb`, and `03_keys_and_relationships.ipynb`; showcased in Tab 4 *Path to the Podium* analytics while remaining **strictly excluded from all pre-Games ML features**. | **Quarantined from ML; used in Tab 4 only** |
| **Bracketed `athletes.disciplines` & `schedules_preliminary.sport` Aliases** | `3` `current=False` athlete rows (`1972077`, `1899865`, `1924402`) store unquoted `[Athletics]` / `[Equestrian]`; `schedules_preliminary.sport` has `77` whitespace rows and `72` alias rows (`Basketball 3x3`, `Trampoline`). | `_parse_list_column()` parses bracketed strings cleanly (`47` -> `45` canonical `primary_sport`); `load_preliminary_schedules()` strips & maps aliases to `events.sport` in `sport_clean` while preserving raw columns. Full audit in `docs/data_quality_report.md`. | **Verified & implemented (3B.1)** |

---

## 2. External Reference Data Decisions (Stage A)

Stored statically in `data/reference/` with full attribution in `data/reference/README.md` (zero runtime network calls):

1. **Country & Continent Mapping (`data/reference/noc_country_continent.csv`):**
   - Maps IOC `noc_code` -> `iso3` + 6-continent scheme (`Africa`, `Asia`, `Europe`, `North America`, `South America`, `Oceania`).
   - Preserves IOC `noc_code` as primary identifier; handles IOC-vs-ISO divergences (`BRN` -> `BHR` vs `BRU` -> `BRN`, `GER` -> `DEU`, `TPE` -> `TWN`, etc.).
   - Explicitly keeps `AIN`, `EOR` (`Unmapped` ISO-3 and continent) and `KOS` (`Europe` continent, `""` ISO-3) unmapped for choropleth rendering rather than guessing.
2. **Venue Coordinates (`data/reference/venue_coordinates.csv`):**
   - Verified Wikipedia coordinates (`latitude`, `longitude`, `cluster_zone`, `city`) for the `35` venues in `venues.csv`.
   - Unmapped venues in future extensions remain unmapped (`coord_status != 'verified'`) and are surfaced in a fallback table rather than invented.
3. **Athlete Images:**
   - **Decision:** No scraping or unverified image links. Tab 3 uses a clean initials-based avatar placeholder because `athletes.csv` contains no image URLs and external scraping introduces copyright/privacy/runtime risks.

---

## 3. Remaining Unresolved Questions (Open for Team / Professor Review)

1. **Root cause of `INA` discrepancy (`1,044` vs `1,043`):** Confirm whether `1,044` (`medals.csv`) or `1,043` (`medals_total.csv`) should be treated as official in final grading.
2. **Domain semantics of `47` `is_medallist=False` rows:** Confirm whether these represent heat-only/non-podium team members in the official Olympics data feed before using `medallists.csv` as ML target labels.
3. **Final ML problem definition (Milestone 3B & 3B.2 — Implemented, Merged to `main` & Synced):** Approved **Candidate 4 (`NOC × Sport` Delegation Medal Classification, `n = 2,059`, `490` positive)** using `medals.csv` (`1,044` rows incl. `INA` Badminton Bronze) as the authoritative target, excluding `country_code` and `n_unique_events_entered` from the primary `10`-feature set (which adds pre-Games `sport_n_events` from `events.csv`), comparing `DummyClassifier(prior)` vs regularized `LogisticRegression` vs group-calibrated `HistGradientBoostingClassifier` under an 80/20 country-grouped holdout and 5-fold `StratifiedGroupKFold(groups=country_code)`. **Classification result:** `LogisticRegression` selected on primary CV PR-AUC (`0.6499 ± 0.0420`, holdout PR-AUC `0.7326`, ROC-AUC `0.8945`, Brier `0.1093`, threshold `0.26`; calibrated `HistGradientBoostingClassifier`: CV PR-AUC `0.6487 ± 0.0543`, holdout PR-AUC `0.7844`, ROC-AUC `0.9112`, Brier `0.1024`, threshold `0.30`). **Count regression result (`n_medals`):** `hist_gradient_boosting_poisson` selected on CV Poisson deviance (`0.8262`, holdout deviance `0.8976`, holdout MAE `0.5412`) over `dummy_mean`, `poisson_regressor`, and two-stage `hurdle_poisson` (`0.8292`). Full results and limitations documented in [`docs/ml_feasibility.md`](ml_feasibility.md) and [`docs/MODEL_CARD.md`](MODEL_CARD.md). **Status: Implemented on `main` and synced to W&B.**
