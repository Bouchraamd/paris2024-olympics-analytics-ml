# Project Data & Modelling Decisions

> **Status notice:** All definitions below are **PROPOSED — REQUIRES TEAM APPROVAL**. They must not be treated as final business rules until signed off by the team (and, where applicable, confirmed with the professor).

## 1. Proposed KPI Definitions (**PROPOSED — REQUIRES TEAM APPROVAL**)

| Metric | Proposed definition | Rationale & Source Caveat |
|---|---|---|
| **Athletes** | `10,924` actual athletes; alternates (`function == 'Alternate Athlete'`, `189` rows) excluded from the main athlete KPI | Distinguishes accredited competing athletes from alternates in `athletes.csv` (`11,113` total rows, of which `3` also have `current == False`). |
| **Countries/NOCs** | `206` represented NOCs | Matches distinct `country_code` in `athletes.csv` and `nocs.note == 'P'`, excluding `18` historical/non-participating NOCs in `nocs.csv` (`224` total rows). |
| **Sports** | `45` competition sports | Matches `events.sport` and `medals.discipline`, excluding `Opening Ceremony` and `Closing Ceremony` present in `schedules.discipline` (`47`). |
| **Events** | `329` event catalogue entries | Matches `events.csv` (`329` rows) and distinct `(discipline, event)` pairs in `medals.csv` (`329`). |
| **Medals** | `1,044` event-level medal records, with the Indonesia discrepancy documented | Uses `medals.csv` (`1,044` rows: `329` Gold, `330` Silver, `385` Bronze) rather than `medals_total.csv` (`1,043` total) or athlete-level `medallists.csv` (`2,315` rows). See Open Question #1. |

## 2. Proposed Data-Cleaning Rules (**PROPOSED — REQUIRES TEAM APPROVAL**)

- **Zero height/weight sentinels:** Replace `height == 0.0` (`6,032` rows, ~54.3%) and `weight == 0.0` (`10,792` rows, ~97.1%) with `NaN` in analytical columns (`height_cm`, `weight_kg`) while keeping raw columns and retaining all athlete rows.
- **CAF label normalization:** Standardize display label `'Centr Afric Re'` (`athletes.csv`) to `'Centr Afric Rep'` (`nocs.csv`) in analytical country labels while preserving raw fields.
- **Schedule deduplication:** Remove the `8` exact duplicate rows in `schedules.csv` (all `Sailing` `CANCELLED` sessions at `Marseille Marina`) in the analytical loader (`3,895 -> 3,887` rows), while keeping raw CSVs untouched and retaining a `deduplicate=False` option.
- **Gender normalization:** Keep raw values (`Male`/`Female` in `athletes.csv`; `M`/`W`/`X`/`O` in `medals.csv`) and map only `M -> Male` and `W -> Female` analytically, leaving `X` (Mixed) and `O` (Open) explicit.
- **Verified venue mapping:** Map the `17` verified `schedules.venue` names to canonical `venues.venue` names using `location_description` and `venues.tag` (no unverified fuzzy matching).

## 3. Unresolved Questions Requiring Team Decision

1. **Why does `medals.csv` contain 1,044 records while `medals_total.csv` sums to 1,043?**
   - *Observed fact:* Indonesia (`INA`) has `1` Bronze Medal (`Badminton`, `Women's Singles`, where `medal_code` is also `NaN`) in `medals.csv`, but `0` Bronze (`Total = 2`) in `medals_total.csv`.
   - *Decision needed:* Confirm whether `1,044` (`medals.csv`) or `1,043` (`medals_total.csv`) is the official tally for dashboards and whether `INA`'s Bronze row should carry an explanatory footnote.
2. **What is the intended meaning of the 47 `is_medallist=False` rows?**
   - *Observed fact:* All `47` rows in `medallists.csv` occur in `TEAM` (`45`) or `HTEAM` (`2`) events (e.g., Athletics relays, Cycling Track Team Pursuit, Artistic Swimming Team) with non-null `code_team`.
   - *Decision needed:* Verify domain semantics (e.g., reserve/heat-only team members) before using `medallists.csv` for athlete-level medal flags or ML labels.
3. **Should the 8 exact duplicate schedule records be removed from the prepared analytical dataset?**
   - *Observed fact:* All `8` duplicates in `schedules.csv` are `CANCELLED` Sailing sessions at `Marseille Marina` (and `schedules_preliminary.csv` has `292` exact duplicates).
   - *Decision needed:* Confirm default deduplication (`deduplicate=True`) for Tab 4 and analytical summaries.
4. **Should cancelled sessions and opening/closing ceremonies appear in the competition timeline?**
   - *Observed fact:* `schedules.csv` includes `70` `CANCELLED` sessions, `1` `SCHEDULED` session, and `2` ceremony rows (`Opening Ceremony`, `Closing Ceremony`) with null `end_date` and `venue`.
   - *Decision needed:* Decide default Tab 4 timeline filtering and whether to expose UI toggles for ceremonies and cancelled sessions.
5. **Which external lookup sources are permitted for continents, ISO-3 mappings, venue coordinates and athlete images?**
   - *Observed fact:* None of `continent`/`region`, `ISO-3` (vs IOC NOC codes), `lat`/`lon`, or athlete image URLs exist in `data/raw/`.
   - *Decision needed:* Confirm with the professor whether curated static lookup tables (e.g., NOC->Continent/ISO-3, Paris 2024 venue coordinates) and placeholder athlete avatars/monograms are approved.
6. **What is the agreed ML target and how will leakage be prevented?**
   - *Observed fact:* `data/raw/` covers Paris 2024 only (no historical Olympics or country socioeconomic data); `weight` is ~97.1% missing and `height` is ~54.3% missing.
   - *Decision needed:* Select one justified ML problem (e.g., athlete medallist likelihood from pre-event attributes, or unsupervised sport/NOC profiling) and define strict leakage-free feature boundaries.
