# Paris 2024 Olympic Summer Games — Data Dictionary

Source: Kaggle `piterfm/paris-2024-olympic-summer-games` (13 CSV files in `data/raw/`).

## Join Keys Across Tables

| Left Table | Left Key | Right Table | Right Key | Relationship |
|---|---|---|---|---|
| `athletes` | `code` (int64) | `medallists` | `code_athlete` (int64) | 1:N (athlete to awarded medals) |
| `athletes` | `country_code` | `nocs` | `code` | N:1 (athlete to NOC) |
| `medals` | `code` (str: athlete or team code) | `athletes` / `teams` | `code` | N:1 (polymorphic on `event_type`) |
| `medals` | `country_code` | `nocs` / `medals_total` | `code` / `country_code` | N:1 |
| `medallists` | `code_team` | `teams` | `code` | N:1 (when team event) |
| `medals` / `medallists` / `schedules` / `teams` | `discipline` | `events` | `sport` | N:1 (both have 45 unique sports/disciplines) |
| `medals` / `medallists` | `(discipline, event)` | `events` | `(sport, event)` | N:1 |
| `schedules` | `venue` (or `venue_code`) | `venues` | `venue` | N:1 |
| `coaches` | `country_code` | `nocs` | `code` | N:1 |
| `technical_officials` | `organisation_code` | `nocs` | `code` | N:1 |

---

## Table Summaries

### 1. `athletes.csv` — `(11113, 36)`
- Key columns: `code` (int64, 0 missing), `name` (object, 0 missing), `gender` (object, 0 missing: `Male`/`Female`), `country_code` (object, 0 missing), `country` (object, 0 missing), `disciplines` (object, stringified list e.g. `['Wrestling']`), `events` (object, stringified list), `birth_date` (object, 0 missing), `height` (float64, 3 missing; `0.0` indicates unavailable), `weight` (float64, 5 missing; `0.0` indicates unavailable).
- Optional biography columns with missing values: `name_short` (3), `name_tv` (3), `nationality` (3), `nationality_long` (3), `nationality_code` (3), `birth_place` (2386), `birth_country` (1638), `residence_place` (4309), `residence_country` (2825), `nickname` (8147), `hobbies` (6906), `occupation` (1529), `education` (5575), `family` (5552), `lang` (508), `coach` (2891), `reason` (5267), `hero` (7798), `influence` (8958), `philosophy` (8330), `sporting_relatives` (8595), `ritual` (10256), `other_sports` (10053).

### 2. `medals.csv` — `(1044, 13)`
Event-level medal records (one row per awarded medal).
- `medal_type` (object, 0 missing: `Gold Medal`, `Silver Medal`, `Bronze Medal`)
- `medal_code` (float64, 1 missing)
- `medal_date` (object, 0 missing)
- `name` (object, 0 missing)
- `gender` (object, 0 missing: e.g. `M`, `W`, `X`, `O`)
- `discipline` (object, 0 missing)
- `event` (object, 0 missing)
- `event_type` (object, 0 missing: e.g. `ATH`, `TEAM`)
- `url_event` (object, 9 missing)
- `code` (object, 0 missing)
- `country_code` (object, 0 missing)
- `country` (object, 0 missing)
- `country_long` (object, 0 missing)

### 3. `medallists.csv` — `(2315, 21)`
Athlete-level medal records (expands team medals to each individual athlete).
- Zero-missing columns: `medal_date` (object), `medal_type` (object), `name` (object), `gender` (object), `country_code` (object), `country` (object), `country_long` (object), `discipline` (object), `event` (object), `event_type` (object), `birth_date` (object), `code_athlete` (int64), `is_medallist` (bool).
- Columns with missing values: `medal_code` (1), `nationality_code` (1), `nationality` (1), `nationality_long` (1), `url_event` (21), `team` (760), `team_gender` (760), `code_team` (760).

### 4. `medals_total.csv` — `(92, 7)`
Aggregated medal table per NOC (all columns have 0 missing values).
- `country_code` (object), `country` (object), `country_long` (object), `Gold Medal` (int64), `Silver Medal` (int64), `Bronze Medal` (int64), `Total` (int64).

### 5. `nocs.csv` — `(224, 5)`
Reference table of National Olympic Committees (0 missing values).
- `code` (object), `country` (object), `country_long` (object), `tag` (object), `note` (object).

### 6. `events.csv` — `(329, 5)`
Competition events catalog (0 missing values).
- `event` (object), `tag` (object), `sport` (object), `sport_code` (object), `sport_url` (object).

### 7. `schedules.csv` — `(3895, 16)`
Detailed session schedule.
- Zero-missing: `start_date` (object), `day` (object), `status` (object), `discipline` (object), `discipline_code` (object), `event_medal` (int64).
- Missing values: `end_date` (2), `event` (2), `phase` (2), `gender` (2), `event_type` (2), `venue` (2), `venue_code` (2), `location_description` (2), `location_code` (2), `url` (85).

### 8. `schedules_preliminary.csv` — `(2298, 18)`
Preliminary schedule with UTC timestamps and head-to-head team codes.
- Zero-missing: `date_start_utc` (object), `date_end_utc` (object), `estimated` (bool), `estimated_start` (bool), `description` (object), `tag` (object), `sport` (object), `sport_code` (object), `sport_url` (object).
- Missing values: `start_text` (2296), `medal` (1808), `venue_code` (82), `venue_code_other` (2216), `discription_other` (2216), `team_1_code` (2086), `team_1` (2086), `team_2_code` (2086), `team_2` (2086).

### 9. `teams.csv` — `(1698, 16)`
Team entries across disciplines.
- Zero-missing: `code` (object), `current` (bool), `team` (object), `team_gender` (object), `country_code` (object), `country` (object), `country_long` (object), `discipline` (object), `disciplines_code` (object).
- Missing values: `events` (321), `athletes` (3), `athletes_codes` (3), `num_athletes` (3), `coaches` (1452), `coaches_codes` (1452), `num_coaches` (1452).

### 10. `coaches.csv` — `(974, 12)`
- Zero-missing: `code` (int64), `current` (bool), `name` (object), `gender` (object), `function` (object), `category` (object), `country_code` (object), `country` (object), `country_long` (object), `disciplines` (object).
- Missing values: `events` (556), `birth_date` (38).

### 11. `technical_officials.csv` — `(1021, 11)`
- Zero-missing: `code` (int64), `current` (bool), `name` (object), `gender` (object), `function` (object), `category` (object), `organisation_code` (object), `organisation` (object), `organisation_long` (object), `disciplines` (object).
- Missing values: `birth_date` (1002).

### 12. `torch_route.csv` — `(73, 7)`
- Zero-missing: `title` (object), `date_start` (object), `date_end` (object), `tag` (object), `url` (object).
- Missing values: `city` (1), `stage_number` (5).

### 13. `venues.csv` — `(35, 6)`
- Zero-missing: `venue` (object), `sports` (object, stringified list), `tag` (object), `url` (object).
- Missing values: `date_start` (1), `date_end` (1).
