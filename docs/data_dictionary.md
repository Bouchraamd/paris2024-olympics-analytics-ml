# Paris 2024 Olympic Summer Games — Data Dictionary

Generated directly from the 13 CSV files in `data/raw/` (Kaggle: `piterfm/paris-2024-olympic-summer-games`).

## File Summary

| Table | Rows | Columns | Purpose |
|---|---:|---:|---|
| `athletes.csv` | 11,113 | 36 | Individual athlete registry with demographics, NOC affiliation, disciplines, events, and optional biography fields. |
| `coaches.csv` | 974 | 12 | Coach directory with gender, coaching function, NOC, and discipline/event assignments. |
| `events.csv` | 329 | 5 | Master list of Olympic competition events mapped to sports/disciplines. |
| `medallists.csv` | 2,315 | 21 | Athlete-level medal winners (one row per athlete per medal won, expanding team medals). |
| `medals.csv` | 1,044 | 13 | Event-level medal records (one row per awarded medal to an individual athlete or team). |
| `medals_total.csv` | 92 | 7 | NOC-level aggregated medal table (Gold, Silver, Bronze, Total). |
| `nocs.csv` | 224 | 5 | Reference table of National Olympic Committees (NOCs) and delegation tags. |
| `schedules.csv` | 3,895 | 16 | Detailed competition session schedule with local timestamps, status, phase, and venue. |
| `schedules_preliminary.csv` | 2,298 | 18 | Preliminary schedule with UTC timestamps, estimation flags, and head-to-head team codes. |
| `teams.csv` | 1,698 | 16 | Team entries across team disciplines, including member athlete/coach lists. |
| `technical_officials.csv` | 1,021 | 11 | Technical officials (referees, judges) with organisation and discipline. |
| `torch_route.csv` | 73 | 7 | Paris 2024 Olympic torch relay stages, host cities, and dates. |
| `venues.csv` | 35 | 6 | Olympic competition venues, hosted sports, and operational date ranges. |

## Join Keys Across Tables

| Left Table | Left Key | Right Table | Right Key | Observed Relationship & Coverage |
|---|---|---|---|---|
| `athletes` | `country_code` | `nocs` | `code` | many-to-1 (11,113 / 11,113 matched; 0 left orphans; `CAF` country label differs: `'Centr Afric Re'` vs `'Centr Afric Rep'`) |
| `medals` | `country_code` | `nocs` | `code` | many-to-1 (1,044 / 1,044 matched; 0 left orphans; `INA` has 1 Bronze missing from `medals_total.csv`) |
| `medals_total` | `country_code` | `nocs` | `code` | 1-to-1 (92 / 92 matched; 132 NOCs without medals; sums to 1,043 vs 1,044 in `medals.csv`) |
| `coaches` | `country_code` | `nocs` | `code` | many-to-1 (974 / 974 matched; 0 left orphans) |
| `teams` | `country_code` | `nocs` | `code` | many-to-1 (1,698 / 1,698 matched; 0 left orphans) |
| `technical_officials` | `organisation_code` | `nocs` | `code` | many-to-1 (1,021 / 1,021 matched; 0 left orphans) |
| `medallists` | `code_athlete` | `athletes` | `code` | many-to-1 (2,315 / 2,315 matched; 0 left orphans; includes 47 `is_medallist=False` team rows) |
| `medallists` | `code_team` | `teams` | `code` | many-to-1 (1,555 non-null team medallist rows) |
| `medals` | `code` | `athletes` / `teams` | `code` | polymorphic many-to-1 (760 match `athletes.code`, 284 match `teams.code`) |
| `medals` / `schedules` | `discipline` | `events` | `sport` | many-to-many via sport name (45 unique sports; `schedules` adds 2 ceremonies) |
| `schedules` | `venue` | `venues` | `venue` | partial raw match (1,854 matched; 2,039 sub-venue/abbreviation mismatches resolved via 17 verified mappings) |
| `torch_route` | *(none)* | *(none)* | *(none)* | Standalone relay timeline; no foreign key to Olympic competition tables |

---

## Column-Level Schema

### `athletes.csv` — (11,113 rows x 36 columns)

*Individual athlete registry with demographics, NOC affiliation, disciplines, events, and optional biography fields.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `code` | `int64` | 0.00% | Unique entity identifier (or polymorphic athlete/team code in `medals.csv`). |
| `current` | `bool` | 0.00% | Whether the entry is active/current in the Games export. |
| `name` | `object` | 0.00% | Full name of athlete, coach, official, or medal winner. |
| `name_short` | `object` | 0.03% | Abbreviated display name. |
| `name_tv` | `object` | 0.03% | Broadcast/TV display name. |
| `gender` | `object` | 0.00% | Gender category (`Male`/`Female` or `M`/`W`/`X`/`O`). |
| `function` | `object` | 0.00% | Accredited role (e.g., Athlete, Coach, Referee). |
| `country_code` | `object` | 0.00% | 3-letter NOC code referencing `nocs.code`. |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |
| `nationality` | `object` | 0.03% | Short nationality name. |
| `nationality_long` | `object` | 0.03% | Official long nationality name. |
| `nationality_code` | `object` | 0.03% | 3-letter nationality code. |
| `height` | `float64` | 0.03% | Height in cm (`0.0` indicates missing/unreported). |
| `weight` | `float64` | 0.04% | Weight in kg (`0.0` indicates missing/unreported). |
| `disciplines` | `object` | 0.00% | Sport/discipline(s) entered (stringified list in `athletes.csv`). |
| `events` | `object` | 0.00% | List or name of competition events. |
| `birth_date` | `object` | 0.00% | Date of birth (YYYY-MM-DD). |
| `birth_place` | `object` | 21.47% | City/place of birth. |
| `birth_country` | `object` | 14.74% | Country of birth. |
| `residence_place` | `object` | 38.77% | City/place of residence. |
| `residence_country` | `object` | 25.42% | Country of residence. |
| `nickname` | `object` | 73.31% | Athlete nickname. |
| `hobbies` | `object` | 62.14% | Reported hobbies/interests. |
| `occupation` | `object` | 13.76% | Reported occupation outside/inside sport. |
| `education` | `object` | 50.17% | Educational background. |
| `family` | `object` | 49.96% | Family notes. |
| `lang` | `object` | 4.57% | Spoken languages. |
| `coach` | `object` | 26.01% | Coach details from athlete biography. |
| `reason` | `object` | 47.39% | Reason for taking up the sport. |
| `hero` | `object` | 70.17% | Sporting idols/heroes. |
| `influence` | `object` | 80.61% | People who influenced the athlete. |
| `philosophy` | `object` | 74.96% | Personal motto or philosophy. |
| `sporting_relatives` | `object` | 77.34% | Relatives who also competed in sports. |
| `ritual` | `object` | 92.29% | Pre-competition rituals. |
| `other_sports` | `object` | 90.46% | Other sports competed in. |

### `coaches.csv` — (974 rows x 12 columns)

*Coach directory with gender, coaching function, NOC, and discipline/event assignments.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `code` | `int64` | 0.00% | Unique entity identifier (or polymorphic athlete/team code in `medals.csv`). |
| `current` | `bool` | 0.00% | Whether the entry is active/current in the Games export. |
| `name` | `object` | 0.00% | Full name of athlete, coach, official, or medal winner. |
| `gender` | `object` | 0.00% | Gender category (`Male`/`Female` or `M`/`W`/`X`/`O`). |
| `function` | `object` | 0.00% | Accredited role (e.g., Athlete, Coach, Referee). |
| `category` | `object` | 0.00% | Accreditation/role category code — TO VERIFY exact code mapping. |
| `country_code` | `object` | 0.00% | 3-letter NOC code referencing `nocs.code`. |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |
| `disciplines` | `object` | 0.00% | Sport/discipline(s) entered (stringified list in `athletes.csv`). |
| `events` | `object` | 57.08% | List or name of competition events. |
| `birth_date` | `object` | 3.90% | Date of birth (YYYY-MM-DD). |

### `events.csv` — (329 rows x 5 columns)

*Master list of Olympic competition events mapped to sports/disciplines.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `event` | `object` | 0.00% | Specific competition event name. |
| `tag` | `object` | 0.00% | URL slug / identifier tag. |
| `sport` | `object` | 0.00% | Olympic sport/discipline name. |
| `sport_code` | `object` | 0.00% | 3-letter sport code. |
| `sport_url` | `object` | 0.00% | Official Paris 2024 sport page URL. |

### `medallists.csv` — (2,315 rows x 21 columns)

*Athlete-level medal winners (one row per athlete per medal won, expanding team medals).*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `medal_date` | `object` | 0.00% | Date the medal was awarded (YYYY-MM-DD). |
| `medal_type` | `object` | 0.00% | Medal tier (`Gold Medal`, `Silver Medal`, `Bronze Medal`). |
| `medal_code` | `float64` | 0.04% | Numeric medal rank (`1.0`=Gold, `2.0`=Silver, `3.0`=Bronze; 1 missing — TO VERIFY). |
| `name` | `object` | 0.00% | Full name of athlete, coach, official, or medal winner. |
| `gender` | `object` | 0.00% | Gender category (`Male`/`Female` or `M`/`W`/`X`/`O`). |
| `country_code` | `object` | 0.00% | 3-letter NOC code referencing `nocs.code`. |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |
| `nationality_code` | `object` | 0.04% | 3-letter nationality code. |
| `nationality` | `object` | 0.04% | Short nationality name. |
| `nationality_long` | `object` | 0.04% | Official long nationality name. |
| `team` | `object` | 32.83% | Team display name. |
| `team_gender` | `object` | 32.83% | Team gender category (`M`, `W`, `X`, `O`). |
| `discipline` | `object` | 0.00% | Olympic sport/discipline name. |
| `event` | `object` | 0.00% | Specific competition event name. |
| `event_type` | `object` | 0.00% | Event format code (e.g., `ATH`, `TEAM`, `HTEAM`) — TO VERIFY all codes. |
| `url_event` | `object` | 0.91% | Relative URL to event results page. |
| `birth_date` | `object` | 0.00% | Date of birth (YYYY-MM-DD). |
| `code_athlete` | `int64` | 0.00% | Unique athlete identifier referencing `athletes.code`. |
| `code_team` | `object` | 32.83% | Team identifier referencing `teams.code` (populated for team medals). |
| `is_medallist` | `bool` | 0.00% | Boolean indicator confirming medallist status. |

### `medals.csv` — (1,044 rows x 13 columns)

*Event-level medal records (one row per awarded medal to an individual athlete or team).*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `medal_type` | `object` | 0.00% | Medal tier (`Gold Medal`, `Silver Medal`, `Bronze Medal`). |
| `medal_code` | `float64` | 0.10% | Numeric medal rank (`1.0`=Gold, `2.0`=Silver, `3.0`=Bronze; 1 missing — TO VERIFY). |
| `medal_date` | `object` | 0.00% | Date the medal was awarded (YYYY-MM-DD). |
| `name` | `object` | 0.00% | Full name of athlete, coach, official, or medal winner. |
| `gender` | `object` | 0.00% | Gender category (`Male`/`Female` or `M`/`W`/`X`/`O`). |
| `discipline` | `object` | 0.00% | Olympic sport/discipline name. |
| `event` | `object` | 0.00% | Specific competition event name. |
| `event_type` | `object` | 0.00% | Event format code (e.g., `ATH`, `TEAM`, `HTEAM`) — TO VERIFY all codes. |
| `url_event` | `object` | 0.86% | Relative URL to event results page. |
| `code` | `object` | 0.00% | Unique entity identifier (or polymorphic athlete/team code in `medals.csv`). |
| `country_code` | `object` | 0.00% | 3-letter NOC code referencing `nocs.code`. |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |

### `medals_total.csv` — (92 rows x 7 columns)

*NOC-level aggregated medal table (Gold, Silver, Bronze, Total).*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `country_code` | `object` | 0.00% | 3-letter NOC code referencing `nocs.code`. |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |
| `Gold Medal` | `int64` | 0.00% | Total gold medals won by the NOC. |
| `Silver Medal` | `int64` | 0.00% | Total silver medals won by the NOC. |
| `Bronze Medal` | `int64` | 0.00% | Total bronze medals won by the NOC. |
| `Total` | `int64` | 0.00% | Sum of Gold, Silver, and Bronze medals won by the NOC. |

### `nocs.csv` — (224 rows x 5 columns)

*Reference table of National Olympic Committees (NOCs) and delegation tags.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `code` | `object` | 0.00% | Unique entity identifier (or polymorphic athlete/team code in `medals.csv`). |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |
| `tag` | `object` | 0.00% | URL slug / identifier tag. |
| `note` | `object` | 0.00% | NOC participation note code (e.g., `P`, `H`) — TO VERIFY exact legend. |

### `schedules.csv` — (3,895 rows x 16 columns)

*Detailed competition session schedule with local timestamps, status, phase, and venue.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `start_date` | `object` | 0.00% | Session/stage start timestamp. |
| `end_date` | `object` | 0.05% | Session/stage end timestamp. |
| `day` | `object` | 0.00% | Competition calendar date (YYYY-MM-DD). |
| `status` | `object` | 0.00% | Session status (e.g., `FINISHED`). |
| `discipline` | `object` | 0.00% | Olympic sport/discipline name. |
| `discipline_code` | `object` | 0.00% | 3-letter sport/discipline code. |
| `event` | `object` | 0.05% | Specific competition event name. |
| `event_medal` | `int64` | 0.00% | Indicator of whether the scheduled session is a medal event (0/1) — TO VERIFY. |
| `phase` | `object` | 0.05% | Competition round/phase name. |
| `gender` | `object` | 0.05% | Gender category (`Male`/`Female` or `M`/`W`/`X`/`O`). |
| `event_type` | `object` | 0.05% | Event format code (e.g., `ATH`, `TEAM`, `HTEAM`) — TO VERIFY all codes. |
| `venue` | `object` | 0.05% | Venue name. |
| `venue_code` | `object` | 0.05% | 3-letter venue code. |
| `location_description` | `object` | 0.05% | Full venue + city description. |
| `location_code` | `object` | 0.05% | 3-letter location/venue code. |
| `url` | `object` | 2.18% | Official Paris 2024 resource URL. |

### `schedules_preliminary.csv` — (2,298 rows x 18 columns)

*Preliminary schedule with UTC timestamps, estimation flags, and head-to-head team codes.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `date_start_utc` | `object` | 0.00% | Preliminary session start timestamp (UTC). |
| `date_end_utc` | `object` | 0.00% | Preliminary session end timestamp (UTC). |
| `estimated` | `bool` | 0.00% | Whether schedule timestamps are estimated. |
| `estimated_start` | `bool` | 0.00% | Whether start time is estimated. |
| `start_text` | `object` | 99.91% | Textual start time override. |
| `medal` | `float64` | 78.68% | Medal flag/code in preliminary schedule — TO VERIFY meaning of numeric values. |
| `venue_code` | `object` | 3.57% | 3-letter venue code. |
| `description` | `object` | 0.00% | Primary venue/location description. |
| `venue_code_other` | `object` | 96.43% | Secondary venue code — TO VERIFY. |
| `discription_other` | `object` | 96.43% | Secondary location description (note source typo `discription`) — TO VERIFY. |
| `team_1_code` | `object` | 90.77% | First competing team NOC code. |
| `team_1` | `object` | 90.77% | First competing team name. |
| `team_2_code` | `object` | 90.77% | Second competing team NOC code. |
| `team_2` | `object` | 90.77% | Second competing team name. |
| `tag` | `object` | 0.00% | URL slug / identifier tag. |
| `sport` | `object` | 0.00% | Olympic sport/discipline name. |
| `sport_code` | `object` | 0.00% | 3-letter sport code. |
| `sport_url` | `object` | 0.00% | Official Paris 2024 sport page URL. |

### `teams.csv` — (1,698 rows x 16 columns)

*Team entries across team disciplines, including member athlete/coach lists.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `code` | `object` | 0.00% | Unique entity identifier (or polymorphic athlete/team code in `medals.csv`). |
| `current` | `bool` | 0.00% | Whether the entry is active/current in the Games export. |
| `team` | `object` | 0.00% | Team display name. |
| `team_gender` | `object` | 0.00% | Team gender category (`M`, `W`, `X`, `O`). |
| `country_code` | `object` | 0.00% | 3-letter NOC code referencing `nocs.code`. |
| `country` | `object` | 0.00% | Short country/delegation name. |
| `country_long` | `object` | 0.00% | Official long country/delegation name. |
| `discipline` | `object` | 0.00% | Olympic sport/discipline name. |
| `disciplines_code` | `object` | 0.00% | 3-letter sport/discipline code. |
| `events` | `object` | 18.90% | List or name of competition events. |
| `athletes` | `object` | 0.18% | Stringified list of athlete names on the team. |
| `coaches` | `object` | 85.51% | Stringified list of coach names on the team. |
| `athletes_codes` | `object` | 0.18% | Stringified list of athlete codes on the team. |
| `num_athletes` | `float64` | 0.18% | Number of athletes on the team. |
| `coaches_codes` | `object` | 85.51% | Stringified list of coach codes on the team. |
| `num_coaches` | `float64` | 85.51% | Number of coaches on the team. |

### `technical_officials.csv` — (1,021 rows x 11 columns)

*Technical officials (referees, judges) with organisation and discipline.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `code` | `int64` | 0.00% | Unique entity identifier (or polymorphic athlete/team code in `medals.csv`). |
| `current` | `bool` | 0.00% | Whether the entry is active/current in the Games export. |
| `name` | `object` | 0.00% | Full name of athlete, coach, official, or medal winner. |
| `gender` | `object` | 0.00% | Gender category (`Male`/`Female` or `M`/`W`/`X`/`O`). |
| `function` | `object` | 0.00% | Accredited role (e.g., Athlete, Coach, Referee). |
| `category` | `object` | 0.00% | Accreditation/role category code — TO VERIFY exact code mapping. |
| `organisation_code` | `object` | 0.00% | 3-letter NOC/organisation code referencing `nocs.code`. |
| `organisation` | `object` | 0.00% | Short organisation name. |
| `organisation_long` | `object` | 0.00% | Official long organisation name. |
| `disciplines` | `object` | 0.00% | Sport/discipline(s) entered (stringified list in `athletes.csv`). |
| `birth_date` | `object` | 98.14% | Date of birth (YYYY-MM-DD). |

### `torch_route.csv` — (73 rows x 7 columns)

*Paris 2024 Olympic torch relay stages, host cities, and dates.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `title` | `object` | 0.00% | Torch relay stage title. |
| `city` | `object` | 1.37% | Host city for the torch relay stage. |
| `date_start` | `object` | 0.00% | Venue/relay stage start timestamp. |
| `date_end` | `object` | 0.00% | Venue/relay stage end timestamp. |
| `tag` | `object` | 0.00% | URL slug / identifier tag. |
| `url` | `object` | 0.00% | Official Paris 2024 resource URL. |
| `stage_number` | `float64` | 6.85% | Sequential torch relay stage number. |

### `venues.csv` — (35 rows x 6 columns)

*Olympic competition venues, hosted sports, and operational date ranges.*

| Column | Dtype | % Missing | Meaning |
|---|---|---:|---|
| `venue` | `object` | 0.00% | Venue name. |
| `sports` | `object` | 0.00% | List of sports hosted at the venue (stringified list). |
| `date_start` | `object` | 2.86% | Venue/relay stage start timestamp. |
| `date_end` | `object` | 2.86% | Venue/relay stage end timestamp. |
| `tag` | `object` | 0.00% | URL slug / identifier tag. |
| `url` | `object` | 0.00% | Official Paris 2024 resource URL. |
