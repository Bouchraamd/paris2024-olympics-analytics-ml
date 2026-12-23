# External Reference Datasets

Static, version-controlled reference tables added in Milestone 2 so the application runs completely offline without live geocoding or web APIs.

---

## 1. `noc_country_continent.csv`

- **Purpose:** Maps Paris 2024 IOC NOC codes (`nocs.code`) to ISO 3166-1 alpha-3 codes (for Plotly world choropleths) and 6-continent classifications (for continent-level hierarchy and comparison charts), while preserving IOC `noc_code` as the primary identifier.
- **Sources:**
  - International Olympic Committee (IOC) NOC codes & ISO 3166-1 alpha-3 cross-reference (*Wikipedia: Comparison of IOC, FIFA, and ISO 3166 country codes*; ISO 3166 Maintenance Agency).
  - UN M49 geoscheme 6-continent classification (`Africa`, `Asia`, `Europe`, `North America`, `South America`, `Oceania`).
- **License:** Reference compilation from Wikipedia (CC BY-SA 4.0) and public ISO/UN code standards.
- **Retrieval / Verification Date:** `2026-12-23`
- **Coverage & Unmapped Handling:**
  - Covers all `224` rows in `data/raw/nocs.csv`, distinguishing the `206` Paris 2024 represented NOCs (`is_represented_2024 == True`) from `18` historical/non-participating codes.
  - Among the `206` represented NOCs, `203` map cleanly to ISO 3166-1 alpha-3 codes (`BRN` -> `BHR` for Bahrain vs `BRU` -> `BRN` for Brunei, `GER` -> `DEU`, `SUI` -> `CHE`, `ALG` -> `DZA`, `TPE` -> `TWN`, etc.).
  - `3` represented delegations intentionally remain unmapped for ISO-3 choropleth plotting: `AIN` (Individual Neutral Athletes, also `Unmapped` continent), `EOR` (Refugee Olympic Team, also `Unmapped` continent), and `KOS` (Kosovo: mapped to `Europe`, but no permanent standard ISO 3166-1 alpha-3 code).

---

## 2. `venue_coordinates.csv`

- **Purpose:** Provides verified WGS84 decimal latitude/longitude coordinates, Paris 2024 zone clusters, and host municipalities for `data/raw/venues.csv` to power the Competition tab venue map.
- **Sources:** Wikipedia — *"Venues of the 2024 Summer Olympics and Paralympics"* and individual venue articles (including *Stade Geoffroy-Guichard*, *Parc Olympique Lyonnais*, *Stade Vélodrome*, *Allianz Riviera*, *Matmut Atlantique*, *Stade de la Beaujoire*, *Paris La Défense Arena*, *Aquatics Centre*, *Le Bourget Sport Climbing Venue*, *Vélodrome National*, *Paris Expo Porte de Versailles*, *Hôtel de Ville, Paris*, *Place du Trocadéro*).
- **License:** CC BY-SA 4.0 (Wikipedia contributors).
- **Retrieval / Verification Date:** `2026-12-23`
- **Methodology:**
  - Coordinates were verified per venue and converted from DMS to decimal degrees.
  - Links to `schedules.csv` via `venue_canonical` in `src/data_loader.py` (which uses the 17-entry `VERIFIED_VENUE_MAP` derived from `location_description` and `venues.tag`, avoiding fuzzy matching).
  - Any venue lacking coordinates in future updates is kept in the dataset with `coord_status != 'verified'` and displayed in a dedicated unmapped-venues fallback table rather than guessed.

---

## 3. Athlete Images Policy

- **Decision:** No external athlete image dataset is included.
- **Rationale:** `data/raw/athletes.csv` contains no image URLs, and scraping third-party sports/news sites introduces copyright, licensing, and privacy risks as well as runtime network dependencies. The Athletes tab renders a clean **initials-based SVG/HTML avatar placeholder** instead.
