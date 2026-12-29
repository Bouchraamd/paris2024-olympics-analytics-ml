# Dashboard Visual Assets & Attribution

All visual assets in `assets/` are original vector graphics created specifically for the **Paris 2024 — Beyond the Podium** analytics dashboard so the application runs offline with zero third-party image dependencies or copyright/trademark issues.

| Asset | Purpose | Origin & License | Notes |
|---|---|---|---|
| `assets/beyond_podium_logo.svg` | Custom project identity mark in the hero header | Original project SVG artwork (repository-owned) | Abstract 3-tier podium and data-arc motif in `#001432`, `#006A63`, `#B58516`, `#5B6573`, `#9B5A2E`. Does not use or recreate protected Olympic rings, Paris 2024 emblems, or mascots. |
| `assets/paris_skyline_hero.svg` | Compact panoramic Paris skyline & Seine illustration in the hero header | Original project SVG artwork (repository-owned) | Architectural silhouette (Eiffel Tower, Grand Palais dome, Seine river) in `#001432`, `#006A63`, and `#B58516` on `#FBF9F6`. |
| `assets/medal_gold.svg`, `assets/medal_silver.svg`, `assets/medal_bronze.svg` | Distinct medal filter icons in the global filter bar | Original project SVG artwork (repository-owned) | Star (Gold), concentric rings (Silver), and diamond (Bronze) emblems for shape + color accessibility. |
| `assets/tab_overview.svg`, `assets/tab_global.svg`, `assets/tab_athletes.svg`, `assets/tab_competition.svg`, `assets/tab_prediction.svg` | Navigation tab icons across all 5 dashboard tabs | Original project SVG artwork (repository-owned) | Cohesive `24x24` stroke icons rendered as decorative CSS masks inheriting tab contrast colors. |
| `src/tabs/visual_assets.py` & `src/tabs/flag_recipes.py` (Country Flags) | Decorative country/NOC flags (`20x14`) beside country names (`202` ISO-3 nations covered) and neutral fallbacks (`AIN`/`EOR`/`KOS`/`ISR`) | Original offline geometric SVG flag renderer (repository-owned) | Mapped from `noc_country_continent.csv` (`iso3`); never guesses flags for special delegations or excluded/unmapped codes. |
| `src/tabs/visual_assets.py` (Sport Icons) | Cohesive `24x24` stroke SVG icons for all 45 Paris 2024 sports + neutral fallback | Original offline SVG sport-category icon set (repository-owned) | `stroke="#006A63"`, `aria-hidden="true"`, always paired with visible sport names. |

## Data-Integrity Policy
- **Athlete portraits:** No athlete photographs are bundled or scraped. The Athletes tab renders a deterministic initials-based placeholder avatar (`#001432` navy badge) and explicitly states that athlete images are unavailable in the source dataset.
- **Geographic & venue reference data:** See `data/reference/README.md` for provenance and licensing of `noc_country_continent.csv` and `venue_coordinates.csv`.
