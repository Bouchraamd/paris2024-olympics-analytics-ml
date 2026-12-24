# Dashboard Visual Assets & Attribution

All visual assets in `assets/` are original vector graphics created specifically for the **Paris 2024 — Beyond the Podium** analytics dashboard so the application runs offline with zero third-party image dependencies or copyright/trademark issues.

| Asset | Purpose | Origin & License | Notes |
|---|---|---|---|
| `assets/beyond_podium_logo.svg` | Custom project identity mark in the hero header | Original project SVG artwork (repository-owned) | Abstract 3-tier podium and data-arc motif in `#001432`, `#006A63`, `#B58516`, `#5B6573`, `#9B5A2E`. Does not use or recreate protected Olympic rings, Paris 2024 emblems, or mascots. |
| `assets/paris_skyline_hero.svg` | Compact panoramic Paris skyline & Seine illustration in the hero header | Original project SVG artwork (repository-owned) | Architectural silhouette (Eiffel Tower, Grand Palais dome, Seine river) in `#001432`, `#006A63`, and `#B58516` on `#FBF9F6`. |

## Data-Integrity Policy
- **Athlete portraits:** No athlete photographs are bundled or scraped. The Athletes tab renders a deterministic initials-based placeholder avatar (`#001432` navy badge) and explicitly states that athlete images are unavailable in the source dataset.
- **Geographic & venue reference data:** See `data/reference/README.md` for provenance and licensing of `noc_country_continent.csv` and `venue_coordinates.csv`.
