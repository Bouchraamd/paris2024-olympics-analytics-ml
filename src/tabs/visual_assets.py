"""Cohesive offline SVG country flags and sport icons for the Paris 2024 dashboard."""

from __future__ import annotations

import base64
import html
from functools import lru_cache

from src.data_loader import load_noc_reference
from src.tabs.flag_recipes import EXTRA_FLAG_RECIPES


# Verified geometric national flag recipes keyed by ISO-3 code (20x14 viewBox).
# Special delegations (AIN, EOR, KOS) and unmapped codes always use neutral fallbacks.
_FLAG_RECIPES: dict[str, str] = {
    "FRA": (
        '<rect width="6.67" height="14" x="0" fill="#002395"/>'
        '<rect width="6.67" height="14" x="6.67" fill="#FFFFFF"/>'
        '<rect width="6.67" height="14" x="13.33" fill="#ED2939"/>'
    ),
    "USA": (
        '<rect width="20" height="14" fill="#FFFFFF"/>'
        '<rect width="20" height="2" y="0" fill="#B22234"/>'
        '<rect width="20" height="2" y="4" fill="#B22234"/>'
        '<rect width="20" height="2" y="8" fill="#B22234"/>'
        '<rect width="20" height="2" y="12" fill="#B22234"/>'
        '<rect width="9" height="8" x="0" y="0" fill="#3C3B6E"/>'
        '<circle cx="2.5" cy="2.2" r="0.7" fill="#FFFFFF"/>'
        '<circle cx="6.2" cy="2.2" r="0.7" fill="#FFFFFF"/>'
        '<circle cx="4.3" cy="4.2" r="0.7" fill="#FFFFFF"/>'
        '<circle cx="2.5" cy="6.0" r="0.7" fill="#FFFFFF"/>'
        '<circle cx="6.2" cy="6.0" r="0.7" fill="#FFFFFF"/>'
    ),
    "CHN": (
        '<rect width="20" height="14" fill="#DE2910"/>'
        '<polygon points="4.2,2.0 4.8,3.8 6.7,3.8 5.2,4.9 5.7,6.7 4.2,5.6 2.7,6.7 3.2,4.9 1.7,3.8 3.6,3.8" fill="#FFDE00"/>'
        '<circle cx="8.2" cy="2.0" r="0.55" fill="#FFDE00"/>'
        '<circle cx="9.3" cy="3.5" r="0.55" fill="#FFDE00"/>'
        '<circle cx="9.2" cy="5.3" r="0.55" fill="#FFDE00"/>'
        '<circle cx="8.0" cy="6.6" r="0.55" fill="#FFDE00"/>'
    ),
    "GBR": (
        '<rect width="20" height="14" fill="#012169"/>'
        '<path d="M0 0L20 14M20 0L0 14" stroke="#FFFFFF" stroke-width="2.6"/>'
        '<path d="M0 0L20 14M20 0L0 14" stroke="#C8102E" stroke-width="1.3"/>'
        '<path d="M10 0v14M0 7h20" stroke="#FFFFFF" stroke-width="4.2"/>'
        '<path d="M10 0v14M0 7h20" stroke="#C8102E" stroke-width="2.4"/>'
    ),
    "JPN": (
        '<rect width="20" height="14" fill="#FFFFFF"/>'
        '<circle cx="10" cy="7" r="4.1" fill="#BC002D"/>'
    ),
    "AUS": (
        '<rect width="20" height="14" fill="#00008B"/>'
        '<rect width="9.5" height="6.8" fill="#012169"/>'
        '<path d="M0 0L9.5 6.8M9.5 0L0 6.8" stroke="#FFFFFF" stroke-width="1.2"/>'
        '<path d="M4.75 0v6.8M0 3.4h9.5" stroke="#FFFFFF" stroke-width="2"/>'
        '<path d="M4.75 0v6.8M0 3.4h9.5" stroke="#C8102E" stroke-width="1.1"/>'
        '<circle cx="4.8" cy="10.4" r="1.2" fill="#FFFFFF"/>'
        '<circle cx="15" cy="3.3" r="0.85" fill="#FFFFFF"/>'
        '<circle cx="13" cy="6.6" r="0.85" fill="#FFFFFF"/>'
        '<circle cx="17" cy="6.2" r="0.85" fill="#FFFFFF"/>'
        '<circle cx="15" cy="10.5" r="0.85" fill="#FFFFFF"/>'
    ),
    "NZL": (
        '<rect width="20" height="14" fill="#00247D"/>'
        '<rect width="9.5" height="6.8" fill="#012169"/>'
        '<path d="M0 0L9.5 6.8M9.5 0L0 6.8" stroke="#FFFFFF" stroke-width="1.2"/>'
        '<path d="M4.75 0v6.8M0 3.4h9.5" stroke="#FFFFFF" stroke-width="2"/>'
        '<path d="M4.75 0v6.8M0 3.4h9.5" stroke="#CC142B" stroke-width="1.1"/>'
        '<circle cx="15" cy="3.3" r="0.85" fill="#CC142B" stroke="#FFFFFF" stroke-width="0.35"/>'
        '<circle cx="13" cy="6.6" r="0.85" fill="#CC142B" stroke="#FFFFFF" stroke-width="0.35"/>'
        '<circle cx="17" cy="6.2" r="0.85" fill="#CC142B" stroke="#FFFFFF" stroke-width="0.35"/>'
        '<circle cx="15" cy="10.5" r="0.85" fill="#CC142B" stroke="#FFFFFF" stroke-width="0.35"/>'
    ),
    "DEU": (
        '<rect width="20" height="4.67" y="0" fill="#000000"/>'
        '<rect width="20" height="4.67" y="4.67" fill="#DD0000"/>'
        '<rect width="20" height="4.67" y="9.33" fill="#FFCE00"/>'
    ),
    "ITA": (
        '<rect width="6.67" height="14" x="0" fill="#009246"/>'
        '<rect width="6.67" height="14" x="6.67" fill="#FFFFFF"/>'
        '<rect width="6.67" height="14" x="13.33" fill="#CE2B37"/>'
    ),
    "NLD": (
        '<rect width="20" height="4.67" y="0" fill="#AE1C28"/>'
        '<rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/>'
        '<rect width="20" height="4.67" y="9.33" fill="#21468B"/>'
    ),
    "KOR": (
        '<rect width="20" height="14" fill="#FFFFFF"/>'
        '<path d="M10 3.5a3.5 3.5 0 0 1 0 7a1.75 1.75 0 0 1 0-3.5a1.75 1.75 0 0 0 0-3.5z" fill="#CD2E3A"/>'
        '<path d="M10 10.5a3.5 3.5 0 0 1 0-7a1.75 1.75 0 0 1 0 3.5a1.75 1.75 0 0 0 0 3.5z" fill="#0047A0"/>'
        '<path d="M3.5 3.2l2 1.8M14.5 5l2-1.8M3.5 10.8l2-1.8M14.5 9l2 1.8" stroke="#000000" stroke-width="1.1"/>'
    ),
    "CAN": (
        '<rect width="5" height="14" x="0" fill="#FF0000"/>'
        '<rect width="10" height="14" x="5" fill="#FFFFFF"/>'
        '<rect width="5" height="14" x="15" fill="#FF0000"/>'
        '<polygon points="10,3.2 10.9,5.5 12.8,5.1 11.7,7.0 13.0,7.8 10.5,8.3 10.5,10.6 9.5,10.6 9.5,8.3 7.0,7.8 8.3,7.0 7.2,5.1 9.1,5.5" fill="#FF0000"/>'
    ),
    "BRA": (
        '<rect width="20" height="14" fill="#009B3A"/>'
        '<polygon points="10,1.8 18,7 10,12.2 2,7" fill="#FEDF00"/>'
        '<circle cx="10" cy="7" r="2.8" fill="#002776"/>'
    ),
    "ESP": (
        '<rect width="20" height="3.5" y="0" fill="#AA151B"/>'
        '<rect width="20" height="7" y="3.5" fill="#F1BF00"/>'
        '<rect width="20" height="3.5" y="10.5" fill="#AA151B"/>'
    ),
    "POL": '<rect width="20" height="7" y="0" fill="#FFFFFF"/><rect width="20" height="7" y="7" fill="#DC143C"/>',
    "SWE": '<rect width="20" height="14" fill="#006AA7"/><path d="M7 0v14M0 7h20" stroke="#FECC00" stroke-width="2.6"/>',
    "NOR": (
        '<rect width="20" height="14" fill="#BA0C2F"/>'
        '<path d="M7 0v14M0 7h20" stroke="#FFFFFF" stroke-width="3.2"/>'
        '<path d="M7 0v14M0 7h20" stroke="#00205B" stroke-width="1.6"/>'
    ),
    "DNK": '<rect width="20" height="14" fill="#C60C30"/><path d="M7 0v14M0 7h20" stroke="#FFFFFF" stroke-width="2.4"/>',
    "FIN": '<rect width="20" height="14" fill="#FFFFFF"/><path d="M7 0v14M0 7h20" stroke="#003580" stroke-width="2.8"/>',
    "CHE": '<rect width="20" height="14" fill="#D52B1E"/><path d="M10 3.2v7.6M6.2 7h7.6" stroke="#FFFFFF" stroke-width="2.4"/>',
    "BEL": '<rect width="6.67" height="14" x="0" fill="#000000"/><rect width="6.67" height="14" x="6.67" fill="#FAE042"/><rect width="6.67" height="14" x="13.33" fill="#ED2939"/>',
    "AUT": '<rect width="20" height="4.67" y="0" fill="#ED2939"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#ED2939"/>',
    "IRL": '<rect width="6.67" height="14" x="0" fill="#169B62"/><rect width="6.67" height="14" x="6.67" fill="#FFFFFF"/><rect width="6.67" height="14" x="13.33" fill="#FF883E"/>',
    "HUN": '<rect width="20" height="4.67" y="0" fill="#CE2939"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#477050"/>',
    "ROU": '<rect width="6.67" height="14" x="0" fill="#002B7F"/><rect width="6.67" height="14" x="6.67" fill="#FCD116"/><rect width="6.67" height="14" x="13.33" fill="#CE1126"/>',
    "CZE": '<rect width="20" height="7" y="0" fill="#FFFFFF"/><rect width="20" height="7" y="7" fill="#D7141A"/><polygon points="0,0 10,7 0,14" fill="#11457E"/>',
    "UKR": '<rect width="20" height="7" y="0" fill="#0057B7"/><rect width="20" height="7" y="7" fill="#FFD700"/>',
    "GRC": (
        '<rect width="20" height="14" fill="#0D5EAF"/>'
        '<rect width="20" height="1.6" y="1.6" fill="#FFFFFF"/><rect width="20" height="1.6" y="4.8" fill="#FFFFFF"/>'
        '<rect width="20" height="1.6" y="8.0" fill="#FFFFFF"/><rect width="20" height="1.6" y="11.2" fill="#FFFFFF"/>'
        '<rect width="8" height="8" fill="#0D5EAF"/><path d="M4 0v8M0 4h8" stroke="#FFFFFF" stroke-width="1.6"/>'
    ),
    "PRT": '<rect width="8" height="14" x="0" fill="#006600"/><rect width="12" height="14" x="8" fill="#FF0000"/><circle cx="8" cy="7" r="2.2" fill="#FFCC00"/>',
    "TUR": '<rect width="20" height="14" fill="#E30A17"/><circle cx="8.2" cy="7" r="3.4" fill="#FFFFFF"/><circle cx="9.2" cy="7" r="2.7" fill="#E30A17"/><polygon points="12.5,7 14.3,6.4 13.7,8.2 13.7,5.8 14.3,7.6" fill="#FFFFFF"/>',
    "IND": '<rect width="20" height="4.67" y="0" fill="#FF9933"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#138808"/><circle cx="10" cy="7" r="1.7" fill="none" stroke="#000080" stroke-width="0.9"/>',
    "IDN": '<rect width="20" height="7" y="0" fill="#CE1126"/><rect width="20" height="7" y="7" fill="#FFFFFF"/>',
    "THA": (
        '<rect width="20" height="2.3" y="0" fill="#A51931"/><rect width="20" height="2.3" y="2.3" fill="#F4F5F8"/>'
        '<rect width="20" height="4.8" y="4.6" fill="#2D2A4A"/><rect width="20" height="2.3" y="9.4" fill="#F4F5F8"/><rect width="20" height="2.3" y="11.7" fill="#A51931"/>'
    ),
    "JAM": '<rect width="20" height="14" fill="#009B3A"/><polygon points="0,0 10,7 0,14" fill="#000000"/><polygon points="20,0 10,7 20,14" fill="#000000"/><path d="M0 0L20 14M20 0L0 14" stroke="#FED100" stroke-width="2.1"/>',
    "KEN": (
        '<rect width="20" height="4" y="0" fill="#000000"/><rect width="20" height="1" y="4" fill="#FFFFFF"/>'
        '<rect width="20" height="4" y="5" fill="#BB0000"/><rect width="20" height="1" y="9" fill="#FFFFFF"/>'
        '<rect width="20" height="4" y="10" fill="#006600"/><ellipse cx="10" cy="7" rx="1.6" ry="3.2" fill="#BB0000" stroke="#FFFFFF" stroke-width="0.6"/>'
    ),
    "ETH": '<rect width="20" height="4.67" y="0" fill="#078930"/><rect width="20" height="4.67" y="4.67" fill="#FCDD09"/><rect width="20" height="4.67" y="9.33" fill="#DA121A"/><circle cx="10" cy="7" r="2.2" fill="#0F47AF"/>',
    "ZAF": (
        '<rect width="20" height="5" y="0" fill="#DE3831"/><rect width="20" height="4" y="5" fill="#FFFFFF"/><rect width="20" height="5" y="9" fill="#002395"/>'
        '<polygon points="0,0 9,7 0,14" fill="#000000"/><path d="M0 0L9 7L0 14M9 7H20" fill="none" stroke="#007A4D" stroke-width="2.6"/>'
    ),
    "ARG": '<rect width="20" height="4.67" y="0" fill="#74ACDF"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#74ACDF"/><circle cx="10" cy="7" r="1.5" fill="#F6B40E"/>',
    "COL": '<rect width="20" height="7" y="0" fill="#FCD116"/><rect width="20" height="3.5" y="7" fill="#003893"/><rect width="20" height="3.5" y="10.5" fill="#CE1126"/>',
    "CHL": '<rect width="20" height="7" y="0" fill="#FFFFFF"/><rect width="20" height="7" y="7" fill="#D52B1E"/><rect width="8" height="7" fill="#0039A6"/><circle cx="4" cy="3.5" r="1.4" fill="#FFFFFF"/>',
    "CUB": (
        '<rect width="20" height="14" fill="#002A8F"/><rect width="20" height="2.8" y="2.8" fill="#FFFFFF"/><rect width="20" height="2.8" y="8.4" fill="#FFFFFF"/>'
        '<polygon points="0,0 9.5,7 0,14" fill="#CF142B"/><circle cx="3.3" cy="7" r="1.3" fill="#FFFFFF"/>'
    ),
    "MEX": '<rect width="6.67" height="14" x="0" fill="#006847"/><rect width="6.67" height="14" x="6.67" fill="#FFFFFF"/><rect width="6.67" height="14" x="13.33" fill="#CE1126"/><circle cx="10" cy="7" r="1.5" fill="#8C6239"/>',
    "EGY": '<rect width="20" height="4.67" y="0" fill="#CE1126"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#000000"/><circle cx="10" cy="7" r="1.3" fill="#C09300"/>',
    "MAR": '<rect width="20" height="14" fill="#C1272D"/><polygon points="10,4.2 11.7,9.2 7.4,6.1 12.6,6.1 8.3,9.2" fill="none" stroke="#006233" stroke-width="0.9"/>',
    "NGA": '<rect width="6.67" height="14" x="0" fill="#008751"/><rect width="6.67" height="14" x="6.67" fill="#FFFFFF"/><rect width="6.67" height="14" x="13.33" fill="#008751"/>',
    "DZA": '<rect width="10" height="14" x="0" fill="#006233"/><rect width="10" height="14" x="10" fill="#FFFFFF"/><circle cx="10" cy="7" r="2.6" fill="#D21034"/><circle cx="10.8" cy="7" r="2.0" fill="#FFFFFF"/>',
    "TUN": '<rect width="20" height="14" fill="#E70013"/><circle cx="10" cy="7" r="3.4" fill="#FFFFFF"/><circle cx="10.2" cy="7" r="2.3" fill="#E70013"/><circle cx="10.9" cy="7" r="1.8" fill="#FFFFFF"/>',
    "IRN": '<rect width="20" height="4.67" y="0" fill="#239F40"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#DA0000"/>',
    "UZB": '<rect width="20" height="4.4" y="0" fill="#1EB53A"/><rect width="20" height="4.4" y="4.8" fill="#FFFFFF"/><rect width="20" height="4.4" y="9.6" fill="#0099B5"/>',
    "KAZ": '<rect width="20" height="14" fill="#00AFCA"/><circle cx="10" cy="7" r="2.5" fill="#FEC50C"/>',
    "GEO": '<rect width="20" height="14" fill="#FFFFFF"/><path d="M10 0v14M0 7h20" stroke="#FF0000" stroke-width="2.4"/>',
    "AZE": '<rect width="20" height="4.67" y="0" fill="#00B5E2"/><rect width="20" height="4.67" y="4.67" fill="#EF3340"/><rect width="20" height="4.67" y="9.33" fill="#509E2F"/>',
    "ARM": '<rect width="20" height="4.67" y="0" fill="#D90012"/><rect width="20" height="4.67" y="4.67" fill="#0033A0"/><rect width="20" height="4.67" y="9.33" fill="#F2A800"/>',
    "SRB": '<rect width="20" height="4.67" y="0" fill="#C6363C"/><rect width="20" height="4.67" y="4.67" fill="#0C4076"/><rect width="20" height="4.67" y="9.33" fill="#FFFFFF"/>',
    "HRV": '<rect width="20" height="4.67" y="0" fill="#FF0000"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#171796"/><rect x="8.5" y="4.5" width="3" height="3.5" fill="#FF0000"/>',
    "SVN": '<rect width="20" height="4.67" y="0" fill="#FFFFFF"/><rect width="20" height="4.67" y="4.67" fill="#005DA4"/><rect width="20" height="4.67" y="9.33" fill="#ED1C24"/>',
    "SVK": '<rect width="20" height="4.67" y="0" fill="#FFFFFF"/><rect width="20" height="4.67" y="4.67" fill="#0B4EA2"/><rect width="20" height="4.67" y="9.33" fill="#EE1C25"/>',
    "BGR": '<rect width="20" height="4.67" y="0" fill="#FFFFFF"/><rect width="20" height="4.67" y="4.67" fill="#00966E"/><rect width="20" height="4.67" y="9.33" fill="#D62612"/>',
    "LTU": '<rect width="20" height="4.67" y="0" fill="#FDB913"/><rect width="20" height="4.67" y="4.67" fill="#006A44"/><rect width="20" height="4.67" y="9.33" fill="#C1272D"/>',
    "LVA": '<rect width="20" height="5.6" y="0" fill="#9E3039"/><rect width="20" height="2.8" y="5.6" fill="#FFFFFF"/><rect width="20" height="5.6" y="8.4" fill="#9E3039"/>',
    "EST": '<rect width="20" height="4.67" y="0" fill="#0072CE"/><rect width="20" height="4.67" y="4.67" fill="#000000"/><rect width="20" height="4.67" y="9.33" fill="#FFFFFF"/>',
    "ISL": '<rect width="20" height="14" fill="#02529C"/><path d="M7 0v14M0 7h20" stroke="#FFFFFF" stroke-width="3.2"/><path d="M7 0v14M0 7h20" stroke="#DC1E35" stroke-width="1.6"/>',
    "LUX": '<rect width="20" height="4.67" y="0" fill="#EA141D"/><rect width="20" height="4.67" y="4.67" fill="#FFFFFF"/><rect width="20" height="4.67" y="9.33" fill="#51ADDA"/>',
    "SGP": '<rect width="20" height="7" y="0" fill="#EF3340"/><rect width="20" height="7" y="7" fill="#FFFFFF"/><circle cx="4.5" cy="3.5" r="1.8" fill="#FFFFFF"/><circle cx="5.2" cy="3.5" r="1.5" fill="#EF3340"/>',
    "VNM": '<rect width="20" height="14" fill="#DA251D"/><polygon points="10,3.2 11.1,6.4 14.5,6.4 11.8,8.4 12.8,11.6 10,9.6 7.2,11.6 8.2,8.4 5.5,6.4 8.9,6.4" fill="#FFFF00"/>',
    "PAK": '<rect width="5" height="14" x="0" fill="#FFFFFF"/><rect width="15" height="14" x="5" fill="#01411C"/><circle cx="12.5" cy="7" r="3" fill="#FFFFFF"/><circle cx="13.4" cy="6.6" r="2.4" fill="#01411C"/>',
    "QAT": '<rect width="20" height="14" fill="#8D1B3D"/><polygon points="0,0 6,0 7.5,1.4 6,2.8 7.5,4.2 6,5.6 7.5,7 6,8.4 7.5,9.8 6,11.2 7.5,12.6 6,14 0,14" fill="#FFFFFF"/>',
    "ARE": '<rect width="5" height="14" x="0" fill="#FF0000"/><rect width="15" height="4.67" x="5" y="0" fill="#00732F"/><rect width="15" height="4.67" x="5" y="4.67" fill="#FFFFFF"/><rect width="15" height="4.67" x="5" y="9.33" fill="#000000"/>',
    "SAU": '<rect width="20" height="14" fill="#006C35"/><path d="M5 10h10" stroke="#FFFFFF" stroke-width="1.2"/>',
}
_FLAG_RECIPES.update(EXTRA_FLAG_RECIPES)


@lru_cache(maxsize=1)
def _noc_to_iso3_map() -> dict[str, str]:
    ref = load_noc_reference(represented_only=True)
    return {
        str(row.noc_code).strip().upper(): str(row.iso3).strip().upper()
        for row in ref.itertuples()
    }


def render_flag_svg(
    noc_code: str,
    iso3: str | None = None,
    width: int = 20,
    height: int = 14,
) -> str:
    """Return a decorative inline SVG flag for a NOC code or a neutral monogram fallback."""
    code = str(noc_code or "").strip().upper()
    resolved_iso3 = str(iso3).strip().upper() if iso3 is not None else _noc_to_iso3_map().get(code, "")

    # Never guess national flags for special Olympic delegations (AIN, EOR) or unmapped codes.
    if code in {"AIN", "EOR"}:
        label = html.escape(code)
        inner = (
            '<rect width="20" height="14" fill="#F5F3F0"/>'
            f'<text x="10" y="9.8" text-anchor="middle" font-family="Commissioner,sans-serif" '
            f'font-size="6.4" font-weight="700" fill="#44474E">{label}</text>'
        )
    elif resolved_iso3 in _FLAG_RECIPES:
        inner = _FLAG_RECIPES[resolved_iso3]
    else:
        badge_text = html.escape((resolved_iso3 or code or "---")[:3])
        inner = (
            '<rect width="20" height="14" fill="#F5F3F0"/>'
            f'<text x="10" y="9.8" text-anchor="middle" font-family="Commissioner,sans-serif" '
            f'font-size="6.2" font-weight="700" fill="#001432">{badge_text}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 14" '
        f'width="{width}" height="{height}" aria-hidden="true" '
        f'style="display:inline-block;vertical-align:-2px;border-radius:2px;'
        f'border:1px solid #C4C6CF;flex-shrink:0;box-sizing:border-box;">'
        f"{inner}</svg>"
    )


def render_country_with_flag_html(
    country_name: str,
    noc_code: str,
    iso3: str | None = None,
    show_noc: bool = False,
) -> str:
    """Render a decorative SVG flag next to a readable country name (and optional NOC)."""
    flag_svg = render_flag_svg(noc_code=noc_code, iso3=iso3)
    safe_name = html.escape(str(country_name))
    suffix = f" ({html.escape(str(noc_code))})" if show_noc and noc_code else ""
    return (
        f'<span style="display:inline-flex;align-items:center;gap:6px;white-space:nowrap;">'
        f"{flag_svg}<span>{safe_name}{suffix}</span></span>"
    )


_SPORT_TO_CATEGORY: dict[str, str] = {
    "Swimming": "aquatics",
    "Artistic Swimming": "aquatics",
    "Diving": "aquatics",
    "Marathon Swimming": "aquatics",
    "Water Polo": "aquatics",
    "Athletics": "athletics",
    "Basketball": "basketball",
    "3x3 Basketball": "basketball",
    "Volleyball": "court_ball",
    "Beach Volleyball": "court_ball",
    "Handball": "court_ball",
    "Football": "court_ball",
    "Hockey": "court_ball",
    "Rugby Sevens": "court_ball",
    "Badminton": "racket",
    "Tennis": "racket",
    "Table Tennis": "racket",
    "Boxing": "combat",
    "Judo": "combat",
    "Taekwondo": "combat",
    "Wrestling": "combat",
    "Fencing": "combat",
    "Cycling BMX Freestyle": "cycling",
    "Cycling BMX Racing": "cycling",
    "Cycling Mountain Bike": "cycling",
    "Cycling Road": "cycling",
    "Cycling Track": "cycling",
    "Artistic Gymnastics": "gymnastics",
    "Rhythmic Gymnastics": "gymnastics",
    "Trampoline Gymnastics": "gymnastics",
    "Breaking": "gymnastics",
    "Rowing": "boat_water",
    "Canoe Slalom": "boat_water",
    "Canoe Sprint": "boat_water",
    "Sailing": "boat_water",
    "Surfing": "boat_water",
    "Archery": "target",
    "Shooting": "target",
    "Equestrian": "equestrian",
    "Sport Climbing": "climbing_skate",
    "Skateboarding": "climbing_skate",
    "Weightlifting": "strength",
    "Triathlon": "multisport",
    "Modern Pentathlon": "multisport",
    "Golf": "golf",
}

_SPORT_ICON_PATHS: dict[str, str] = {
    "aquatics": '<path d="M3 15c2.2 0 2.2-2 4.5-2s2.3 2 4.5 2 2.3-2 4.5-2 2.3 2 4.5 2"/><path d="M3 19c2.2 0 2.2-2 4.5-2s2.3 2 4.5 2 2.3-2 4.5-2 2.3 2 4.5 2"/><circle cx="15.5" cy="7" r="2"/><path d="M6.5 11l4.5-2.5 3 2"/>',
    "athletics": '<circle cx="12" cy="13" r="7"/><path d="M12 9v4l2.5 1.5"/><path d="M9.5 3.5h5M12 3.5V6"/>',
    "basketball": '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17M12 3.5v17"/><path d="M6.2 6.2c3.2 3 3.2 8.6 0 11.6M17.8 6.2c-3.2 3-3.2 8.6 0 11.6"/>',
    "court_ball": '<circle cx="12" cy="12" r="8.5"/><path d="M4.5 9.5c4.5 1.5 10.5 1.5 15 0M4.5 14.5c4.5-1.5 10.5-1.5 15 0"/><path d="M12 3.5v17"/>',
    "racket": '<ellipse cx="14" cy="9.5" rx="4.5" ry="5.5" transform="rotate(35 14 9.5)"/><path d="M10.5 13.5L5 19.5"/><path d="M12 7.5l4 4"/>',
    "combat": '<path d="M12 3.5l7 3v5c0 4.5-3 7.8-7 9-4-1.2-7-4.5-7-9v-5l7-3z"/><path d="M9 10.5l6 4M15 10.5l-6 4"/>',
    "cycling": '<circle cx="6.5" cy="15.5" r="3.5"/><circle cx="17.5" cy="15.5" r="3.5"/><path d="M6.5 15.5l4-6h4l3 6M10.5 9.5l1.5 6"/>',
    "gymnastics": '<circle cx="12" cy="5.5" r="2"/><path d="M5 10.5c3-1.5 11-1.5 14 0"/><path d="M9 10l1.5 5-2.5 5M15 10l-1.5 5 2.5 5"/>',
    "boat_water": '<path d="M4 15.5h16l-2 3H6l-2-3z"/><path d="M12 4.5v11M12 5.5l5 5.5h-5"/>',
    "target": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1.3" fill="currentColor"/>',
    "equestrian": '<path d="M7 18.5V11a5 5 0 0 1 10 0v7.5"/><path d="M5.5 18.5h3M15.5 18.5h3"/>',
    "climbing_skate": '<path d="M4 18.5L10.5 7l4 6 2.5-3.5L20 18.5H4z"/>',
    "strength": '<path d="M6 12h12"/><rect x="3.5" y="8.5" width="2.5" height="7" rx="0.8"/><rect x="18" y="8.5" width="2.5" height="7" rx="0.8"/>',
    "multisport": '<circle cx="12" cy="7" r="2.8"/><circle cx="7.5" cy="15.5" r="2.8"/><circle cx="16.5" cy="15.5" r="2.8"/>',
    "golf": '<path d="M8 20V4.5l8 3.5-8 3.5"/><path d="M5 20h14"/>',
    "default": '<circle cx="12" cy="12" r="8"/><path d="M9 12l2 2 4-4"/>',
}


def get_sport_icon_category(sport_name: str) -> str:
    """Map a Paris 2024 sport name to its cohesive icon category."""
    return _SPORT_TO_CATEGORY.get(str(sport_name or "").strip(), "default")


def render_sport_icon_svg(sport_name: str, size: int = 15) -> str:
    """Return a decorative 24x24-viewBox stroke SVG icon for a sport name."""
    category = get_sport_icon_category(sport_name)
    paths = _SPORT_ICON_PATHS.get(category, _SPORT_ICON_PATHS["default"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'width="{size}" height="{size}" fill="none" stroke="#006A63" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
        f'style="display:inline-block;vertical-align:-2px;flex-shrink:0;">'
        f"{paths}</svg>"
    )


def render_sport_with_icon_html(sport_name: str, size: int = 15) -> str:
    """Render a decorative sport SVG icon next to the readable sport name."""
    icon_svg = render_sport_icon_svg(sport_name, size=size)
    return (
        f'<span style="display:inline-flex;align-items:center;gap:5px;white-space:nowrap;">'
        f"{icon_svg}<span>{html.escape(str(sport_name))}</span></span>"
    )


def _svg_data_uri(svg_markup: str) -> str:
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def build_filter_dropdown_icon_css(
    nocs: list[str],
    sports: list[str],
) -> str:
    """Generate CSS ::before rules to show SVG flags/sport icons inside opened Gradio Dropdown options."""
    noc_ref = load_noc_reference(represented_only=True)
    noc_to_country = {
        str(r.noc_code).strip().upper(): str(r.country).strip()
        for r in noc_ref.itertuples()
    }
    rules: list[str] = [
        """
.filter-dropdown-country ul.options,
.filter-dropdown-sport ul.options,
.country-flag-dropdown ul.options {
    width: auto !important;
    min-width: 220px !important;
    max-width: min(340px, 90vw) !important;
}
.filter-dropdown-country ul.options li.item,
.filter-dropdown-sport ul.options li.item,
.country-flag-dropdown ul.options li.item {
    width: 100% !important;
    white-space: nowrap !important;
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
}
.filter-dropdown-country ul.options li.item::before,
.country-flag-dropdown ul.options li.item::before {
    content: "";
    display: inline-block;
    width: 20px;
    height: 14px;
    flex-shrink: 0;
    border-radius: 2px;
    background-repeat: no-repeat;
    background-position: center;
    background-size: contain;
}
.filter-dropdown-sport ul.options li.item::before {
    content: "";
    display: inline-block;
    width: 15px;
    height: 15px;
    flex-shrink: 0;
    background-repeat: no-repeat;
    background-position: center;
    background-size: contain;
}
""".strip()
    ]

    for code in nocs:
        safe_code = str(code).replace('"', '\\"')
        uri = _svg_data_uri(render_flag_svg(code))
        country_name = noc_to_country.get(str(code).strip().upper(), "")
        selectors = [
            f'.filter-dropdown-country ul.options li.item[aria-label="{safe_code}"]::before',
            f'.country-flag-dropdown ul.options li.item[aria-label="{safe_code}"]::before',
        ]
        if country_name:
            safe_label = f"{country_name} ({code})".replace('"', '\\"')
            selectors.append(
                f'.country-flag-dropdown ul.options li.item[aria-label="{safe_label}"]::before'
            )
        rules.append(f'{", ".join(selectors)} {{ background-image: url("{uri}"); }}')

    by_category: dict[str, list[str]] = {}
    for sport in sports:
        cat = get_sport_icon_category(sport)
        by_category.setdefault(cat, []).append(sport)

    for cat, cat_sports in by_category.items():
        uri = _svg_data_uri(render_sport_icon_svg(cat_sports[0], size=15))
        selectors = ",\n".join(
            f'.filter-dropdown-sport ul.options li.item[aria-label="{str(sp).replace(chr(34), chr(92)+chr(34))}"]::before'
            for sp in cat_sports
        )
        rules.append(f'{selectors} {{ background-image: url("{uri}"); }}')

    return "\n".join(rules)
