"""
data_acquisition.py
-------------------
Acquires external/public reference data to enrich the (synthetic) automotive
order-to-delivery event log.

Sources (real, public):
  - REST Countries API  (https://restcountries.com) : country metadata, capital,
    coordinates, EU membership, currency, population.
  - Public industry references (Statista / OICA)    : plant locations and
    typical production specialization.

Fallbacks:
  - If the REST Countries API is unreachable, the script loads the bundled
    fallback samples already committed to data/external/.
  - The fallback samples are NOT random: they were populated manually from
    publicly available country information (capitals, lat/lon, EU status).

Outputs:
  data/external/market_reference.csv   (10 EU/EEA markets)
  data/external/plant_reference.csv    (2 German plants)
  data/external/distance_matrix.csv    (Haversine distances plant <-> market)

Run:
  python -m src.data_acquisition
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Configuration: scope of markets and plants
# ---------------------------------------------------------------------------
MARKETS = [
    "Germany", "Switzerland", "France", "Italy", "Spain",
    "UK", "Netherlands", "Austria", "Belgium", "Poland",
]

# Plant locations from public industry references (Statista / OICA)
PLANTS = [
    {
        "plant": "Plant Stuttgart",
        "country": "Germany",
        "city": "Stuttgart",
        "latitude": 48.7758,
        "longitude": 9.1829,
        "production_capacity_units_year": 180_000,
        "specialization": "Sports Coupe / Luxury Sedan / Convertible",
        "source": "Public industry references (Statista / OICA)",
    },
    {
        "plant": "Plant Leipzig",
        "country": "Germany",
        "city": "Leipzig",
        "latitude": 51.3397,
        "longitude": 12.3731,
        "production_capacity_units_year": 140_000,
        "specialization": "Premium SUV / Electric SUV / Performance EV",
        "source": "Public industry references (Statista / OICA)",
    },
]

REST_COUNTRIES_URL = "https://restcountries.com/v3.1/alpha/{code}?fields=name,capital,latlng,capitalInfo,region,subregion,cca2,currencies,population"

# Use ISO-3166 alpha-2 codes for deterministic lookups (avoids ambiguity such as
# "Netherlands" matching the Caribbean BQ territory in the v3.1 /name endpoint).
MARKET_TO_QUERY = {
    "Germany": "DE",
    "Switzerland": "CH",
    "France": "FR",
    "Italy": "IT",
    "Spain": "ES",
    "UK": "GB",
    "Netherlands": "NL",
    "Austria": "AT",
    "Belgium": "BE",
    "Poland": "PL",
}

# EU membership (truth source: europa.eu, retrieved manually for reproducibility)
EU_MEMBERS = {"Germany", "France", "Italy", "Spain", "Netherlands",
              "Austria", "Belgium", "Poland"}


# ---------------------------------------------------------------------------
# Public API extraction (with fallback)
# ---------------------------------------------------------------------------
def fetch_market_reference(timeout: float = 6.0) -> pd.DataFrame:
    """Try REST Countries API for each market; fall back to bundled CSV."""
    rows = []
    api_ok = True
    for market, query in MARKET_TO_QUERY.items():
        try:
            r = requests.get(REST_COUNTRIES_URL.format(code=query),
                             timeout=timeout)
            r.raise_for_status()
            payload = r.json()
            # /alpha/{code} returns a single object; /name returns a list. Be defensive.
            data = payload[0] if isinstance(payload, list) else payload
            capital = data.get("capital", [""])[0] if data.get("capital") else ""
            # Prefer capitalInfo coordinates (capital lat/lon) over country centroid
            cap_info = data.get("capitalInfo", {}) or {}
            cap_latlng = cap_info.get("latlng")
            latlng = cap_latlng if cap_latlng else data.get("latlng", [None, None])
            currency_code = next(iter(data.get("currencies", {})), "")
            rows.append({
                "market": market,
                "country_code": data.get("cca2", ""),
                "capital": capital,
                "region": data.get("subregion", data.get("region", "")),
                "latitude": latlng[0],
                "longitude": latlng[1],
                "is_eu_member": market in EU_MEMBERS,
                "currency": currency_code,
                "population_millions": round(
                    data.get("population", 0) / 1_000_000, 1
                ),
                "source": "REST Countries API",
            })
        except Exception as exc:  # noqa: BLE001 - we explicitly want broad catch
            print(f"  [warn] API failed for {market}: {exc}")
            api_ok = False
            break

    if api_ok and rows:
        df = pd.DataFrame(rows)
        df.to_csv(EXTERNAL_DIR / "market_reference.csv", index=False)
        print(f"  [ok] market_reference.csv refreshed from API ({len(df)} rows)")
        return df

    # Fallback: load the committed CSV (real values, manually curated)
    fallback = EXTERNAL_DIR / "market_reference.csv"
    df = pd.read_csv(fallback)
    print(f"  [fallback] Using bundled market_reference.csv ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# Plant reference (static public data)
# ---------------------------------------------------------------------------
def build_plant_reference() -> pd.DataFrame:
    df = pd.DataFrame(PLANTS)
    df.to_csv(EXTERNAL_DIR / "plant_reference.csv", index=False)
    print(f"  [ok] plant_reference.csv written ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# Haversine distance + shipment zone classification
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two (lat, lon) points in kilometers."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def classify_shipment_zone(market: str, distance_km: float,
                           is_eu_member: bool) -> str:
    """
    domestic              : Germany (same country)
    nearby_export         : EU member, <= 700 km
    long_distance_export  : everything else (non-EU OR > 700 km)
    """
    if market == "Germany":
        return "domestic"
    if is_eu_member and distance_km <= 700:
        return "nearby_export"
    return "long_distance_export"


def build_distance_matrix(markets_df: pd.DataFrame,
                          plants_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, p in plants_df.iterrows():
        for _, m in markets_df.iterrows():
            d = haversine_km(p["latitude"], p["longitude"],
                             m["latitude"], m["longitude"])
            rows.append({
                "plant": p["plant"],
                "market": m["market"],
                "distance_km": int(round(d)),
                "shipment_zone": classify_shipment_zone(
                    m["market"], d, bool(m["is_eu_member"])
                ),
                "is_eu_member": bool(m["is_eu_member"]),
                "computation_method": "Haversine (capitals)",
            })
    df = pd.DataFrame(rows)
    df.to_csv(EXTERNAL_DIR / "distance_matrix.csv", index=False)
    print(f"  [ok] distance_matrix.csv computed ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run() -> dict:
    print("[data_acquisition] Starting external data extraction...")
    markets = fetch_market_reference()
    plants = build_plant_reference()
    distances = build_distance_matrix(markets, plants)
    print("[data_acquisition] Done. External tables written to data/external/")
    return {"markets": markets, "plants": plants, "distances": distances}


if __name__ == "__main__":
    run()
