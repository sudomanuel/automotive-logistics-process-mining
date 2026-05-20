"""
data_generation.py
------------------
Generates the synthetic order-to-delivery event log for a *premium automotive
manufacturer* (inspired by real industry challenges; NOT actual data from any
specific OEM).

DESIGN NOTES
============
The event log is synthetic *because* real OEM event logs are not public, but
the simulation is calibrated against the externally-acquired reference data
produced by `src/data_acquisition.py`:

  - shipment_started -> dealer_delivery duration is driven by
    `distance_km` from data/external/distance_matrix.csv.
  - The set of valid markets / plants / shipment zones comes from
    data/external/market_reference.csv + plant_reference.csv.

Realism rules (all explicitly documented in data/README_data.md):
  - Custom Configuration orders take longer than Standard.
  - Electric SUV / Performance EV have higher probability of delay at
    parts_allocated (semiconductor / battery supply realism).
  - Some orders re-loop through rework_if_needed, inflating lead time.
  - VIP priority reduces some durations but does not eliminate delays.
  - Plant Stuttgart and Plant Leipzig have distinct quality / throughput
    profiles.
  - Non-domestic markets show more shipment variability.
  - Timestamps within a case_id are strictly monotonically increasing.

Run:
  python -m src.data_generation
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42

# ---------------------------------------------------------------------------
# Master configuration
# ---------------------------------------------------------------------------
ACTIVITIES = [
    "order_created",
    "configuration_validated",
    "production_scheduled",
    "parts_allocated",
    "body_shop_started",
    "paint_shop_completed",
    "final_assembly_completed",
    "quality_check",
    "rework_if_needed",       # optional - only ~12-25% cases
    "vehicle_released",
    "shipment_started",
    "dealer_delivery",
]

VEHICLE_MODELS = [
    "Sports Coupe",
    "Electric SUV",
    "Luxury Sedan",
    "Performance EV",
    "Convertible",
    "Premium SUV",
]

# Plant specialization shapes which model is built where
PLANT_MODEL_AFFINITY = {
    "Plant Stuttgart": {
        "Sports Coupe": 0.30,
        "Luxury Sedan": 0.30,
        "Convertible": 0.25,
        "Premium SUV":  0.05,
        "Electric SUV": 0.05,
        "Performance EV": 0.05,
    },
    "Plant Leipzig": {
        "Sports Coupe": 0.05,
        "Luxury Sedan": 0.05,
        "Convertible": 0.05,
        "Premium SUV":  0.30,
        "Electric SUV": 0.30,
        "Performance EV": 0.25,
    },
}

# Mean (hours) and stddev for the duration BETWEEN consecutive activities
# These are the "happy path" values, before realism modifiers
ACTIVITY_DURATIONS_HOURS = {
    "order_created -> configuration_validated":      (8,    4),
    "configuration_validated -> production_scheduled": (24,  10),
    "production_scheduled -> parts_allocated":        (48,  18),
    "parts_allocated -> body_shop_started":           (12,   6),
    "body_shop_started -> paint_shop_completed":      (36,  10),
    "paint_shop_completed -> final_assembly_completed": (40, 12),
    "final_assembly_completed -> quality_check":      (8,    3),
    "quality_check -> rework_if_needed":              (6,    3),  # only if rework
    "rework_if_needed -> vehicle_released":           (30,  12),  # only if rework
    "quality_check -> vehicle_released":              (10,   4),  # if no rework
    "vehicle_released -> shipment_started":           (16,   6),
    # shipment_started -> dealer_delivery is computed from distance_km
}

DELAY_REASONS = [
    "supplier_delay",
    "semiconductor_shortage",
    "battery_module_late",
    "paint_defect_rework",
    "qa_failure",
    "logistics_carrier_delay",
    "customs_clearance",
    "weather_disruption",
    "production_overload",
    "no_delay",  # most frequent
]

PRIORITIES = ["Standard", "Express", "VIP"]
PRIORITY_WEIGHTS = [0.72, 0.20, 0.08]

ORDER_TYPES = ["Standard", "Custom Configuration"]
ORDER_TYPE_WEIGHTS = [0.62, 0.38]

RESOURCES_PER_ACTIVITY = {
    "order_created":              ["sales_portal", "dealer_portal"],
    "configuration_validated":    ["config_team_a", "config_team_b"],
    "production_scheduled":       ["scheduler_stuttgart", "scheduler_leipzig"],
    "parts_allocated":            ["scm_team_emea", "scm_team_global"],
    "body_shop_started":          ["body_line_1", "body_line_2"],
    "paint_shop_completed":       ["paint_line_a", "paint_line_b"],
    "final_assembly_completed":   ["assembly_line_1", "assembly_line_2"],
    "quality_check":              ["qa_team_1", "qa_team_2"],
    "rework_if_needed":           ["rework_cell_1", "rework_cell_2"],
    "vehicle_released":           ["release_office"],
    "shipment_started":           ["logistics_dhl", "logistics_kuehne_nagel"],
    "dealer_delivery":            ["dealer_handover"],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sample_lognormal(mean_h: float, std_h: float, rng) -> float:
    """Positive duration with right-skew (typical for logistics times)."""
    if mean_h <= 0:
        return 0.0
    sigma = np.sqrt(np.log(1 + (std_h / mean_h) ** 2))
    mu = np.log(mean_h) - sigma ** 2 / 2
    return float(rng.lognormal(mean=mu, sigma=sigma))


def _market_distribution(markets: List[str]) -> List[float]:
    """Bias volume toward Germany / large markets (realistic premium OEM mix)."""
    weights = {
        "Germany": 0.30, "UK": 0.12, "France": 0.10, "Italy": 0.10,
        "Spain": 0.08,   "Switzerland": 0.07, "Netherlands": 0.07,
        "Austria": 0.06, "Belgium": 0.05, "Poland": 0.05,
    }
    w = np.array([weights[m] for m in markets], dtype=float)
    return list(w / w.sum())


def _delay_probability(activity: str, vehicle_model: str, order_type: str,
                      shipment_zone: str, plant: str, priority: str,
                      went_to_rework: bool) -> float:
    """Realistic, calibrated probability that the *next* step is delayed."""
    base = {
        "order_created": 0.02,
        "configuration_validated": 0.05,
        "production_scheduled": 0.07,
        "parts_allocated": 0.18,     # supply chain pain point
        "body_shop_started": 0.06,
        "paint_shop_completed": 0.10,
        "final_assembly_completed": 0.08,
        "quality_check": 0.09,
        "rework_if_needed": 0.40,    # rework almost always means delay
        "vehicle_released": 0.03,
        "shipment_started": 0.15,
    }.get(activity, 0.05)

    # EV-specific risk at parts_allocated (semiconductor / battery)
    if activity == "parts_allocated" and vehicle_model in ("Electric SUV", "Performance EV"):
        base += 0.20

    # Custom Configuration adds risk almost everywhere
    if order_type == "Custom Configuration":
        base += 0.05

    # Long-distance export adds shipment-side risk
    if activity == "shipment_started" and shipment_zone == "long_distance_export":
        base += 0.12
    if activity == "shipment_started" and shipment_zone == "nearby_export":
        base += 0.05

    # Plant Leipzig has slightly higher parts_allocated delay (EV-heavy)
    if plant == "Plant Leipzig" and activity == "parts_allocated":
        base += 0.03

    # VIP priority shaves some delay risk
    if priority == "VIP":
        base *= 0.55
    elif priority == "Express":
        base *= 0.80

    # Rework propagates downstream risk
    if went_to_rework and activity in (
        "vehicle_released", "shipment_started"
    ):
        base += 0.05

    return min(base, 0.85)


def _pick_delay_reason(activity: str, vehicle_model: str,
                      shipment_zone: str, rng) -> str:
    """Sample a plausible delay reason given the activity and context."""
    if activity == "parts_allocated":
        if vehicle_model in ("Electric SUV", "Performance EV"):
            return rng.choice(
                ["semiconductor_shortage", "battery_module_late", "supplier_delay"],
                p=[0.45, 0.40, 0.15],
            )
        return rng.choice(["supplier_delay", "semiconductor_shortage", "production_overload"],
                          p=[0.55, 0.25, 0.20])
    if activity == "paint_shop_completed":
        return "paint_defect_rework"
    if activity == "quality_check":
        return "qa_failure"
    if activity == "shipment_started":
        if shipment_zone == "long_distance_export":
            return rng.choice(["logistics_carrier_delay", "customs_clearance",
                              "weather_disruption"], p=[0.55, 0.30, 0.15])
        return rng.choice(["logistics_carrier_delay", "weather_disruption"],
                          p=[0.75, 0.25])
    if activity == "rework_if_needed":
        return rng.choice(["paint_defect_rework", "qa_failure"], p=[0.5, 0.5])
    return rng.choice(["supplier_delay", "production_overload"], p=[0.5, 0.5])


def _delay_multiplier(rng) -> float:
    """When delayed, how much longer than baseline? Lognormal heavy tail."""
    return float(rng.uniform(1.6, 3.2))


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------
def generate_event_log(n_cases: int = 1500,
                       start_date: str = "2024-01-02",
                       seed: int = RNG_SEED) -> pd.DataFrame:
    """Build the event log calibrated with external reference data."""
    rng = np.random.default_rng(seed)

    # External reference data (real / public values)
    markets_df = pd.read_csv(EXTERNAL_DIR / "market_reference.csv")
    plants_df = pd.read_csv(EXTERNAL_DIR / "plant_reference.csv")
    dist_df = pd.read_csv(EXTERNAL_DIR / "distance_matrix.csv")

    market_names = markets_df["market"].tolist()
    market_probs = _market_distribution(market_names)

    plant_names = plants_df["plant"].tolist()
    plant_probs = [0.55, 0.45]  # Stuttgart slightly larger

    start_dt = datetime.fromisoformat(start_date)

    events: List[Dict] = []
    for case_idx in range(n_cases):
        case_id = f"ORD-{100000 + case_idx}"

        market = rng.choice(market_names, p=market_probs)
        plant = rng.choice(plant_names, p=plant_probs)

        # Vehicle model is biased by plant specialization
        affinity = PLANT_MODEL_AFFINITY[plant]
        models = list(affinity.keys())
        probs = list(affinity.values())
        vehicle_model = rng.choice(models, p=probs)

        order_type = rng.choice(ORDER_TYPES, p=ORDER_TYPE_WEIGHTS)
        priority = rng.choice(PRIORITIES, p=PRIORITY_WEIGHTS)

        # Look up enrichment from external tables
        row = dist_df[(dist_df["plant"] == plant) & (dist_df["market"] == market)].iloc[0]
        distance_km = float(row["distance_km"])
        shipment_zone = row["shipment_zone"]
        is_eu = bool(row["is_eu_member"])

        # Decide rework up front (~18% baseline, higher for EV / custom)
        rework_p = 0.18
        if vehicle_model in ("Electric SUV", "Performance EV"):
            rework_p += 0.05
        if order_type == "Custom Configuration":
            rework_p += 0.07
        if priority == "VIP":
            rework_p -= 0.04
        went_to_rework = rng.random() < max(0.04, min(0.45, rework_p))

        # Less frequent variant: double rework (~6% of rework cases re-loop once)
        double_rework = went_to_rework and (rng.random() < 0.06)

        # Express path: ~4% of VIP / Express orders pre-validate config offline,
        # so `configuration_validated` is skipped in the event log.
        skip_config = (priority in ("VIP", "Express") and rng.random() < 0.10)

        # Order creation time is staggered through 2024
        current_time = start_dt + timedelta(
            hours=float(rng.uniform(0, 365 * 24))
        )

        # Custom Configuration takes longer at config_validated
        config_inflate = 1.5 if order_type == "Custom Configuration" else 1.0

        seq = 0
        rework_emitted = 0  # how many times rework_if_needed already emitted
        for activity in ACTIVITIES:
            # Skip rework branch for cases that don't go to rework
            if activity == "rework_if_needed" and not went_to_rework:
                continue
            # Skip configuration_validated for express path
            if activity == "configuration_validated" and skip_config:
                continue

            # Decide if this step is delayed
            p_delay = _delay_probability(
                activity, vehicle_model, order_type, shipment_zone,
                plant, priority, went_to_rework
            )
            is_delayed = bool(rng.random() < p_delay)
            delay_reason = (_pick_delay_reason(activity, vehicle_model,
                                              shipment_zone, rng)
                            if is_delayed else "no_delay")

            resource = rng.choice(RESOURCES_PER_ACTIVITY[activity])

            ts = current_time
            events.append({
                "case_id": case_id,
                "vehicle_model": vehicle_model,
                "market": market,
                "plant": plant,
                "activity": activity,
                "timestamp": ts,
                "resource": resource,
                "delay_reason": delay_reason,
                "priority": priority,
                "order_type": order_type,
                "is_delayed": is_delayed,
                "market_distance_km": distance_km,
                "shipment_zone": shipment_zone,
                "is_eu_member": is_eu,
                "sequence_number": seq,
            })
            seq += 1

            # Compute the duration UNTIL the NEXT activity
            next_idx = ACTIVITIES.index(activity) + 1
            if next_idx >= len(ACTIVITIES):
                break
            next_activity = ACTIVITIES[next_idx]

            # rework branching
            if activity == "quality_check":
                key = ("quality_check -> rework_if_needed"
                       if went_to_rework else "quality_check -> vehicle_released")
            elif activity == "rework_if_needed":
                rework_emitted += 1
                # In ~6% of rework cases, a second QA failure re-triggers rework
                if double_rework and rework_emitted == 1:
                    # Append a second quality_check + rework_if_needed pair
                    mean_h, std_h = ACTIVITY_DURATIONS_HOURS["rework_if_needed -> vehicle_released"]
                    dur_h = _sample_lognormal(mean_h * 0.6, std_h * 0.6, rng)
                    current_time = current_time + timedelta(hours=dur_h)
                    events.append({
                        "case_id": case_id,
                        "vehicle_model": vehicle_model,
                        "market": market,
                        "plant": plant,
                        "activity": "quality_check",
                        "timestamp": current_time,
                        "resource": rng.choice(RESOURCES_PER_ACTIVITY["quality_check"]),
                        "delay_reason": "qa_failure",
                        "priority": priority,
                        "order_type": order_type,
                        "is_delayed": True,
                        "market_distance_km": distance_km,
                        "shipment_zone": shipment_zone,
                        "is_eu_member": is_eu,
                        "sequence_number": seq,
                    })
                    seq += 1
                    # Add the second rework_if_needed
                    mean_h2, std_h2 = ACTIVITY_DURATIONS_HOURS["quality_check -> rework_if_needed"]
                    current_time = current_time + timedelta(
                        hours=_sample_lognormal(mean_h2, std_h2, rng))
                    events.append({
                        "case_id": case_id,
                        "vehicle_model": vehicle_model,
                        "market": market,
                        "plant": plant,
                        "activity": "rework_if_needed",
                        "timestamp": current_time,
                        "resource": rng.choice(RESOURCES_PER_ACTIVITY["rework_if_needed"]),
                        "delay_reason": "paint_defect_rework",
                        "priority": priority,
                        "order_type": order_type,
                        "is_delayed": True,
                        "market_distance_km": distance_km,
                        "shipment_zone": shipment_zone,
                        "is_eu_member": is_eu,
                        "sequence_number": seq,
                    })
                    seq += 1
                key = "rework_if_needed -> vehicle_released"
                next_activity = "vehicle_released"
            elif activity == "shipment_started":
                # Distance-driven shipment duration (calibrated by external data)
                # ~ 2 hours per 100 km + variability + zone surcharge
                base_h = distance_km / 100.0 * 2.0
                if shipment_zone == "long_distance_export":
                    base_h *= 1.20
                duration_h = _sample_lognormal(base_h, base_h * 0.30, rng)
                if is_delayed:
                    duration_h *= _delay_multiplier(rng)
                current_time = current_time + timedelta(hours=duration_h)
                continue
            else:
                key = f"{activity} -> {next_activity}"

            mean_h, std_h = ACTIVITY_DURATIONS_HOURS[key]
            if activity == "configuration_validated":
                mean_h = mean_h * config_inflate

            duration_h = _sample_lognormal(mean_h, std_h, rng)
            if is_delayed:
                duration_h *= _delay_multiplier(rng)
            current_time = current_time + timedelta(hours=duration_h)

    df = pd.DataFrame(events)
    # Sort and enrich with calendar features
    df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    df["weekday"] = df["timestamp"].dt.day_name()
    df["month"] = df["timestamp"].dt.month
    df["quarter"] = df["timestamp"].dt.quarter
    df["is_weekend"] = df["timestamp"].dt.weekday >= 5

    # Region from market
    region_lookup = dict(zip(markets_df["market"], markets_df["region"]))
    df["market_region"] = df["market"].map(region_lookup)
    return df


def run(n_cases: int = 1500) -> pd.DataFrame:
    print(f"[data_generation] Generating event log for {n_cases} cases...")
    df = generate_event_log(n_cases=n_cases)
    out = RAW_DIR / "order_to_delivery_event_log.csv"
    df.to_csv(out, index=False)
    print(f"[data_generation] Wrote {len(df):,} events across "
          f"{df['case_id'].nunique():,} cases -> {out}")
    return df


if __name__ == "__main__":
    run()
