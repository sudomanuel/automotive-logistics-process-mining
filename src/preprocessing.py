"""
preprocessing.py
----------------
Cleans the raw event log and produces the analytical dataset.

Steps:
  1. Type coercion (timestamps, booleans, categoricals).
  2. Sort by case_id + timestamp; enforce monotonic order.
  3. Compute per-activity duration to next activity (hours).
  4. Compute per-case total lead_time and useful per-case aggregates.
  5. Persist the processed analytical CSV.

Outputs:
  data/processed/order_to_delivery_processed.csv  (event-level, enriched)
  Also returns a per-case dataframe in-memory (used by KPI / modeling).

Run:
  python -m src.preprocessing
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = REPO_ROOT / "data" / "raw" / "order_to_delivery_event_log.csv"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE, parse_dates=["timestamp"])
    return df


def enrich_event_level(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["case_id", "timestamp"]).reset_index(drop=True)
    # Duration in hours to the *next* event of the same case
    df["next_timestamp"] = df.groupby("case_id")["timestamp"].shift(-1)
    df["duration_to_next_h"] = (
        (df["next_timestamp"] - df["timestamp"]).dt.total_seconds() / 3600.0
    )
    df.drop(columns=["next_timestamp"], inplace=True)
    return df


def build_case_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per case_id with lead time + key aggregates."""
    first_last = df.groupby("case_id").agg(
        first_event_ts=("timestamp", "min"),
        last_event_ts=("timestamp", "max"),
        n_events=("activity", "count"),
        n_delays=("is_delayed", "sum"),
    ).reset_index()
    first_last["total_lead_time_h"] = (
        (first_last["last_event_ts"] - first_last["first_event_ts"])
        .dt.total_seconds() / 3600.0
    )
    first_last["total_lead_time_days"] = first_last["total_lead_time_h"] / 24.0

    # Static per-case attributes (same value across the case)
    static_cols = [
        "case_id", "vehicle_model", "market", "plant", "priority",
        "order_type", "market_distance_km", "shipment_zone",
        "is_eu_member", "market_region",
    ]
    static = df[static_cols].drop_duplicates(subset=["case_id"])
    case_df = first_last.merge(static, on="case_id", how="left")

    # Did the case go through rework?
    rework = df.assign(_r=df["activity"] == "rework_if_needed") \
        .groupby("case_id")["_r"].max().reset_index() \
        .rename(columns={"_r": "went_to_rework"})
    case_df = case_df.merge(rework, on="case_id", how="left")

    # parts_allocation_duration: time from parts_allocated -> body_shop_started
    pivot = df.pivot_table(
        index="case_id", columns="activity", values="timestamp", aggfunc="min"
    )
    if "parts_allocated" in pivot.columns and "body_shop_started" in pivot.columns:
        case_df = case_df.merge(
            ((pivot["body_shop_started"] - pivot["parts_allocated"])
             .dt.total_seconds() / 3600.0)
            .rename("parts_allocation_duration_h").reset_index(),
            on="case_id", how="left",
        )

    # early_stage_delay flag (delay in first 3 activities)
    early = df[df["sequence_number"] < 3] \
        .groupby("case_id")["is_delayed"].max().reset_index() \
        .rename(columns={"is_delayed": "early_stage_delay"})
    case_df = case_df.merge(early, on="case_id", how="left")

    # is_delayed_case: any delay in the case
    case_df["is_delayed_case"] = case_df["n_delays"] > 0
    return case_df


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[preprocessing] Loading raw event log...")
    df = load_raw()
    print(f"  raw events: {len(df):,}, cases: {df['case_id'].nunique():,}")

    df = enrich_event_level(df)
    case_df = build_case_table(df)

    out_event = PROCESSED_DIR / "order_to_delivery_processed.csv"
    out_case = PROCESSED_DIR / "order_to_delivery_cases.csv"
    df.to_csv(out_event, index=False)
    case_df.to_csv(out_case, index=False)
    print(f"[preprocessing] Wrote {out_event.name} ({len(df):,} rows)")
    print(f"[preprocessing] Wrote {out_case.name} ({len(case_df):,} rows)")
    return df, case_df


if __name__ == "__main__":
    run()
