"""
kpi_calculation.py
------------------
Computes the logistics KPIs requested in the business brief:

  1. Total lead time per case
  2. Average lead time per activity (duration_to_next)
  3. Bottleneck ranking (longest mean step duration)
  4. Delay rate by market
  5. Delay rate by plant
  6. Delay rate by vehicle model
  7. Shipment duration vs distance
  8. Custom Configuration impact on lead time
  9. Rework impact on lead time
 10. Monthly throughput
 11. Delay reason distribution
 12. Domestic vs export comparison

All KPI helpers return pandas DataFrames; the orchestrator at the bottom
writes a single summary CSV with the top-level numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_processed():
    df = pd.read_csv(PROCESSED_DIR / "order_to_delivery_processed.csv",
                     parse_dates=["timestamp"])
    case_df = pd.read_csv(PROCESSED_DIR / "order_to_delivery_cases.csv",
                          parse_dates=["first_event_ts", "last_event_ts"])
    return df, case_df


# ---------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------
def kpi_lead_time_overview(case_df: pd.DataFrame) -> dict:
    return {
        "n_cases": int(case_df.shape[0]),
        "mean_lead_time_days": round(case_df["total_lead_time_days"].mean(), 2),
        "median_lead_time_days": round(case_df["total_lead_time_days"].median(), 2),
        "p90_lead_time_days": round(case_df["total_lead_time_days"].quantile(0.9), 2),
        "delay_rate_overall": round(case_df["is_delayed_case"].mean(), 3),
        "rework_rate_overall": round(case_df["went_to_rework"].mean(), 3),
    }


def kpi_lead_time_by_activity(df: pd.DataFrame) -> pd.DataFrame:
    """Average duration spent at each activity (time to next activity)."""
    out = (df.groupby("activity")["duration_to_next_h"]
             .agg(["mean", "median", "count"])
             .dropna()
             .sort_values("mean", ascending=False)
             .reset_index())
    out.columns = ["activity", "mean_duration_h", "median_duration_h", "n_events"]
    out["mean_duration_h"] = out["mean_duration_h"].round(2)
    out["median_duration_h"] = out["median_duration_h"].round(2)
    return out


def kpi_bottleneck_ranking(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    ranked = kpi_lead_time_by_activity(df).head(top_n)
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked[["rank", "activity", "mean_duration_h", "n_events"]]


def kpi_delay_rate(case_df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = (case_df.groupby(by)["is_delayed_case"]
             .agg(["mean", "count"])
             .rename(columns={"mean": "delay_rate", "count": "n_cases"})
             .sort_values("delay_rate", ascending=False)
             .reset_index())
    out["delay_rate"] = (out["delay_rate"] * 100).round(1)
    return out


def kpi_shipment_vs_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Mean shipment duration per case, grouped by market_distance_km bin."""
    ship = df[df["activity"] == "shipment_started"].copy()
    ship = ship[["case_id", "market", "market_distance_km",
                  "shipment_zone", "duration_to_next_h"]]
    ship = ship.dropna(subset=["duration_to_next_h"])
    ship.rename(columns={"duration_to_next_h": "shipment_duration_h"}, inplace=True)
    return ship


def kpi_order_type_impact(case_df: pd.DataFrame) -> pd.DataFrame:
    out = (case_df.groupby("order_type")["total_lead_time_days"]
             .agg(["mean", "median", "count"])
             .reset_index())
    out.columns = ["order_type", "mean_lead_time_days",
                   "median_lead_time_days", "n_cases"]
    out["mean_lead_time_days"] = out["mean_lead_time_days"].round(2)
    out["median_lead_time_days"] = out["median_lead_time_days"].round(2)
    return out


def kpi_rework_impact(case_df: pd.DataFrame) -> pd.DataFrame:
    out = (case_df.groupby("went_to_rework")["total_lead_time_days"]
             .agg(["mean", "median", "count"])
             .reset_index())
    out["went_to_rework"] = out["went_to_rework"].map({True: "rework", False: "no_rework"})
    out.columns = ["case_path", "mean_lead_time_days",
                   "median_lead_time_days", "n_cases"]
    out["mean_lead_time_days"] = out["mean_lead_time_days"].round(2)
    out["median_lead_time_days"] = out["median_lead_time_days"].round(2)
    return out


def kpi_monthly_throughput(df: pd.DataFrame) -> pd.DataFrame:
    """Cases that *completed* (dealer_delivery) by month."""
    delivered = df[df["activity"] == "dealer_delivery"].copy()
    delivered["delivery_month"] = delivered["timestamp"].dt.to_period("M").astype(str)
    out = (delivered.groupby("delivery_month")["case_id"]
                    .nunique().reset_index()
                    .rename(columns={"case_id": "deliveries"}))
    return out


def kpi_delay_reasons(df: pd.DataFrame) -> pd.DataFrame:
    out = (df[df["is_delayed"]]
           .groupby("delay_reason")["case_id"].count()
           .sort_values(ascending=False)
           .reset_index().rename(columns={"case_id": "n_events"}))
    out["share_pct"] = (out["n_events"] / out["n_events"].sum() * 100).round(1)
    return out


def kpi_domestic_vs_export(case_df: pd.DataFrame) -> pd.DataFrame:
    out = (case_df.groupby("shipment_zone").agg(
        n_cases=("case_id", "count"),
        mean_lead_time_days=("total_lead_time_days", "mean"),
        delay_rate=("is_delayed_case", "mean"),
    ).reset_index())
    out["mean_lead_time_days"] = out["mean_lead_time_days"].round(2)
    out["delay_rate"] = (out["delay_rate"] * 100).round(1)
    return out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run() -> dict:
    df, case_df = load_processed()

    overview = kpi_lead_time_overview(case_df)
    print("[kpi] Overview:", overview)

    by_activity = kpi_lead_time_by_activity(df)
    bottlenecks = kpi_bottleneck_ranking(df)
    delay_by_market = kpi_delay_rate(case_df, "market")
    delay_by_plant = kpi_delay_rate(case_df, "plant")
    delay_by_model = kpi_delay_rate(case_df, "vehicle_model")
    ship_dist = kpi_shipment_vs_distance(df)
    order_impact = kpi_order_type_impact(case_df)
    rework_impact = kpi_rework_impact(case_df)
    throughput = kpi_monthly_throughput(df)
    reasons = kpi_delay_reasons(df)
    dom_exp = kpi_domestic_vs_export(case_df)

    # Persist a flat summary CSV (small, easy to embed in README)
    summary_rows = [
        {"kpi": k, "value": v} for k, v in overview.items()
    ]
    pd.DataFrame(summary_rows).to_csv(REPORTS_DIR / "kpi_summary.csv", index=False)

    return {
        "overview": overview,
        "by_activity": by_activity,
        "bottlenecks": bottlenecks,
        "delay_by_market": delay_by_market,
        "delay_by_plant": delay_by_plant,
        "delay_by_model": delay_by_model,
        "shipment_vs_distance": ship_dist,
        "order_type_impact": order_impact,
        "rework_impact": rework_impact,
        "monthly_throughput": throughput,
        "delay_reasons": reasons,
        "domestic_vs_export": dom_exp,
    }


if __name__ == "__main__":
    run()
