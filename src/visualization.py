"""
visualization.py
----------------
Generates all the required figures for the report:

  01_lead_time_by_activity.png
  02_delay_rate_by_market.png
  03_delay_rate_by_vehicle_model.png
  04_total_lead_time_by_order_type.png
  05_shipment_duration_vs_distance.png
  06_delay_reason_distribution.png
  07_process_variant_frequency.png
  08_process_transition_network.png
  09_monthly_throughput.png
  10_rework_impact_on_lead_time.png

Uses matplotlib + seaborn + networkx. No interactive backend required.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless safe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from src import kpi_calculation as kpis
from src import process_mining as pm

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")
PALETTE = sns.color_palette("crest", n_colors=12)


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------
def fig_lead_time_by_activity(by_activity: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 6))
    plot_df = by_activity.dropna().sort_values("mean_duration_h")
    sns.barplot(data=plot_df, y="activity", x="mean_duration_h",
                ax=ax, hue="activity", palette="crest", legend=False)
    ax.set_title("Average duration per activity (hours)")
    ax.set_xlabel("Mean duration to next activity (h)")
    ax.set_ylabel("")
    for i, v in enumerate(plot_df["mean_duration_h"]):
        ax.text(v + 0.5, i, f"{v:.1f}", va="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_lead_time_by_activity.png", dpi=130)
    plt.close(fig)


def fig_delay_rate_by_market(delay_by_market: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=delay_by_market, x="market", y="delay_rate",
                ax=ax, hue="market", palette="crest", legend=False)
    ax.set_title("Delay rate by market (% of cases with any delay)")
    ax.set_ylabel("Delay rate (%)")
    ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right")
    for i, v in enumerate(delay_by_market["delay_rate"]):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_delay_rate_by_market.png", dpi=130)
    plt.close(fig)


def fig_delay_rate_by_model(delay_by_model: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=delay_by_model, x="vehicle_model", y="delay_rate",
                ax=ax, hue="vehicle_model", palette="rocket_r", legend=False)
    ax.set_title("Delay rate by vehicle model")
    ax.set_ylabel("Delay rate (%)")
    ax.set_xlabel("")
    plt.xticks(rotation=20, ha="right")
    for i, v in enumerate(delay_by_model["delay_rate"]):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_delay_rate_by_vehicle_model.png", dpi=130)
    plt.close(fig)


def fig_total_lead_time_by_order_type(case_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=case_df, x="order_type", y="total_lead_time_days",
                ax=ax, hue="order_type", palette="crest", legend=False)
    ax.set_title("Total lead time by order type")
    ax.set_ylabel("Lead time (days)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_total_lead_time_by_order_type.png", dpi=130)
    plt.close(fig)


def fig_shipment_duration_vs_distance(ship_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.scatterplot(data=ship_df, x="market_distance_km",
                    y="shipment_duration_h", hue="shipment_zone",
                    alpha=0.55, ax=ax, palette="crest")
    # Trend line
    if not ship_df.empty:
        z = np.polyfit(ship_df["market_distance_km"],
                       ship_df["shipment_duration_h"], 1)
        xx = np.linspace(ship_df["market_distance_km"].min(),
                         ship_df["market_distance_km"].max(), 50)
        ax.plot(xx, z[0] * xx + z[1], "--", color="black",
                label=f"trend ({z[0]:.2f} h/km)")
    ax.set_title("Shipment duration vs market distance")
    ax.set_xlabel("Distance plant → market capital (km)")
    ax.set_ylabel("Shipment duration (h)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_shipment_duration_vs_distance.png", dpi=130)
    plt.close(fig)


def fig_delay_reasons(reasons: pd.DataFrame):
    plot_df = reasons[reasons["delay_reason"] != "no_delay"].head(10)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=plot_df, y="delay_reason", x="share_pct",
                ax=ax, hue="delay_reason", palette="rocket_r", legend=False)
    ax.set_title("Distribution of delay reasons (share of delayed events)")
    ax.set_xlabel("Share (%)")
    ax.set_ylabel("")
    for i, v in enumerate(plot_df["share_pct"]):
        ax.text(v + 0.2, i, f"{v:.1f}%", va="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_delay_reason_distribution.png", dpi=130)
    plt.close(fig)


def fig_variant_frequency(variants: pd.DataFrame):
    plot_df = variants.head(8).copy()
    plot_df["label"] = plot_df.apply(
        lambda r: f"V{r['rank']} ({r['n_activities']} steps)", axis=1)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=plot_df, y="label", x="n_cases", ax=ax,
                hue="label", palette="crest", legend=False)
    ax.set_title("Top process variants by case frequency")
    ax.set_xlabel("# of cases following this variant")
    ax.set_ylabel("")
    for i, v in enumerate(plot_df["n_cases"]):
        ax.text(v + 1, i, str(int(v)), va="center")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_process_variant_frequency.png", dpi=130)
    plt.close(fig)


def fig_transition_network(G: nx.DiGraph):
    fig, ax = plt.subplots(figsize=(18, 9))
    # Manual two-row layered layout: main flow on top, rework below
    layer_order = [
        "order_created", "configuration_validated", "production_scheduled",
        "parts_allocated", "body_shop_started", "paint_shop_completed",
        "final_assembly_completed", "quality_check", "vehicle_released",
        "shipment_started", "dealer_delivery",
    ]
    pos = {}
    for i, node in enumerate(layer_order):
        if node in G.nodes:
            pos[node] = (i * 2.0, 0)
    if "rework_if_needed" in G.nodes:
        # Place rework between quality_check and vehicle_released, lower row
        qc_idx = layer_order.index("quality_check")
        pos["rework_if_needed"] = (qc_idx * 2.0 + 1.0, -1.6)

    weights = [G[u][v]["weight"] for u, v in G.edges]
    if weights:
        max_w = max(weights)
        edge_widths = [0.5 + 4.5 * (w / max_w) for w in weights]
    else:
        edge_widths = []

    nx.draw_networkx_nodes(G, pos, node_color="#2A6F97",
                           node_size=1500, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths,
                           edge_color="#6c757d", arrows=True,
                           arrowsize=18, ax=ax,
                           connectionstyle="arc3,rad=0.08",
                           node_size=1500)
    # Labels offset slightly below each node so they don't overlap each other
    label_pos = {n: (x, y - 0.45) for n, (x, y) in pos.items()}
    nx.draw_networkx_labels(G, label_pos, font_size=9, font_color="#1a1a1a",
                             ax=ax)
    ax.set_title("Process transition network (edge width scales with frequency)",
                 fontsize=15, pad=18)
    ax.set_xlim(-1.5, max(p[0] for p in pos.values()) + 1.5)
    ax.set_ylim(-3.0, 1.5)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_process_transition_network.png", dpi=130,
                 bbox_inches="tight")
    plt.close(fig)


def fig_monthly_throughput(throughput: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=throughput, x="delivery_month", y="deliveries",
                 marker="o", ax=ax, color=PALETTE[6])
    ax.set_title("Monthly throughput (dealer deliveries)")
    ax.set_ylabel("Deliveries")
    ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_monthly_throughput.png", dpi=130)
    plt.close(fig)


def fig_rework_impact(case_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 6))
    plot_df = case_df.copy()
    plot_df["path"] = plot_df["went_to_rework"].map(
        {True: "Rework path", False: "No rework"})
    sns.boxplot(data=plot_df, x="path", y="total_lead_time_days",
                ax=ax, hue="path", palette="crest", legend=False)
    ax.set_title("Lead time impact of rework loop")
    ax.set_ylabel("Total lead time (days)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_rework_impact_on_lead_time.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run() -> None:
    print("[visualization] Loading KPIs and process artefacts...")
    res = kpis.run()
    pm_res = pm.run()

    df = pm.load_events()
    case_df = pd.read_csv(REPO_ROOT / "data" / "processed" /
                           "order_to_delivery_cases.csv")

    fig_lead_time_by_activity(res["by_activity"])
    fig_delay_rate_by_market(res["delay_by_market"])
    fig_delay_rate_by_model(res["delay_by_model"])
    fig_total_lead_time_by_order_type(case_df)
    fig_shipment_duration_vs_distance(res["shipment_vs_distance"])
    fig_delay_reasons(res["delay_reasons"])
    fig_variant_frequency(pm_res["variants"])
    fig_transition_network(pm_res["graph"])
    fig_monthly_throughput(res["monthly_throughput"])
    fig_rework_impact(case_df)
    print(f"[visualization] All figures written to {FIG_DIR}")


if __name__ == "__main__":
    run()
