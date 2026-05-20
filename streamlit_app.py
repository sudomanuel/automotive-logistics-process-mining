"""
streamlit_app.py
----------------
Interactive logistics dashboard for the Order-to-Delivery analytics project.

Run:
    streamlit run streamlit_app.py

Pages:
  - Overview         : headline KPIs + monthly throughput
  - Bottlenecks      : per-activity duration ranking
  - Markets & Plants : filter by market/plant/model + delay rate
  - Process Mining   : top variants + transition table
  - Methodology      : data sources & assumptions (Markdown)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
EXTERNAL_DIR = REPO_ROOT / "data" / "external"


# ---------------------------------------------------------------------------
# Data loaders (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_events() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "order_to_delivery_processed.csv",
                       parse_dates=["timestamp"])


@st.cache_data(show_spinner=False)
def load_cases() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "order_to_delivery_cases.csv",
                       parse_dates=["first_event_ts", "last_event_ts"])


@st.cache_data(show_spinner=False)
def load_markets() -> pd.DataFrame:
    return pd.read_csv(EXTERNAL_DIR / "market_reference.csv")


@st.cache_data(show_spinner=False)
def load_variants() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "process_variants_top.csv")


@st.cache_data(show_spinner=False)
def load_transitions() -> pd.DataFrame:
    return pd.read_csv(REPORTS_DIR / "process_transitions.csv")


# ---------------------------------------------------------------------------
# Page config + sidebar
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Automotive O2D Analytics",
    page_icon=":car:",
    layout="wide",
)

st.sidebar.title("Order-to-Delivery")
st.sidebar.caption("Premium automotive case study")
page = st.sidebar.radio(
    "Section",
    ["Overview", "Bottlenecks", "Markets & Plants",
     "Process Mining", "Methodology"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Data lineage**")
st.sidebar.markdown(
    "- External: REST Countries API + public industry refs\n"
    "- Synthetic: calibrated event log\n"
    "- See `data/README_data.md` for the full lineage."
)


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Order-to-Delivery — Overview")
    st.caption(
        "Where are the main bottlenecks in the vehicle order-to-delivery process, "
        "and which markets or configurations are most exposed to delays?"
    )

    cases = load_cases()
    events = load_events()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cases", f"{len(cases):,}")
    c2.metric("Mean lead time", f"{cases['total_lead_time_days'].mean():.2f} d")
    c3.metric("P90 lead time", f"{cases['total_lead_time_days'].quantile(0.9):.2f} d")
    c4.metric("Delay rate", f"{cases['is_delayed_case'].mean() * 100:.1f} %")
    c5.metric("Rework rate", f"{cases['went_to_rework'].mean() * 100:.1f} %")

    st.subheader("Monthly throughput")
    delivered = events[events["activity"] == "dealer_delivery"].copy()
    delivered["delivery_month"] = delivered["timestamp"].dt.to_period("M").astype(str)
    monthly = (delivered.groupby("delivery_month")["case_id"]
                        .nunique().reset_index()
                        .rename(columns={"case_id": "deliveries"}))
    fig = px.line(monthly, x="delivery_month", y="deliveries", markers=True)
    fig.update_layout(height=420, xaxis_title="", yaxis_title="Dealer deliveries")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Lead time distribution")
    fig2 = px.histogram(cases, x="total_lead_time_days", nbins=40,
                        color="went_to_rework",
                        labels={"total_lead_time_days": "Lead time (days)",
                                "went_to_rework": "Rework"})
    fig2.update_layout(height=400, bargap=0.05)
    st.plotly_chart(fig2, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Bottlenecks
# ---------------------------------------------------------------------------
elif page == "Bottlenecks":
    st.title("Bottlenecks — average duration per activity")
    events = load_events()
    by_act = (events.groupby("activity")["duration_to_next_h"]
                    .agg(["mean", "median", "count"])
                    .dropna()
                    .sort_values("mean", ascending=False)
                    .reset_index())
    by_act.columns = ["activity", "mean_duration_h",
                      "median_duration_h", "n_events"]

    fig = px.bar(by_act.sort_values("mean_duration_h"),
                 x="mean_duration_h", y="activity", orientation="h",
                 text="mean_duration_h",
                 labels={"mean_duration_h": "Mean duration (h)",
                          "activity": ""})
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Numerical view")
    st.dataframe(by_act.round(2), use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Markets & Plants (interactive filters)
# ---------------------------------------------------------------------------
elif page == "Markets & Plants":
    st.title("Markets & Plants — delay analysis")
    cases = load_cases()

    f1, f2, f3 = st.columns(3)
    sel_models = f1.multiselect("Vehicle model(s)",
                                 sorted(cases["vehicle_model"].unique()),
                                 default=sorted(cases["vehicle_model"].unique()))
    sel_zones = f2.multiselect("Shipment zone(s)",
                                sorted(cases["shipment_zone"].unique()),
                                default=sorted(cases["shipment_zone"].unique()))
    sel_orders = f3.multiselect("Order type(s)",
                                 sorted(cases["order_type"].unique()),
                                 default=sorted(cases["order_type"].unique()))

    df = cases[cases["vehicle_model"].isin(sel_models)
                & cases["shipment_zone"].isin(sel_zones)
                & cases["order_type"].isin(sel_orders)]

    st.caption(f"Filtered cases: **{len(df):,}** of {len(cases):,}")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Delay rate by market")
        agg = (df.groupby("market")["is_delayed_case"]
                 .mean().reset_index()
                 .assign(delay_rate=lambda d: d["is_delayed_case"] * 100)
                 .sort_values("delay_rate", ascending=False))
        fig = px.bar(agg, x="market", y="delay_rate",
                      labels={"delay_rate": "Delay rate (%)", "market": ""},
                      text="delay_rate")
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_layout(height=440)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Delay rate by plant")
        agg2 = (df.groupby("plant")["is_delayed_case"]
                  .mean().reset_index()
                  .assign(delay_rate=lambda d: d["is_delayed_case"] * 100))
        fig2 = px.bar(agg2, x="plant", y="delay_rate", text="delay_rate",
                      labels={"delay_rate": "Delay rate (%)", "plant": ""})
        fig2.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig2.update_layout(height=440)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Shipment duration vs distance")
    events = load_events()
    ship = events[events["activity"] == "shipment_started"].dropna(
        subset=["duration_to_next_h"])
    ship = ship[ship["case_id"].isin(df["case_id"])]
    fig3 = px.scatter(ship, x="market_distance_km", y="duration_to_next_h",
                       color="shipment_zone", opacity=0.55,
                       labels={"market_distance_km": "Distance (km)",
                               "duration_to_next_h": "Shipment duration (h)"})
    fig3.update_layout(height=460)
    st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Process Mining
# ---------------------------------------------------------------------------
elif page == "Process Mining":
    st.title("Process Mining")
    variants = load_variants()
    transitions = load_transitions()

    st.subheader("Top process variants")
    st.dataframe(variants, use_container_width=True)

    st.subheader("Slowest transitions (potential bottlenecks)")
    slow = transitions.sort_values("mean_duration_h", ascending=False).head(10)
    st.dataframe(slow, use_container_width=True)

    st.subheader("Most frequent transitions")
    freq = transitions.sort_values("n", ascending=False).head(10)
    fig = px.bar(freq, x="n", y=freq["activity"] + " -> " + freq["next_activity"],
                 orientation="h", text="n",
                 labels={"n": "# transitions", "y": ""})
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Methodology
# ---------------------------------------------------------------------------
elif page == "Methodology":
    st.title("Methodology & Data Lineage")
    readme_path = REPO_ROOT / "data" / "README_data.md"
    if readme_path.exists():
        st.markdown(readme_path.read_text(encoding="utf-8"))
    else:
        st.warning("data/README_data.md not found.")
