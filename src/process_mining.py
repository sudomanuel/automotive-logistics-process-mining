"""
process_mining.py
-----------------
Lightweight process mining without heavy dependencies. Uses pandas + networkx.

If pm4py is installed, an extra block computes a Directly-Follows Graph (DFG)
and a basic Petri net for cross-validation; otherwise it falls back to the
pandas implementation.

Functions:
  - case_variants(df)               : ordered activity tuples per case + freq.
  - transition_matrix(df)           : edges + frequencies between activities.
  - mean_transition_durations(df)   : mean time per transition (hours).
  - build_transition_graph(df)      : networkx.DiGraph for visualization.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"


def load_events() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "order_to_delivery_processed.csv",
                       parse_dates=["timestamp"])


def case_variants(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    df_sorted = df.sort_values(["case_id", "timestamp"])
    variants = (df_sorted.groupby("case_id")["activity"]
                          .apply(tuple).value_counts())
    out = variants.head(top_n).reset_index()
    out.columns = ["variant", "n_cases"]
    out["n_activities"] = out["variant"].apply(len)
    out["variant_str"] = out["variant"].apply(lambda t: " -> ".join(t))
    out["rank"] = range(1, len(out) + 1)
    return out[["rank", "variant_str", "n_activities", "n_cases"]]


def transition_pairs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["case_id", "timestamp"]).copy()
    df["next_activity"] = df.groupby("case_id")["activity"].shift(-1)
    pairs = (df.dropna(subset=["next_activity"])
               .groupby(["activity", "next_activity"])
               .agg(n=("case_id", "count"),
                    mean_duration_h=("duration_to_next_h", "mean"))
               .reset_index())
    pairs["mean_duration_h"] = pairs["mean_duration_h"].round(2)
    pairs = pairs.sort_values("n", ascending=False)
    return pairs


def build_transition_graph(df: pd.DataFrame) -> nx.DiGraph:
    pairs = transition_pairs(df)
    G = nx.DiGraph()
    for _, r in pairs.iterrows():
        G.add_edge(r["activity"], r["next_activity"],
                   weight=int(r["n"]),
                   mean_duration_h=float(r["mean_duration_h"]))
    return G


def try_pm4py(df: pd.DataFrame) -> dict | None:
    """Optional cross-check with PM4Py: DFG + Petri net rendered to PNG."""
    try:
        import pm4py
    except Exception as exc:  # noqa: BLE001
        print(f"[process_mining] pm4py not available ({exc}). "
              "Skipping enhanced DFG/Petri-net step.")
        return None

    print("[process_mining] pm4py available -> computing DFG + Petri net")
    fig_dir = REPO_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    event_log = pm4py.format_dataframe(
        df.rename(columns={
            "case_id": "case:concept:name",
            "activity": "concept:name",
            "timestamp": "time:timestamp",
        }),
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )

    out = {"log_size": len(event_log)}

    # Export to XES (standard interchange format — works without Graphviz,
    # opens cleanly in Disco, ProM, Celonis, etc.)
    try:
        xes_path = REPO_ROOT / "data" / "processed" / "order_to_delivery.xes"
        pm4py.write_xes(event_log, str(xes_path))
        print(f"  [pm4py] XES exported -> {xes_path.name}")
        out["xes_path"] = str(xes_path)
    except Exception as e:
        print(f"  [pm4py] XES export failed: {e}")

    # Directly-Follows Graph with frequencies
    try:
        dfg, start_acts, end_acts = pm4py.discover_dfg(event_log)
        out["dfg_edges"] = len(dfg)
        try:
            pm4py.save_vis_dfg(dfg, start_acts, end_acts,
                                str(fig_dir / "12_pm4py_dfg.png"))
            print("  [pm4py] DFG saved -> 12_pm4py_dfg.png")
        except Exception as render_exc:  # graphviz / image backend
            print(f"  [pm4py] DFG image render skipped ({render_exc}). "
                  "Install Graphviz binaries to enable it.")
    except Exception as e:
        print(f"  [pm4py] DFG discovery failed: {e}")

    # Inductive miner -> Petri net
    try:
        net, im, fm = pm4py.discover_petri_net_inductive(event_log)
        out["petri_places"] = len(net.places)
        out["petri_transitions"] = len(net.transitions)
        try:
            pm4py.save_vis_petri_net(net, im, fm,
                                      str(fig_dir / "13_pm4py_petri_net.png"))
            print("  [pm4py] Petri net saved -> 13_pm4py_petri_net.png")
        except Exception as render_exc:
            print(f"  [pm4py] Petri image render skipped ({render_exc}). "
                  "Install Graphviz binaries to enable it.")
    except Exception as e:
        print(f"  [pm4py] Petri net discovery failed: {e}")

    return out


def run() -> dict:
    df = load_events()
    variants = case_variants(df, top_n=10)
    pairs = transition_pairs(df)
    G = build_transition_graph(df)

    variants.to_csv(REPORTS_DIR / "process_variants_top.csv", index=False)
    pairs.to_csv(REPORTS_DIR / "process_transitions.csv", index=False)

    print(f"[process_mining] Top variants: {len(variants)}")
    print(f"[process_mining] Transitions in graph: {G.number_of_edges()}")

    _ = try_pm4py(df)  # optional / informational
    return {"variants": variants, "transitions": pairs, "graph": G}


if __name__ == "__main__":
    run()
