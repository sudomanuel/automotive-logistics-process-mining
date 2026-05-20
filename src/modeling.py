"""
modeling.py
-----------
Optional ML supplement. The center of the project is process analytics, not
prediction, but a small classifier helps validate which features actually
explain delays.

Builds a binary classifier: target = is_delayed_case.

Models:
  - Logistic Regression (interpretable baseline)
  - Random Forest        (feature importance ranking)

Output:
  reports/modeling_summary.md
  reports/figures/11_feature_importance.png  (RF, top features)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORTS_DIR = REPO_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


FEATURES_CAT = ["vehicle_model", "market", "plant", "priority",
                "order_type", "shipment_zone"]
FEATURES_NUM = ["market_distance_km", "parts_allocation_duration_h"]
FEATURES_BIN = ["went_to_rework", "early_stage_delay"]


def load_case_df() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "order_to_delivery_cases.csv")
    df["went_to_rework"] = df["went_to_rework"].astype(int)
    df["early_stage_delay"] = df["early_stage_delay"].astype(int)
    df["is_delayed_case"] = df["is_delayed_case"].astype(int)
    df["parts_allocation_duration_h"] = df["parts_allocation_duration_h"] \
        .fillna(df["parts_allocation_duration_h"].median())
    return df


def build_pipeline(model_name: str) -> Pipeline:
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                  random_state=42)
    else:
        clf = RandomForestClassifier(n_estimators=400, max_depth=None,
                                      class_weight="balanced",
                                      random_state=42, n_jobs=-1)
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT),
        ("num", StandardScaler(), FEATURES_NUM + FEATURES_BIN),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def run() -> dict:
    df = load_case_df()
    X = df[FEATURES_CAT + FEATURES_NUM + FEATURES_BIN]
    y = df["is_delayed_case"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    out_lines = ["# Modeling summary (delay prediction)", ""]

    results = {}
    for name in ("logreg", "rf"):
        pipe = build_pipeline(name)
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = pipe.predict(X_te)
        auc = roc_auc_score(y_te, proba)
        report = classification_report(y_te, pred, digits=3)
        cm = confusion_matrix(y_te, pred).tolist()
        results[name] = {"auc": auc, "report": report, "cm": cm}
        out_lines += [
            f"## {name.upper()}",
            f"- ROC-AUC: **{auc:.3f}**",
            "- Confusion matrix (rows=true, cols=pred):",
            f"  - {cm}",
            "",
            "```",
            report,
            "```",
            "",
        ]

    # Random Forest feature importance
    rf_pipe = build_pipeline("rf").fit(X_tr, y_tr)
    pre = rf_pipe.named_steps["pre"]
    rf = rf_pipe.named_steps["clf"]
    feat_names = (list(pre.named_transformers_["cat"]
                       .get_feature_names_out(FEATURES_CAT))
                  + FEATURES_NUM + FEATURES_BIN)
    importances = pd.DataFrame({
        "feature": feat_names, "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=importances, y="feature", x="importance",
                ax=ax, hue="feature", palette="rocket_r", legend=False)
    ax.set_title("Top 15 feature importances (Random Forest)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "11_feature_importance.png", dpi=130)
    plt.close(fig)

    # Markdown table without depending on `tabulate`
    md_lines = ["| feature | importance |", "|---|---|"]
    for _, r in importances.iterrows():
        md_lines.append(f"| {r['feature']} | {r['importance']:.4f} |")
    out_lines += [
        "## Top features (Random Forest)",
        "",
        *md_lines,
        "",
    ]
    (REPORTS_DIR / "modeling_summary.md").write_text(
        "\n".join(out_lines), encoding="utf-8")
    print("[modeling] Done. ROC-AUC LR =",
          round(results["logreg"]["auc"], 3),
          "| RF =", round(results["rf"]["auc"], 3))
    return results


if __name__ == "__main__":
    run()
