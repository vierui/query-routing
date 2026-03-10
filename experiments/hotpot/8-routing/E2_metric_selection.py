# %% [markdown]
# # E2: Quality Metric Selection — Router Training
#
# Trains a full utility-scoring router (RF, 23 features) under each of the
# 7 non-empty subsets of {fc, faith, sup_f1} across τ ∈ {0.5, 0.6, 0.7, 0.8, 0.9}.
# Produces a line plot: X = τ, Y = config_acc, one line per metric combo.
#
# Output: fig_metric_selection.pdf/png + E2_metric_selection.csv

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SCRIPT_DIR))
from common import (
    FEATURE_SETS,
    LAMBDA_GRID,
    SEED,
    available_cols,
    build_train_frame,
    ensure_bool_int,
    full_evaluation,
    train_gbt_two_models,
)
from nohyde_common import (
    NOHYDE_CONFIG_IDS,
    load_nohyde_data,
    label_dir_from_here,
)

HOTPOT_DIR = SCRIPT_DIR.parent
PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = SCRIPT_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = HOTPOT_DIR / "config.yaml"
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# Sweep parameters
TAU_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9]

# 7 non-empty subsets of {fc, faith, sup_f1}
METRIC_COMBOS = [
    ("fc",),
    ("faith",),
    ("sup_f1",),
    ("fc", "faith"),
    ("fc", "sup_f1"),
    ("faith", "sup_f1"),
    ("fc", "faith", "sup_f1"),
]

METRIC_COL_MAP = {
    "fc": "factual_correctness",
    "faith": "faithfulness",
    "sup_f1": "sup_f1",
}

# Display labels for combos
COMBO_LABELS = {
    ("fc",): "fc",
    ("faith",): "faith",
    ("sup_f1",): "sup_f1",
    ("fc", "faith"): "fc + faith",
    ("fc", "sup_f1"): "fc + sup_f1",
    ("faith", "sup_f1"): "faith + sup_f1",
    ("fc", "faith", "sup_f1"): "fc + faith + sup_f1",
}

# Colors per combo (distinct, colorblind-friendly)
COMBO_COLORS = {
    ("fc",): "#e74c3c",           # red
    ("faith",): "#3498db",        # blue
    ("sup_f1",): "#2ecc71",       # green
    ("fc", "faith"): "#c0392b",   # dark red (our choice — highlighted)
    ("fc", "sup_f1"): "#9b59b6",  # purple
    ("faith", "sup_f1"): "#f39c12",  # orange
    ("fc", "faith", "sup_f1"): "#7f8c8d",  # gray
}


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_edgecolor("black")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(False)


def save_figure(fig, name):
    for ext in ["pdf", "png"]:
        path = PLOTS_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {PLOTS_DIR / name}")


def build_labels_for_combo(
    df_sessions: pd.DataFrame,
    combo: tuple[str, ...],
    tau: float,
) -> pd.DataFrame:
    """Build oracle labels with arbitrary metric subset as pass gate."""
    cols = [METRIC_COL_MAP[m] for m in combo]
    df = df_sessions.dropna(subset=cols).copy()

    rows = []
    for qid, qdf in df.groupby("query_id"):
        passing = qdf.copy()
        for col in cols:
            passing = passing[passing[col] >= tau]

        if len(passing) > 0:
            best = passing.sort_values(["energy_total_j", "config_id"]).iloc[0]
        else:
            best = qdf.sort_values(
                ["factual_correctness", "faithfulness", "energy_total_j"],
                ascending=[False, False, True],
            ).iloc[0]

        rows.append({
            "query_id": qid,
            "label": best["config_id"],
            "label_energy_j": best["energy_total_j"],
            "label_fc": best["factual_correctness"],
            "label_faith": best["faithfulness"],
            "had_passing": len(passing) > 0,
            "num_passing": len(passing),
        })

    return pd.DataFrame(rows)


# %%
# Load base data
label_dir = label_dir_from_here(Path(__file__))
df_features, df_sessions = load_nohyde_data(label_dir)

# Feature setup (full 23 features, same as S5)
fset = FEATURE_SETS["full"]
num_cols = available_cols(df_features, fset["num"])
bool_cols = available_cols(df_features, fset["bool"])
cat_cols = available_cols(df_features, fset["cat"])
feature_cols = num_cols + bool_cols + cat_cols

print(f"Queries: {df_features['query_id'].nunique()}")
print(f"Features: {len(feature_cols)}")

# %%
# Train router for each (combo, tau) pair
all_results = []
total = len(METRIC_COMBOS) * len(TAU_VALUES)
run_idx = 0

for tau in TAU_VALUES:
    for combo in METRIC_COMBOS:
        run_idx += 1
        combo_name = " + ".join(combo)
        print(f"\n[{run_idx}/{total}] tau={tau}  combo={combo_name}")
        print(f"{'='*60}")

        # 1. Build labels for this (combo, tau)
        df_labels = build_labels_for_combo(df_sessions, combo, tau)
        pass_rate = df_labels["had_passing"].mean() * 100
        label_dist = df_labels["label"].value_counts(normalize=True)
        print(f"  Labels: {len(df_labels)}, pass rate: {pass_rate:.1f}%")

        # 2. Build training frame
        df_train = build_train_frame(df_features, df_labels, label_col="label")
        ensure_bool_int(df_train, bool_cols)

        X = df_train[feature_cols].copy()
        query_ids = df_train["query_id"].values
        y_hybrid = df_train["label"].isin(["C3", "C6"]).astype(int).values
        y_rerank = df_train["label"].isin(["C2", "C6"]).astype(int).values
        y_strat = df_train["label"].values

        # 3. Train RF two-model pipeline
        model_results = train_gbt_two_models(
            X, y_hybrid, y_rerank, y_strat, num_cols, bool_cols, cat_cols,
        )

        # 4. Evaluate with utility scoring
        df_eval = full_evaluation(
            query_ids, model_results, df_sessions, df_labels,
            lambda_grid=LAMBDA_GRID,
            experiment_name=f"E2: {combo_name} tau={tau}",
        )

        # 5. Find best policy (excluding baselines)
        learned = df_eval[df_eval["strategy"].str.startswith("E2")]
        if len(learned) > 0:
            best = learned.sort_values("config_acc", ascending=False).iloc[0]
        else:
            best = df_eval.sort_values("config_acc", ascending=False).iloc[0]

        # Static C0 for this (combo, tau) oracle
        c0_row = df_eval[df_eval["policy"] == "Static C0"].iloc[0]

        row = {
            "tau": tau,
            "combo": combo_name,
            "n_metrics": len(combo),
            "pass_rate_pct": pass_rate,
            "best_policy": best["policy"],
            "config_acc": best["config_acc"],
            "config_f1_macro": best["config_f1_macro"],
            "mean_energy_j": best["mean_energy_j"],
            "pass_rate_router": best["pass_rate"],
            "static_c0_acc": c0_row["config_acc"],
            "margin": best["config_acc"] - c0_row["config_acc"],
        }
        for cid in NOHYDE_CONFIG_IDS:
            row[f"pct_{cid}"] = label_dist.get(cid, 0) * 100

        all_results.append(row)
        print(f"  Best: {best['policy']}  acc={best['config_acc']:.4f}  "
              f"C0={c0_row['config_acc']:.4f}  margin={row['margin']:+.4f}")

results_df = pd.DataFrame(all_results)
results_df.to_csv(OUT_DIR / "E2_metric_selection.csv", index=False)
print(f"\nSaved: E2_metric_selection.csv")

# %%
# Line plot: config_acc vs tau, one line per metric combo
fig, ax = plt.subplots(figsize=(8, 5))

for combo in METRIC_COMBOS:
    combo_name = " + ".join(combo)
    label = COMBO_LABELS[combo]
    color = COMBO_COLORS[combo]
    subset = results_df[results_df["combo"] == combo_name].sort_values("tau")

    # Solid line for router, dashed for Static C0
    lw = 2.0 if combo == ("fc", "faith") else 1.2
    ax.plot(subset["tau"], subset["config_acc"], "o-",
            color=color, label=label, linewidth=lw, markersize=4, alpha=0.85)
    ax.plot(subset["tau"], subset["static_c0_acc"], "s--",
            color=color, linewidth=0.8, markersize=3, alpha=0.4)

# Highlight fc+faith
fc_faith = results_df[results_df["combo"] == "fc + faith"].sort_values("tau")

ax.set_xlabel(r"Quality threshold $\tau$")
ax.set_ylabel("Config accuracy")
ax.set_xticks(TAU_VALUES)
ax.set_xticklabels([f"{t:.1f}" for t in TAU_VALUES], rotation=0)

# Legend: solid = router, dashed = Static C0
from matplotlib.lines import Line2D
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([0], [0], color="gray", linestyle="--", linewidth=0.8))
labels.append("Static C0 (each combo)")
ax.legend(handles, labels, loc="best", fontsize=8, frameon=False, ncol=2)

style_ax(ax)
plt.tight_layout()
save_figure(fig, "fig_metric_selection")
plt.show()

# %%
# Summary table
print("\n=== Summary ===")
pivot = results_df.pivot_table(
    index="combo", columns="tau",
    values=["config_acc", "margin", "pass_rate_pct"],
)
print(pivot.to_string())
