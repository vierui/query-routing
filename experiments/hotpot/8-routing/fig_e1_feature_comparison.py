# %% [markdown]
# # E1: Feature Selection Comparison
#
# Grouped bar chart: config_acc for 10 vs 23 features, per model (LogReg, RF, XGB).
# Shows model-dependent response to feature reduction.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def style_bar_ax(ax):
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


# %%
# Load results
e1 = pd.read_csv(SCRIPT_DIR / "E1_results.csv")
e2 = pd.read_csv(SCRIPT_DIR / "E2_results.csv")

models = ["LogReg", "RF", "XGB"]

# Best config_acc per model (at best lambda)
acc_10 = {}
acc_23 = {}

e1_models = e1[e1["strategy"] == "E1: GBT Minimal"]
e2_models = e2[e2["strategy"] == "E2: GBT Full"]

for m in models:
    best_10 = e1_models[e1_models["model"] == m].sort_values("config_acc", ascending=False).iloc[0]
    best_23 = e2_models[e2_models["model"] == m].sort_values("config_acc", ascending=False).iloc[0]
    acc_10[m] = best_10["config_acc"]
    acc_23[m] = best_23["config_acc"]
    print(f"{m}: 10feat={acc_10[m]:.4f}  23feat={acc_23[m]:.4f}  "
          f"diff={acc_23[m]-acc_10[m]:+.4f}")

# Static C0 baseline
baselines = e1[e1["policy"] == "Static C0"]
c0_acc = baselines["config_acc"].iloc[0]
print(f"Static C0: {c0_acc:.4f}")

# %%
# Grouped bar chart
x = np.arange(len(models))
width = 0.3

fig, ax = plt.subplots(figsize=(6, 4))

bars_10 = ax.bar(x - width / 2, [acc_10[m] for m in models], width,
                 label="10 features", color="#4dabf7", alpha=0.85,
                 edgecolor="white", linewidth=0.5)
bars_23 = ax.bar(x + width / 2, [acc_23[m] for m in models], width,
                 label="23 features", color="#f783ac", alpha=0.85,
                 edgecolor="white", linewidth=0.5)

# Value labels on top of bars
for bars in [bars_10, bars_23]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)

# Static C0 reference line
ax.axhline(y=c0_acc, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
ax.text(len(models) - 0.5, c0_acc + 0.002, f"Static C0 ({c0_acc:.3f})",
        fontsize=8, color="gray", ha="right")

ax.set_xticks(x)
ax.set_xticklabels(models, rotation=0, fontsize=10)
ax.set_ylabel("Config accuracy")
ax.set_ylim(0.34, 0.42)
ax.legend(loc="upper left", fontsize=9, frameon=False)
style_bar_ax(ax)

plt.tight_layout()
save_figure(fig, "fig_e1_feature_comparison")
plt.show()
