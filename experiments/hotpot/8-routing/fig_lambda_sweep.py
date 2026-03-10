# %% [markdown]
# # Lambda Sweep Visualization
#
# Shows config_acc vs lambda for S5 utility scoring (E2: GBT Full, 23 features).
# Demonstrates that lambda is the dominant design parameter.

# %%
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = SCRIPT_DIR / "output" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def style_line_ax(ax):
    """Full frame for line plots."""
    for spine in ["top", "right", "left", "bottom"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_edgecolor("black")
    ax.yaxis.grid(True, alpha=0.3)
    ax.xaxis.grid(False)


def save_figure(fig, name):
    for ext in ["pdf", "png"]:
        path = PLOTS_DIR / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {PLOTS_DIR / name}")


# %%
# Load E2 results (S5 utility scoring, 23 features, main experiment)
e2 = pd.read_csv(SCRIPT_DIR / "E2_results.csv")
e2_models = e2[e2["strategy"] == "E2: GBT Full"]

# Static C0 baseline
c0_acc = e2[e2["policy"] == "Static C0"]["config_acc"].iloc[0]

# %%
# Line plot: config_acc vs lambda per model
colors = {"LogReg": "#868e96", "RF": "#4dabf7", "XGB": "#f783ac"}
markers = {"LogReg": "s", "RF": "o", "XGB": "D"}

fig, ax = plt.subplots(figsize=(6, 3.8))

for model in ["LogReg", "RF", "XGB"]:
    subset = e2_models[e2_models["model"] == model].sort_values("lambda")
    ax.plot(
        subset["lambda"],
        subset["config_acc"],
        marker=markers[model],
        color=colors[model],
        label=model,
        linewidth=1.5,
        markersize=5,
        alpha=0.85,
    )

# Static C0 baseline
ax.axhline(
    y=c0_acc,
    color="#e03131",
    linestyle="--",
    linewidth=1,
    alpha=0.7,
    label=f"Static C0 ({c0_acc:.1%})",
)

ax.set_xlabel(r"Energy penalty $\lambda$", fontsize=11)
ax.set_ylabel("Config accuracy", fontsize=11)
ax.set_xticks(sorted(e2_models["lambda"].unique()))
ax.tick_params(axis="x", rotation=0)
ax.tick_params(axis="y", rotation=0)

ax.legend(fontsize=9, frameon=False)
style_line_ax(ax)

plt.tight_layout()
save_figure(fig, "fig_lambda_sweep")
plt.close()
print("Done.")
