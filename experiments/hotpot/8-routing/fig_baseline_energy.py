# %% [markdown]
# # Baseline Energy Bar Chart
# Vertical bar chart showing energy per configuration baseline + oracle.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

# %%
# Data from consolidated_8routing.csv (baselines only)
baselines = {
    "C0":     317.92,
    "C2":     423.62,
    "C3":     324.00,
    "C6":     434.92,
    "Oracle": 341.24,
}

# Order: cheapest to most expensive configs, then oracle
order = ["C0", "C3", "Oracle", "C2", "C6"]
labels = [f"$\\mathbf{{{k}}}$" if k != "Oracle" else "Oracle" for k in order]
values = [baselines[k] for k in order]

# %%
# Colours: grey for configs, green-ish for oracle
colors = []
for k in order:
    if k == "Oracle":
        colors.append("#27ae60")
    else:
        colors.append("#7f8c8d")

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(labels, values, color=colors, alpha=0.85, edgecolor="none", width=0.6)

# C0 reference line
ax.axhline(baselines["C0"], color="#e74c3c", linestyle="--", linewidth=1,
           alpha=0.7, label=f"C0 baseline ({baselines['C0']:.0f} J)")

# Value labels on bars
for bar, val in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
            f"{val:.0f}", ha="center", va="bottom", fontsize=9)

# Style: frameless, horizontal grid only
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_edgecolor("black")
ax.spines["bottom"].set_linewidth(0.8)
ax.yaxis.grid(True, alpha=0.3)
ax.xaxis.grid(False)

ax.set_ylabel("Mean energy per query (J)")
ax.set_ylim(0, max(values) * 1.15)
ax.tick_params(axis="x", rotation=0)
ax.legend(fontsize=9, loc="upper left")

plt.tight_layout()
fig.savefig(OUT_DIR / "fig_baseline_energy.pdf", bbox_inches="tight", dpi=150)
fig.savefig(OUT_DIR / "fig_baseline_energy.png", bbox_inches="tight", dpi=150)
plt.close(fig)
print(f"Saved: {OUT_DIR / 'fig_baseline_energy.pdf'}")
