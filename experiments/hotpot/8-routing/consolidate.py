# %% [markdown]
# # Consolidate 8-routing Experiment Results
#
# Load all E1-E6 results, pick best policy per experiment, and compare.

# %%
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent

# %%
# ============================================================
#  LOAD ALL RESULTS
# ============================================================
experiments = {}
for csv in sorted(OUT_DIR.glob("E*_results.csv")):
    name = csv.stem.split("_")[0]  # E1, E2, ...
    experiments[name] = pd.read_csv(csv)
    print(f"Loaded {csv.name}: {len(experiments[name])} rows")

if not experiments:
    print("No result CSVs found. Run E1-E6 first.")
    raise SystemExit(0)

# %%
# ============================================================
#  BEST PER EXPERIMENT (excluding baselines)
# ============================================================
best_rows = []

for exp_name, df in experiments.items():
    models = df[df["strategy"] != "Baseline"]
    if models.empty:
        continue
    best = models.sort_values("config_acc", ascending=False).iloc[0]
    best_rows.append({
        "experiment": exp_name,
        "best_policy": best["policy"],
        "strategy": best.get("strategy", ""),
        "config_acc": best["config_acc"],
        "config_f1_macro": best["config_f1_macro"],
        "config_f1_weighted": best["config_f1_weighted"],
        "pass_rate": best["pass_rate"],
        "mean_fc": best["mean_fc"],
        "mean_faith": best["mean_faith"],
        "mean_energy_j": best["mean_energy_j"],
        "mean_ans_f1": best.get("mean_ans_f1", float("nan")),
    })

df_best = pd.DataFrame(best_rows)

# Add baselines from first experiment
first_df = list(experiments.values())[0]
baselines = first_df[first_df["strategy"] == "Baseline"][
    ["policy", "config_acc", "config_f1_macro", "config_f1_weighted",
     "pass_rate", "mean_fc", "mean_faith", "mean_energy_j"]
].copy()
baselines.insert(0, "experiment", "Baseline")
baselines = baselines.rename(columns={"policy": "best_policy"})

# Reference: previous best from 7-routing (Model 140 Utility RF)
ref_row = {
    "experiment": "Ref: M140",
    "best_policy": "Utility RF \u03bb=0.75",
    "config_acc": 0.3736,
    "config_f1_macro": 0.2096,
    "config_f1_weighted": 0.2983,
    "pass_rate": 0.3311,
    "mean_fc": 0.6225,
    "mean_faith": 0.7953,
    "mean_energy_j": 319.38,
}

df_compare = pd.concat(
    [baselines, df_best, pd.DataFrame([ref_row])],
    ignore_index=True,
)

# %%
# ============================================================
#  ENERGY COMPARISON
# ============================================================
c0_energy = df_compare.loc[df_compare["best_policy"] == "Static C0", "mean_energy_j"].values
if len(c0_energy) > 0:
    c0_e = c0_energy[0]
    df_compare["energy_vs_c0_pct"] = (
        (df_compare["mean_energy_j"] - c0_e) / c0_e * 100
    )

# %%
# ============================================================
#  PRINT + SAVE
# ============================================================
print("\n" + "=" * 90)
print("  CONSOLIDATED RESULTS: 8-routing Experiments")
print("=" * 90)

cols = ["experiment", "best_policy", "config_acc", "config_f1_macro",
        "pass_rate", "mean_energy_j"]
if "energy_vs_c0_pct" in df_compare.columns:
    cols.append("energy_vs_c0_pct")

print(df_compare[cols].to_string(index=False))

out_path = OUT_DIR / "consolidated_8routing.csv"
df_compare.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")

# %%
