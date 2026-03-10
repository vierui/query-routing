# %% [markdown]
# # P1: McNemar Test — S5 RF (λ=1.50) vs Static C0
#
# Re-runs E2 (GBT Full, 23 features, utility scoring) and extracts
# per-query predictions to run a McNemar test against Static C0.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    FEATURE_SETS,
    available_cols,
    ensure_bool_int,
    load_experiment_data,
    train_gbt_two_models,
    utility_assignments,
)
from nohyde_common import (
    build_lookups,
    energy_order,
    normalized_energy_penalty,
    static_assignments,
)

# %%
# ============================================================
#  DATA
# ============================================================
df_train, df_sessions, df_labels = load_experiment_data("fc_faith")

fset = FEATURE_SETS["full"]
num_cols = available_cols(df_train, fset["num"])
bool_cols = available_cols(df_train, fset["bool"])
cat_cols = available_cols(df_train, fset["cat"])
feature_cols = num_cols + bool_cols + cat_cols

X = df_train[feature_cols].copy()
ensure_bool_int(X, bool_cols)

query_ids = df_train["query_id"].values
y_hybrid = df_train["needs_hybrid"].values
y_rerank = df_train["needs_reranking"].values
y_strat = df_train["label"].values

oracle_map = df_labels.set_index("query_id")["label"].to_dict()

print(f"Queries: {len(df_train)}")
print(f"Features: {len(feature_cols)}")
print(f"Label dist:\n{df_train['label'].value_counts().sort_index().to_string()}")

# %%
# ============================================================
#  TRAIN (identical to E2)
# ============================================================
model_results = train_gbt_two_models(
    X, y_hybrid, y_rerank, y_strat, num_cols, bool_cols, cat_cols,
)

# %%
# ============================================================
#  EXTRACT PER-QUERY ASSIGNMENTS
# ============================================================
penalty_by_cfg = normalized_energy_penalty(df_sessions)
e_rank = energy_order(df_sessions)

# S5 RF at λ=1.50
rf_probs = model_results["RF"]
s5_rf_assignments = utility_assignments(
    rf_probs["p_hybrid"], rf_probs["p_rerank"],
    query_ids, penalty_by_cfg, e_rank, lam=1.50,
)

# Static C0
c0_assignments = static_assignments(query_ids, "C0")

# %%
# ============================================================
#  McNEMAR TEST
# ============================================================
# For each query: is the router's prediction correct?
s5_correct = np.array([s5_rf_assignments[qid] == oracle_map[qid] for qid in query_ids])
c0_correct = np.array([c0_assignments[qid] == oracle_map[qid] for qid in query_ids])

# Contingency table for McNemar
#                  C0 correct   C0 wrong
# S5 correct       a            b
# S5 wrong         c            d
a = np.sum(s5_correct & c0_correct)
b = np.sum(s5_correct & ~c0_correct)
c = np.sum(~s5_correct & c0_correct)
d = np.sum(~s5_correct & ~c0_correct)

n = len(query_ids)
print(f"\n{'='*60}")
print(f"  McNemar Test: S5 RF (λ=1.50) vs Static C0")
print(f"{'='*60}")
print(f"\nContingency table:")
print(f"                    C0 correct   C0 wrong")
print(f"  S5 correct         {a:>6d}       {b:>6d}")
print(f"  S5 wrong           {c:>6d}       {d:>6d}")
print(f"\nTotal queries: {n}")
print(f"S5 RF accuracy:  {s5_correct.mean():.4f} ({s5_correct.sum()}/{n})")
print(f"Static C0 accuracy: {c0_correct.mean():.4f} ({c0_correct.sum()}/{n})")
print(f"\nDiscordant pairs: b={b}, c={c} (b+c={b+c})")

# McNemar exact test (binomial)
# Under H0: P(b > c) = 0.5 among discordant pairs
if b + c > 0:
    # Two-sided exact McNemar test using binomial distribution
    # P(X >= max(b,c)) where X ~ Binom(b+c, 0.5)
    p_exact = 2 * binom.sf(max(b, c) - 1, b + c, 0.5)
    p_exact = min(p_exact, 1.0)  # cap at 1
    print(f"\nMcNemar exact test (two-sided):")
    print(f"  p-value = {p_exact:.4f}")
    print(f"  Significant at α=0.05? {'Yes' if p_exact < 0.05 else 'No'}")
    print(f"  Significant at α=0.01? {'Yes' if p_exact < 0.01 else 'No'}")
else:
    print("\nNo discordant pairs — models make identical predictions.")

# Chi-square McNemar (with continuity correction, for large samples)
if b + c > 25:
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    from scipy.stats import chi2 as chi2_dist
    p_chi2 = 1 - chi2_dist.cdf(chi2, df=1)
    print(f"\nMcNemar chi-squared (continuity-corrected):")
    print(f"  χ² = {chi2:.3f}, df=1, p = {p_chi2:.4f}")

# Effect size: proportion of queries where they disagree
print(f"\nDisagreement rate: {(b+c)/n:.4f} ({b+c}/{n} queries)")
print(f"Net advantage S5 over C0: {b-c} queries ({(b-c)/n*100:.2f}%)")

# Also check per-fold if possible
print(f"\n{'='*60}")
print(f"  Per-config prediction breakdown")
print(f"{'='*60}")
s5_preds = pd.Series([s5_rf_assignments[qid] for qid in query_ids])
c0_preds = pd.Series([c0_assignments[qid] for qid in query_ids])
oracle_labels = pd.Series([oracle_map[qid] for qid in query_ids])

print(f"\nS5 RF prediction distribution:")
print(s5_preds.value_counts().sort_index().to_string())
print(f"\nOracle label distribution:")
print(oracle_labels.value_counts().sort_index().to_string())

# %%
