"""Offline quickstart demonstrating the three-stage geneleak workflow on synthetic data.

python examples/quickstart.py
"""

import numpy as np
import pandas as pd

import geneleak

rng = np.random.default_rng(0)

# --- Stage 1: Audit before modelling ----------------------------------------------------------
genes = [f"G{i}" for i in range(60)]
hub_genes = genes[:3]
other_genes = genes[3:]

# Synthetic pair benchmark where positives concentrate on 3 hub genes.
train_pos = [(hub_genes[i % 3], other_genes[i]) for i in range(25)]
train_neg = [tuple(rng.choice(genes, 2, replace=False)) for _ in range(25)]
test_pos = [(hub_genes[i % 3], other_genes[25 + i]) for i in range(25)]
test_neg = [tuple(rng.choice(other_genes, 2, replace=False)) for _ in range(25)]

train_pairs = train_pos + train_neg
y_train = np.r_[np.ones(len(train_pos), dtype=int), np.zeros(len(train_neg), dtype=int)]
test_pairs = test_pos + test_neg
y_test = np.r_[np.ones(len(test_pos), dtype=int), np.zeros(len(test_neg), dtype=int)]

popularity = {g: (500 if g in hub_genes else 10) for g in genes}
prof_before = geneleak.pair_profile(train_pairs, y_train, test_pairs, y_test, popularity=popularity)
print("=== Stage 1: Leakage profile (usual random negatives) ===")
print(prof_before.to_string(index=False))
print(f"Strongest label-free shortcut AUROC: {geneleak.strongest_shortcut(prof_before):.3f}\n")

# --- Stage 2: Match the control to the leak ---------------------------------------------------
# Degree-matched negatives remove hub shortcuts where hubs are not overwhelmingly dominant.
# Here we use a balanced synthetic positive set to demonstrate degree-matched negatives:
bal_pos = [(genes[i], genes[(i + 1) % 30]) for i in range(30)] + [
    (genes[i], genes[(i + 3) % 30]) for i in range(30)
]
forbidden = {frozenset(p) for p in bal_pos}
bal_neg, unpaired = geneleak.degree_matched_negatives(
    bal_pos, reject=lambda a, b: frozenset((a, b)) in forbidden, rng=rng
)
bal_pairs = bal_pos + bal_neg
y_bal = np.r_[np.ones(len(bal_pos), dtype=int), np.zeros(len(bal_neg), dtype=int)]
prof_after = geneleak.pair_profile([], [], bal_pairs, y_bal, popularity=popularity)
print("=== Stage 2: Leakage profile (degree-matched negatives) ===")
print(prof_after.to_string(index=False))
print(f"Unpaired slots: {unpaired}\n")

# Per-query-gene evaluation handles extreme hubs that cannot be balanced by matched negatives:
# score each hub against all candidate partners (positives + remaining candidate genes).
cand_pairs = [(h, g) for h in hub_genes for g in other_genes]
pos_set = {frozenset(p) for p in test_pos}
y_cand = np.array([int(frozenset(p) in pos_set) for p in cand_pairs])
scored_scores = rng.normal(size=len(cand_pairs)) + 0.1 * y_cand
pq = geneleak.per_query_auroc_from_scored(
    cand_pairs, y_cand, scored_scores, min_pos=5, directed=True
)
print("=== Stage 2b: Per-query-gene AUROC on hub-heavy test ===")
print(pq.to_string(index=False))
print(f"Weighted mean per-query AUROC: {np.average(pq['auroc'], weights=pq['n_pos']):.3f}\n")

# --- Stage 3: Test ranking change against two-sample bootstrap noise --------------------------
n_terms, n_models = 80, 12
model_names = [f"M{i:02d}" for i in range(n_models)]
true_usual = np.linspace(0.60, 0.88, n_models)
true_ctrl = true_usual.copy()
true_ctrl[-4:] -= 0.16  # top text-like models drop sharply under controlled evaluation

usual_df = pd.DataFrame(
    np.clip(true_usual + rng.normal(0, 0.04, (n_terms, n_models)), 0.05, 0.99),
    columns=model_names,
)
ctrl_df = pd.DataFrame(
    np.clip(true_ctrl + rng.normal(0, 0.05, (n_terms, n_models)), 0.05, 0.99),
    columns=model_names,
)
res = geneleak.compare_rankings(usual_df, ctrl_df, n_boot=500, seed=0)
print("=== Stage 3: Two-sample ranking shift test ===")
for key in ("tau", "two_median", "null_median", "p_two", "above_chance", "outcome"):
    print(f"  {key:15s}: {res[key]}")
