"""Evaluation metrics and ranking comparisons."""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score


def auc(scores: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    """AUROC of `pos` against `neg`; genes in neither set are left out."""
    keep = pos | neg
    if not pos.any() or not neg.any():
        return np.nan
    return roc_auc_score(pos[keep], scores[keep])


def stratified_auc(scores, pos, neg, strata) -> float:
    """Probability that a positive outranks a negative from the same stratum.

    Per-stratum AUROCs weighted by their number of positive-negative pairs.
    """
    total, weight = 0.0, 0
    for s in np.unique(strata):
        p, n = pos & (strata == s), neg & (strata == s)
        pairs = int(p.sum()) * int(n.sum())
        if pairs:
            total += auc(scores, p, n) * pairs
            weight += pairs
    return total / weight if weight else np.nan


def rank_agreement(
    per_term: pd.DataFrame, reference: str, other: str, n_boot: int = 1000, seed: int = 0
) -> dict:
    """Kendall tau between model rankings in two settings, with a bootstrap over terms.

    per_term: rows = terms, columns = MultiIndex (setting, model) of AUROC. Each bootstrap
    sample resamples terms, re-ranks models in both settings and recomputes tau.
    """
    a, b = per_term[reference], per_term[other]
    tau = kendalltau(a.mean(), b.mean()).statistic
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(per_term), len(per_term))
        boot.append(kendalltau(a.iloc[idx].mean(), b.iloc[idx].mean()).statistic)
    lo, hi = np.quantile(boot, [0.025, 0.975]) if boot else (np.nan, np.nan)
    return {"tau": tau, "tau_lo": lo, "tau_hi": hi}
