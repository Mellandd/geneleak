"""Noise of a model ranking: the criterion shared by every benchmark.

A change of ranking between the usual and the controlled evaluation counts only if it is larger
than the change between two independent draws of the controlled benchmark itself. Re-drawing
follows how the benchmark was sampled: its terms or tasks with replacement, then its genes with
replacement within each. Pair tasks have one task; their genes are drawn and a pair is weighted
by the product of its two genes' draws (geneleak.pairs.gene_bootstrap_weights); per-query-gene
evaluation draws query genes.

Null distributions. Under "both protocols estimate the same ranking", the observed
tau(usual, controlled) compares two noisy estimates, one with the error of the usual benchmark and
one with the error of the controlled benchmark.

  two-sample (primary)  tau(R_c + k (R_u*b - R_u), R_c*b'): the controlled ranking perturbed once
                        by a usual-side bootstrap error (rescaled by k = sd(R_c) / sd(R_u), the
                        ratio of the between-model spreads, since the controlled AUROCs are
                        compressed) and once by an independent controlled-side replicate. The two
                        errors are drawn independently; real errors share genes and terms and are
                        positively correlated, which would raise tau, so this is slightly
                        conservative.
  replicate pairs       tau(R_c*b, R_c*b') over disjoint pairs: both errors of controlled size, an
                        upper bound on the noise (conservative bound), since the usual side has as
                        many or more positives.

    null_median  reproducibility: median tau between two independent controlled replicates
    null_q05     its 5% quantile
    p_pairs      (1 + #{replicate-pair tau <= observed tau}) / (1 + pairs), one-sided
    two_median, two_q05, p_two   same for the two-sample null
    above_chance share of models whose controlled AUROC is above 0.5 in 97.5% of replicates

Earlier criterion, kept as a sensitivity check (it compares the controlled ranking with its own
replicates, so it ignores the noise of the usual ranking and is an anti-conservative bound):

    noise_median, noise_q05, p_noise   same statistics for tau(controlled, its replicate)

For gene-level tasks only the positives are redrawn: AUROC is the mean, over positives, of the
share of negatives each one outscores (its win rate), and with hundreds to thousands of
negatives per term their sampling variance is negligible next to that of the positives.
"""

import numpy as np

N_BOOT = 1000


def win_rates(
    scores: np.ndarray, pos: np.ndarray, neg: np.ndarray, strata: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Win rate and weight of each positive (ties count half).

    Without strata, every positive weighs 1 and the weighted mean is the AUROC. With strata, a
    positive is compared with the negatives of its stratum and weighs their number, so the
    weighted mean is geneleak.metrics.stratified_auc.
    """
    pos_idx = np.flatnonzero(pos)
    if strata is None:
        strata = np.zeros(len(scores), dtype=int)
    w = np.zeros(len(pos_idx))
    weight = np.zeros(len(pos_idx))
    for s in np.unique(strata[pos_idx]):
        ref = np.sort(scores[neg & (strata == s)])
        mine = strata[pos_idx] == s
        if len(ref) == 0:
            continue  # weight stays 0
        x = scores[pos_idx[mine]]
        lo = np.searchsorted(ref, x, side="left")
        hi = np.searchsorted(ref, x, side="right")
        w[mine] = (lo + hi) / (2 * len(ref))
        weight[mine] = len(ref)
    return w, weight


def block_means(blocks: list[tuple[np.ndarray, np.ndarray]], rng=None) -> np.ndarray:
    """Model means over terms of the per-term AUROC; with `rng`, a two-level resample.

    blocks: per term, (positives x models win rates, weight per positive).
    """
    picked = range(len(blocks)) if rng is None else rng.integers(0, len(blocks), len(blocks))
    out = []
    for i in picked:
        W, wt = blocks[i]
        if rng is not None:
            take = rng.integers(0, len(wt), len(wt))
            W, wt = W[take], wt[take]
        if wt.sum() > 0:
            out.append((W * wt[:, None]).sum(axis=0) / wt.sum())
    if not out:
        return np.full(blocks[0][0].shape[1], np.nan) if blocks else np.array([], dtype=float)
    return np.mean(out, axis=0)


def replicate_pair_taus(replicates) -> np.ndarray:
    """Kendall tau between disjoint pairs of replicate rankings (0-1, 2-3, ...)."""
    from scipy.stats import kendalltau

    reps = [np.asarray(r, dtype=float) for r in replicates]
    out = []
    for a, b in zip(reps[0::2], reps[1::2], strict=False):
        ok = ~(np.isnan(a) | np.isnan(b))
        out.append(kendalltau(a[ok], b[ok]).statistic if ok.sum() > 2 else np.nan)
    return np.array(out, dtype=float)


def share_above_chance(replicates, level: float = 0.025) -> float:
    """Share of models whose AUROC exceeds 0.5 in at least 1 - level of the replicates."""
    R = np.vstack([np.asarray(r, dtype=float) for r in replicates])
    return float(np.mean(np.nanquantile(R, level, axis=0) > 0.5))


def two_sample_taus(point_c, reps_c, point_u, reps_u) -> np.ndarray:
    """tau between the controlled ranking plus a rescaled usual-side error and an independent
    controlled replicate (replicate b of the usual side with replicate b + 1 of the controlled)."""
    from scipy.stats import kendalltau

    pc, pu = np.asarray(point_c, dtype=float), np.asarray(point_u, dtype=float)
    sd_c, sd_u = np.nanstd(pc), np.nanstd(pu)
    k = sd_c / sd_u if sd_u > 0 else 1.0
    n = min(len(reps_c), len(reps_u))
    out = []
    for b in range(n):
        a = pc + k * (np.asarray(reps_u[b], dtype=float) - pu)
        c = np.asarray(reps_c[(b + 1) % n], dtype=float)
        ok = ~(np.isnan(a) | np.isnan(c))
        out.append(kendalltau(a[ok], c[ok]).statistic if ok.sum() > 2 else np.nan)
    return np.array(out, dtype=float)


def summary(tau: float, noise, replicates=None, usual=None) -> dict:
    """Noise statistics; `noise` = tau(controlled, replicate), `replicates` = replicate AUROCs
    of the controlled side (one vector over the same models per replicate), `usual` = (usual
    point AUROCs, usual replicate AUROCs, controlled point AUROCs), same model order."""
    noise = np.asarray(noise, dtype=float)
    noise = noise[~np.isnan(noise)]
    out = {
        "noise_median": float(np.median(noise)),
        "noise_q05": float(np.quantile(noise, 0.05)),
        "p_noise": float((1 + np.sum(noise <= tau)) / (1 + len(noise))),
        "n_boot": len(noise),
    }
    if replicates is not None:
        null = replicate_pair_taus(replicates)
        null = null[~np.isnan(null)]
        out |= {
            "null_median": float(np.median(null)),
            "null_q05": float(np.quantile(null, 0.05)),
            "p_pairs": float((1 + np.sum(null <= tau)) / (1 + len(null))),
            "n_pairs": len(null),
            "above_chance": share_above_chance(replicates),
        }
        if usual is not None:
            point_u, reps_u, point_c = usual
            two = two_sample_taus(point_c, replicates, point_u, reps_u)
            two = two[~np.isnan(two)]
            out |= {
                "two_median": float(np.median(two)),
                "two_q05": float(np.quantile(two, 0.05)),
                "p_two": float((1 + np.sum(two <= tau)) / (1 + len(two))),
            }
    return out


def classify_outcome(
    q: float,
    p_two: float,
    reproducibility: float,
    above_chance: float,
    *,
    alpha: float = 0.05,
    reproducible_min: float = 0.8,
) -> str:
    """Assign the paper's four-way outcome label to a ranking comparison.

    - ``reordered``: ``q < alpha`` under the two-sample null.
    - ``dissolved``: not reordered and fewer than half of models beat chance under the control.
    - ``stable``: not reordered, at least half beat chance, ``reproducibility >= reproducible_min``
      and uncorrected ``p_two >= alpha``.
    - ``within noise``: otherwise.
    """
    if q < alpha:
        return "reordered"
    if above_chance < 0.5:
        return "dissolved"
    if reproducibility >= reproducible_min and p_two >= alpha:
        return "stable"
    return "within noise"


def compare_replicate_rankings(point_u, reps_u, point_c, reps_c, *, alpha: float = 0.05) -> dict:
    """Test whether a ranking changed using precomputed bootstrap replicates on both sides."""
    from scipy.stats import kendalltau

    pu, pc = np.asarray(point_u, dtype=float), np.asarray(point_c, dtype=float)
    ok = ~(np.isnan(pu) | np.isnan(pc))
    tau = float(kendalltau(pu[ok], pc[ok]).statistic) if ok.sum() > 2 else float("nan")
    noise_taus = []
    for r in reps_c:
        ra = np.asarray(r, dtype=float)
        m = ~(np.isnan(pc) | np.isnan(ra))
        noise_taus.append(kendalltau(pc[m], ra[m]).statistic if m.sum() > 2 else np.nan)
    res = summary(tau, noise_taus, replicates=reps_c, usual=(pu, reps_u, pc))
    res["tau"] = tau
    res["n_models"] = int(ok.sum())
    res["outcome"] = classify_outcome(
        res["p_two"],
        res["p_two"],
        res["null_median"],
        res["above_chance"],
        alpha=alpha,
    )
    return res


def compare_rankings(
    usual, controlled, *, n_boot: int = N_BOOT, seed: int = 0, alpha: float = 0.05
) -> dict:
    """Two-sample bootstrap ranking test from per-unit (terms/tasks/queries x models) AUROC tables.

    Both inputs are 2D arrays or DataFrames with one column per model (shared columns are aligned
    when DataFrames are given). Rows are resampled with replacement `n_boot` times on each side.
    """
    import pandas as pd

    if isinstance(usual, pd.DataFrame) and isinstance(controlled, pd.DataFrame):
        common = [c for c in usual.columns if c in controlled.columns]
        if len(common) < 3:
            raise ValueError("need at least 3 shared model columns between usual and controlled")
        U = usual[common].to_numpy(dtype=float)
        C = controlled[common].to_numpy(dtype=float)
    else:
        U = np.asarray(usual, dtype=float)
        C = np.asarray(controlled, dtype=float)
        if U.ndim != 2 or C.ndim != 2 or U.shape[1] != C.shape[1]:
            raise ValueError("usual and controlled must be 2D matrices with the same model columns")
    point_u = np.nanmean(U, axis=0)
    point_c = np.nanmean(C, axis=0)
    rng = np.random.default_rng(seed)
    reps_u = [np.nanmean(U[rng.integers(0, len(U), len(U))], axis=0) for _ in range(n_boot)]
    reps_c = [np.nanmean(C[rng.integers(0, len(C), len(C))], axis=0) for _ in range(n_boot)]
    res = compare_replicate_rankings(point_u, reps_u, point_c, reps_c, alpha=alpha)
    res["n_units_usual"] = len(U)
    res["n_units_controlled"] = len(C)
    return res
