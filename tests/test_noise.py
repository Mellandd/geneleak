import numpy as np

from geneleak.metrics import auc, stratified_auc
from geneleak.noise import block_means, summary, win_rates


def test_win_rates_reproduce_auc_and_stratified_auc():
    rng = np.random.default_rng(0)
    n = 500
    scores = rng.normal(size=n).round(1)  # rounding creates ties
    pos = rng.random(n) < 0.2
    neg = ~pos & (rng.random(n) < 0.9)
    strata = rng.integers(0, 5, n)

    w, wt = win_rates(scores, pos, neg)
    assert np.isclose((w * wt).sum() / wt.sum(), auc(scores, pos, neg))
    w, wt = win_rates(scores, pos, neg, strata)
    assert np.isclose((w * wt).sum() / wt.sum(), stratified_auc(scores, pos, neg, strata))


def test_block_means_without_resampling_is_mean_of_term_aurocs():
    rng = np.random.default_rng(1)
    blocks, expected = [], []
    for _ in range(4):
        n = 300
        pos = rng.random(n) < 0.1
        cols = [rng.normal(size=n) + pos * k for k in (0.0, 0.5, 1.0)]
        rates = [win_rates(c, pos, ~pos) for c in cols]
        blocks.append((np.column_stack([r[0] for r in rates]), rates[0][1]))
        expected.append([auc(c, pos, ~pos) for c in cols])
    assert np.allclose(block_means(blocks), np.mean(expected, axis=0))
    assert block_means(blocks, np.random.default_rng(0)).shape == (3,)


def test_summary_p_value_is_one_sided_with_plus_one():
    s = summary(0.5, [0.4, 0.6, 0.7, 0.8])
    assert s["p_noise"] == (1 + 1) / (1 + 4)
    assert s["n_boot"] == 4


def test_cohen_kappa_matches_sklearn():
    import sys
    from pathlib import Path

    import pandas as pd
    from sklearn.metrics import cohen_kappa_score

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from review_agreement import cohen_kappa

    rng = np.random.default_rng(3)
    codes = np.array(["yes", "partial", "no", "na", "unknown"])
    a = pd.Series(rng.choice(codes, 85))
    b = a.where(rng.random(85) < 0.7, pd.Series(rng.choice(codes, 85)))
    assert np.isclose(cohen_kappa(a, b), cohen_kappa_score(a, b))


def test_replicate_pairs_null_and_chance():
    from geneleak.noise import replicate_pair_taus, share_above_chance

    rng = np.random.default_rng(4)
    truth = np.linspace(0.55, 0.9, 20)
    reps = [truth + rng.normal(0, 0.01, 20) for _ in range(200)]
    null = replicate_pair_taus(reps)
    assert len(null) == 100 and np.median(null) > 0.8
    s = summary(0.0, [0.9] * 10, reps)
    assert s["p_pairs"] == 1 / 101 and s["n_pairs"] == 100
    assert share_above_chance(reps) == 1.0
    assert share_above_chance([r - 0.4 for r in reps]) == 0.0


def test_two_sample_null_between_the_bounds():
    from geneleak.noise import replicate_pair_taus, two_sample_taus

    rng = np.random.default_rng(5)
    truth = np.linspace(0.6, 0.8, 30)
    point_c = truth + rng.normal(0, 0.01, 30)
    reps_c = [point_c + rng.normal(0, 0.01, 30) for _ in range(200)]
    point_u = 2 * truth + rng.normal(0, 0.002, 30)  # wider spread, smaller error
    reps_u = [point_u + rng.normal(0, 0.002, 30) for _ in range(200)]
    two = np.median(two_sample_taus(point_c, reps_c, point_u, reps_u))
    pairs = np.median(replicate_pair_taus(reps_c))
    assert two > pairs


def test_two_sample_taus_guards_zero_variance_usual():
    from geneleak.noise import two_sample_taus

    pc = np.linspace(0.5, 0.8, 10)
    pu = np.full(10, 0.5)
    reps_c = [pc + 0.01 * i for i in range(4)]
    reps_u = [pu.copy() for _ in range(4)]
    taus = two_sample_taus(pc, reps_c, pu, reps_u)
    assert len(taus) == 4 and np.isfinite(taus).all()
