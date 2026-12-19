"""Gene-pair benchmarks: negative sampling, pair probes and gene-level bootstrap.

Pair benchmarks (shared function, genetic interaction, TF-target) usually draw negatives as
random gene pairs. When positives concentrate on a few hub genes, a score that only knows each
gene (how studied it is, how often it appears) separates the classes without looking at the
pair. Degree-preserving negatives remove that shortcut: every gene appears as often among
negatives as among positives.
"""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PROBES = ["pair", "additive", "cosine"]


def degree_matched_negatives(positives, reject, rng, max_rounds: int = 200):
    """Shuffle the genes of the positive pairs into new pairs, so each gene keeps its degree.

    Rejected pairs (self pairs, repeats, `reject(a, b)`) put their genes back for the next round.
    Returns the negatives and the number of gene slots left unpaired.
    """
    stubs = np.array([g for p in positives for g in p])
    taken, out = set(), []
    for _ in range(max_rounds):
        if len(stubs) < 2:
            break
        rng.shuffle(stubs)
        n = len(stubs) // 2
        left = [stubs[2 * n :]] if len(stubs) % 2 else []
        for a, b in zip(stubs[0 : 2 * n : 2], stubs[1 : 2 * n : 2], strict=True):
            key = frozenset((a, b))
            if a == b or key in taken or reject(a, b):
                left.append(np.array([a, b]))
            else:
                taken.add(key)
                out.append(
                    (a.item() if hasattr(a, "item") else a, b.item() if hasattr(b, "item") else b)
                )
        stubs = np.concatenate(left) if left else np.array([], dtype=stubs.dtype)
    return out, len(stubs)


def gene_folds(pairs, n_folds: int, rng) -> list[tuple[list[int], list[int]]]:
    """Gene-disjoint folds: a pair is in a fold's test set if both genes are in that fold, in its
    training set if neither is; pairs that cross folds are left out (Zhong et al.'s scheme)."""
    genes = sorted({g for p in pairs for g in p})
    fold = dict(zip(rng.permutation(genes), np.arange(len(genes)) % n_folds, strict=True))
    out = []
    for k in range(n_folds):
        test = [i for i, (a, b) in enumerate(pairs) if fold[a] == k and fold[b] == k]
        train = [i for i, (a, b) in enumerate(pairs) if fold[a] != k and fold[b] != k]
        out.append((train, test))
    return out


def features(X: np.ndarray, idx: dict, pairs, probe: str) -> np.ndarray:
    a = X[[idx[p[0]] for p in pairs]]
    b = X[[idx[p[1]] for p in pairs]]
    if probe == "pair":
        return np.hstack([a + b, a * b, np.abs(a - b)])
    if probe == "additive":
        return a + b
    an = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
    bn = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-12)
    return (an * bn).sum(axis=1)


def fit_score(X, idx, train, y_train, tests: dict, probe: str) -> dict:
    """Scores on every test set; cosine needs no training.

    `pair` is free to use per-gene signal too; `additive` can only learn how likely each gene is
    to be in a positive pair, so it measures how much a gene-level shortcut solves.
    """
    if probe == "cosine":
        return {k: features(X, idx, pairs, probe) for k, pairs in tests.items()}
    scaler = StandardScaler().fit(features(X, idx, train, probe))
    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit(scaler.transform(features(X, idx, train, probe)), y_train)
    return {
        k: model.decision_function(scaler.transform(features(X, idx, pairs, probe)))
        for k, pairs in tests.items()
    }


def occurrence_scores(pairs) -> np.ndarray:
    """log of how often each gene appears in the test set, summed over the pair (no labels)."""
    occ = Counter(g for p in pairs for g in p)
    return np.array([np.log(occ[a]) + np.log(occ[b]) for a, b in pairs])


def popularity_scores(pairs, counts: pd.Series) -> np.ndarray:
    """log(1 + articles) of each gene, summed over the pair."""
    return np.array([np.log1p(counts.get(a, 0)) + np.log1p(counts.get(b, 0)) for a, b in pairs])


def gene_bootstrap_weights(pairs, reps: int, seed: int = 0) -> np.ndarray:
    """reps x pairs weights: genes drawn with replacement, a pair weighted by both draws."""
    genes = sorted({g for p in pairs for g in p})
    pos = {g: i for i, g in enumerate(genes)}
    a = np.array([pos[p[0]] for p in pairs])
    b = np.array([pos[p[1]] for p in pairs])
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(genes), np.full(len(genes), 1 / len(genes)), size=reps)
    return draws[:, a] * draws[:, b]


def auroc_table(scores, y, models, probe, setting, w=None) -> pd.Series:
    """AUROC of each model in one setting; `w` = bootstrap weights per pair."""
    keep = slice(None) if w is None else w > 0
    sw = None if w is None else w[keep]
    return pd.Series(
        {
            m: roc_auc_score(y[keep], scores[(m, probe, setting)][keep], sample_weight=sw)
            for m in models
        }
    )


def query_sets(test_pos, candidates, known_train: set, min_pos: int) -> dict:
    """query -> (candidate pairs, labels) for genes with at least `min_pos` test positives.

    Per-query evaluation: each query gene is scored against every candidate partner that is not
    a known training pair, and AUROC is computed within the query, so how often a gene appears
    cannot separate the classes (stage 2 of the paper's workflow).
    """
    partners = defaultdict(set)
    for a, b in test_pos:
        partners[a].add(b)
        partners[b].add(a)
    out = {}
    for q, ps in partners.items():
        if len(ps) < min_pos:
            continue
        cands = [x for x in sorted(candidates) if x != q and frozenset((q, x)) not in known_train]
        pairs = [(q, x) for x in cands]
        labels = np.array([x in ps for x in cands], dtype=int)
        if 0 < labels.sum() < len(labels):
            out[q] = (pairs, labels)
    return out


def per_query_auroc(queries: dict, score) -> pd.DataFrame:
    """AUROC within each query of query_sets; `score(pairs)` returns one score per pair.

    The summary used in the paper is the mean weighted by positives:
    np.average(df["auroc"], weights=df["n_pos"]).
    """
    rows = []
    for q, (pairs, labels) in queries.items():
        rows.append(
            {
                "query": q,
                "n_pos": int(labels.sum()),
                "n_candidates": len(labels),
                "auroc": roc_auc_score(labels, score(pairs)),
            }
        )
    return pd.DataFrame(rows)


def per_query_auroc_from_scored(
    scored_pairs, labels, scores, min_pos: int = 5, directed: bool = False
) -> pd.DataFrame:
    """Per-query-gene AUROC directly from already-scored test pairs.

    Groups scored pairs by query gene (both endpoints unless `directed=True`) and computes
    AUROC for every query with at least `min_pos` positives and at least one negative.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    by_q: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (a, b), yi, si in zip(scored_pairs, y, s, strict=True):
        by_q[a].append((int(yi), float(si)))
        if not directed and b != a:
            by_q[b].append((int(yi), float(si)))
    rows = []
    for q in sorted(by_q):
        ys = np.array([v[0] for v in by_q[q]], dtype=int)
        ss = np.array([v[1] for v in by_q[q]], dtype=float)
        n_pos = int(ys.sum())
        if n_pos >= min_pos and n_pos < len(ys):
            rows.append(
                {
                    "query": q,
                    "n_pos": n_pos,
                    "n_candidates": len(ys),
                    "auroc": float(roc_auc_score(ys, ss)),
                }
            )
    return pd.DataFrame(rows, columns=["query", "n_pos", "n_candidates", "auroc"])
