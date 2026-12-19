"""Leakage statistics, one per measurable type of the taxonomy (Table 1 of the paper).

Each function measures one type of leakage on a benchmark as it is evaluated (its own split and
negatives), so that the same number can be compared across benchmarks. Gene-level benchmarks
are boolean genes x terms matrices; pair benchmarks are lists of (gene, gene) tuples with 0/1
labels and a train/test split. Codes in brackets refer to the taxonomy.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score

# --- B. split -----------------------------------------------------------------------------------


def component_overlap(train_pairs, test_pairs) -> dict[str, float]:
    """[B1] Share of test pairs with 0, 1 or 2 genes seen in training (Park and Marcotte)."""
    seen = {g for p in train_pairs for g in p}
    n = Counter(sum(g in seen for g in p) for p in test_pairs)
    total = max(len(test_pairs), 1)
    return {f"seen_{k}": n[k] / total for k in (0, 1, 2)}


def paralog_map(pairs: Iterable[tuple[str, str]]) -> dict[str, set[str]]:
    out = defaultdict(set)
    for a, b in pairs:
        if a != b:
            out[a].add(b)
            out[b].add(a)
    return out


def homologous_positive_pairs(train_pos, test_pos, paralogs: dict) -> float:
    """[B2] Share of test positive pairs with a training positive made of the same genes or
    their paralogues (excluding the identical pair)."""
    train = {frozenset(p) for p in train_pos}
    hits = 0
    for a, b in test_pos:
        key = frozenset((a, b))
        ca, cb = {a} | paralogs.get(a, set()), {b} | paralogs.get(b, set())
        if any(
            frozenset((x, y)) in train
            for x in ca
            for y in cb
            if x != y and frozenset((x, y)) != key
        ):
            hits += 1
    return hits / max(len(test_pos), 1)


def homologous_positives(Y: np.ndarray, genes: list[str], paralogs: dict) -> float:
    """[B2] Share of (gene, term) positives with a paralogue that is also positive for the term.
    Under random gene folds most of those paralogues end up in training."""
    index = {g: i for i, g in enumerate(genes)}
    par = [
        np.array([index[p] for p in paralogs.get(g, ()) if p in index], dtype=int) for g in genes
    ]
    hits = total = 0
    for j in range(Y.shape[1]):
        for i in np.flatnonzero(Y[:, j]):
            total += 1
            hits += bool(len(par[i]) and Y[par[i], j].any())
    return hits / max(total, 1)


def shared_study(train_studies: list[set], test_studies: list[set]) -> float:
    """[B3] Share of test positives supported by at least one study that also supports a
    training positive."""
    seen = set().union(*train_studies) if train_studies else set()
    return float(np.mean([bool(s & seen) for s in test_studies])) if test_studies else np.nan


def shared_evidence(support: list[list[set]]) -> float:
    """[B3, gene-level] Share of positives whose supporting article also supports another positive
    of the same term; with random gene folds those articles end up on both sides.

    support: one list per term, holding the set of article IDs of each positive.
    """
    hits = total = 0
    for term in support:
        counts = Counter(p for s in term for p in s)
        for s in term:
            total += 1
            hits += any(counts[p] > 1 for p in s)
    return hits / max(total, 1)


def duplicate_pairs(train_pairs, test_pairs) -> dict[str, float]:
    """[B7] Share of test pairs repeated within the test (in either order) and found in training."""
    keys = [frozenset(p) for p in test_pairs]
    counts = Counter(keys)
    train = {frozenset(p) for p in train_pairs}
    n = max(len(keys), 1)
    return {
        "within_test": sum(c - 1 for c in counts.values()) / n,
        "in_train": sum(k in train for k in keys) / n,
    }


# --- C. shortcuts -------------------------------------------------------------------------------


def pair_score_auroc(pairs, labels, score: dict, default: float = 0.0) -> float:
    """[C1, C2] AUROC of a per-gene score summed over the pair (no embedding, no pair signal)."""
    s = np.array([score.get(a, default) + score.get(b, default) for a, b in pairs])
    return roc_auc_score(labels, s)


def occurrence_auroc(pairs, labels) -> float:
    """[C3] AUROC of how often each gene appears in the test set itself (no labels used)."""
    occ = Counter(g for p in pairs for g in p)
    return roc_auc_score(labels, [np.log(occ[a]) + np.log(occ[b]) for a, b in pairs])


def hub_concentration(pos_pairs, k: int = 3) -> float:
    """[C3] Share of positive pairs that involve one of the k most frequent genes."""
    top = {g for g, _ in Counter(g for p in pos_pairs for g in p).most_common(k)}
    return float(np.mean([a in top or b in top for a, b in pos_pairs])) if pos_pairs else np.nan


def term_auroc(score: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> float:
    """[C1, C2] Mean over terms of the AUROC of a per-gene score (genes x terms or genes)."""
    out = []
    for j in range(pos.shape[1]):
        s = score[:, j] if score.ndim == 2 else score
        p, n = pos[:, j], neg[:, j]
        if p.any() and n.any():
            out.append(roc_auc_score(p[p | n], s[p | n]))
    return float(np.mean(out)) if out else np.nan


def multifunctionality(direct: dict[str, set[str]], genes, terms, ancestors) -> np.ndarray:
    """[C2] genes x terms: number of a gene's direct annotations that do not propagate to the
    term, i.e. how multifunctional the gene is apart from the function being predicted
    (Gillis and Pavlidis 2011)."""
    col = {t: j for j, t in enumerate(terms)}
    out = np.zeros((len(genes), len(terms)))
    for i, g in enumerate(genes):
        d = direct.get(g, set())
        below = Counter(a for t in d for a in ancestors(t) | {t} if a in col)
        out[i] = len(d)
        for a, c in below.items():
            out[i, col[a]] -= c
    return out


def unannotated_negatives(neg: np.ndarray, annotated_any: np.ndarray) -> float:
    """[C4] Share of negatives (gene, term) whose gene has no annotation at all in the aspect:
    genes nobody has studied, negative for every term."""
    return float((neg & ~annotated_any[:, None]).sum() / max(neg.sum(), 1))


def latent_positives(neg_then: np.ndarray, pos_later: np.ndarray) -> float:
    """[C4] Share of negatives at one release that are positives in a later one."""
    return float((neg_then & pos_later).sum() / max(neg_then.sum(), 1))
