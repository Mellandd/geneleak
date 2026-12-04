"""Leakage profile of any benchmark, without training a model.

The profile says which controls of geneleak.splits a benchmark needs before anyone evaluates
on it. Each row is one statistic of the taxonomy (codes as in the paper, Table 1):

- Shortcut AUROCs (C1 popularity, C2 multifunctionality, C3 occurrence in the test set): how
  well a per-gene score that knows nothing about the biology separates positives from
  negatives. 0.5 means no shortcut. Values below 0.5 are a shortcut too, in the reverse
  direction, which a probe could learn; the paper counts the direct direction.
- Split statistics (B1 gene identity, B2 homology, B7 duplicates): shares of test positives
  whose genes, paralogues or exact pair already appear in training. 0 means no leak.

Recommended reading: if the strongest shortcut is above about 0.7, report it next to the models
and use degree-matched negatives (geneleak.pairs) or popularity strata; if B2 is above a few
percent, use family-disjoint folds (splits.gene_group_folds, splits.pair_group_folds).
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from geneleak import audit

COLUMNS = ["code", "statistic", "value", "reading"]


def _row(code: str, statistic: str, value: float, reading: str) -> dict:
    return {"code": code, "statistic": statistic, "value": float(value), "reading": reading}


def pair_profile(
    train_pairs: list[tuple[str, str]],
    train_labels,
    test_pairs: list[tuple[str, str]],
    test_labels,
    popularity: Mapping[str, float] | pd.Series | None = None,
    paralogs: Mapping[str, set[str]] | None = None,
    multifunctionality: Mapping[str, float] | pd.Series | None = None,
    hubs: int = 3,
) -> pd.DataFrame:
    """Profile of a pair benchmark (interactions, synthetic lethality, co-function).

    popularity: gene -> number of articles (e.g. ncbi.publication_counts); paralogs: gene ->
    paralogues (audit.paralog_map); multifunctionality: gene -> number of GO annotations.
    Statistics that need them are skipped when missing.
    """
    y_train, y_test = np.asarray(train_labels).astype(int), np.asarray(test_labels).astype(int)
    train_pos = [p for p, y in zip(train_pairs, y_train, strict=True) if y]
    test_pos = [p for p, y in zip(test_pairs, y_test, strict=True) if y]
    rows = []
    seen = audit.component_overlap(train_pairs, test_pairs)
    rows.append(
        _row("B1", "test pairs with no gene seen in training", seen["seen_0"], "1 = gene-disjoint")
    )
    if paralogs is not None:
        rows.append(
            _row(
                "B2",
                "test positives with a training positive between the same genes or paralogues",
                audit.homologous_positive_pairs(train_pos, test_pos, paralogs),
                "0 = no leak",
            )
        )
    dup = audit.duplicate_pairs(train_pairs, test_pairs)
    rows.append(_row("B7", "test pairs also in training", dup["in_train"], "0 = no leak"))
    rows.append(_row("B7", "test pairs repeated within the test", dup["within_test"], "0 = none"))
    has_both = 0 < y_test.sum() < len(y_test)
    if popularity is not None and has_both:
        pop = {g: np.log1p(v) for g, v in dict(popularity).items()}
        rows.append(
            _row(
                "C1",
                "AUROC of gene popularity (sum over the pair)",
                audit.pair_score_auroc(test_pairs, y_test, pop),
                "0.5 = no shortcut",
            )
        )
    if multifunctionality is not None and has_both:
        rows.append(
            _row(
                "C2",
                "AUROC of multifunctionality (sum over the pair)",
                audit.pair_score_auroc(test_pairs, y_test, dict(multifunctionality)),
                "0.5 = no shortcut",
            )
        )
    if has_both:
        rows.append(
            _row(
                "C3",
                "AUROC of how often each gene occurs in the test set",
                audit.occurrence_auroc(test_pairs, y_test),
                "0.5 = no shortcut",
            )
        )
    rows.append(
        _row(
            "C3",
            f"test positives involving one of the {hubs} most frequent genes",
            audit.hub_concentration(test_pos, hubs),
            "low = no hubs",
        )
    )
    return pd.DataFrame(rows, columns=COLUMNS)


def gene_profile(
    positives: np.ndarray,
    negatives: np.ndarray,
    genes: list[str],
    terms: list[str],
    popularity: Mapping[str, float] | pd.Series | None = None,
    paralogs: Mapping[str, set[str]] | None = None,
    direct: Mapping[str, set[str]] | None = None,
    ancestors: Callable[[str], frozenset[str]] | None = None,
    annotated_any: np.ndarray | None = None,
) -> pd.DataFrame:
    """Profile of a gene x term benchmark (function prediction, disease genes, gene classes).

    positives, negatives: boolean genes x terms matrices as the benchmark evaluates them.
    popularity: gene -> number of articles; paralogs: gene -> paralogues; direct + ancestors:
    gene -> directly annotated terms and the ontology's ancestor function, for C2;
    annotated_any: genes with any annotation in the aspect, for C4.
    """
    positives, negatives = np.asarray(positives, bool), np.asarray(negatives, bool)
    rows = []
    if popularity is not None:
        pop = pd.Series(dict(popularity)).reindex(genes).fillna(0).to_numpy()
        rows.append(
            _row(
                "C1",
                "AUROC of gene popularity, mean over terms",
                audit.term_auroc(np.log1p(pop), positives, negatives),
                "0.5 = no shortcut",
            )
        )
    if direct is not None and ancestors is not None:
        mf = audit.multifunctionality(direct, genes, terms, ancestors)
        rows.append(
            _row(
                "C2",
                "AUROC of multifunctionality (annotations outside the term), mean over terms",
                audit.term_auroc(mf, positives, negatives),
                "0.5 = no shortcut",
            )
        )
    if paralogs is not None:
        rows.append(
            _row(
                "B2",
                "positives with a paralogue positive for the same term",
                audit.homologous_positives(positives, genes, paralogs),
                "0 = no leak under random gene folds",
            )
        )
    if annotated_any is not None:
        rows.append(
            _row(
                "C4",
                "negatives whose gene has no annotation at all",
                audit.unannotated_negatives(negatives, np.asarray(annotated_any, bool)),
                "high = negatives are just unstudied genes",
            )
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def strongest_shortcut(profile: pd.DataFrame) -> float:
    """Largest shortcut AUROC (C codes) in the direct direction, as used in the paper."""
    is_auc = profile["code"].str.startswith("C") & profile["statistic"].str.startswith("AUROC")
    auc = profile[is_auc]
    return float(auc["value"].max()) if len(auc) else np.nan
