"""Gene sets per GO term from GAF annotations, propagated up the ontology."""

from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field

import pandas as pd

from geneleak.sources.ontology import Ontology


def term_sets(
    gaf: pd.DataFrame, go: Ontology, evidence: Collection[str] | None = None
) -> dict[str, set[str]]:
    """term -> genes annotated to it or to a descendant (column `entrez` identifies genes)."""
    if evidence is not None:
        gaf = gaf[gaf["evidence_code"].isin(evidence)]
    out: dict[str, set[str]] = defaultdict(set)
    for (gene, term), _ in gaf.groupby(["entrez", "go_id"]):
        for t in {term} | go.ancestors(term):
            out[t].add(gene)
    return dict(out)


@dataclass
class Support:
    """Evidence behind a propagated (gene, term) pair: codes and PMIDs of the direct annotations."""

    codes: set[str] = field(default_factory=set)
    pmids: set[str] = field(default_factory=set)


def pair_support(
    gaf: pd.DataFrame, go: Ontology, evidence: Collection[str]
) -> dict[tuple[str, str], Support]:
    """(gene, term) -> codes and PMIDs of every direct annotation that propagates to it."""
    gaf = gaf[gaf["evidence_code"].isin(evidence)]
    direct = gaf.groupby(["entrez", "go_id"]).agg(
        codes=("evidence_code", set), pmids=("pmids", lambda s: {p for ps in s for p in ps})
    )
    out: dict[tuple[str, str], Support] = defaultdict(Support)
    for (gene, term), row in direct.iterrows():
        for t in {term} | go.ancestors(term):
            support = out[(gene, t)]
            support.codes |= row["codes"]
            support.pmids |= row["pmids"]
    return dict(out)


def non_redundant(sets: dict[str, set[str]], terms: list[str], max_jaccard: float = 0.5) -> list:
    """Greedy filter, smallest terms first: drop a term too similar to one already kept.

    Ties in size are broken by term ID, so the result does not depend on set iteration order.
    """
    kept: list[str] = []
    for t in sorted(terms, key=lambda t: (len(sets[t]), t)):
        s = sets[t]
        if all(len(s & sets[k]) / len(s | sets[k]) <= max_jaccard for k in kept):
            kept.append(t)
    return kept
