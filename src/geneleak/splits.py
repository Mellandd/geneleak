"""Leakage-controlled splits for gene benchmarks, built from plain tables.

Each builder materialises one of the practices recommended in the paper and works on any
benchmark, not only the ones audited here:

- dated_function_split: test function annotations by the publication date of their evidence,
  not by the date of the annotation [A1].
- text_before_cutoff: keep only input text (GeneRIFs, abstracts) published before the cutoff,
  so post-cutoff evidence does not re-enter through the input of text models [A1, A4].
- temporal_pair_split: train on gene pairs first reported before a date, test on later ones.
- homology_groups, gene_group_folds, pair_group_folds: keep paralogue families within one fold,
  for gene-level and for pair benchmarks [B1, B2].
- ontology_term_split: put test terms far from every training term in the ontology, for models
  that share information across terms (multi-label heads, text models that read term names,
  zero-shot function prediction) [B4, B5].

Degree-matched negatives and per-query evaluation for pair benchmarks are in geneleak.pairs; the
statistics that say which of these controls a benchmark needs are in geneleak.profile.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

from geneleak.sources.ensembl import families
from geneleak.sources.ontology import Ontology

# --- A. temporal ----------------------------------------------------------------------------

ROLES = ("train_positive", "test_positive", "test_excluded", "annotated")


def dated_function_split(
    positives_now: Mapping[str, set[str]],
    annotated_now: Mapping[str, set[str]],
    positives_then: Mapping[str, set[str]],
    annotated_then: Mapping[str, set[str]],
    evidence: Mapping[tuple[str, str], Iterable[str]],
    pubdates: pd.Series,
    cutoff: pd.Timestamp,
    terms: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Publication-dated test for function prediction (one row per gene and term).

    positives_now / positives_then: term -> genes with a positive (e.g. experimental, propagated)
        annotation in the current release and in the release at the cutoff.
    annotated_now / annotated_then: term -> genes with an annotation of any evidence.
    evidence: (gene, term) -> PMIDs supporting the current positive.
    pubdates: PMID -> publication date (geneleak.pubmed.publication_dates).

    Roles:
      train_positive  positive at the cutoff: the only labels a model may be trained on.
      test_positive   new since the cutoff (no annotation of any evidence then) and every dated
                      supporting article published after the cutoff: genuinely new knowledge.
      test_excluded   new since the cutoff but backed by evidence that was already published
                      (or undated): an annotation-date holdout would test on it, but a model
                      could have read it. Leave it out of both classes.
      annotated       annotated now with any evidence and in none of the roles above: not a
                      valid negative.

    Negatives are the remaining genes of the universe (no annotation of any evidence now). Score
    test genes with a model trained only on train_positive labels, out of fold.
    """
    cutoff = pd.Timestamp(cutoff)
    rows = []
    for t in sorted(terms if terms is not None else positives_now):
        then_any = annotated_then.get(t, set())
        train = positives_then.get(t, set())
        roles: dict[str, str] = {g: "train_positive" for g in train}
        for g in positives_now.get(t, set()) - then_any:
            dates = pubdates.reindex(list(evidence.get((g, t), ()))).dropna()
            post = len(dates) > 0 and dates.min() >= cutoff
            roles[g] = "test_positive" if post else "test_excluded"
        for g in annotated_now.get(t, set()) | then_any:
            roles.setdefault(g, "annotated")
        rows += [(t, g, r) for g, r in roles.items()]
    out = pd.DataFrame(rows, columns=["term", "gene", "role"])
    out["role"] = pd.Categorical(out["role"], categories=ROLES)
    return out.sort_values(["term", "role", "gene"], ignore_index=True)


def dated_go_split(
    gaf_now: pd.DataFrame,
    gaf_then: pd.DataFrame,
    ontology: Ontology,
    cutoff: pd.Timestamp,
    evidence_codes: Iterable[str],
    namespace: str = "biological_process",
    gene_column: str = "db_object_symbol",
    min_pos: int = 20,
    max_pos: int = 1000,
    min_post: int = 5,
    max_jaccard: float | None = 0.5,
    pubdates: Callable[[Iterable[str]], pd.Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """dated_function_split from two GAF releases (sources.goa.read_gaf), as in the paper.

    Terms are kept if they have between `min_pos` and `max_pos` positives now, at least
    `min_pos` at the cutoff and `min_post` test positives; with `max_jaccard`, near-duplicate
    terms are then removed (go_labels.non_redundant). `pubdates` maps PMIDs to dates (default:
    geneleak.pubmed.publication_dates, which queries PubMed and caches the answers).

    Returns the long split table and one row per kept term with its counts.
    """
    from geneleak.go_labels import non_redundant, pair_support, term_sets
    from geneleak.pubmed import publication_dates

    pubdates = pubdates or publication_dates
    codes = frozenset(evidence_codes)
    now = gaf_now.assign(entrez=gaf_now[gene_column]).dropna(subset=["entrez"])
    then = gaf_then.assign(entrez=gaf_then[gene_column]).dropna(subset=["entrez"])
    pos_now, any_now = term_sets(now, ontology, codes), term_sets(now, ontology)
    pos_then, any_then = term_sets(then, ontology, codes), term_sets(then, ontology)
    support = pair_support(now, ontology, codes)
    evidence = {k: v.pmids for k, v in support.items()}
    new_pmids = {
        p
        for t, gs in pos_now.items()
        for g in gs - any_then.get(t, set())
        for p in evidence[(g, t)]
    }
    candidates = [
        t
        for t, gs in pos_now.items()
        if ontology.namespaces.get(t) == namespace
        and min_pos <= len(gs) <= max_pos
        and len(pos_then.get(t, ())) >= min_pos
    ]
    split = dated_function_split(
        pos_now, any_now, pos_then, any_then, evidence, pubdates(new_pmids), cutoff, candidates
    )
    counts = split.groupby(["term", "role"], observed=False).size().unstack(fill_value=0)
    eligible = counts.index[counts["test_positive"] >= min_post].tolist()
    terms = non_redundant(pos_now, eligible, max_jaccard) if max_jaccard else eligible
    counts = counts.loc[sorted(terms)].reset_index()
    counts.insert(1, "name", counts["term"].map(ontology.names))
    return split[split["term"].isin(terms)].reset_index(drop=True), counts


def text_before_cutoff(
    text: pd.DataFrame, pubdates: pd.Series, cutoff: pd.Timestamp, pmid_column: str = "pmid"
) -> pd.DataFrame:
    """Rows of `text` (one per sentence or abstract, with a PMID) published before `cutoff`.

    Undated rows are dropped: their evidence could be post-cutoff.
    """
    dates = pd.to_datetime(text[pmid_column].astype(str).map(pubdates), errors="coerce")
    return text[dates < pd.Timestamp(cutoff)].copy()


def temporal_pair_split(
    reports: pd.DataFrame, pubdates: pd.Series, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """One row per unordered pair: date of its first report and train/test by `cutoff`.

    reports: columns gene_a, gene_b, pmid (one row per report; a pair may have several).
    Pairs without a dated report are dropped. A pair reported before and after the cutoff is a
    training pair: it was already known.
    """
    df = reports.copy()
    a, b = df["gene_a"].astype(str), df["gene_b"].astype(str)
    df["gene_a"], df["gene_b"] = np.where(a <= b, a, b), np.where(a <= b, b, a)
    df["date"] = pd.to_datetime(df["pmid"].astype(str).map(pubdates), errors="coerce")
    df = df[(df["gene_a"] != df["gene_b"]) & df["date"].notna()]
    first = df.groupby(["gene_a", "gene_b"], as_index=False)["date"].min()
    first["split"] = np.where(first["date"] < pd.Timestamp(cutoff), "train", "test")
    return first.rename(columns={"date": "first_report"})


# --- B. homology ----------------------------------------------------------------------------


def homology_groups(genes: Iterable[str], paralog_pairs: Iterable[tuple[str, str]]) -> pd.Series:
    """gene -> paralogue family (connected component of the paralogue graph; singletons too)."""
    genes = sorted(set(genes))
    labels = families(list(paralog_pairs), genes)
    _, compact = np.unique(labels, return_inverse=True)
    return pd.Series(compact, index=pd.Index(genes, name="gene"), name="family")


def gene_group_folds(
    genes: Iterable[str], groups: Mapping[str, int] | pd.Series, n_folds: int = 5, seed: int = 0
) -> pd.Series:
    """gene -> fold, with every group in a single fold and folds of similar size.

    Groups are shuffled and then placed, largest first, in the currently smallest fold. Genes
    missing from `groups` are their own group.
    """
    genes = sorted(set(genes))
    groups = dict(groups)
    members: dict = defaultdict(list)
    for g in genes:
        members[groups.get(g, ("singleton", g))].append(g)
    rng = np.random.default_rng(seed)
    keys = list(members)
    order = rng.permutation(len(keys))
    order = sorted(order, key=lambda i: -len(members[keys[i]]))  # stable: ties stay shuffled
    size = np.zeros(n_folds, dtype=int)
    fold = {}
    for i in order:
        k = int(np.argmin(size))
        for g in members[keys[i]]:
            fold[g] = k
        size[k] += len(members[keys[i]])
    return pd.Series(fold, name="fold").rename_axis("gene").sort_index()


def pair_group_folds(
    pairs: list[tuple[str, str]],
    groups: Mapping[str, int] | pd.Series,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Fold of each pair under family-disjoint folds, or -1 if its genes fall in two folds.

    A pair is in the test set of fold k if both genes' families are in fold k, and in its
    training set if neither is (the scheme of Zhong et al. with families instead of genes), so
    no test gene, and no paralogue of one, appears in training. Pairs that cross folds are left
    out of that fold's training and test sets.
    """
    fold = gene_group_folds({g for p in pairs for g in p}, groups, n_folds, seed)
    a = fold.reindex([p[0] for p in pairs]).to_numpy()
    b = fold.reindex([p[1] for p in pairs]).to_numpy()
    return np.where(a == b, a, -1).astype(int)


def folds_to_splits(pair_fold: np.ndarray, pairs: list[tuple[str, str]], gene_fold: pd.Series):
    """(train, test) index lists per fold from pair_group_folds and gene_group_folds.

    Training pairs of fold k touch no gene of fold k; test pairs have both genes in fold k.
    """
    a = gene_fold.reindex([p[0] for p in pairs]).to_numpy()
    b = gene_fold.reindex([p[1] for p in pairs]).to_numpy()
    out = []
    for k in range(int(gene_fold.max()) + 1):
        test = np.flatnonzero(pair_fold == k).tolist()
        train = np.flatnonzero((a != k) & (b != k)).tolist()
        out.append((train, test))
    return out


# --- B. ontology distance -------------------------------------------------------------------


def ancestor_jaccard(a: str, b: str, ontology: Ontology) -> float:
    """Similarity of two terms: Jaccard of their ancestor sets, each including the term itself
    (simUI). 1 for the same term; high for a parent and child deep in the ontology."""
    sa, sb = ontology.ancestors(a) | {a}, ontology.ancestors(b) | {b}
    return len(sa & sb) / len(sa | sb)


def _components(n: int, edges: Iterable[tuple[int, int]]) -> np.ndarray:
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in range(n)])


def term_links(
    terms: list[str],
    ontology: Ontology,
    max_similarity: float = 0.5,
    lineage: bool = True,
    gene_sets: Mapping[str, set[str]] | None = None,
    max_gene_jaccard: float | None = None,
) -> list[tuple[int, int]]:
    """Pairs of terms (indices) too close to sit on opposite sides of a split.

    Two terms are linked if their ancestor Jaccard exceeds `max_similarity`, if one is an
    ancestor of the other (`lineage`), or if their gene sets overlap with Jaccard above
    `max_gene_jaccard` (redundant terms, B4).
    """
    anc = [ontology.ancestors(t) | {t} for t in terms]
    pos = {t: i for i, t in enumerate(terms)}
    edges = []
    for i in range(len(terms)):
        if lineage:
            edges += [(i, pos[a]) for a in anc[i] if a in pos and pos[a] != i]
        for j in range(i + 1, len(terms)):
            if len(anc[i] & anc[j]) / len(anc[i] | anc[j]) > max_similarity:
                edges.append((i, j))
            elif gene_sets is not None and max_gene_jaccard is not None:
                gi, gj = gene_sets.get(terms[i], set()), gene_sets.get(terms[j], set())
                union = len(gi | gj)
                if union and len(gi & gj) / union > max_gene_jaccard:
                    edges.append((i, j))
    return edges


def ontology_term_split(
    terms: Iterable[str],
    ontology: Ontology,
    test_fraction: float = 0.2,
    max_similarity: float = 0.5,
    lineage: bool = True,
    gene_sets: Mapping[str, set[str]] | None = None,
    max_gene_jaccard: float | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Split terms into train and test so that no test term is close to a training term.

    Terms linked by term_links form clusters; whole clusters go to the test set, in random
    order, until it holds `test_fraction` of the terms. Returns one row per term with its
    cluster, split and nearest_train (highest ancestor Jaccard to any training term), which is
    at most `max_similarity` by construction. If one cluster holds most terms, lower the
    linkage (raise `max_similarity`) or split a narrower branch of the ontology.
    """
    terms = sorted(set(terms))
    cluster = _components(
        len(terms),
        term_links(terms, ontology, max_similarity, lineage, gene_sets, max_gene_jaccard),
    )
    _, cluster = np.unique(cluster, return_inverse=True)
    sizes = np.bincount(cluster)
    rng = np.random.default_rng(seed)
    target = test_fraction * len(terms)
    test_clusters, n_test = set(), 0
    for c in rng.permutation(len(sizes)):
        if n_test >= target:
            break
        if n_test + sizes[c] <= target * 1.1 or n_test == 0 and sizes[c] <= 0.5 * len(terms):
            test_clusters.add(int(c))
            n_test += sizes[c]
    split = np.where(np.isin(cluster, list(test_clusters)), "test", "train")
    out = pd.DataFrame({"term": terms, "cluster": cluster, "split": split})
    train = [t for t, s in zip(terms, split, strict=True) if s == "train"]
    out["nearest_train"] = [
        max((ancestor_jaccard(t, u, ontology) for u in train if u != t), default=np.nan)
        for t in terms
    ]
    return out


def nearest_term_similarity(
    test_terms: Iterable[str], train_terms: Iterable[str], ontology: Ontology
) -> pd.Series:
    """For an existing term split: highest ancestor Jaccard of each test term to a training
    term. Values near 1 mean the test terms are paraphrases or children of training terms."""
    train = list(train_terms)
    return pd.Series(
        {
            t: max((ancestor_jaccard(t, u, ontology) for u in train), default=np.nan)
            for t in test_terms
        },
        name="nearest_train",
    )


# --- helpers --------------------------------------------------------------------------------


def sets_from_long(df: pd.DataFrame, key: str = "term", value: str = "gene") -> dict:
    """{key: set(values)} from a long table."""
    return {k: set(v) for k, v in df.groupby(key)[value]}


def evidence_from_long(df: pd.DataFrame) -> dict[tuple[str, str], set[str]]:
    """(gene, term) -> PMIDs from a long table with columns gene, term, pmid."""
    return {(g, t): set(p) for (g, t), p in df.groupby(["gene", "term"])["pmid"]}


def propagate_sets(direct: Mapping[str, set[str]], ancestors: Callable) -> dict[str, set[str]]:
    """term -> genes annotated to it or to a descendant, from term -> directly annotated genes."""
    out: dict[str, set[str]] = defaultdict(set)
    for t, genes in direct.items():
        for u in {t} | ancestors(t):
            out[u] |= genes
    return dict(out)
