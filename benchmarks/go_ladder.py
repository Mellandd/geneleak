"""Leakage ladder for GO function prediction with the 38 gene embeddings of Zhong et al.

Each rung evaluates the same models on the same GO terms with one more source of leakage or
shortcut removed. If the ranking of models changes between rungs, the standard benchmark is not
measuring what it claims to measure. The ladder is repeated for several temporal cutoffs and
several probes (see geneleak.probes).

Rungs (labels: experimental annotations, propagated; probes on 256 PCs, out of fold):
  standard      random gene folds, all positives vs unannotated genes (common practice)
  popularity    as standard, AUROC computed within gene2pubmed popularity deciles
  homology      folds that keep paralogue families together
  circularity   positives backed only by IEP/HEP/IPI evidence removed
  temporal-ann  trained on the cutoff release, tested on pairs annotated afterwards (Zhong et al.)
  temporal-pre  only the new pairs whose evidence had already been published at the cutoff
  temporal-pub  only the new pairs whose evidence was published after the cutoff
  all           temporal-pub + homology folds + no circular evidence + popularity strata

Null controls for temporal-pub, both drawn from the temporal-ann positives of each term:
  null          random subsets of the same size
  matched       subsets of temporal-pre genes matched one to one on popularity

    uv run --extra probes python benchmarks/go_ladder.py
    uv run --extra probes python benchmarks/go_ladder.py --cutoffs 221 --probes ridge
"""

import argparse
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from geneleak import RESULTS_DIR
from geneleak import models as registry
from geneleak.evidence import EXPERIMENTAL
from geneleak.go_labels import non_redundant, pair_support, term_sets
from geneleak.metrics import auc, rank_agreement, stratified_auc
from geneleak.probes import PROBES, folds, out_of_fold_scores, reduce
from geneleak.pubmed import publication_dates
from geneleak.sources import ensembl, goa, ncbi, ontology

OUT_DIR = RESULTS_DIR / "go_ladder"
CIRCULAR_CODES = {"IEP", "HEP", "IPI"}
NAMESPACES = {"P": "biological_process", "F": "molecular_function", "C": "cellular_component"}
RUNGS = [
    "standard",
    "popularity",
    "homology",
    "circularity",
    "temporal-ann",
    "temporal-pre",
    "temporal-pub",
    "all",
]
POPULARITY = "POPULARITY (gene2pubmed)"
NULL_REPS = 20


@dataclass
class Context:
    """Everything that depends only on the current release: genes, labels, strata."""

    go: ontology.Ontology
    universe: list[str]
    exp_now: dict
    any_now: dict
    support: dict
    popularity: np.ndarray
    deciles: np.ndarray
    families: np.ndarray
    sym2entrez: dict
    genes_all: set[str]
    aspect: str
    _index: dict = field(init=False, repr=False)

    def __post_init__(self):
        self._index = {g: i for i, g in enumerate(self.universe)}

    def mask(self, genes: set[str]) -> np.ndarray:
        m = np.zeros(len(self.universe), dtype=bool)
        m[[self._index[g] for g in genes if g in self._index]] = True
        return m

    def matrix(self, sets: dict, terms) -> np.ndarray:
        return np.column_stack([self.mask(sets.get(t, set())) for t in terms])


def load_gaf(release: goa.Release, sym2entrez: dict, genes: set[str], aspect: str):
    gaf = goa.read_gaf(goa.download(release), aspect=aspect)
    gaf["entrez"] = gaf["db_object_symbol"].map(sym2entrez)
    return gaf[gaf["entrez"].isin(genes)]


def build_context(current: goa.Release, aspect: str) -> Context:
    sym2entrez = ncbi.symbol_to_entrez(ncbi.download_gene_info())
    go = ontology.read_obo(ontology.download())
    genes_all = set(registry.load("ESM2").index)
    now = load_gaf(current, sym2entrez, genes_all, aspect)
    universe = sorted(set(now["entrez"]))
    print(f"genes: {len(genes_all)} with embeddings, {len(universe)} with an annotation")

    pop = ncbi.publication_counts().reindex(universe).fillna(0).to_numpy()
    paralogs = ensembl.read_paralogs(ensembl.download_paralogs())
    ens2entrez = ncbi.ensembl_to_entrez(ncbi.download_gene_info())
    pairs = zip(paralogs["gene"].map(ens2entrez), paralogs["paralog"].map(ens2entrez), strict=True)
    families = ensembl.families([(a, b) for a, b in pairs if pd.notna(a) and pd.notna(b)], universe)
    return Context(
        go=go,
        universe=universe,
        exp_now=term_sets(now, go, EXPERIMENTAL),
        any_now=term_sets(now, go),
        support=pair_support(now, go, EXPERIMENTAL),
        popularity=pop,
        deciles=pd.qcut(pd.Series(pop).rank(method="first"), 10, labels=False).to_numpy(),
        families=families,
        sym2entrez=sym2entrez,
        genes_all=genes_all,
        aspect=aspect,
    )


def build_cutoff(ctx: Context, past: goa.Release, args, terms: list | None = None) -> dict:
    """Terms and masks (genes x terms) for one temporal cutoff.

    `terms` fixes the term list (e.g. that of a saved run) instead of selecting it.
    """
    cutoff = pd.Timestamp(past.date)
    then = load_gaf(past, ctx.sym2entrez, ctx.genes_all, ctx.aspect)
    any_then, exp_then = term_sets(then, ctx.go), term_sets(then, ctx.go, EXPERIMENTAL)

    # A pair is new if the gene had no annotation to the term at the cutoff, with any evidence.
    new = {t: genes - any_then.get(t, set()) for t, genes in ctx.exp_now.items()}
    new_pmids = {p for t, gs in new.items() for g in gs for p in ctx.support[(g, t)].pmids}
    pubdates = publication_dates(new_pmids)

    def published_after(gene: str, term: str) -> bool:
        dates = pubdates.reindex(list(ctx.support[(gene, term)].pmids)).dropna()
        return len(dates) > 0 and dates.min() >= cutoff

    post = {t: {g for g in gs if published_after(g, t)} for t, gs in new.items()}
    eligible = [
        t
        for t in ctx.exp_now
        if ctx.go.namespaces.get(t) == NAMESPACES[ctx.aspect]
        and args.min_pos <= len(ctx.exp_now[t]) <= args.max_pos
        and len(exp_then.get(t, ())) >= args.min_pos
        and len(post[t]) >= args.min_post
    ]
    if terms is None:
        terms = non_redundant(ctx.exp_now, eligible)

    new_m, post_m = ctx.matrix(new, terms), ctx.matrix(post, terms)
    circular_only = np.column_stack(
        [
            ctx.mask({g for g in ctx.exp_now[t] if ctx.support[(g, t)].codes <= CIRCULAR_CODES})
            for t in terms
        ]
    )
    info = pd.DataFrame(
        {
            "go_id": terms,
            "name": [ctx.go.names.get(t, "") for t in terms],
            "n_pos": ctx.matrix(ctx.exp_now, terms).sum(axis=0),
            "n_new": new_m.sum(axis=0),
            "n_new_post": post_m.sum(axis=0),
            "n_circular_only": circular_only.sum(axis=0),
        }
    )
    print(
        f"cutoff {past.number} ({past.date}): {len(eligible)} eligible terms, "
        f"{len(terms)} non-redundant, {int(post_m.sum())} post-cutoff positives"
    )
    return {
        "release": past,
        "terms": info,
        "n_eligible": len(eligible),
        "neg_then": ~ctx.matrix(any_then, terms),
        "pos_then": ctx.matrix(exp_then, terms),
        "new": new_m,
        "post": post_m,
        "circular_only": circular_only,
        "null": random_subsets(new_m, post_m, NULL_REPS),
        "matched": matched_subsets(new_m & ~post_m, post_m, ctx.popularity, NULL_REPS),
    }


def random_subsets(new: np.ndarray, post: np.ndarray, reps: int, seed: int = 0) -> list:
    """Per term, random subsets of the new positives with as many genes as the post ones."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        m = np.zeros_like(new)
        for j in range(new.shape[1]):
            pool = np.flatnonzero(new[:, j])
            m[rng.choice(pool, size=int(post[:, j].sum()), replace=False), j] = True
        out.append(m)
    return out


def matched_subsets(pre: np.ndarray, post: np.ndarray, popularity, reps: int, seed: int = 1):
    """Per term, one pre-cutoff positive per post-cutoff positive, closest in popularity.

    If temporal-pub reorders models only because its genes are less studied, these subsets
    (old knowledge, same popularity) reorder them just as much. Terms with fewer pre than post
    positives get an empty column and are scored NaN.
    """
    rng = np.random.default_rng(seed)
    logpop = np.log1p(popularity)
    out = []
    for _ in range(reps):
        m = np.zeros_like(pre)
        for j in range(pre.shape[1]):
            pool = list(np.flatnonzero(pre[:, j]))
            targets = rng.permutation(np.flatnonzero(post[:, j]))
            if len(pool) < len(targets):
                continue
            for g in targets:
                dist = np.abs(logpop[pool] - logpop[g]) + rng.uniform(0, 1e-6, len(pool))
                m[pool.pop(int(np.argmin(dist))), j] = True
        out.append(m)
    return out


def evaluate(ctx: Context, cut: dict, pos: np.ndarray, neg: np.ndarray, s: dict) -> dict:
    """Per-term AUROC in every rung. `s` holds out-of-fold scores per training setup."""
    new, post, dec = cut["new"], cut["post"], ctx.deciles
    clean = ~cut["circular_only"]
    out = {r: [] for r in RUNGS}
    for name in ("null", "matched"):
        out |= {f"{name}-{k}": [] for k in range(NULL_REPS)}
    for j in range(pos.shape[1]):
        now, then = s["now"][:, j], s["then"][:, j]
        p, n = pos[:, j], neg[:, j]
        out["standard"].append(auc(now, p, n))
        out["popularity"].append(stratified_auc(now, p, n, dec))
        out["homology"].append(auc(s["now_hom"][:, j], p, n))
        out["circularity"].append(auc(now, p & clean[:, j], n))
        out["temporal-ann"].append(auc(then, new[:, j], n))
        out["temporal-pre"].append(auc(then, new[:, j] & ~post[:, j], n))
        out["temporal-pub"].append(auc(then, post[:, j], n))
        out["all"].append(stratified_auc(s["then_hom"][:, j], post[:, j] & clean[:, j], n, dec))
        for name in ("null", "matched"):
            for k, sub in enumerate(cut[name]):
                out[f"{name}-{k}"].append(auc(then, sub[:, j], n))
    return out


def summarise(per_term: pd.DataFrame, out_dir) -> pd.DataFrame:
    """Write AUROC, ranks and rank agreement for one (cutoff, probe); return tau rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_term.to_csv(out_dir / "per_term_auroc.tsv", sep="\t")
    family = {**registry.FAMILY, POPULARITY: "baseline"}
    summary = per_term.mean().unstack("rung")[RUNGS]
    ranks = summary.drop(index=POPULARITY).rank(ascending=False).astype(int)
    summary.insert(0, "family", summary.index.map(family))
    summary.to_csv(out_dir / "summary_auroc.tsv", sep="\t")
    ranks.to_csv(out_dir / "ranks.tsv", sep="\t")

    models = per_term.drop(columns=POPULARITY, level="model")
    rows = [{"rung": r, **rank_agreement(models, "standard", r)} for r in RUNGS[1:]]
    for name in ("null", "matched"):
        cols = [f"{name}-{k}" for k in range(NULL_REPS)]
        # Matched subsets leave out terms without enough pre positives; compare on the rest.
        kept = models[cols[0]].notna().all(axis=1)
        taus = [rank_agreement(models[kept], "standard", c, n_boot=0)["tau"] for c in cols]
        rows.append(
            {"rung": name, "tau": np.mean(taus), "tau_lo": np.min(taus), "tau_hi": np.max(taus)}
        )
    agreement = pd.DataFrame(rows)
    agreement.to_csv(out_dir / "rank_agreement.tsv", sep="\t", index=False)
    return agreement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", type=int, default=237, help="GOA release used as truth")
    parser.add_argument(
        "--cutoffs", type=int, nargs="+", default=[204, 214, 221], help="GOA releases at cutoff"
    )
    parser.add_argument("--probes", nargs="+", default=list(PROBES), choices=list(PROBES))
    parser.add_argument("--aspect", default="P", choices=list(NAMESPACES))
    parser.add_argument("--min-pos", type=int, default=20)
    parser.add_argument("--max-pos", type=int, default=1000)
    parser.add_argument("--min-post", type=int, default=5)
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    args = parser.parse_args()

    releases = {r.number: r for r in goa.list_releases()}
    ctx = build_context(releases[args.current], args.aspect)
    cuts = {c: build_cutoff(ctx, releases[c], args) for c in args.cutoffs}

    # Labels from the current release do not depend on the cutoff: fit them once on the union
    # of every cutoff's terms and slice per cutoff.
    union = sorted({t for cut in cuts.values() for t in cut["terms"]["go_id"]})
    column = {t: i for i, t in enumerate(union)}
    y_now = ctx.matrix(ctx.exp_now, union).astype(np.float32)
    neg_now = ~ctx.matrix(ctx.any_now, union)
    random_folds = folds(len(ctx.universe))
    family_folds = folds(len(ctx.universe), groups=ctx.families)

    names = args.models or registry.names()
    results: dict = {}  # (cutoff, probe) -> model -> rung -> per-term AUROC
    for name in names:
        start = time.time()
        X = reduce(registry.load(name).loc[ctx.universe].to_numpy())
        for probe in args.probes:
            now = out_of_fold_scores(X, y_now, random_folds, probe)
            now_hom = out_of_fold_scores(X, y_now, family_folds, probe)
            for c, cut in cuts.items():
                cols = [column[t] for t in cut["terms"]["go_id"]]
                y_then = cut["pos_then"].astype(np.float32)
                scores = {
                    "now": now[:, cols],
                    "now_hom": now_hom[:, cols],
                    "then": out_of_fold_scores(X, y_then, random_folds, probe),
                    "then_hom": out_of_fold_scores(X, y_then, family_folds, probe),
                }
                pos, neg = y_now[:, cols] > 0, neg_now[:, cols]
                results.setdefault((c, probe), {})[name] = evaluate(ctx, cut, pos, neg, scores)
        print(f"  {name} ({time.time() - start:.0f}s)", flush=True)

    pop = np.log1p(ctx.popularity)[:, None]
    taus, shifts = [], []
    for (c, probe), res in results.items():
        cut = cuts[c]
        cols = [column[t] for t in cut["terms"]["go_id"]]
        k = len(cols)
        pop_scores = {s: pop.repeat(k, axis=1) for s in ("now", "now_hom", "then", "then_hom")}
        res[POPULARITY] = evaluate(ctx, cut, y_now[:, cols] > 0, neg_now[:, cols], pop_scores)
        per_term = pd.DataFrame(
            {(rung, m): v for m, r in res.items() for rung, v in r.items()},
            index=cut["terms"]["go_id"],
        )
        per_term.columns = pd.MultiIndex.from_tuples(per_term.columns, names=["rung", "model"])
        out_dir = OUT_DIR / f"{args.aspect}_{c}_{probe}"
        agreement = summarise(per_term, out_dir)
        cut["terms"].to_csv(OUT_DIR / f"terms_{args.aspect}_{c}.tsv", sep="\t", index=False)
        taus.append(agreement.assign(cutoff=c, cutoff_date=cut["release"].date, probe=probe, n=k))
        ranks = pd.read_csv(out_dir / "ranks.tsv", sep="\t", index_col=0)
        shifts.append(
            pd.DataFrame(
                {
                    "cutoff": c,
                    "probe": probe,
                    "model": ranks.index,
                    "family": ranks.index.map(registry.FAMILY),
                    "rank_standard": ranks["standard"].to_numpy(),
                    "rank_temporal_ann": ranks["temporal-ann"].to_numpy(),
                    "rank_temporal_pub": ranks["temporal-pub"].to_numpy(),
                }
            )
        )

    taus = pd.concat(taus, ignore_index=True)
    taus.to_csv(OUT_DIR / f"robustness_tau_{args.aspect}.tsv", sep="\t", index=False)
    pd.concat(shifts).to_csv(OUT_DIR / f"rank_shift_{args.aspect}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    wide = taus.pivot_table(index=["cutoff", "probe", "n"], columns="rung", values="tau")
    order = ["temporal-ann", "temporal-pre", "temporal-pub", "all", "null", "matched"]
    print("\nKendall tau vs standard ranking:")
    print(wide[order].round(3).to_string())


if __name__ == "__main__":
    main()
