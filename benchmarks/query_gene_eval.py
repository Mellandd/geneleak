"""Genetic interaction benchmarks evaluated per query gene, which removes the hub shortcut that
degree-matched negatives cannot remove when one gene is in most positive pairs.

In Zhong et al.'s synthetic lethality and negative genetic benchmarks a few screened genes (KRAS,
EGFR, RIT1) carry most positives. Degree-preserving negatives cannot balance a gene that is in
more than half of the pairs, so a per-gene score still separates the classes. Here the question
is the one a screen answers: given a query gene, which of the candidate genes are its partners?

  queries      genes with at least `min_pos` positive pairs in the test set
  candidates   every other gene of the test set; known positives of the query from training are
               left out (filtered ranking, as in link prediction)
  score        AUROC of the query's partners against its other candidates, averaged over queries
               (weighted by positives); the query is constant, so per-query AUROC can only come
               from the partner side
  training     each positive (a, b) yields negatives (a, x) and (x', b) with random x, x' from the
               training genes, so every gene, hubs included, is as frequent among negatives as
               among positives

Splits:
  folds      Zhong et al.'s three gene-disjoint outer folds (their pairs, restricted to genes with
             all 38 embeddings)
  temporal   negative genetic only: pairs first published before 2021 for training, later ones
             for testing (genes may appear on both sides)

Probes: pair, additive and cosine as in geneleak.pairs. Baselines rank the partner by its
gene2pubmed articles (C1) and by its number of experimental GO BP terms (C2); with the query
fixed, these measure the shortcut that is left. Uncertainty: bootstrap over queries.

    uv run --extra probes python benchmarks/query_gene_eval.py
    uv run --extra probes python benchmarks/query_gene_eval.py --from-saved
"""

import argparse
import time
from collections import Counter

import numpy as np
import pandas as pd
from genetic_interactions import OUT_DIR as GI_DIR
from genetic_interactions import SYSTEMS, first_publication, fold_mean_auroc, load_zhong_splits
from go_ladder import load_gaf
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from geneleak import RESULTS_DIR
from geneleak import models as registry
from geneleak.evidence import EXPERIMENTAL
from geneleak.noise import N_BOOT, summary
from geneleak.pairs import fit_score, gene_bootstrap_weights, query_sets
from geneleak.probes import reduce
from geneleak.sources import goa, ncbi

OUT_DIR = RESULTS_DIR / "query_gene_eval"
PROBES = ["pair", "additive", "cosine"]
POPULARITY = "POPULARITY (gene2pubmed)"
MULTIFUNCTIONALITY = "MULTIFUNCTIONALITY (GO BP terms)"
TEMPORAL_CUTOFF = pd.Timestamp("2021-01-01")


def corrupted_negatives(positives, genes, known: set, rng) -> list[tuple[str, str]]:
    """Two negatives per positive, replacing one side at a time by a random gene."""
    genes = np.array(sorted(genes))
    out = []
    for a, b in positives:
        for keep in (a, b):
            while True:
                x = genes[rng.integers(len(genes))]
                if x != keep and frozenset((keep, x)) not in known:
                    out.append((keep, x))
                    break
    return out


def build_splits(task: str, genes: set[str], min_pos: int, seed: int = 0) -> list[dict]:
    """Each split: training pairs and labels, and the query sets of its test side."""
    rng = np.random.default_rng(seed)
    first = first_publication(SYSTEMS[task], genes)
    every_pos = {frozenset(p) for p in first.index}
    splits = []
    for k, f in enumerate(load_zhong_splits(task, genes)):
        train_pos = [p for p, y in zip(f["train"], f["y_train"], strict=True) if y]
        test_pos = [p for p, y in zip(f["test"], f["y_test"], strict=True) if y]
        train_genes = {g for p in f["train"] for g in p}
        test_genes = {g for p in f["test"] for g in p}
        neg = corrupted_negatives(train_pos, train_genes, every_pos, rng)
        splits.append(
            {
                "name": f"fold{k}",
                "train": train_pos + neg,
                "y_train": np.r_[np.ones(len(train_pos)), np.zeros(len(neg))].astype(int),
                "queries": query_sets(test_pos, test_genes, set(), min_pos),
            }
        )
    if task == "ng":
        early = [p for p, d in first.items() if d < TEMPORAL_CUTOFF]
        late = [p for p, d in first.items() if d >= TEMPORAL_CUTOFF]
        early_genes = {g for p in early for g in p}
        neg = corrupted_negatives(early, early_genes, every_pos, rng)
        known = {frozenset(p) for p in early}
        splits.append(
            {
                "name": "temporal",
                "train": early + neg,
                "y_train": np.r_[np.ones(len(early)), np.zeros(len(neg))].astype(int),
                "queries": query_sets(late, {g for p in late for g in p}, known, min_pos),
            }
        )
    return splits


def run(task: str, args) -> None:
    genes = set(registry.load("ESM2").index)
    splits = build_splits(task, genes, args.min_pos)
    for s in splits:
        q = s["queries"]
        print(
            f"{task} {s['name']}: {len(s['train'])} training pairs, {len(q)} queries, "
            f"{sum(int(v[1].sum()) for v in q.values())} test positives",
            flush=True,
        )

    pop = np.log1p(ncbi.publication_counts())
    releases = {r.number: r for r in goa.list_releases()}
    gaf = load_gaf(releases[237], ncbi.symbol_to_entrez(ncbi.download_gene_info()), genes, "P")
    gaf = gaf[gaf["evidence_code"].isin(EXPERIMENTAL)]
    mf = Counter(dict(gaf.groupby("entrez")["go_id"].nunique()))
    scores = {}  # (model, probe, split, query) -> scores over the query's candidates
    for s in splits:
        for q, (pairs, _) in s["queries"].items():
            scores[(POPULARITY, "baseline", s["name"], q)] = np.array(
                [pop.get(x, 0) for _, x in pairs]
            )
            scores[(MULTIFUNCTIONALITY, "baseline", s["name"], q)] = np.array(
                [mf[x] for _, x in pairs]
            )

    for name in args.models or registry.names():
        start = time.time()
        emb = registry.load(name)
        X = reduce(emb.to_numpy())
        idx = {g: i for i, g in enumerate(emb.index)}
        for probe in PROBES:
            for s in splits:
                tests = {q: pairs for q, (pairs, _) in s["queries"].items()}
                out = fit_score(X, idx, s["train"], s["y_train"], tests, probe)
                for q, v in out.items():
                    scores[(name, probe, s["name"], q)] = v
        print(f"  {task} {name} ({time.time() - start:.0f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f"scores_{task}.npz", **{"|".join(k): v for k, v in scores.items()}
    )
    labels = {(s["name"], q): y for s in splits for q, (_, y) in s["queries"].items()}
    pd.to_pickle(labels, OUT_DIR / f"labels_{task}.pkl")


def per_query_table(scores, labels) -> pd.DataFrame:
    rows = []
    for (m, p, split, q), v in scores.items():
        y = labels[(split, q)]
        rows.append(
            {
                "model": m,
                "probe": p,
                "split": split,
                "query": q,
                "n_pos": int(y.sum()),
                "auroc": roc_auc_score(y, v),
            }
        )
    return pd.DataFrame(rows)


def weighted(df: pd.DataFrame) -> pd.Series:
    """Mean per-query AUROC weighted by positives, per model."""
    return df.groupby("model").apply(lambda g: np.average(g["auroc"], weights=g["n_pos"]))


def standard_replicates(task: str, models: list[str], reps: int) -> list[np.ndarray]:
    """Bootstrap replicates of the usual ranking (pair probe on Zhong et al.'s folds), drawn as in
    genetic_interactions.py: test genes with replacement, a pair weighted by both draws."""
    saved = np.load(GI_DIR / f"scores_{task}.npz")
    scores = {tuple(k.split("|")): saved[k] for k in saved.files if "|pair|standard|" in k}
    settings = pd.read_pickle(GI_DIR / f"settings_{task}.pkl")
    w = [gene_bootstrap_weights(f["test"], reps, seed=1) for f in settings["standard"]]
    return [
        fold_mean_auroc(scores, settings, models, "pair", "standard", [x[r] for x in w])[
            models
        ].to_numpy()
        for r in range(reps)
    ]


def analyse(task: str, reps: int) -> tuple:
    saved = np.load(OUT_DIR / f"scores_{task}.npz")
    scores = {tuple(k.split("|")): saved[k] for k in saved.files}
    table = per_query_table(scores, pd.read_pickle(OUT_DIR / f"labels_{task}.pkl"))
    table["family"] = table["model"].map(lambda m: registry.FAMILY.get(m, "baseline"))
    table["kind"] = np.where(table["split"] == "temporal", "temporal", "folds")
    table.to_csv(OUT_DIR / f"per_query_{task}.tsv", sep="\t", index=False, float_format="%.4f")

    # Standard ranking: Zhong et al.'s scheme with the same logistic pair probe
    std = pd.read_csv(GI_DIR / f"ranks_{task}_pair.tsv", sep="\t", index_col=0)["standard"]
    rows = []
    for kind, sub in table[table["probe"] == "pair"].groupby("kind"):
        models = sorted(set(sub["model"]) & set(std.index))
        sub = sub[sub["model"].isin(models)]
        point = weighted(sub)[models]
        units = sub[["split", "query"]].drop_duplicates().to_numpy()
        std_reps = standard_replicates(task, models, reps)
        rng = np.random.default_rng(0)
        boot, noise, ctrl_reps = [], [], []
        for _ in range(reps):
            pick = units[rng.integers(0, len(units), len(units))]
            parts = [sub[(sub["split"] == s) & (sub["query"] == q)] for s, q in pick]
            r = weighted(pd.concat(parts))[models]
            boot.append(kendalltau(std[models], r).statistic)
            noise.append(kendalltau(point, r).statistic)
            ctrl_reps.append(r.to_numpy())
        rows.append(
            {
                "task": task,
                "split": kind,
                "n_queries": len(units),
                "tau_vs_standard": kendalltau(std[models], point).statistic,
                "tau_lo": np.nanquantile(boot, 0.025),
                "tau_hi": np.nanquantile(boot, 0.975),
                **summary(
                    kendalltau(std[models], point).statistic,
                    noise,
                    ctrl_reps,
                    (std[models].to_numpy(), std_reps, point.to_numpy()),
                ),
            }
        )
    return pd.DataFrame(rows), table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--min-pos", type=int, default=5, help="positives needed to be a query")
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    parser.add_argument(
        "--reps", type=int, default=N_BOOT, help="bootstrap replicates over queries"
    )
    parser.add_argument("--from-saved", action="store_true", help="rerun the analysis only")
    args = parser.parse_args()

    pd.set_option("display.width", 220)
    taus = []
    for task in args.tasks:
        if not args.from_saved:
            run(task, args)
        tau, table = analyse(task, args.reps)
        taus.append(tau)
        summary = (
            table.groupby(["kind", "probe", "family", "model"])
            .apply(lambda g: np.average(g["auroc"], weights=g["n_pos"]))
            .groupby(level=["kind", "probe", "family"])
            .mean()
            .unstack("kind")
        )
        print(f"\n{task}: per-query AUROC by probe and family (mean over models)")
        print(summary.round(3).to_string())
    taus = pd.concat(taus, ignore_index=True)
    taus.to_csv(OUT_DIR / "tau.tsv", sep="\t", index=False, float_format="%.3f")
    print("\nKendall tau, per-query ranking vs Zhong et al.'s scheme (same probe):")
    print(taus.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
