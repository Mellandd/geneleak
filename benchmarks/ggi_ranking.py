"""Ranking of the 38 Zhong et al. embeddings on the Gene2vec GGI benchmark, with and without
its degree shortcut.

The GGI test set (Du et al. 2019, reused by GenePT) draws its positive pairs from fewer genes
than its negatives, and each of those genes appears more than twice as often. A score that only
knows how studied or annotated each gene is therefore separates the classes without looking at
the pair (benchmarks/gene2vec_ggi_shortcuts.py). Here the positives are kept and the negatives are
redrawn so that every gene appears as often among negatives as among positives, which gives any
per-gene score an AUROC of about 0.5.

Settings (pairs restricted to genes with all 38 embeddings; the split stays gene-disjoint):
  standard   original train and test pairs
  matched    original positives, degree-preserving negatives in train and test (one per seed)
  transfer   probe trained on standard, tested on matched

Probes on 256 PCs per gene:
  pair       logistic regression on [a + b, a * b, |a - b|], free to use per-gene signal too
  additive   logistic regression on a + b, which can only learn how likely each gene is to be in
             a positive pair: how much of the benchmark a gene-level shortcut solves
  cosine     cosine similarity, no training
Baselines: gene2pubmed popularity up to early 2018 and test-set occurrence (both per gene).
Uncertainty: bootstrap over test genes, a pair weighted by the product of its genes' draws.

    uv run --extra probes python benchmarks/ggi_ranking.py
    uv run --extra probes python benchmarks/ggi_ranking.py --from-saved   # analysis only
"""

import argparse
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from geneleak import RAW_DIR, RESULTS_DIR
from geneleak import models as registry
from geneleak.noise import N_BOOT, summary
from geneleak.pairs import (
    PROBES,
    auroc_table,
    degree_matched_negatives,
    fit_score,
    gene_bootstrap_weights,
    occurrence_scores,
    popularity_scores,
)
from geneleak.probes import reduce
from geneleak.sources import goa, ncbi

GGI_DIR = RAW_DIR / "gene2vec_ggi"
OUT_DIR = RESULTS_DIR / "ggi_ranking"
PMID_EARLY_2018 = 29_300_000
GOA_2018 = 176  # 2018-01-29, about when the benchmark was built
POPULARITY = "POPULARITY (gene2pubmed)"
OCCURRENCE = "OCCURRENCE (test set)"


def load_split(name: str) -> tuple[list[tuple[str, str]], np.ndarray]:
    pairs = [tuple(line.split()) for line in open(GGI_DIR / f"{name}_text.txt")]
    labels = np.array([int(line) for line in open(GGI_DIR / f"{name}_label.txt")])
    return pairs, labels


def clean(pairs, labels, sym2entrez: dict, genes: set[str]):
    """Pairs of distinct genes with embeddings, as Entrez IDs, first occurrence of each pair."""
    seen, out, y = set(), [], []
    for (a, b), label in zip(pairs, labels, strict=True):
        ea, eb = sym2entrez.get(a), sym2entrez.get(b)
        key = frozenset((ea, eb))
        if ea in genes and eb in genes and ea != eb and key not in seen:
            seen.add(key)
            out.append((ea, eb))
            y.append(label)
    return out, np.array(y)


def build_benchmarks(seeds: int):
    sym2entrez = ncbi.symbol_to_entrez(ncbi.download_gene_info())
    genes = set(registry.load("ESM2").index)
    raw = {s: load_split(s) for s in ("train", "test")}
    std = {s: clean(*raw[s], sym2entrez, genes) for s in raw}
    for s, (pairs, y) in std.items():
        print(f"{s}: {len(pairs)} pairs with embeddings, {y.mean():.3f} positive")

    # Forbidden negatives: any GGI positive, and any pair sharing a BP term (any evidence) in 2018.
    gaf = goa.read_gaf(goa.GOA_DIR / f"goa_human.gaf.{GOA_2018}.gz", aspect="P")
    gaf["entrez"] = gaf["db_object_symbol"].map(sym2entrez)
    terms = defaultdict(set)
    for g, t in zip(gaf["entrez"], gaf["go_id"], strict=True):
        terms[g].add(t)
    positives = {s: [p for p, label in zip(*std[s], strict=True) if label] for s in std}
    forbidden = {frozenset(p) for s in positives for p in positives[s]}

    def reject(a, b):
        return frozenset((a, b)) in forbidden or bool(terms.get(a, set()) & terms.get(b, set()))

    matched = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        bench = {}
        for s, pos in positives.items():
            neg, left = degree_matched_negatives(pos, reject, rng)
            bench[s] = (pos + neg, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int))
            print(
                f"  seed {seed} {s}: {len(pos)} positives, {len(neg)} negatives, "
                f"{left} gene slots unpaired"
            )
        matched.append(bench)
    return std, matched, genes


def run(args) -> None:
    std, matched, genes = build_benchmarks(args.seeds)
    pop = ncbi.publication_counts(max_pmid=PMID_EARLY_2018)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tests = {"standard": std["test"][0]}
    labels = {"standard": std["test"][1]}
    for k, bench in enumerate(matched):
        tests[f"matched{k}"] = bench["test"][0]
        labels[f"matched{k}"] = bench["test"][1]
    scores = {}  # (model, probe, setting) -> scores
    for setting, pairs in tests.items():
        scores[(OCCURRENCE, "baseline", setting)] = occurrence_scores(pairs)
        scores[(POPULARITY, "baseline", setting)] = popularity_scores(pairs, pop)

    names = args.models or registry.names()
    for name in names:
        start = time.time()
        emb = registry.load(name)
        X = reduce(emb.to_numpy())
        idx = {g: i for i, g in enumerate(emb.index)}
        for probe in args.probes:
            out = fit_score(X, idx, *std["train"], tests, probe)
            scores[(name, probe, "standard")] = out["standard"]
            for k in range(len(matched)):
                scores[(name, probe, f"transfer{k}")] = out[f"matched{k}"]
            if probe == "cosine":
                for k in range(len(matched)):
                    scores[(name, probe, f"matched{k}")] = out[f"matched{k}"]
                continue
            for k, bench in enumerate(matched):
                if probe == "additive" and k > 0:
                    continue
                own = fit_score(X, idx, *bench["train"], {"m": tests[f"matched{k}"]}, probe)
                scores[(name, probe, f"matched{k}")] = own["m"]
        print(f"  {name} ({time.time() - start:.0f}s)", flush=True)

    np.savez_compressed(
        OUT_DIR / "scores.npz",
        **{"|".join(k): v for k, v in scores.items()},
    )
    pd.to_pickle({"tests": tests, "labels": labels}, OUT_DIR / "tests.pkl")


def analyse(reps: int) -> None:
    saved = np.load(OUT_DIR / "scores.npz")
    scores = {tuple(k.split("|")): saved[k] for k in saved.files}
    meta = pd.read_pickle(OUT_DIR / "tests.pkl")
    tests, labels = meta["tests"], meta["labels"]

    def setting_of(s):  # transfer{k} is scored on matched{k}'s pairs
        return s.replace("transfer", "matched")

    rows = [
        {
            "model": m,
            "family": registry.FAMILY.get(m, "baseline"),
            "probe": p,
            "setting": s,
            "auroc": roc_auc_score(labels[setting_of(s)], v),
        }
        for (m, p, s), v in scores.items()
    ]
    auroc = pd.DataFrame(rows)
    auroc["kind"] = auroc["setting"].str.rstrip("0123456789")
    auroc.to_csv(OUT_DIR / "auroc.tsv", sep="\t", index=False, float_format="%.4f")
    mean = auroc.groupby(["model", "family", "probe", "kind"])["auroc"].mean().unstack("kind")
    mean.to_csv(OUT_DIR / "auroc_mean.tsv", sep="\t", float_format="%.4f")

    # Rankings: standard vs matched (seed 0 for the bootstrap; seeds give the sampling spread)
    weights = {s: gene_bootstrap_weights(tests[s], reps, seed=1) for s in ("standard", "matched0")}
    taus = []
    for probe in ["pair", "cosine"]:
        models = sorted(m for (m, p, s) in scores if p == probe and s == "standard")
        seeds = sorted({s for (m, p, s) in scores if p == probe and s.startswith("matched")})

        def table(setting, w=None, probe=probe, models=models):
            return auroc_table(scores, labels[setting_of(setting)], models, probe, setting, w)

        std_auc = table("standard")
        matched0 = table("matched0")
        tau = {s: kendalltau(std_auc, table(s)).statistic for s in seeds}
        between_seeds = [
            kendalltau(table(a), table(b)).statistic
            for i, a in enumerate(seeds)
            for b in seeds[i + 1 :]
        ]
        boot, noise, ctrl_reps, std_reps = [], [], [], []
        for r in range(reps):
            s_r = table("standard", weights["standard"][r])
            m_r = table("matched0", weights["matched0"][r])
            boot.append(kendalltau(s_r, m_r).statistic)
            noise.append(kendalltau(matched0, m_r).statistic)  # noise of the controlled side
            ctrl_reps.append(m_r[models].to_numpy())
            std_reps.append(s_r[models].to_numpy())
        taus.append(
            {
                "probe": probe,
                "tau": tau["matched0"],  # the seed the bootstrap and the noise use
                "tau_matched_mean": np.mean(list(tau.values())),
                "tau_matched_seeds": ",".join(f"{t:.3f}" for t in tau.values()),
                "tau_lo": np.quantile(boot, 0.025),
                "tau_hi": np.quantile(boot, 0.975),
                **summary(
                    tau["matched0"],
                    noise,
                    ctrl_reps,
                    (std_auc[models].to_numpy(), std_reps, matched0[models].to_numpy()),
                ),
                "tau_between_seeds_min": min(between_seeds) if between_seeds else np.nan,
            }
        )
        if probe == "pair":
            matched_auc = pd.concat([table(s) for s in seeds], axis=1).mean(axis=1)
            ranks = pd.DataFrame(
                {
                    "family": std_auc.index.map(registry.FAMILY),
                    "auroc_standard": std_auc,
                    "auroc_matched": matched_auc,
                    "rank_standard": std_auc.rank(ascending=False).astype(int),
                    "rank_matched": matched_auc.rank(ascending=False).astype(int),
                }
            ).sort_values("rank_standard")
            ranks.to_csv(OUT_DIR / "ranks_pair.tsv", sep="\t", float_format="%.4f")
            fam = ranks.groupby("family")[["rank_standard", "rank_matched"]].mean()
            fam.to_csv(OUT_DIR / "family_ranks_pair.tsv", sep="\t", float_format="%.1f")

    taus = pd.DataFrame(taus)
    taus.to_csv(OUT_DIR / "tau.tsv", sep="\t", index=False, float_format="%.3f")

    pd.set_option("display.width", 200)
    print("\nMean AUROC by family (pair probe) and baselines:")
    fam_auc = mean.reset_index()
    fam_auc = fam_auc[fam_auc["probe"].isin(["pair", "additive", "baseline"])]
    print(
        fam_auc.groupby(["probe", "family"])[["standard", "transfer", "matched"]]
        .mean()
        .round(3)
        .to_string()
    )
    print("\nRanks, pair probe:")
    print(ranks.round(3).to_string())
    print("\nFamily mean rank, pair probe:")
    print(fam.round(1).to_string())
    print("\nKendall tau, standard vs matched:")
    print(taus.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3, help="degree-matched negative draws")
    parser.add_argument("--probes", nargs="+", default=PROBES, choices=PROBES)
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    parser.add_argument("--reps", type=int, default=N_BOOT, help="gene bootstrap replicates")
    parser.add_argument("--from-saved", action="store_true", help="rerun the analysis only")
    args = parser.parse_args()
    if not args.from_saved:
        run(args)
    analyse(args.reps)


if __name__ == "__main__":
    main()
