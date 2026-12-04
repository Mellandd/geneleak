"""Disease gene prediction (OMIM) with the 38 Zhong et al. embeddings, with and without its
shortcuts.

Zhong et al.'s gene-level disease task predicts, for each Disease Ontology term, which genes
OMIM associates with it. Their splits are pickled pandas objects, which cannot be loaded without
running code, so the task is rebuilt from their label files (OMIM of 2023-10-30 mapped to DO,
propagated) with the same rules as our GO ladder: terms with 20-1000 genes with embeddings,
redundant terms dropped (Jaccard > 0.5), negatives = genes with some OMIM annotation but not to
the term. OMIM carries no dates, so instead of a temporal split the controls target the
shortcuts:

  standard       random gene folds, all positives against all negatives
  popularity     AUROC within gene2pubmed popularity deciles (C1)
  multifunction  AUROC within deciles of the gene's number of other disease terms (C2)
  homology       folds that keep paralogue families together (B2)
  all            homology folds, AUROC within popularity x multifunctionality strata

Probes as in go_ladder.py (ridge and kNN on 256 PCs, out of fold). The ranking of each control
is compared with the standard one (Kendall tau) and with the noise of the controlled ranking
under the shared criterion of geneleak.noise: terms, then positive genes within each term, drawn
with replacement.

    uv run --extra probes python benchmarks/omim_benchmark.py
"""

import argparse
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from geneleak import RAW_DIR, RESULTS_DIR, audit
from geneleak import models as registry
from geneleak.go_labels import non_redundant
from geneleak.metrics import auc, stratified_auc
from geneleak.noise import N_BOOT, block_means, summary, win_rates
from geneleak.probes import folds, out_of_fold_scores, reduce
from geneleak.sources import ensembl, ncbi
from geneleak.sources.ontology import read_obo

ZHONG_REPO = RAW_DIR / "zhong_repo"
OUT_DIR = RESULTS_DIR / "omim"
SETTINGS = ["standard", "popularity", "multifunction", "homology", "all"]
POPULARITY = "POPULARITY (gene2pubmed)"
MULTIFUNCTIONALITY = "MULTIFUNCTIONALITY (other disease terms)"


def read_gmt(path) -> dict[str, set[str]]:
    out = {}
    for line in open(path):
        term, _, *genes = line.rstrip("\n").split("\t")
        out[term] = set(genes)
    return out


def deciles(values: np.ndarray) -> np.ndarray:
    return pd.qcut(pd.Series(values).rank(method="first"), 10, labels=False).to_numpy()


def build(min_pos: int, max_pos: int):
    genes_all = set(registry.load("ESM2").index)
    prop = {t: g & genes_all for t, g in read_gmt(ZHONG_REPO / "omim.20231030.prop.gmt").items()}
    direct_by_term = read_gmt(ZHONG_REPO / "omim.20231030.direct.gmt")
    direct = defaultdict(set)
    for t, gs in direct_by_term.items():
        for g in gs:
            if g in genes_all:
                direct[g].add(t)
    universe = sorted(set().union(*prop.values()))
    eligible = [t for t, g in prop.items() if min_pos <= len(g) <= max_pos]
    terms = non_redundant(prop, eligible)
    index = {g: i for i, g in enumerate(universe)}
    Y = np.zeros((len(universe), len(terms)), dtype=bool)
    for j, t in enumerate(terms):
        Y[[index[g] for g in prop[t]], j] = True
    do = read_obo(ZHONG_REPO / "doid.obo", prefix="DOID:")
    mf = audit.multifunctionality(direct, universe, terms, do.ancestors)
    pop = ncbi.publication_counts().reindex(universe).fillna(0).to_numpy()

    paralogs = ensembl.read_paralogs(ensembl.download_paralogs())
    ens2entrez = ncbi.ensembl_to_entrez(ncbi.download_gene_info())
    pairs = zip(paralogs["gene"].map(ens2entrez), paralogs["paralog"].map(ens2entrez), strict=True)
    pairs = [(a, b) for a, b in pairs if pd.notna(a) and pd.notna(b)]
    families = ensembl.families(pairs, universe)

    info = pd.DataFrame(
        {"term": terms, "name": [do.names.get(t, "") for t in terms], "n_pos": Y.sum(axis=0)}
    )
    print(
        f"{len(universe)} genes with an OMIM annotation and embeddings; {len(eligible)} eligible "
        f"terms, {len(terms)} non-redundant"
    )
    profile = {
        "B2 homologous positives": audit.homologous_positives(
            Y, universe, audit.paralog_map(pairs)
        ),
        "B4 redundant terms": 1 - len(terms) / len(eligible),
        "C1 popularity AUROC": audit.term_auroc(np.log1p(pop), Y, ~Y),
        "C2 multifunctionality AUROC": audit.term_auroc(mf, Y, ~Y),
    }
    return universe, terms, info, Y, pop, mf, families, profile


def evaluate(scores: dict, Y, pop_strata, mf) -> dict:
    """Per-term AUROC in every setting; scores: 'random' and 'family' out-of-fold scores."""
    out = {s: [] for s in SETTINGS}
    for j in range(Y.shape[1]):
        pos, neg = Y[:, j], ~Y[:, j]
        mf_strata = deciles(mf[:, j])
        joint = pop_strata * 10 + mf_strata
        r, f = scores["random"][:, j], scores["family"][:, j]
        out["standard"].append(auc(r, pos, neg))
        out["popularity"].append(stratified_auc(r, pos, neg, pop_strata))
        out["multifunction"].append(stratified_auc(r, pos, neg, mf_strata))
        out["homology"].append(auc(f, pos, neg))
        out["all"].append(stratified_auc(f, pos, neg, joint))
    return out


def rates(scores: dict, Y, pop_strata, mf) -> dict:
    """Per setting and term, the win rate and weight of every positive (see geneleak.noise)."""
    out = {s: [] for s in SETTINGS}
    for j in range(Y.shape[1]):
        pos, neg = Y[:, j], ~Y[:, j]
        mf_strata = deciles(mf[:, j])
        joint = pop_strata * 10 + mf_strata
        r, f = scores["random"][:, j], scores["family"][:, j]
        out["standard"].append(win_rates(r, pos, neg))
        out["popularity"].append(win_rates(r, pos, neg, pop_strata))
        out["multifunction"].append(win_rates(r, pos, neg, mf_strata))
        out["homology"].append(win_rates(f, pos, neg))
        out["all"].append(win_rates(f, pos, neg, joint))
    return out


def ranking_tests(per_model: dict, models: list[str], n_terms: int) -> list[dict]:
    """Tau of every control against standard, with the noise of the controlled ranking.

    All settings share their positives, so replicate r draws the same terms and genes in both
    (same seed), which pairs the bootstrap for the confidence interval.
    """
    blocks = {
        s: [
            (
                np.column_stack([per_model[m][s][j][0] for m in models]),
                per_model[models[0]][s][j][1],
            )
            for j in range(n_terms)
        ]
        for s in SETTINGS
    }
    std = block_means(blocks["standard"])
    std_r = [block_means(blocks["standard"], np.random.default_rng(r)) for r in range(N_BOOT)]
    rows = []
    for s in SETTINGS[1:]:
        ctl = block_means(blocks[s])
        ctl_r = [block_means(blocks[s], np.random.default_rng(r)) for r in range(N_BOOT)]
        tau = kendalltau(std, ctl).statistic
        boot = [kendalltau(a, b).statistic for a, b in zip(std_r, ctl_r, strict=True)]
        noise = [kendalltau(ctl, b).statistic for b in ctl_r]
        rows.append(
            {
                "setting": s,
                "tau": tau,
                "tau_lo": np.quantile(boot, 0.025),
                "tau_hi": np.quantile(boot, 0.975),
                **summary(tau, noise, ctl_r, (std, std_r, ctl)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probes", nargs="+", default=["ridge", "knn"])
    parser.add_argument("--min-pos", type=int, default=20)
    parser.add_argument("--max-pos", type=int, default=1000)
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    args = parser.parse_args()

    universe, terms, info, Y, pop, mf, families, profile = build(args.min_pos, args.max_pos)
    pop_strata = deciles(pop)
    random_folds, family_folds = folds(len(universe)), folds(len(universe), groups=families)
    Yf = Y.astype(np.float32)

    results = defaultdict(dict)  # probe -> model -> setting -> per-term AUROC
    win = defaultdict(dict)  # probe -> model -> setting -> per-term (win rates, weights)
    for name in args.models or registry.names():
        start = time.time()
        X = reduce(registry.load(name).loc[universe].to_numpy())
        for probe in args.probes:
            scores = {
                "random": out_of_fold_scores(X, Yf, random_folds, probe),
                "family": out_of_fold_scores(X, Yf, family_folds, probe),
            }
            results[probe][name] = evaluate(scores, Y, pop_strata, mf)
            win[probe][name] = rates(scores, Y, pop_strata, mf)
        print(f"  {name} ({time.time() - start:.0f}s)", flush=True)
    for probe in args.probes:
        base = {"random": np.repeat(np.log1p(pop)[:, None], len(terms), axis=1)}
        base["family"] = base["random"]
        results[probe][POPULARITY] = evaluate(base, Y, pop_strata, mf)
        results[probe][MULTIFUNCTIONALITY] = evaluate(
            {"random": mf, "family": mf}, Y, pop_strata, mf
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    info.to_csv(OUT_DIR / "terms.tsv", sep="\t", index=False)
    pd.Series(profile).to_csv(
        OUT_DIR / "profile.tsv", sep="\t", header=["value"], float_format="%.4f"
    )
    family = {**registry.FAMILY, POPULARITY: "baseline", MULTIFUNCTIONALITY: "baseline"}
    taus = []
    pd.set_option("display.width", 220)
    for probe, res in results.items():
        per_term = pd.DataFrame(
            {(s, m): v for m, r in res.items() for s, v in r.items()}, index=terms
        )
        per_term.columns = pd.MultiIndex.from_tuples(per_term.columns, names=["setting", "model"])
        per_term.to_csv(OUT_DIR / f"per_term_{probe}.tsv", sep="\t")
        summary = per_term.mean().unstack("setting")[SETTINGS]
        summary.insert(0, "family", summary.index.map(family))
        summary.to_csv(OUT_DIR / f"summary_{probe}.tsv", sep="\t", float_format="%.4f")
        models = sorted(win[probe])
        for row in ranking_tests(win[probe], models, len(terms)):
            taus.append({"probe": probe, **row})
        ranks = summary.drop(index=[POPULARITY, MULTIFUNCTIONALITY])[SETTINGS].rank(ascending=False)
        print(f"\n{probe}: mean AUROC by family")
        print(summary.groupby("family")[SETTINGS].mean().round(3).to_string())
        n_beaten = {
            b: int(
                (
                    summary.drop(index=[POPULARITY, MULTIFUNCTIONALITY])["standard"]
                    < summary.loc[b, "standard"]
                ).sum()
            )
            for b in (POPULARITY, MULTIFUNCTIONALITY)
        }
        print(f"models beaten by the baselines (standard): {n_beaten}")
        ranks.astype(int).to_csv(OUT_DIR / f"ranks_{probe}.tsv", sep="\t")
    taus = pd.DataFrame(taus)
    taus.to_csv(OUT_DIR / "tau.tsv", sep="\t", index=False, float_format="%.3f")
    print("\nProfile:", {k: round(v, 3) for k, v in profile.items()})
    print("\nKendall tau vs standard ranking:")
    print(taus.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
