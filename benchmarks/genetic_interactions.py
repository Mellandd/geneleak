"""Genetic interaction benchmarks of Zhong et al. (synthetic lethality, negative genetic), with and
without their hub shortcut.

Zhong et al. take every human pair BioGRID 4.4.240 reports for one experimental system as a
positive, draw 10 negatives per positive as uniform random pairs of the positives' genes, and
split genes into 3 disjoint outer folds (3 inner folds for model selection). A handful of CRISPR
screens supply most positives, so a few query genes appear in most positive pairs (KRAS in 62% of
the synthetic lethal pairs with embeddings; EGFR, KRAS and RIT1 in 51% of the negative genetic
ones) but in negatives only at the average rate. Knowing which genes are hubs, or simply which
are the most studied, separates the classes.

Their splits are read from the pickles in their repository with an unpickler that refuses every
global, so only plain lists, tuples and dicts can be built. Pairs are restricted to genes with all
38 embeddings, as in their code.

Settings:
  standard   their pairs, labels and folds
  matched    same outer folds, degree-preserving negatives (1x) within each fold's train and test
  temporal   trained on pairs first published before the cutoff, tested on later ones, with
             degree-preserving negatives in both (genes may appear on both sides)

Probes:
  svc        their classifier: RBF SVM with balanced classes on the concatenated raw embeddings,
             C chosen by inner gene-disjoint CV on AUROC (synthetic lethality only; too slow for
             the 23k training pairs of negative genetic)
  pair, additive, cosine   as in ggi_ranking.py (geneleak.pairs), on 256 PCs
AUROC is averaged over outer folds; the bootstrap resamples test genes.

    uv run --extra probes python benchmarks/genetic_interactions.py
    uv run --extra probes python benchmarks/genetic_interactions.py --from-saved
"""

import argparse
import io
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from geneleak import RAW_DIR, RESULTS_DIR
from geneleak import models as registry
from geneleak.noise import N_BOOT, summary
from geneleak.pairs import (
    auroc_table,
    degree_matched_negatives,
    fit_score,
    gene_bootstrap_weights,
    gene_folds,
    occurrence_scores,
    popularity_scores,
)
from geneleak.probes import reduce
from geneleak.pubmed import publication_dates
from geneleak.sources import ncbi

BIOGRID = RAW_DIR / "biogrid" / "BIOGRID-ORGANISM-Homo_sapiens-4.4.240.tab3.txt"
ZHONG_REPO = RAW_DIR / "zhong_repo"
OUT_DIR = RESULTS_DIR / "genetic_interactions"
SYSTEMS = {"sl": "Synthetic Lethality", "ng": "Negative Genetic"}
CUTOFFS = {"sl": "2019-01-01", "ng": "2021-01-01"}
PROBES = {"sl": ["svc", "pair", "additive", "cosine"], "ng": ["pair", "additive", "cosine"]}
SVC_C = [0.1, 1, 10, 100, 1000]  # their grid
POPULARITY = "POPULARITY (gene2pubmed)"
OCCURRENCE = "OCCURRENCE (test set)"


class _PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_zhong_splits(task: str, genes: set[str]) -> list[dict]:
    """Their outer folds as lists of pairs, restricted to genes with embeddings."""
    raw = (ZHONG_REPO / f"{task}_nested_cv_splits.pkl").read_bytes()
    data = _PlainUnpickler(io.BytesIO(raw)).load()
    pairs, labels = data["pairs"], np.array(data["labels"])
    keep = np.array([a in genes and b in genes for a, b in pairs])
    folds = []
    for split in data["cv_splits"].values():
        train = [i for i in split["train_idx"] if keep[i]]
        pos = {i: j for j, i in enumerate(train)}
        inner = [
            ([pos[i] for i in tr if i in pos], [pos[i] for i in va if i in pos])
            for tr, va in split["inner_splits"]
        ]
        test = [i for i in split["test_idx"] if keep[i]]
        folds.append(
            {
                "train": [pairs[i] for i in train],
                "y_train": labels[train],
                "test": [pairs[i] for i in test],
                "y_test": labels[test],
                "inner": [(tr, va) for tr, va in inner if tr and va],
            }
        )
    return folds


def biogrid_pairs(system: str, genes: set[str]) -> pd.DataFrame:
    """Human pairs of one system (columns a < b as Entrez IDs, pmid), one row per report."""
    cols = [
        "Entrez Gene Interactor A",
        "Entrez Gene Interactor B",
        "Experimental System",
        "Publication Source",
        "Organism ID Interactor A",
        "Organism ID Interactor B",
    ]
    df = pd.read_csv(BIOGRID, sep="\t", dtype=str, usecols=cols)
    a, b = df["Entrez Gene Interactor A"], df["Entrez Gene Interactor B"]
    df = df[
        (df["Organism ID Interactor A"] == "9606")
        & (df["Organism ID Interactor B"] == "9606")
        & (df["Experimental System"] == system)
        & a.isin(genes)
        & b.isin(genes)
        & (a != b)
    ]
    a, b = df["Entrez Gene Interactor A"], df["Entrez Gene Interactor B"]
    return pd.DataFrame(
        {
            "a": np.minimum(a, b),
            "b": np.maximum(a, b),
            "pmid": df["Publication Source"].str.replace("PUBMED:", "", regex=False),
        }
    )


def first_publication(system: str, genes: set[str]) -> pd.Series:
    """First publication date of every human pair of one system (index: sorted Entrez pair)."""
    pairs = biogrid_pairs(system, genes)
    pairs["date"] = pairs["pmid"].map(publication_dates(set(pairs["pmid"])))
    return pairs.groupby(["a", "b"])["date"].min()


def with_matched_negatives(pos, reject, rng):
    neg = degree_matched_negatives(pos, reject, rng)[0]
    return pos + neg, np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)


def inner_folds(pairs, rng) -> list:
    return [(tr, va) for tr, va in gene_folds(pairs, 3, rng) if tr and va]


def build_settings(task: str, genes: set[str], seeds: int) -> dict:
    """setting -> list of folds (dicts with train, y_train, test, y_test, inner)."""
    standard = load_zhong_splits(task, genes)
    first = first_publication(SYSTEMS[task], genes)
    forbidden = {frozenset(p) for p in first.index}
    for f in standard:
        forbidden |= {
            frozenset(p)
            for p, y in zip(f["train"] + f["test"], [*f["y_train"], *f["y_test"]], strict=True)
            if y
        }

    def reject(a, b):
        return frozenset((a, b)) in forbidden

    settings = {"standard": standard}
    for seed in range(seeds):
        rng = np.random.default_rng(100 + seed)
        folds = []
        for f in standard:
            train, y_train = with_matched_negatives(
                [p for p, y in zip(f["train"], f["y_train"], strict=True) if y], reject, rng
            )
            test, y_test = with_matched_negatives(
                [p for p, y in zip(f["test"], f["y_test"], strict=True) if y], reject, rng
            )
            folds.append(
                {
                    "train": train,
                    "y_train": y_train,
                    "test": test,
                    "y_test": y_test,
                    "inner": inner_folds(train, rng),
                }
            )
        settings[f"matched{seed}"] = folds

    rng = np.random.default_rng(200)
    cutoff = pd.Timestamp(CUTOFFS[task])
    train, y_train = with_matched_negatives(
        [p for p, d in first.items() if d < cutoff], reject, rng
    )
    test, y_test = with_matched_negatives([p for p, d in first.items() if d >= cutoff], reject, rng)
    settings["temporal"] = [
        {
            "train": train,
            "y_train": y_train,
            "test": test,
            "y_test": y_test,
            "inner": inner_folds(train, rng),
        }
    ]
    return settings


def svc_scores(X, idx, fold) -> np.ndarray:
    """Zhong et al.'s classifier: RBF SVM on concatenated embeddings, C by inner CV."""

    def feats(pairs):
        return np.hstack([X[[idx[a] for a, _ in pairs]], X[[idx[b] for _, b in pairs]]])

    grid = GridSearchCV(
        SVC(class_weight="balanced"), {"C": SVC_C}, scoring="roc_auc", cv=fold["inner"], n_jobs=6
    )
    grid.fit(feats(fold["train"]), fold["y_train"])
    return grid.decision_function(feats(fold["test"]))


def run(task: str, args) -> None:
    genes = set(registry.load("ESM2").index)
    settings = build_settings(task, genes, args.seeds)
    for s, folds in settings.items():
        n_test = sum(len(f["test"]) for f in folds)
        n_pos = sum(int(f["y_test"].sum()) for f in folds)
        print(f"{task} {s}: {len(folds)} folds, {n_test} test pairs, {n_pos} positives", flush=True)

    pop = ncbi.publication_counts()
    scores = {}  # (model, probe, setting, fold) -> scores
    for s, folds in settings.items():
        for k, f in enumerate(folds):
            scores[(OCCURRENCE, "baseline", s, str(k))] = occurrence_scores(f["test"])
            scores[(POPULARITY, "baseline", s, str(k))] = popularity_scores(f["test"], pop)

    for name in args.models or registry.names():
        start = time.time()
        emb = registry.load(name)
        raw, X = emb.to_numpy(), reduce(emb.to_numpy())
        idx = {g: i for i, g in enumerate(emb.index)}
        for probe in PROBES[task]:
            for s, folds in settings.items():
                if probe in ("additive", "svc") and s not in ("standard", "matched0", "temporal"):
                    continue
                for k, f in enumerate(folds):
                    if probe == "svc":
                        out = svc_scores(raw, idx, f)
                    else:
                        out = fit_score(X, idx, f["train"], f["y_train"], {"t": f["test"]}, probe)
                        out = out["t"]
                    scores[(name, probe, s, str(k))] = out
        print(f"  {task} {name} ({time.time() - start:.0f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / f"scores_{task}.npz", **{"|".join(k): v for k, v in scores.items()}
    )
    pd.to_pickle(settings, OUT_DIR / f"settings_{task}.pkl")


def fold_mean_auroc(scores, settings, models, probe, setting, weights=None) -> pd.Series:
    """AUROC averaged over folds; `weights` = one bootstrap weight vector per fold."""
    tables = []
    for k, f in enumerate(settings[setting]):
        w = None if weights is None else weights[k]
        fold = {(m, probe, setting): scores[(m, probe, setting, str(k))] for m in models}
        tables.append(auroc_table(fold, f["y_test"], models, probe, setting, w))
    return pd.concat(tables, axis=1).mean(axis=1)


def analyse(task: str, reps: int) -> tuple:
    warnings.filterwarnings("ignore", message="Only one class is present")
    saved = np.load(OUT_DIR / f"scores_{task}.npz")
    scores = {tuple(k.split("|")): saved[k] for k in saved.files}
    settings = pd.read_pickle(OUT_DIR / f"settings_{task}.pkl")
    keys = sorted({(m, p, s) for (m, p, s, _) in scores})
    auroc = pd.DataFrame(
        [
            {
                "task": task,
                "model": m,
                "family": registry.FAMILY.get(m, "baseline"),
                "probe": p,
                "setting": s,
                "kind": s.rstrip("0123456789"),
                "auroc": fold_mean_auroc(scores, settings, [m], p, s).iloc[0],
            }
            for (m, p, s) in keys
        ]
    )
    auroc.to_csv(OUT_DIR / f"auroc_{task}.tsv", sep="\t", index=False, float_format="%.4f")

    reported = pd.read_csv(ZHONG_REPO / f"paired_gene_{task}_concat_outerloop_avgs.tsv", sep="\t")
    reported = reported.set_index("embedding")["outer_AUC"]

    def weights(setting):
        # Positives are few: a replicate can leave a fold with one class (NaN, ignored below).
        return [gene_bootstrap_weights(f["test"], reps, seed=1) for f in settings[setting]]

    rows, ranks = [], {}
    for probe in [p for p in ("svc", "pair") if p in PROBES[task]]:
        models = sorted(m for (m, p, s) in keys if p == probe and s == "standard")
        std = fold_mean_auroc(scores, settings, models, probe, "standard")
        w_std = weights("standard")
        std_r = [
            fold_mean_auroc(scores, settings, models, probe, "standard", [w[r] for w in w_std])
            for r in range(reps)
        ]
        rows.append(
            {
                "task": task,
                "probe": probe,
                "setting": "zhong_reported",
                # only models Zhong et al. benchmarked (the recent ones have no reported value)
                "tau": kendalltau(std, reported.reindex(models), nan_policy="omit").statistic,
            }
        )
        targets = sorted({s for (m, p, s) in keys if p == probe and s != "standard"})
        for target in targets:
            other = fold_mean_auroc(scores, settings, models, probe, target)
            w_t = weights(target)
            other_r = [
                fold_mean_auroc(scores, settings, models, probe, target, [w[r] for w in w_t])
                for r in range(reps)
            ]
            boot = [kendalltau(std_r[r], other_r[r]).statistic for r in range(reps)]
            noise = [kendalltau(other, o).statistic for o in other_r]  # controlled side
            tau = kendalltau(std, other).statistic
            rows.append(
                {
                    "task": task,
                    "probe": probe,
                    "setting": target,
                    "tau": tau,
                    "tau_lo": np.nanquantile(boot, 0.025),
                    "tau_hi": np.nanquantile(boot, 0.975),
                    **summary(
                        tau,
                        noise,
                        [o[models].to_numpy() for o in other_r],
                        (
                            std[models].to_numpy(),
                            [s[models].to_numpy() for s in std_r],
                            other[models].to_numpy(),
                        ),
                    ),
                }
            )
        table = pd.DataFrame(
            {
                "family": std.index.map(registry.FAMILY),
                "auroc_reported": reported.reindex(models),
                "standard": std,
            }
        )
        for target in targets:
            table[target] = fold_mean_auroc(scores, settings, models, probe, target)
        for col in ["standard", *targets]:
            table[f"rank_{col}"] = table[col].rank(ascending=False).astype(int)
        ranks[probe] = table.sort_values("rank_standard")
        ranks[probe].to_csv(OUT_DIR / f"ranks_{task}_{probe}.tsv", sep="\t", float_format="%.4f")
    return pd.DataFrame(rows), auroc, ranks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--seeds", type=int, default=3, help="degree-matched negative draws")
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    parser.add_argument("--reps", type=int, default=N_BOOT, help="gene bootstrap replicates")
    parser.add_argument("--from-saved", action="store_true", help="rerun the analysis only")
    args = parser.parse_args()

    pd.set_option("display.width", 220)
    taus = []
    for task in args.tasks:
        if not args.from_saved:
            run(task, args)
        tau, auroc, ranks = analyse(task, args.reps)
        taus.append(tau)
        print(f"\n{task}: mean AUROC by probe, family and setting")
        print(
            auroc.groupby(["probe", "family", "kind"])["auroc"]
            .mean()
            .unstack("kind")
            .round(3)
            .to_string()
        )
        for probe, table in ranks.items():
            print(f"\n{task}: ranks, {probe}")
            print(table.round(3).to_string())
    taus = pd.concat(taus, ignore_index=True)
    taus.to_csv(OUT_DIR / "tau.tsv", sep="\t", index=False, float_format="%.3f")
    print("\nKendall tau vs standard ranking:")
    print(taus.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
