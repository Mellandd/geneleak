"""Gene classification tasks of Geneformer with the 38 Zhong et al. embeddings, with and without
their leaks and shortcuts.

Theodoris et al. (2023) released six binary gene sets (dosage-sensitive vs insensitive TFs,
bivalent vs non-methylated and vs Lys4-only promoters, long vs short range TFs, NOTCH1 network
central vs peripheral genes, NOTCH1 targets vs non-targets). GenePT, GeneCompass, scEval and the
IBM gene benchmark reuse them with random cross-validation over genes. The lists are read from
the Genecorpus-30M pickles with an unpickler that refuses every global (they are plain dicts of
lists of Ensembl IDs).

Settings (5 folds, genes with all 38 embeddings):
  standard     random folds over the lists as released, duplicates included (a gene listed twice
               can sit on both sides of a fold)
  deduplicated each gene once; genes listed in both classes dropped (B7)
  popularity   deduplicated, AUROC within gene2pubmed popularity quintiles (C1)
  homology     deduplicated, folds that keep paralogue families together (B2)
  all          homology folds, AUROC within popularity quintiles

Probes: L2 logistic regression and kNN on 256 PCs (geneleak.probes). Baselines rank genes by
articles (C1) and by number of experimental GO BP terms (C2). The ranking uses the mean AUROC
over the six tasks. Noise follows geneleak.noise: tasks with replacement, then genes (both
classes, the lists are short) within each task; tau of a control is compared with the noise of
the controlled ranking itself.

    uv run --extra probes python benchmarks/geneformer_tasks.py
"""

import argparse
import io
import pickle
import time
from collections import Counter

import numpy as np
import pandas as pd
from go_ladder import load_gaf
from scipy.stats import kendalltau
from sklearn.metrics import roc_auc_score

from geneleak import RAW_DIR, RESULTS_DIR, audit
from geneleak import models as registry
from geneleak.evidence import EXPERIMENTAL
from geneleak.metrics import stratified_auc
from geneleak.noise import N_BOOT
from geneleak.noise import summary as noise_summary
from geneleak.probes import folds, out_of_fold_scores, reduce
from geneleak.sources import ensembl, goa, ncbi

TASK_DIR = RAW_DIR / "geneformer_tasks"
OUT_DIR = RESULTS_DIR / "geneformer_tasks"
TASKS = {
    "dosage sensitivity": (
        "dosage_sensitivity_TFs.pickle",
        "Dosage-sensitive TFs",
        "Dosage-insensitive TFs",
    ),
    "bivalent vs no methylation": ("bivalent_vs_no_methyl.pickle", "bivalent", "no_methylation"),
    "bivalent vs Lys4 only": ("bivalent_vs_lys4_only.pickle", "bivalent", "lys4_only"),
    "TF regulatory range": ("tf_regulatory_range.pickle", "long_range", "short_range"),
    "NOTCH1 network": ("n1_network.pickle", "n1_central", "n1_peripheral"),
    "NOTCH1 targets": ("n1_target.pickle", "n1_activated", "n1_nontarget"),
}
SETTINGS = ["standard", "deduplicated", "popularity", "homology", "all"]
POPULARITY = "POPULARITY (gene2pubmed)"
MULTIFUNCTIONALITY = "MULTIFUNCTIONALITY (GO BP terms)"


class _PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def load_task(file, pos_key, neg_key, ens2entrez, genes) -> dict:
    data = _PlainUnpickler(io.BytesIO((TASK_DIR / file).read_bytes())).load()
    pos = [ens2entrez.get(g) for g in data[pos_key]]
    neg = [ens2entrez.get(g) for g in data[neg_key]]
    pos = [g for g in pos if g in genes]
    neg = [g for g in neg if g in genes]
    both = set(pos) & set(neg)
    raw_genes = pos + neg
    y_raw = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    dedup_pos = sorted(set(pos) - both)
    dedup_neg = sorted(set(neg) - both)
    return {
        "raw": (raw_genes, y_raw),
        "dedup": (
            dedup_pos + dedup_neg,
            np.r_[np.ones(len(dedup_pos)), np.zeros(len(dedup_neg))].astype(int),
        ),
        "n_duplicates": len(raw_genes) - len(set(raw_genes)),
        "n_both_classes": len(both),
    }


def quintiles(values) -> np.ndarray:
    return pd.qcut(pd.Series(values).rank(method="first"), 5, labels=False).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probes", nargs="+", default=["logistic", "knn"])
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    parser.add_argument("--reps", type=int, default=N_BOOT, help="bootstrap replicates")
    args = parser.parse_args()

    genes = set(registry.load("ESM2").index)
    gene_info = ncbi.download_gene_info()
    ens2entrez = ncbi.ensembl_to_entrez(gene_info)
    tasks = {name: load_task(*spec, ens2entrez, genes) for name, spec in TASKS.items()}
    pop = np.log1p(ncbi.publication_counts())
    releases = {r.number: r for r in goa.list_releases()}
    gaf = load_gaf(releases[237], ncbi.symbol_to_entrez(gene_info), genes, "P")
    mf = Counter(
        dict(gaf[gaf["evidence_code"].isin(EXPERIMENTAL)].groupby("entrez")["go_id"].nunique())
    )
    paralogs = ensembl.read_paralogs(ensembl.download_paralogs())
    pairs = zip(paralogs["gene"].map(ens2entrez), paralogs["paralog"].map(ens2entrez), strict=True)
    pairs = [(a, b) for a, b in pairs if pd.notna(a) and pd.notna(b)]
    par = audit.paralog_map(pairs)

    profile, setups = [], {}
    for name, t in tasks.items():
        raw_g, raw_y = t["raw"]
        dd_g, dd_y = t["dedup"]
        Y = dd_y[:, None].astype(bool)
        pop_dd = np.array([pop.get(g, 0) for g in dd_g])
        profile.append(
            {
                "task": name,
                "n_genes": len(dd_g),
                "n_pos": int(dd_y.sum()),
                "B7 duplicated entries": t["n_duplicates"] / len(raw_g),
                "B7 genes in both classes": t["n_both_classes"],
                "B2 positives with a positive paralogue": audit.homologous_positives(Y, dd_g, par),
                "C1 popularity AUROC": roc_auc_score(dd_y, pop_dd),
                "C2 multifunctionality AUROC": roc_auc_score(dd_y, [mf[g] for g in dd_g]),
            }
        )
        setups[name] = {
            "raw": (raw_g, raw_y, folds(len(raw_g))),
            "dedup": (dd_g, dd_y, folds(len(dd_g))),
            "family": (dd_g, dd_y, folds(len(dd_g), groups=ensembl.families(pairs, dd_g))),
            "strata": quintiles(pop_dd),
            "baselines": {
                POPULARITY: pop_dd,
                MULTIFUNCTIONALITY: np.array([mf[g] for g in dd_g], float),
            },
        }
    profile = pd.DataFrame(profile)
    print(profile.round(3).to_string(index=False))

    # oof[(probe, model, task, setup)] = out-of-fold scores
    oof = {}
    for model in args.models or registry.names():
        start = time.time()
        emb = registry.load(model)
        X_all = reduce(emb.to_numpy())
        idx = {g: i for i, g in enumerate(emb.index)}
        for probe in args.probes:
            for name, s in setups.items():
                for setup in ("raw", "dedup", "family"):
                    g, y, f = s[setup]
                    X = X_all[[idx[x] for x in g]]
                    oof[(probe, model, name, setup)] = out_of_fold_scores(
                        X, y[:, None].astype(np.float32), f, probe
                    )[:, 0]
        print(f"  {model} ({time.time() - start:.0f}s)", flush=True)

    def auroc(probe, model, name, setting, sample=None):
        s = setups[name]
        if setting == "standard":
            g, y, _ = s["raw"]
            sc = oof[(probe, model, name, "raw")]
            strata = None
        else:
            g, y, _ = s["dedup"]
            sc = oof[(probe, model, name, "family" if setting in ("homology", "all") else "dedup")]
            strata = s["strata"] if setting in ("popularity", "all") else None
        if sample is not None:
            take = sample[name]["raw" if setting == "standard" else "dedup"]
            y, sc = y[take], sc[take]
            strata = None if strata is None else strata[take]
        if strata is None:
            return roc_auc_score(y, sc)
        return stratified_auc(sc, y == 1, y == 0, strata)

    def table(probe, models, setting, sample=None):
        names = list(setups) if sample is None else sample["tasks"]
        return pd.Series(
            {m: np.mean([auroc(probe, m, n, setting, sample) for n in names]) for m in models}
        )

    rng = np.random.default_rng(0)

    def resample():
        out = {"tasks": list(rng.choice(list(setups), len(setups)))}
        for name, s in setups.items():
            out[name] = {}
            for key in ("raw", "dedup"):
                y = s[key][1]
                pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                out[name][key] = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        return out

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    profile.to_csv(OUT_DIR / "profile.tsv", sep="\t", index=False, float_format="%.4f")
    taus, summaries = [], []
    models = sorted({m for (_, m, _, _) in oof})
    pd.set_option("display.width", 220)
    for probe in args.probes:
        point = {s: table(probe, models, s) for s in SETTINGS}
        samples = [resample() for _ in range(args.reps)]
        boot = {s: [table(probe, models, s, smp) for smp in samples] for s in SETTINGS}
        for s in SETTINGS[1:]:
            bt = [
                kendalltau(a, b).statistic for a, b in zip(boot["standard"], boot[s], strict=True)
            ]
            tau = kendalltau(point["standard"], point[s]).statistic
            noise = [kendalltau(point[s], b).statistic for b in boot[s]]
            taus.append(
                {
                    "probe": probe,
                    "setting": s,
                    "tau": tau,
                    "tau_lo": np.quantile(bt, 0.025),
                    "tau_hi": np.quantile(bt, 0.975),
                    **noise_summary(
                        tau,
                        noise,
                        [b[models].to_numpy() for b in boot[s]],
                        (
                            point["standard"][models].to_numpy(),
                            [b[models].to_numpy() for b in boot["standard"]],
                            point[s][models].to_numpy(),
                        ),
                    ),
                }
            )
        summary = pd.DataFrame(point)
        summary.insert(0, "family", summary.index.map(registry.FAMILY))
        for b in (POPULARITY, MULTIFUNCTIONALITY):
            summary.loc[b] = [
                "baseline",
                *[
                    np.mean(
                        [
                            roc_auc_score(setups[n]["dedup"][1], setups[n]["baselines"][b])
                            for n in setups
                        ]
                    )
                ]
                * len(SETTINGS),
            ]
        summary["probe"] = probe
        summaries.append(summary)
        print(f"\n{probe}: mean AUROC over the six tasks, by family")
        print(summary.groupby("family")[SETTINGS].mean().round(3).to_string())
        per_task = pd.DataFrame(
            {
                n: [np.mean([auroc(probe, m, n, s) for m in models]) for s in SETTINGS]
                for n in setups
            },
            index=SETTINGS,
        ).T
        print(f"\n{probe}: mean AUROC over models, by task")
        print(per_task.round(3).to_string())
    pd.concat(summaries).to_csv(OUT_DIR / "summary.tsv", sep="\t", float_format="%.4f")
    taus = pd.DataFrame(taus)
    taus.to_csv(OUT_DIR / "tau.tsv", sep="\t", index=False, float_format="%.3f")
    print("\nKendall tau vs standard ranking:")
    print(taus.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
