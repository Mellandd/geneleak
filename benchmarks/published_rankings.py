"""Agreement with the rankings Zhong et al. published, and their own temporal holdout.

Two questions, answered from saved results (no models are refitted):

1. Does our usual evaluation reproduce the published ranking? For each benchmark, Kendall tau
   between the mean AUROC per model that Zhong et al. published (their repository,
   results/tsvs) and ours, under the usual evaluation and under the controlled one. The
   reference is the noise of their own benchmark: tau between their ranking and the ranking
   after resampling their terms (5 % quantile).

     GO    their 56 BP terms (single_gene_go_AUROC.tsv) vs our GO ladder (BP, 3 cutoffs)
     OMIM  their 103 DO terms (single_gene_omim_AUROC.tsv) vs our rebuilt OMIM task
     SL/NG copied from results/genetic_interactions/tau.tsv (their pair splits and SVM)

2. Is the ranking stable on their own temporal holdout? Zhong et al. train once per GO term
   and test on held-out genes annotated before March 2024 ("pre2024") and on genes annotated
   after it ("post2024"), 19 terms. They report the ranking as stable; here the tau between
   both columns is compared with the noise of resampling the 19 terms (earlier criterion) and
   with the two-sample null of geneleak.noise (independent term draws for each column).

    uv run python benchmarks/published_rankings.py
"""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from geneleak import RAW_DIR, RESULTS_DIR
from geneleak.noise import replicate_pair_taus, two_sample_taus
from geneleak.sources import zhong

ZHONG_REPO = RAW_DIR / "zhong_repo"
OUT_DIR = RESULTS_DIR / "published"
N_BOOT = 2000


def published(name: str) -> pd.DataFrame:
    """Models x terms AUROC table from Zhong et al.'s repository."""
    return pd.read_csv(ZHONG_REPO / f"single_gene_{name}_AUROC.tsv", sep="\t", index_col=0)


def tau(a: pd.Series, b: pd.Series) -> float:
    common = a.index.intersection(b.index)
    return kendalltau(a[common], b[common]).statistic


def term_noise(table: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Tau between the ranking and the ranking on resampled terms."""
    full = table.mean(axis=1)
    n = table.shape[1]
    return np.array(
        [
            kendalltau(full, table.iloc[:, rng.integers(0, n, n)].mean(axis=1)).statistic
            for _ in range(N_BOOT)
        ]
    )


def agreement(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    sources = {
        "GO": (
            published("go"),
            {
                (f"BP {cutoff}", probe): RESULTS_DIR
                / "go_ladder"
                / f"P_{cutoff}_{probe}"
                / "summary_auroc.tsv"
                for cutoff in (204, 214, 221)
                for probe in ("ridge", "logistic", "knn")
            },
            {
                "usual": "standard",
                "controlled (publication date)": "temporal-pub",
                "controlled (all)": "all",
            },
        ),
        "OMIM": (
            published("omim"),
            {
                ("", probe): RESULTS_DIR / "omim" / f"summary_{probe}.tsv"
                for probe in ("ridge", "knn")
            },
            {"usual": "standard", "controlled (all)": "all"},
        ),
    }
    for bench, (pub, files, settings) in sources.items():
        ref = pub.mean(axis=1)
        noise = term_noise(pub, rng)
        for (variant, probe), path in files.items():
            if not path.exists():
                continue
            ours = pd.read_csv(path, sep="\t", index_col=0)
            for label, column in settings.items():
                rows.append(
                    {
                        "benchmark": bench,
                        "variant": variant,
                        "probe": probe,
                        "evaluation": label,
                        "tau_vs_published": tau(ours[column], ref),
                        "noise_median": np.median(noise),
                        "noise_q05": np.quantile(noise, 0.05),
                    }
                )
    pairs = pd.read_csv(RESULTS_DIR / "genetic_interactions" / "tau.tsv", sep="\t")
    pairs = pairs[pairs["setting"] == "zhong_reported"]
    for _, r in pairs.iterrows():
        rows.append(
            {
                "benchmark": r["task"].upper(),
                "variant": "",
                "probe": r["probe"],
                "evaluation": "usual",
                "tau_vs_published": r["tau"],
            }
        )
    return pd.DataFrame(rows)


def temporal_holdout(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    pre = published("go_pre2024")
    post = published("go_post2024").reindex(index=pre.index, columns=pre.columns)
    assert not pre.isna().any().any() and not post.isna().any().any()
    n = pre.shape[1]
    observed = kendalltau(pre.mean(axis=1), post.mean(axis=1)).statistic
    noise = term_noise(pre, rng)
    boot = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boot.append(
            kendalltau(pre.iloc[:, idx].mean(axis=1), post.iloc[:, idx].mean(axis=1)).statistic
        )
    # Two-sample null of geneleak.noise: independent term draws for each column
    reps = {
        name: [t.iloc[:, rng.integers(0, n, n)].mean(axis=1).to_numpy() for _ in range(N_BOOT)]
        for name, t in (("pre", pre), ("post", post))
    }
    two = two_sample_taus(post.mean(axis=1), reps["post"], pre.mean(axis=1), reps["pre"])
    pairs = replicate_pair_taus(reps["post"])
    summary = pd.DataFrame(
        [
            {
                "n_terms": n,
                "n_models": len(pre),
                "tau": observed,
                "tau_lo": np.quantile(boot, 0.025),
                "tau_hi": np.quantile(boot, 0.975),
                "noise_median": np.median(noise),
                "noise_q05": np.quantile(noise, 0.05),
                "p_noise": (np.sum(noise <= observed) + 1) / (N_BOOT + 1),
                "two_median": np.median(two),
                "two_q05": np.quantile(two, 0.05),
                "p_two": (np.sum(two <= observed) + 1) / (len(two) + 1),
                "pairs_median": np.median(pairs),
                "p_pairs": (np.sum(pairs <= observed) + 1) / (len(pairs) + 1),
            }
        ]
    )
    models = pd.DataFrame({"pre2024": pre.mean(axis=1), "post2024": post.mean(axis=1)})
    models["change"] = models["post2024"] - models["pre2024"]
    models["family"] = pd.Series(zhong.FAMILY).reindex(models.index)
    models["rank_pre2024"] = models["pre2024"].rank(ascending=False).astype(int)
    models["rank_post2024"] = models["post2024"].rank(ascending=False).astype(int)
    models = models.sort_values("rank_pre2024")
    return summary, models


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    agree = agreement(rng)
    agree.to_csv(OUT_DIR / "agreement.tsv", sep="\t", index=False, float_format="%.3f")
    print("Kendall tau with the published ranking:")
    print(agree.to_string(index=False, float_format="%.3f"))

    summary, models = temporal_holdout(rng)
    summary.to_csv(
        OUT_DIR / "zhong_temporal_holdout_tau.tsv", sep="\t", index=False, float_format="%.4f"
    )
    models.to_csv(OUT_DIR / "zhong_temporal_holdout_models.tsv", sep="\t", float_format="%.4f")
    print("\nZhong et al.'s own holdout, genes annotated before vs after March 2024:")
    print(summary.to_string(index=False, float_format="%.3f"))
    print(
        models.groupby("family")[["pre2024", "post2024", "change"]]
        .mean()
        .sort_values("change")
        .round(3)
    )
    print(models.head(12).round(3).to_string())


if __name__ == "__main__":
    main()
