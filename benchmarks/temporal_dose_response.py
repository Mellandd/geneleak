"""Temporal dose-response: how much GO prediction inflates as leaked positives enter the test.

For each cutoff and term the clean test holds the post-cutoff positives (new annotation whose
evidence was published after the cutoff, the temporal-pub rung of go_ladder.py). Each of them
gets a partner among the pre-cutoff positives (annotated after the cutoff, but backed only by
papers that already existed): the closest in gene2pubmed popularity (matched) or any (random).
A test where a fraction L of the clean positives is replaced by partners has leakage level L.

AUROC is the mean, over positives, of the share of negatives each one outscores (its win rate),
so the expected AUROC of a mixture is exactly (1 - L) * AUROC(clean) + L * AUROC(partners). The
curve is linear by construction; what carries information is its slope beta = AUROC(partners) -
AUROC(clean) per model, and how it differs between models. The script therefore stores per-gene
win rates once and derives everything from them:

  endpoints     clean and leaked AUROC per model, and beta
  decomposition beta per family, split into a difficulty part (mean beta of models that never
                read the literature: sequence and expression) and a leakage part (the excess of
                text, PPI and mixed models over it), with a two-level bootstrap (terms, then
                genes within terms)
  tolerance     the largest L whose change of ranking (Kendall tau against the clean ranking)
                stays within the noise of resampling the clean test itself

Zhong et al.'s holdout by annotation date sits at L = share of pre-cutoff positives among all
new ones.

    uv run --extra probes python benchmarks/temporal_dose_response.py
    uv run --extra probes python benchmarks/temporal_dose_response.py --from-saved
"""

import argparse
import time

import numpy as np
import pandas as pd
from go_ladder import NAMESPACES, build_context, build_cutoff
from scipy.stats import kendalltau

from geneleak import RESULTS_DIR
from geneleak import models as registry
from geneleak.probes import PROBES, folds, out_of_fold_scores, reduce
from geneleak.sources import goa

OUT_DIR = RESULTS_DIR / "dose_response"
LEVELS = np.round(np.linspace(0, 1, 21), 2)
REPS = 20
N_BOOT = 1000
BLIND = {"sequence", "expression (bulk)", "expression (single cell)"}
EXPOSED = {"text", "ppi", "mixed"}


def win_rates(scores: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Per gene and term, the share of negatives it outscores (ties count half)."""
    out = np.full(scores.shape, np.nan, dtype=np.float64)
    for j in range(scores.shape[1]):
        ref = np.sort(scores[neg[:, j], j])
        lo = np.searchsorted(ref, scores[:, j], side="left")
        hi = np.searchsorted(ref, scores[:, j], side="right")
        out[:, j] = (lo + hi) / (2 * len(ref))
    return out


def partners(cut: dict, popularity: np.ndarray, seed: int = 0) -> dict:
    """Per term, the post genes and REPS draws of a matched and a random pre partner for each.

    Matching is greedy in a random order, so each draw gives a slightly different pairing; win
    rates of partners are averaged over draws. Terms with fewer pre than post positives cannot
    be fully replaced and are dropped.
    """
    rng = np.random.default_rng(seed)
    logpop = np.log1p(popularity)
    pre_m, post_m = cut["new"] & ~cut["post"], cut["post"]
    out = {}
    for j in range(post_m.shape[1]):
        post, pre = np.flatnonzero(post_m[:, j]), np.flatnonzero(pre_m[:, j])
        if len(pre) < len(post):
            continue
        matched = np.zeros((REPS, len(post)), dtype=int)
        random = np.zeros((REPS, len(post)), dtype=int)
        for r in range(REPS):
            pool = list(rng.permutation(pre))
            for i in rng.permutation(len(post)):
                dist = np.abs(logpop[pool] - logpop[post[i]])
                matched[r, i] = pool.pop(int(np.argmin(dist)))
            random[r] = rng.choice(pre, size=len(post), replace=False)
        out[j] = {"post": post, "matched": matched, "random": random, "n_pre": len(pre)}
    return out


def compute(args) -> None:
    releases = {r.number: r for r in goa.list_releases()}
    ctx = build_context(releases[args.current], args.aspect)
    cuts = {c: build_cutoff(ctx, releases[c], args) for c in args.cutoffs}
    pairs = {c: partners(cut, ctx.popularity) for c, cut in cuts.items()}

    union = sorted({t for cut in cuts.values() for t in cut["terms"]["go_id"]})
    column = {t: i for i, t in enumerate(union)}
    y_now = ctx.matrix(ctx.exp_now, union).astype(np.float32)
    neg_now = ~ctx.matrix(ctx.any_now, union)
    splits = folds(len(ctx.universe))

    names = args.models or registry.names()
    genes, standard = [], []
    for name in names:
        start = time.time()
        X = reduce(registry.load(name).loc[ctx.universe].to_numpy())
        for probe in args.probes:
            now = out_of_fold_scores(X, y_now, splits, probe)
            for c, cut in cuts.items():
                terms = cut["terms"]["go_id"].tolist()
                cols = [column[t] for t in terms]
                neg = neg_now[:, cols]
                then = out_of_fold_scores(X, cut["pos_then"].astype(np.float32), splits, probe)
                win = win_rates(then, neg)
                win_now = win_rates(now[:, cols], neg)
                pos_now = y_now[:, cols] > 0
                for j, p in pairs[c].items():
                    genes.append(
                        pd.DataFrame(
                            {
                                "cutoff": c,
                                "probe": probe,
                                "model": name,
                                "term": terms[j],
                                "gene": p["post"],
                                "w_clean": win[p["post"], j],
                                "w_matched": win[p["matched"], j].mean(axis=0),
                                "w_random": win[p["random"], j].mean(axis=0),
                            }
                        )
                    )
                    standard.append((c, probe, name, terms[j], win_now[pos_now[:, j], j].mean()))
        print(f"  {name} ({time.time() - start:.0f}s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(genes).to_parquet(OUT_DIR / f"genes_{args.aspect}.parquet", index=False)
    pd.DataFrame(standard, columns=["cutoff", "probe", "model", "term", "auroc"]).to_csv(
        OUT_DIR / f"standard_{args.aspect}.tsv", sep="\t", index=False
    )
    l_ann = [
        {
            "cutoff": c,
            "term": cut["terms"]["go_id"].iloc[j],
            "n_post": len(p["post"]),
            "n_pre": p["n_pre"],
        }
        for c, cut in cuts.items()
        for j, p in pairs[c].items()
    ]
    pd.DataFrame(l_ann).to_csv(OUT_DIR / f"terms_{args.aspect}.tsv", sep="\t", index=False)


class Setting:
    """Per-gene win rates of one (cutoff, probe) as models x genes arrays, genes grouped by term."""

    def __init__(self, df: pd.DataFrame):
        self.models = sorted(df["model"].unique())
        values = ["w_clean", "w_matched", "w_random"]
        wide = df.pivot_table(index=["term", "gene"], columns="model", values=values, sort=True)
        self.clean = wide["w_clean"][self.models].to_numpy().T
        self.matched = wide["w_matched"][self.models].to_numpy().T
        self.random = wide["w_random"][self.models].to_numpy().T
        terms = wide.index.get_level_values("term").to_numpy()
        self.term_names, self.term_of = np.unique(terms, return_inverse=True)
        self.members = [np.flatnonzero(self.term_of == t) for t in range(len(self.term_names))]
        self.family = np.array([registry.FAMILY[m] for m in self.models])

    def auroc(self, w: np.ndarray, idx: list[np.ndarray] | None = None) -> np.ndarray:
        """Per-model AUROC averaged over terms; idx = genes per (resampled) term."""
        idx = idx if idx is not None else self.members
        return np.mean([w[:, i].mean(axis=1) for i in idx], axis=0)

    def resample(self, rng) -> list[np.ndarray]:
        """Two-level bootstrap: terms with replacement, then genes within each term."""
        chosen = rng.integers(0, len(self.members), len(self.members))
        return [rng.choice(self.members[t], size=len(self.members[t])) for t in chosen]


def tau(a, b) -> float:
    return kendalltau(a, b).statistic


def analyse(aspect: str, seed: int = 0) -> None:
    genes = pd.read_parquet(OUT_DIR / f"genes_{aspect}.parquet")
    std = pd.read_csv(OUT_DIR / f"standard_{aspect}.tsv", sep="\t")
    terms = pd.read_csv(OUT_DIR / f"terms_{aspect}.tsv", sep="\t")
    rng = np.random.default_rng(seed)
    endpoints, decomposition, tolerance, curves = [], [], [], []

    for (c, probe), df in genes.groupby(["cutoff", "probe"]):
        s = Setting(df)
        reference = std[(std["cutoff"] == c) & (std["probe"] == probe)]
        a_std = reference.groupby("model")["auroc"].mean().reindex(s.models).to_numpy()
        a0, a1, a1r = s.auroc(s.clean), s.auroc(s.matched), s.auroc(s.random)
        t = terms[terms["cutoff"] == c]
        l_zhong = (t["n_pre"] / (t["n_pre"] + t["n_post"])).mean()

        # Bootstrap: per-model beta, family split, and the noise of the clean ranking.
        betas, noise = [], []
        for _ in range(N_BOOT):
            idx = s.resample(rng)
            b0 = s.auroc(s.clean, idx)
            betas.append(s.auroc(s.matched, idx) - b0)
            noise.append(tau(b0, a0))
        betas, noise = np.array(betas), np.array(noise)
        floor = np.quantile(noise, 0.05)

        endpoints.append(
            pd.DataFrame(
                {
                    "cutoff": c,
                    "probe": probe,
                    "model": s.models,
                    "family": s.family,
                    "auroc_standard": a_std,
                    "auroc_clean": a0,
                    "auroc_leaked": a1,
                    "beta": a1 - a0,
                    "beta_lo": np.quantile(betas, 0.025, axis=0),
                    "beta_hi": np.quantile(betas, 0.975, axis=0),
                    "beta_random": a1r - a0,
                }
            )
        )

        blind = np.isin(s.family, list(BLIND))
        difficulty = betas[:, blind].mean(axis=1)
        groups = {f: s.family == f for f in np.unique(s.family)}
        groups["literature-exposed (text, ppi, mixed)"] = np.isin(s.family, list(EXPOSED))
        for f, mask in groups.items():
            beta_f = betas[:, mask].mean(axis=1)
            leak = beta_f - difficulty
            decomposition.append(
                {
                    "cutoff": c,
                    "probe": probe,
                    "family": f,
                    "n_models": int(mask.sum()),
                    "beta": (a1 - a0)[mask].mean(),
                    "beta_lo": np.quantile(beta_f, 0.025),
                    "beta_hi": np.quantile(beta_f, 0.975),
                    "difficulty": (a1 - a0)[blind].mean(),
                    "difficulty_lo": np.quantile(difficulty, 0.025),
                    "difficulty_hi": np.quantile(difficulty, 0.975),
                    "leakage": (a1 - a0)[mask].mean() - (a1 - a0)[blind].mean(),
                    "leakage_lo": np.quantile(leak, 0.025),
                    "leakage_hi": np.quantile(leak, 0.975),
                    "p_leakage_le_0": (leak <= 0).mean(),
                }
            )

        tau_clean = np.array([tau((1 - L) * a0 + L * a1, a0) for L in LEVELS])
        tau_std = np.array([tau((1 - L) * a0 + L * a1, a_std) for L in LEVELS])
        within = LEVELS[tau_clean >= floor]
        # Largest L before the ranking first leaves the noise band.
        first_out = np.flatnonzero(tau_clean < floor)
        l_star = LEVELS[first_out[0] - 1] if len(first_out) else 1.0
        tolerance.append(
            {
                "cutoff": c,
                "probe": probe,
                "n_terms": len(s.members),
                "n_genes": len(s.term_of),
                "noise_tau_median": np.median(noise),
                "noise_tau_q05": floor,
                "L_star": l_star,
                "L_within_noise_max": within.max() if len(within) else np.nan,
                "L_zhong_holdout": l_zhong,
                "tau_clean_at_zhong": np.interp(l_zhong, LEVELS, tau_clean),
                "inflation_at_zhong": l_zhong * (a1 - a0).mean(),
                "inflation_standard": (a_std - a0).mean(),
            }
        )
        curves.append(
            pd.DataFrame(
                {
                    "cutoff": c,
                    "probe": probe,
                    "L": LEVELS,
                    "inflation": LEVELS * (a1 - a0).mean(),
                    "tau_vs_clean": tau_clean,
                    "tau_vs_standard": tau_std,
                    "noise_tau_q05": floor,
                }
            )
        )

    def save(frames, name):
        out = pd.concat(frames) if isinstance(frames[0], pd.DataFrame) else pd.DataFrame(frames)
        out.to_csv(OUT_DIR / f"{name}_{aspect}.tsv", sep="\t", index=False, float_format="%.4f")
        return out

    save(endpoints, "endpoints")
    dec = save(decomposition, "decomposition")
    tol = save(tolerance, "tolerance")
    save(curves, "curves")

    pd.set_option("display.width", 220)
    print("\nInflation at L = 1 (beta) split into difficulty and leakage, per family:")
    show = dec.set_index(["cutoff", "probe", "family"])
    print(show[["beta", "difficulty", "leakage", "leakage_lo", "leakage_hi"]].round(3).to_string())
    print("\nTolerance (tau against the clean ranking vs resampling noise):")
    print(tol.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", type=int, default=237)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[204, 214, 221])
    parser.add_argument("--probes", nargs="+", default=["ridge", "knn"], choices=list(PROBES))
    parser.add_argument("--aspect", default="P", choices=list(NAMESPACES))
    parser.add_argument("--min-pos", type=int, default=20)
    parser.add_argument("--max-pos", type=int, default=1000)
    parser.add_argument("--min-post", type=int, default=5)
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    parser.add_argument("--from-saved", action="store_true", help="only rerun the analysis")
    args = parser.parse_args()
    if not args.from_saved:
        compute(args)
    analyse(args.aspect)


if __name__ == "__main__":
    main()
