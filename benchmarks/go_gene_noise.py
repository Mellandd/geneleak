"""GO ranking change against noise from resampling both terms and genes.

go_pooled.py compares the change of ranking (standard vs temporal-pub) with the noise of
resampling terms only. Positives within a term are few in the clean test, so resampling them too
is a stricter check. This script stores, for every positive, its win rate (share of the term's
negatives it outscores; the term's AUROC is their mean) in the standard and the temporal-pub
settings of go_ladder.py, for every aspect, and runs a two-level bootstrap pooled over aspects:
terms with replacement, then positives with replacement within each term (negatives are kept).

  tau        Kendall tau between the standard and temporal-pub rankings, CI from the bootstrap
  noise      tau between the temporal-pub ranking and its own bootstrap replicates

    uv run --extra probes python benchmarks/go_gene_noise.py
    uv run --extra probes python benchmarks/go_gene_noise.py --from-saved
"""

import argparse
import time

import numpy as np
import pandas as pd
from go_ladder import OUT_DIR, build_context, build_cutoff
from scipy.stats import kendalltau
from temporal_dose_response import win_rates

from geneleak import models as registry
from geneleak.noise import N_BOOT, summary
from geneleak.probes import folds, out_of_fold_scores, reduce
from geneleak.sources import goa


def compute(args, aspect: str) -> pd.DataFrame:
    releases = {r.number: r for r in goa.list_releases()}
    ctx = build_context(releases[args.current], aspect)
    cuts = {c: build_cutoff(ctx, releases[c], args) for c in args.cutoffs}
    union = sorted({t for cut in cuts.values() for t in cut["terms"]["go_id"]})
    column = {t: i for i, t in enumerate(union)}
    y_now = ctx.matrix(ctx.exp_now, union).astype(np.float32)
    neg_now = ~ctx.matrix(ctx.any_now, union)
    splits = folds(len(ctx.universe))

    rows = []
    for name in args.models or registry.names():
        start = time.time()
        X = reduce(registry.load(name).loc[ctx.universe].to_numpy())
        for probe in args.probes:
            now = out_of_fold_scores(X, y_now, splits, probe)
            for c, cut in cuts.items():
                terms = cut["terms"]["go_id"].tolist()
                cols = [column[t] for t in terms]
                neg = neg_now[:, cols]
                then = out_of_fold_scores(X, cut["pos_then"].astype(np.float32), splits, probe)
                settings = {
                    "standard": (win_rates(now[:, cols], neg), y_now[:, cols] > 0),
                    "clean": (win_rates(then, neg), cut["post"]),
                }
                for setting, (win, pos) in settings.items():
                    for j, term in enumerate(terms):
                        g = np.flatnonzero(pos[:, j])
                        rows.append(
                            pd.DataFrame(
                                {
                                    "aspect": aspect,
                                    "cutoff": c,
                                    "probe": probe,
                                    "model": name,
                                    "setting": setting,
                                    "term": term,
                                    "gene": g,
                                    "w": win[g, j].astype(np.float32),
                                }
                            )
                        )
        print(f"  {aspect} {name} ({time.time() - start:.0f}s)", flush=True)
    return pd.concat(rows, ignore_index=True)


def term_blocks(df: pd.DataFrame, models: list[str]) -> list[np.ndarray]:
    """One genes x models array of win rates per term."""
    wide = df.pivot_table(index=["term", "gene"], columns="model", values="w")[models]
    return [g.to_numpy() for _, g in wide.groupby(level="term")]


def means(blocks, rng=None) -> np.ndarray:
    """Model means over terms of the per-term AUROC; with `rng`, a two-level resample."""
    if rng is None:
        return np.mean([b.mean(axis=0) for b in blocks], axis=0)
    picked = rng.integers(0, len(blocks), len(blocks))
    out = []
    for i in picked:
        b = blocks[i]
        out.append(b[rng.integers(0, len(b), len(b))].mean(axis=0))
    return np.mean(out, axis=0)


def analyse(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    models = sorted(data["model"].unique())
    for (cutoff, probe), df in data.groupby(["cutoff", "probe"]):
        # Pool aspects: a term is identified by its GO ID, which is unique across aspects.
        std = term_blocks(df[df["setting"] == "standard"], models)
        clean = term_blocks(df[df["setting"] == "clean"], models)
        s_full, c_full = means(std), means(clean)
        rng = np.random.default_rng(0)
        boot, noise, reps, s_reps = [], [], [], []
        for _ in range(N_BOOT):
            s_r, c_r = means(std, rng), means(clean, rng)
            boot.append(kendalltau(s_r, c_r).statistic)
            noise.append(kendalltau(c_full, c_r).statistic)
            reps.append(c_r)
            s_reps.append(s_r)
        rows.append(
            {
                "cutoff": cutoff,
                "probe": probe,
                "n_terms": len(clean),
                "tau": kendalltau(s_full, c_full).statistic,
                "tau_lo": np.quantile(boot, 0.025),
                "tau_hi": np.quantile(boot, 0.975),
                **summary(
                    kendalltau(s_full, c_full).statistic, noise, reps, (s_full, s_reps, c_full)
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", type=int, default=237)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[204, 214, 221])
    parser.add_argument("--probes", nargs="+", default=["ridge", "knn"])
    parser.add_argument("--aspects", nargs="+", default=["P", "F", "C"])
    parser.add_argument("--min-pos", type=int, default=20)
    parser.add_argument("--max-pos", type=int, default=1000)
    parser.add_argument("--min-post", type=int, default=5)
    parser.add_argument("--models", nargs="*", help="subset of methods (default: all 38)")
    parser.add_argument("--from-saved", action="store_true", help="only rerun the analysis")
    args = parser.parse_args()

    path = OUT_DIR / "gene_noise_winrates.parquet"
    if not args.from_saved:
        data = pd.concat([compute(args, a) for a in args.aspects], ignore_index=True)
        data.to_parquet(path, index=False)
    table = analyse(pd.read_parquet(path))
    table.to_csv(OUT_DIR / "gene_noise_tau.tsv", sep="\t", index=False, float_format="%.3f")
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
