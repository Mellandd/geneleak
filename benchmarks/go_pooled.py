"""GO ladder pooled over Biological Process, Molecular Function and Cellular Component.

With Biological Process alone the clean test (temporal-pub) is small, and resampling its terms
moves the ranking of models almost as much as removing the leakage does. This script pools the
per-term AUROCs that go_ladder.py writes for each aspect (same cutoffs, probes and models) and
asks, per cutoff and probe, whether the reordering survives a larger test:

  tau           Kendall tau between the standard ranking and a rung, with a bootstrap over terms
  null/matched  mean tau of the 20 random and popularity-matched subsets (min and max)
  noise         tau between the temporal-pub ranking and itself on bootstrap resamples of its
                terms: how much the clean ranking moves by chance alone

    uv run --extra probes python benchmarks/go_ladder.py --aspect F --probes ridge knn
    uv run --extra probes python benchmarks/go_ladder.py --aspect C --probes ridge knn
    uv run python benchmarks/go_pooled.py
"""

import argparse

import numpy as np
import pandas as pd
from go_ladder import NULL_REPS, OUT_DIR, POPULARITY
from scipy.stats import kendalltau

from geneleak import models as registry
from geneleak.metrics import rank_agreement

N_BOOT = 1000


def load(aspects: list[str], cutoff: int, probe: str) -> pd.DataFrame | None:
    """Per-term AUROC (rows = terms of every aspect) without the popularity baseline."""
    frames = []
    for aspect in aspects:
        path = OUT_DIR / f"{aspect}_{cutoff}_{probe}" / "per_term_auroc.tsv"
        if not path.exists():
            return None
        df = pd.read_csv(path, sep="\t", header=[0, 1], index_col=0)
        frames.append(df.drop(columns=POPULARITY, level="model"))
    return pd.concat(frames)


def noise(per_term: pd.DataFrame, rung: str, seed: int = 0) -> np.ndarray:
    """Tau between a rung's ranking and its own ranking on bootstrap resamples of terms."""
    ref = per_term[rung].mean()
    rng = np.random.default_rng(seed)
    n = len(per_term)
    return np.array(
        [
            kendalltau(ref, per_term[rung].iloc[rng.integers(0, n, n)].mean()).statistic
            for _ in range(N_BOOT)
        ]
    )


def null_tau(per_term: pd.DataFrame, name: str) -> list[float]:
    cols = [f"{name}-{k}" for k in range(NULL_REPS)]
    kept = per_term[cols[0]].notna().all(axis=1)
    return [rank_agreement(per_term[kept], "standard", c, n_boot=0)["tau"] for c in cols]


def summarise(per_term: pd.DataFrame) -> dict:
    out = {"n_terms": len(per_term)}
    for rung in ("temporal-ann", "temporal-pub"):
        r = rank_agreement(per_term, "standard", rung, n_boot=N_BOOT)
        key = rung.split("-")[1]
        out |= {f"tau_{key}": r["tau"], f"tau_{key}_lo": r["tau_lo"], f"tau_{key}_hi": r["tau_hi"]}
    for name in ("null", "matched"):
        taus = null_tau(per_term, name)
        out |= {f"{name}_mean": np.mean(taus), f"{name}_min": np.min(taus)}
    nz = noise(per_term, "temporal-pub")
    out |= {"noise_median": np.median(nz), "noise_q05": np.quantile(nz, 0.05)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[204, 214, 221])
    parser.add_argument("--probes", nargs="+", default=["ridge", "knn"])
    args = parser.parse_args()

    scopes = {"P": ["P"], "F": ["F"], "C": ["C"], "P+F+C": ["P", "F", "C"]}
    rows, shifts = [], []
    for cutoff in args.cutoffs:
        for probe in args.probes:
            for scope, aspects in scopes.items():
                per_term = load(aspects, cutoff, probe)
                if per_term is None:
                    continue
                rows.append(
                    {"cutoff": cutoff, "probe": probe, "scope": scope} | summarise(per_term)
                )
                if scope == "P+F+C":
                    mean = per_term.mean().unstack("rung")
                    ranks = mean[["standard", "temporal-pub"]].rank(ascending=False)
                    shifts.append(
                        ranks.assign(
                            cutoff=cutoff, probe=probe, family=ranks.index.map(registry.FAMILY)
                        )
                    )

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "pooled_tau.tsv", sep="\t", index=False, float_format="%.3f")
    pd.set_option("display.width", 220)
    cols = [
        "cutoff",
        "probe",
        "scope",
        "n_terms",
        "tau_ann",
        "tau_pub",
        "tau_pub_lo",
        "tau_pub_hi",
        "null_min",
        "matched_min",
        "noise_median",
        "noise_q05",
    ]
    print(table[cols].round(3).to_string(index=False))

    if shifts:
        shifts = pd.concat(shifts).rename_axis("model").reset_index()
        shifts.to_csv(OUT_DIR / "pooled_rank_shift.tsv", sep="\t", index=False)
        fam = shifts.groupby(["cutoff", "probe", "family"])[["standard", "temporal-pub"]].mean()
        fam["gain"] = fam["standard"] - fam["temporal-pub"]
        print("\nFamily mean rank, P+F+C (gain > 0 = climbs once leakage is removed):")
        print(fam["gain"].unstack("family").round(1).to_string())


if __name__ == "__main__":
    main()
