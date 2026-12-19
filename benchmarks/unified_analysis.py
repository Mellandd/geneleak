"""One table and one figure for the six audited benchmarks, under the same noise criterion.

Every benchmark script compares the ranking of the 43 embeddings under the usual evaluation
with the ranking under each controlled one (Kendall tau) and tests the change against the
agreement expected between two noisy rankings, one with a usual-side and one with a
controlled-side bootstrap error (geneleak.noise, two-sample null: terms or tasks, then genes, drawn
with replacement; 1000 replicates; one-sided p). Two bounds are kept as sensitivity checks: both
errors of controlled size (replicate pairs, conservative) and the earlier criterion (controlled
ranking against its own replicates, anti-conservative).
This script gathers those tests, adjusts the p-values for multiple comparisons
(Benjamini-Hochberg over every test), assigns each test an outcome by a fixed rule and relates,
per benchmark, the strength of its best label-free shortcut to how much its conclusions move.

  shortcut strength  highest AUROC of a baseline that ignores biology (gene popularity, number
                     of annotations, or number of test pairs a gene appears in), taken in its
                     direct direction; for the Geneformer tasks, mean over the six tasks
  change             1 - tau between the usual and the main controlled ranking
  reproducibility    null median: tau between two independent controlled replicates
  above chance       share of models whose controlled AUROC exceeds 0.5 in 97.5% of replicates

Outcome rule, applied to every test:
  reordered      q < 0.05 (two-sample null, Benjamini-Hochberg over all tests)
  dissolved      not reordered and fewer than half of the models are above chance
  stable         not reordered, models above chance, reproducibility >= 0.8 and no sign of a
                 change (uncorrected p >= 0.05)
  within noise   otherwise (a change that does not survive correction, or a controlled ranking
                 too noisy to tell whether it moved)

Sensitivity: q from the earlier criterion (tau of the controlled ranking with its own replicates),
rho with per-query-gene evaluation as the main control of SL and NG, and rho with the shortcut
taken in either direction (max(AUROC, 1 - AUROC)).

Inputs are the tau tables of go_gene_noise.py, ggi_ranking.py, genetic_interactions.py,
query_gene_eval.py, omim_benchmark.py and geneformer_tasks.py.

    uv run --extra figures python benchmarks/unified_analysis.py
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from geneleak import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "unified"
COLUMNS = [
    "tau",
    "tau_lo",
    "tau_hi",
    "noise_median",
    "noise_q05",
    "p_noise",
    "n_boot",
    "null_median",
    "null_q05",
    "p_pairs",
    "n_pairs",
    "above_chance",
    "two_median",
    "two_q05",
    "p_two",
]
REPRODUCIBLE = 0.8
GO_YEAR = {204: 2021, 214: 2023, 221: 2024}
# Main control of each benchmark (the one with every control applied), for the figure.
MAIN = {
    "GO": "publication-dated test (2021)",
    "GGI": "degree-matched negatives",
    "SL": "degree-matched negatives",
    "NG": "degree-matched negatives",
    "OMIM": "all controls",
    "Geneformer tasks": "all controls",
}
# Primary linear probe per benchmark for the pre-specified 6-benchmark primary family.
PRIMARY_PROBE = {
    "GO": "ridge",
    "GGI": "pair",
    "SL": "pair",
    "NG": "pair",
    "OMIM": "ridge",
    "Geneformer tasks": "logistic",
}
MAIN_PER_QUERY = MAIN | {"SL": "per-query-gene evaluation", "NG": "per-query-gene evaluation"}
CONTROL_NAMES = {
    "matched0": "degree-matched negatives",
    "temporal": "temporal split",
    "popularity": "popularity strata",
    "multifunction": "multifunctionality strata",
    "homology": "paralogue-family folds",
    "deduplicated": "duplicates removed",
    "all": "all controls",
}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name, sep="\t")


def gather() -> pd.DataFrame:
    parts = []
    go = read("go_ladder/gene_noise_tau.tsv")
    go["benchmark"] = "GO"
    go["control"] = go["cutoff"].map(lambda c: f"publication-dated test ({GO_YEAR[c]})")
    parts.append(go)

    ggi = read("ggi_ranking/tau.tsv")
    ggi["benchmark"], ggi["control"] = "GGI", "degree-matched negatives"
    parts.append(ggi)

    gi = read("genetic_interactions/tau.tsv")
    gi = gi[gi["setting"].isin(["matched0", "temporal"])].copy()
    gi["benchmark"] = gi["task"].str.upper()
    gi["control"] = gi["setting"].map(CONTROL_NAMES)
    parts.append(gi)

    qg = read("query_gene_eval/tau.tsv").rename(columns={"tau_vs_standard": "tau"})
    qg["benchmark"] = qg["task"].str.upper()
    qg["probe"] = "pair"
    qg["control"] = qg["split"].map(
        {"folds": "per-query-gene evaluation", "temporal": "per-query-gene, temporal split"}
    )
    parts.append(qg)

    for path, bench in (("omim/tau.tsv", "OMIM"), ("geneformer_tasks/tau.tsv", "Geneformer tasks")):
        t = read(path)
        t["benchmark"], t["control"] = bench, t["setting"].map(CONTROL_NAMES)
        parts.append(t)

    tests = pd.concat([p[["benchmark", "control", "probe", *COLUMNS]] for p in parts])
    return tests.reset_index(drop=True)


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(q)
    out[order] = q
    return out


def outcome(r) -> str:
    if r["q_bh"] < 0.05:
        return "reordered"
    if r["above_chance"] < 0.5:
        return "dissolved"
    if r["null_median"] >= REPRODUCIBLE and r["p_two"] >= 0.05:
        return "stable"
    return "within noise"


def shortcut_strength(either_direction: bool = False) -> pd.Series:
    """Best label-free shortcut; by default in its direct direction (more articles, more
    annotations or more test pairs = more likely positive), a rule fixed before seeing labels."""
    fold = (lambda v: np.maximum(v, 1 - v)) if either_direction else (lambda v: v)
    prof = read("leakage_profile/profile.tsv")
    shortcuts = prof[prof["statistic"].str.match(r"C[123] .*AUROC")].copy()
    shortcuts["value"] = fold(shortcuts["value"])
    best = shortcuts.groupby("benchmark")["value"].max()
    omim = read("omim/profile.tsv").set_index(read("omim/profile.tsv").columns[0])["value"]
    gf = read("geneformer_tasks/profile.tsv")
    gf_best = fold(gf[["C1 popularity AUROC", "C2 multifunctionality AUROC"]]).max(axis=1).mean()
    return pd.Series(
        {
            "GO": best["go"],
            "GGI": best["ggi"],
            "SL": best["sl"],
            "NG": best["ng"],
            "OMIM": fold(omim.filter(like="AUROC")).max(),
            "Geneformer tasks": gf_best,
        },
        name="shortcut_auroc",
    )


def figure(points: pd.DataFrame, path_stem) -> None:
    """(a) shortcut strength vs change of ranking; (b) change vs reproducibility."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, base, series = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#2a78d6"
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    dot = dict(s=40, color=series, edgecolor="#ffffff", linewidth=1.5, zorder=3)
    bench_mean = points.groupby("benchmark")[["shortcut_auroc", "change", "tau", "null_median"]]
    bench_mean = bench_mean.mean()

    a.scatter(points["shortcut_auroc"], points["change"], **dot)
    for bench, r in bench_mean.iterrows():
        top = points.loc[points["benchmark"] == bench, "change"].max()
        a.annotate(
            bench,
            (r["shortcut_auroc"], top),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=ink,
        )
    a.set_xlabel("AUROC of the best label-free shortcut", fontsize=9, color=ink)
    a.set_ylabel("Change of ranking (1 − Kendall τ)", fontsize=9, color=ink)
    a.set_xlim(0.5, 0.95)
    a.set_ylim(0, 1)
    a.set_title(
        "a  Shortcut strength and change of conclusions", loc="left", fontsize=9.5, color=ink
    )

    b.plot([0, 1], [0, 1], color=muted, lw=1, ls=(0, (4, 3)), zorder=1)
    b.text(
        0.98,
        0.47,
        "below the line:\nchange within noise",
        color=muted,
        fontsize=7.5,
        ha="right",
        va="top",
    )
    b.axhspan(0, 0.5, color="#f3f2ee", zorder=0)
    b.text(0.03, 0.03, "controlled ranking not reproducible", color=muted, fontsize=7.5)
    b.scatter(points["tau"], points["null_median"], **dot)
    # Each label sits next to one of the benchmark's points: (which point, offset, alignment).
    place = {
        "GO": ("max", (0, 7), "center"),
        "GGI": ("min", (-7, -3), "right"),
        "OMIM": ("max", (0, 7), "center"),
    }
    for bench, g in points.groupby("benchmark"):
        which, offset, ha = place.get(bench, ("max", (7, -3), "left"))
        r = g.loc[g["tau"].idxmax() if which == "max" else g["tau"].idxmin()]
        b.annotate(
            bench,
            (r["tau"], r["null_median"]),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            color=ink,
        )
    b.set_xlabel("Agreement with the usual ranking (Kendall τ)", fontsize=9, color=ink)
    b.set_ylabel(
        "Reproducibility of the controlled ranking\n(median τ between two replicates)",
        fontsize=9,
        color=ink,
    )
    b.set_xlim(-0.1, 1)
    b.set_ylim(0, 1)
    b.set_title("b  Reordered, unchanged or dissolved", loc="left", fontsize=9.5, color=ink)

    for ax in (a, b):
        ax.grid(color=grid, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(base)
        ax.tick_params(colors=muted, labelsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tests = gather()
    tests["q_bh"] = benjamini_hochberg(tests["p_two"].to_numpy())
    tests["beyond_noise"] = tests["q_bh"] < 0.05
    tests["q_bh_pairs"] = benjamini_hochberg(tests["p_pairs"].to_numpy())
    tests["q_bh_earlier"] = benjamini_hochberg(tests["p_noise"].to_numpy())
    tests["outcome"] = tests.apply(outcome, axis=1)

    # Pre-specified primary family: one main control and primary linear probe per benchmark (m = 6).
    is_primary = (tests["control"] == tests["benchmark"].map(MAIN)) & (
        tests["probe"] == tests["benchmark"].map(PRIMARY_PROBE)
    )
    tests["is_primary"] = is_primary
    tests["q_primary"] = np.nan
    tests.loc[is_primary, "q_primary"] = benjamini_hochberg(
        tests.loc[is_primary, "p_two"].to_numpy()
    )
    tests["outcome_primary"] = ""
    for idx in tests.index[is_primary]:
        r = tests.loc[idx].copy()
        r["q_bh"] = r["q_primary"]
        tests.loc[idx, "outcome_primary"] = outcome(r)

    tests.to_csv(OUT_DIR / "tests.tsv", sep="\t", index=False, float_format="%.4f")

    def per_benchmark(main: dict, strength: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, float]:
        rows = tests[tests["control"] == tests["benchmark"].map(main)].copy()
        rows["shortcut_auroc"] = rows["benchmark"].map(strength)
        rows["change"] = 1 - rows["tau"]
        cols = ["shortcut_auroc", "change", "tau", "null_median", "above_chance"]
        bench = rows.groupby("benchmark")[cols].mean()
        bench["outcome"] = rows.groupby("benchmark")["outcome"].agg(
            lambda o: o.iloc[0] if o.nunique() == 1 else "/".join(sorted(set(o)))
        )
        return rows, bench, spearmanr(bench["shortcut_auroc"], bench["change"]).statistic

    strength = shortcut_strength()
    main_rows, per_bench, rho = per_benchmark(MAIN, strength)
    main_rows.to_csv(OUT_DIR / "profile_vs_change.tsv", sep="\t", index=False, float_format="%.4f")
    per_bench.to_csv(OUT_DIR / "per_benchmark.tsv", sep="\t", float_format="%.4f")
    _, pq_bench, rho_pq = per_benchmark(MAIN_PER_QUERY, strength)
    pq_bench.to_csv(OUT_DIR / "per_benchmark_per_query.tsv", sep="\t", float_format="%.4f")
    _, both_bench, rho_both = per_benchmark(MAIN, shortcut_strength(either_direction=True))
    sens = pd.DataFrame(
        {
            "variant": [
                "main (degree-matched negatives for pairs, direct shortcut)",
                "per-query-gene evaluation for SL and NG",
                "shortcut in either direction",
            ],
            "spearman_rho": [rho, rho_pq, rho_both],
            "p": [
                spearmanr(b["shortcut_auroc"], b["change"]).pvalue
                for b in (per_bench, pq_bench, both_bench)
            ],
        }
    )
    sens.to_csv(OUT_DIR / "rho_sensitivity.tsv", sep="\t", index=False, float_format="%.4f")
    figure(main_rows, OUT_DIR / "profile_vs_change")

    pd.set_option("display.width", 220)
    print(tests.round(3).to_string(index=False))
    print(f"\n{int(tests['beyond_noise'].sum())} of {len(tests)} tests beyond noise (BH q < 0.05)")
    print(f"replicate pairs: {int((tests['q_bh_pairs'] < 0.05).sum())} of {len(tests)}")
    print(f"earlier criterion: {int((tests['q_bh_earlier'] < 0.05).sum())} of {len(tests)}")
    print(per_bench.round(3).sort_values("shortcut_auroc").to_string())
    print(pq_bench.round(3).sort_values("shortcut_auroc").to_string())
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
