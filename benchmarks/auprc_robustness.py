"""Robustness check with imbalanced-class metrics (AUPRC, AUPRC lift, Hits@10, MRR).

Computes Average Precision (AUPRC) and ranking metrics directly from the saved scores of:
  - GGI (results/ggi_ranking/scores.npz)
  - SL and NG folds / matched / temporal (results/genetic_interactions/scores_{sl,ng}.npz)
  - SL and NG per-query evaluation (results/query_gene_eval/scores_{sl,ng}.npz)
  - Optionally GO 2021 BP (recomputing out-of-fold ridge and kNN scores for AUPRC)

Because prevalence differs between usual (1:10 in SL/NG) and degree-matched (1:1) evaluations,
we also report AUPRC lift = AUPRC / prevalence (1.0 = chance).

    uv run --extra probes python benchmarks/auprc_robustness.py
    uv run --extra probes python benchmarks/auprc_robustness.py --with-go
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geneleak import RESULTS_DIR  # noqa: E402
from geneleak import models as registry  # noqa: E402

OUT_DIR = RESULTS_DIR / "robustness"


def eval_ggi() -> tuple[pd.DataFrame, dict]:
    saved = np.load(RESULTS_DIR / "ggi_ranking/scores.npz")
    meta = pd.read_pickle(RESULTS_DIR / "ggi_ranking/tests.pkl")
    labels = meta["labels"]
    models = sorted(registry.names())
    rows = []
    for key in saved.files:
        m, probe, setting = key.split("|")
        if setting not in ("standard", "matched0"):
            continue
        if probe not in ("pair", "cosine", "baseline"):
            continue
        y = labels[setting]
        s = saved[key]
        prev = float(y.mean())
        ap = float(average_precision_score(y, s))
        rows.append(
            {
                "benchmark": "GGI",
                "model": m,
                "family": registry.FAMILY.get(m, "baseline"),
                "probe": probe,
                "setting": setting,
                "prevalence": prev,
                "auroc": float(roc_auc_score(y, s)),
                "auprc": ap,
                "ap_lift": ap / prev,
            }
        )
    df = pd.DataFrame(rows)
    summary = {}
    for probe in ("pair", "cosine"):
        sub = df[(df["probe"] == probe) & (df["model"].isin(models))]
        piv_auc = sub.pivot(index="model", columns="setting", values="auroc").loc[models]
        piv_ap = sub.pivot(index="model", columns="setting", values="auprc").loc[models]
        summary[f"GGI_{probe}"] = {
            "tau_auroc_std_vs_ctrl": float(
                kendalltau(piv_auc["standard"], piv_auc["matched0"]).statistic
            ),
            "tau_auprc_std_vs_ctrl": float(
                kendalltau(piv_ap["standard"], piv_ap["matched0"]).statistic
            ),
            "tau_auroc_vs_auprc_std": float(
                kendalltau(piv_auc["standard"], piv_ap["standard"]).statistic
            ),
            "tau_auroc_vs_auprc_ctrl": float(
                kendalltau(piv_auc["matched0"], piv_ap["matched0"]).statistic
            ),
        }
    return df, summary


def eval_gi(task: str) -> tuple[pd.DataFrame, dict]:
    saved = np.load(RESULTS_DIR / f"genetic_interactions/scores_{task}.npz")
    settings = pd.read_pickle(RESULTS_DIR / f"genetic_interactions/settings_{task}.pkl")
    models = sorted(registry.names())
    rows = []
    for key in saved.files:
        m, probe, setting, fold_s = key.split("|")
        if setting not in ("standard", "matched0", "temporal"):
            continue
        if probe not in ("pair", "svc", "baseline"):
            continue
        fold = int(fold_s)
        y = settings[setting][fold]["y_test"]
        s = saved[key]
        prev = float(y.mean())
        ap = float(average_precision_score(y, s))
        rows.append(
            {
                "benchmark": task.upper(),
                "model": m,
                "family": registry.FAMILY.get(m, "baseline"),
                "probe": probe,
                "setting": setting,
                "fold": fold,
                "prevalence": prev,
                "auroc": float(roc_auc_score(y, s)),
                "auprc": ap,
                "ap_lift": ap / prev,
            }
        )
    raw = pd.DataFrame(rows)
    df = (
        raw.groupby(["benchmark", "model", "family", "probe", "setting"], as_index=False)[
            ["prevalence", "auroc", "auprc", "ap_lift"]
        ]
        .mean()
    )
    summary = {}
    for probe in sorted(df["probe"].unique()):
        if probe == "baseline":
            continue
        sub = df[(df["probe"] == probe) & (df["model"].isin(models))]
        piv_auc = sub.pivot(index="model", columns="setting", values="auroc").loc[models]
        piv_ap = sub.pivot(index="model", columns="setting", values="auprc").loc[models]
        for ctrl in ("matched0", "temporal"):
            if ctrl not in piv_auc:
                continue
            summary[f"{task.upper()}_{probe}_{ctrl}"] = {
                "tau_auroc_std_vs_ctrl": float(
                    kendalltau(piv_auc["standard"], piv_auc[ctrl]).statistic
                ),
                "tau_auprc_std_vs_ctrl": float(
                    kendalltau(piv_ap["standard"], piv_ap[ctrl]).statistic
                ),
                "tau_auroc_vs_auprc_std": float(
                    kendalltau(piv_auc["standard"], piv_ap["standard"]).statistic
                ),
                "tau_auroc_vs_auprc_ctrl": float(
                    kendalltau(piv_auc[ctrl], piv_ap[ctrl]).statistic
                ),
            }
    return df, summary


def eval_per_query(task: str) -> pd.DataFrame:
    saved = np.load(RESULTS_DIR / f"query_gene_eval/scores_{task}.npz")
    labels = pd.read_pickle(RESULTS_DIR / f"query_gene_eval/labels_{task}.pkl")
    rows = []
    for key in saved.files:
        m, probe, split, q = key.split("|")
        if probe not in ("pair", "baseline"):
            continue
        y = labels[(split, q)]
        s = saved[key]
        prev = float(y.mean())
        ap = float(average_precision_score(y, s))
        order = np.argsort(-s)
        top10 = y[order[:10]].sum() / min(int(y.sum()), 10)
        first_pos = int(np.flatnonzero(y[order])[0]) + 1
        rows.append(
            {
                "task": task.upper(),
                "model": m,
                "family": registry.FAMILY.get(m, "baseline"),
                "probe": probe,
                "kind": "temporal" if split == "temporal" else "folds",
                "split": split,
                "query": q,
                "n_pos": int(y.sum()),
                "prevalence": prev,
                "auroc": float(roc_auc_score(y, s)),
                "auprc": ap,
                "ap_lift": ap / prev,
                "hits10": float(top10),
                "mrr": 1.0 / first_pos,
            }
        )
    raw = pd.DataFrame(rows)
    out = (
        raw.groupby(["task", "kind", "probe", "family", "model"])
        .apply(
            lambda g: pd.Series(
                {
                    "auroc": np.average(g["auroc"], weights=g["n_pos"]),
                    "auprc": np.average(g["auprc"], weights=g["n_pos"]),
                    "hits10": np.average(g["hits10"], weights=g["n_pos"]),
                    "mrr": np.average(g["mrr"], weights=g["n_pos"]),
                    "prevalence": np.average(g["prevalence"], weights=g["n_pos"]),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    out["ap_lift"] = out["auprc"] / out["prevalence"]
    return out


def eval_go_2021() -> tuple[pd.DataFrame, dict]:
    """Compute AUROC and AUPRC on GO 2021 BP (standard vs temporal-pub, ridge and knn)."""
    import go_ladder as gl

    from geneleak.probes import folds, out_of_fold_scores, reduce
    from geneleak.sources import goa

    class _Args:
        min_pos = 20
        max_pos = 1000
        min_post = 5

    releases = {r.number: r for r in goa.list_releases()}
    ctx = gl.build_context(releases[237], "P")
    saved_terms = pd.read_csv(gl.OUT_DIR / "terms_P_204.tsv", sep="\t")["go_id"].tolist()
    cut = gl.build_cutoff(ctx, releases[204], _Args(), terms=saved_terms)
    y_now = ctx.matrix(ctx.exp_now, saved_terms).astype(np.float32)
    neg_now = ~ctx.matrix(ctx.any_now, saved_terms)
    y_then = cut["pos_then"].astype(np.float32)
    post = cut["post"]
    sp = folds(len(ctx.universe))

    rows = []
    models = sorted(registry.names())
    # Popularity baseline
    pop = np.log1p(ctx.popularity)
    for setting, pos_m in (("standard", y_now > 0), ("temporal-pub", post)):
        aucs, aps, lifts = [], [], []
        for j in range(len(saved_terms)):
            mask = pos_m[:, j] | neg_now[:, j]
            y = pos_m[mask, j].astype(int)
            s = pop[mask]
            prev = float(y.mean())
            ap = float(average_precision_score(y, s))
            aucs.append(roc_auc_score(y, s))
            aps.append(ap)
            lifts.append(ap / prev)
        rows.append(
            {
                "benchmark": "GO-2021-BP",
                "model": "POPULARITY (gene2pubmed)",
                "family": "baseline",
                "probe": "baseline",
                "setting": setting,
                "auroc": float(np.mean(aucs)),
                "auprc": float(np.mean(aps)),
                "ap_lift": float(np.mean(lifts)),
            }
        )

    for name in models:
        t0 = time.time()
        X = reduce(registry.load(name).loc[ctx.universe].to_numpy())
        for probe in ("ridge", "knn"):
            s_now = out_of_fold_scores(X, y_now, sp, probe)
            s_then = out_of_fold_scores(X, y_then, sp, probe)
            for setting, sc, pos_m in (
                ("standard", s_now, y_now > 0),
                ("temporal-pub", s_then, post),
            ):
                aucs, aps, lifts = [], [], []
                for j in range(len(saved_terms)):
                    mask = pos_m[:, j] | neg_now[:, j]
                    y = pos_m[mask, j].astype(int)
                    sv = sc[mask, j]
                    prev = float(y.mean())
                    ap = float(average_precision_score(y, sv))
                    aucs.append(roc_auc_score(y, sv))
                    aps.append(ap)
                    lifts.append(ap / prev)
                rows.append(
                    {
                        "benchmark": "GO-2021-BP",
                        "model": name,
                        "family": registry.FAMILY[name],
                        "probe": probe,
                        "setting": setting,
                        "auroc": float(np.mean(aucs)),
                        "auprc": float(np.mean(aps)),
                        "ap_lift": float(np.mean(lifts)),
                    }
                )
        print(f"  GO AUPRC {name} ({time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    summary = {}
    for probe in ("ridge", "knn"):
        sub = df[(df["probe"] == probe) & (df["model"].isin(models))]
        piv_auc = sub.pivot(index="model", columns="setting", values="auroc").loc[models]
        piv_ap = sub.pivot(index="model", columns="setting", values="auprc").loc[models]
        summary[f"GO2021_{probe}"] = {
            "tau_auroc_std_vs_ctrl": float(
                kendalltau(piv_auc["standard"], piv_auc["temporal-pub"]).statistic
            ),
            "tau_auprc_std_vs_ctrl": float(
                kendalltau(piv_ap["standard"], piv_ap["temporal-pub"]).statistic
            ),
            "tau_auroc_vs_auprc_std": float(
                kendalltau(piv_auc["standard"], piv_ap["standard"]).statistic
            ),
            "tau_auroc_vs_auprc_ctrl": float(
                kendalltau(piv_auc["temporal-pub"], piv_ap["temporal-pub"]).statistic
            ),
        }
    return df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-go", action="store_true", help="also compute GO 2021 BP AUPRC")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ggi_df, ggi_sum = eval_ggi()
    sl_df, sl_sum = eval_gi("sl")
    ng_df, ng_sum = eval_gi("ng")
    pair_df = pd.concat([ggi_df, sl_df, ng_df], ignore_index=True)
    pair_df.to_csv(OUT_DIR / "pair_auprc.tsv", sep="\t", index=False, float_format="%.4f")

    pq_df = pd.concat([eval_per_query("sl"), eval_per_query("ng")], ignore_index=True)
    pq_df.to_csv(OUT_DIR / "per_query_auprc.tsv", sep="\t", index=False, float_format="%.4f")

    all_sum = {**ggi_sum, **sl_sum, **ng_sum}
    if args.with_go:
        go_df, go_sum = eval_go_2021()
        go_df.to_csv(OUT_DIR / "go2021_auprc.tsv", sep="\t", index=False, float_format="%.4f")
        all_sum |= go_sum

    sum_df = pd.DataFrame.from_dict(all_sum, orient="index").rename_axis("comparison").reset_index()
    sum_df.to_csv(
        OUT_DIR / "auprc_ranking_agreement.tsv", sep="\t", index=False, float_format="%.4f"
    )

    pd.set_option("display.width", 220)
    print("=== AUPRC ranking agreement ===")
    print(sum_df.round(3).to_string(index=False))
    print("\n=== Per-query AUPRC / Hits@10 / MRR summary (43 models vs baselines) ===")
    for (task, kind), g in pq_df.groupby(["task", "kind"]):
        m = g[g["probe"] == "pair"]
        b = g[g["probe"] == "baseline"]
        prev = m["prevalence"].iloc[0]
        print(
            f"{task} ({kind}): "
            f"AUROC [{m['auroc'].min():.3f}, {m['auroc'].max():.3f}], "
            f"AUPRC [{m['auprc'].min():.4f}, {m['auprc'].max():.4f}] (prev {prev:.4f}), "
            f"AP_lift [{m['ap_lift'].min():.2f}, {m['ap_lift'].max():.2f}], "
            f"Hits@10 [{m['hits10'].min():.3f}, {m['hits10'].max():.3f}]"
        )
        for _, r in b.iterrows():
            print(
                f"  baseline {r['model']}: AUROC={r['auroc']:.3f}, "
                f"AUPRC={r['auprc']:.4f}, AP_lift={r['ap_lift']:.2f}, Hits@10={r['hits10']:.3f}"
            )


if __name__ == "__main__":
    main()
