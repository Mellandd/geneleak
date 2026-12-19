"""Extensions for the GO audit:
1. Pre-cutoff vs post-cutoff text breakdown and paired bootstrap family contrasts across BP, MF, CC.
2. GO 2021 BP AUPRC robustness check (ridge and kNN, standard vs temporal-pub, all 43 models).
3. PCA-256 sensitivity check on GO 2021 BP (ridge on full standardised embeddings without PCA vs 256 PCs).

  uv run --extra probes python benchmarks/go_audit_extensions.py
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go_ladder as gl  # noqa: E402

from geneleak import RESULTS_DIR  # noqa: E402
from geneleak import models as registry  # noqa: E402
from geneleak.probes import ALPHAS, folds, out_of_fold_scores, reduce  # noqa: E402
from geneleak.sources import goa  # noqa: E402

OUT_DIR = RESULTS_DIR / "robustness"
TEXT_PRE_2021 = {
    "BIOCONCEPTVEC-CBOW",
    "BIOCONCEPTVEC-FASTTEXT",
    "BIOCONCEPTVEC-GLOVE",
    "BIOCONCEPTVEC-SKIP-GRAM",
}
TEXT_POST_2021 = {
    "GENEPT-ADA",
    "GENEPT-MODEL3",
    "QWEN3-SUMMARY",
    "QWEN3-GENERIF",
}


def subgroup(model: str) -> str:
    if model in TEXT_PRE_2021:
        return "text (pre-2021)"
    if model in TEXT_POST_2021:
        return "text (post-2021)"
    return registry.FAMILY.get(model, "other")


def paired_family_contrasts(n_boot: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subgroup means and paired term-level bootstrap contrasts across BP, MF, CC (2021 cutoff)."""
    aspect_names = {"P": "BP", "F": "MF", "C": "CC"}
    mean_rows, contrast_rows = [], []
    rng = np.random.default_rng(0)

    for aspect in ("P", "F", "C"):
        for probe in ("ridge", "knn"):
            path = gl.OUT_DIR / f"{aspect}_204_{probe}" / "per_term_auroc.tsv"
            df = pd.read_csv(path, sep="\t", header=[0, 1], index_col=0)
            models = [m for m in df["standard"].columns if m in registry.FAMILY]
            groups = {}
            for m in models:
                groups.setdefault(subgroup(m), []).append(m)
            groups["text (all)"] = groups["text (pre-2021)"] + groups["text (post-2021)"]

            # Subgroup per-term matrices (terms x rung)
            sub_term = {}
            for gname, ms in groups.items():
                for rung in ("standard", "temporal-pub", "all"):
                    vals = df[rung][ms].mean(axis=1).to_numpy(dtype=float)
                    sub_term[(gname, rung)] = vals
                    mean_rows.append(
                        {
                            "aspect": aspect_names[aspect],
                            "probe": probe,
                            "group": gname,
                            "n_models": len(ms),
                            "rung": rung,
                            "auroc": float(np.nanmean(vals)),
                        }
                    )

            # Paired bootstrap contrasts over terms: gap(standard) vs gap(temporal-pub) and gap(all)
            n_terms = len(df)
            idx = rng.integers(0, n_terms, size=(n_boot, n_terms))
            pairs_to_test = [
                ("text (all)", "expression (single cell)"),
                ("text (pre-2021)", "expression (single cell)"),
                ("text (all)", "sequence"),
                ("text (pre-2021)", "sequence"),
                ("text (post-2021)", "text (pre-2021)"),
            ]
            for g1, g2 in pairs_to_test:
                for rung in ("temporal-pub", "all"):
                    gap_std = sub_term[(g1, "standard")] - sub_term[(g2, "standard")]
                    gap_ctrl = sub_term[(g1, rung)] - sub_term[(g2, rung)]
                    shift = gap_ctrl - gap_std  # negative means g1 lost advantage over g2
                    boot_std = np.nanmean(gap_std[idx], axis=1)
                    boot_ctrl = np.nanmean(gap_ctrl[idx], axis=1)
                    boot_shift = np.nanmean(shift[idx], axis=1)
                    # Two-sided bootstrap p-value for shift != 0
                    p_two = float(
                        2
                        * min(
                            (1 + np.sum(boot_shift >= 0)) / (n_boot + 1),
                            (1 + np.sum(boot_shift <= 0)) / (n_boot + 1),
                        )
                    )
                    contrast_rows.append(
                        {
                            "aspect": aspect_names[aspect],
                            "probe": probe,
                            "n_terms": n_terms,
                            "contrast": f"{g1} - {g2}",
                            "rung": rung,
                            "gap_std": float(np.nanmean(gap_std)),
                            "gap_std_lo": float(np.quantile(boot_std, 0.025)),
                            "gap_std_hi": float(np.quantile(boot_std, 0.975)),
                            "gap_ctrl": float(np.nanmean(gap_ctrl)),
                            "gap_ctrl_lo": float(np.quantile(boot_ctrl, 0.025)),
                            "gap_ctrl_hi": float(np.quantile(boot_ctrl, 0.975)),
                            "shift": float(np.nanmean(shift)),
                            "shift_lo": float(np.quantile(boot_shift, 0.025)),
                            "shift_hi": float(np.quantile(boot_shift, 0.975)),
                            "p_two": min(p_two, 1.0),
                        }
                    )

    return pd.DataFrame(mean_rows), pd.DataFrame(contrast_rows)


def ridge_full_exact(X_train: np.ndarray, Y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Exact LOO-tuned RidgeCV on standardised features without PCA truncation.

    Uses primal RidgeCV when d <= n_train, and exact dual eigendecomposition of K = X_train X_train^T
    (with intercept centring) when d > n_train so 20k-dim embeddings stay fast and exact.
    """
    n, d = X_train.shape
    if d <= n:
        return RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(X_train, Y_train).predict(X_test)
    # Centre features and targets for the intercept (matches sklearn RidgeCV fit_intercept=True)
    x_mean = X_train.mean(axis=0, keepdims=True)
    y_mean = Y_train.mean(axis=0, keepdims=True)
    Xc = X_train - x_mean
    Yc = Y_train - y_mean
    Xte = X_test - x_mean
    K = Xc @ Xc.T
    evals, U = np.linalg.eigh(K)
    evals = np.maximum(evals, 0.0)
    # Exact GCV/LOO per target (same formula as sklearn _RidgeGCV):
    # Hat matrix diagonal h_i(alpha) = sum_k U_{ik}^2 * evals_k / (evals_k + alpha)
    # Fitted y_hat = U diag(evals / (evals + alpha)) U^T Yc + y_mean
    UtY = U.T @ Yc  # n x t
    U2 = U**2  # n x n
    t = Y_train.shape[1]
    best_err = np.full(t, np.inf)
    best_alpha = np.full(t, ALPHAS[0])
    for a in ALPHAS:
        shrink = evals / (evals + a)
        h = U2 @ shrink  # n
        # Residual for each sample and target: Yc - U (shrink[:, None] * UtY)
        resid = Yc - U @ (shrink[:, None] * UtY)
        denom = np.maximum(1.0 - h, 1e-12)[:, None]
        loo = np.mean((resid / denom) ** 2, axis=0)
        better = loo < best_err
        best_err[better] = loo[better]
        best_alpha[better] = a
    # Predict Xte @ Xc^T @ U diag(1 / (evals + alpha_j)) U^T Yc + y_mean
    Kte = Xte @ Xc.T  # n_test x n
    KteU = Kte @ U  # n_test x n
    preds = np.empty((len(X_test), t), dtype=np.float32)
    for a in np.unique(best_alpha):
        cols = np.flatnonzero(best_alpha == a)
        w = 1.0 / (evals + a)
        preds[:, cols] = KteU @ (w[:, None] * UtY[:, cols]) + y_mean[:, cols]
    return preds


def _eval_one_go_model(name: str, universe, y_now, neg_now, y_then, post, sp) -> list[dict]:
    t0 = time.time()
    X_raw_df = registry.load(name).loc[universe].to_numpy(dtype=np.float32)
    X_pca = reduce(X_raw_df)

    rows = []
    # 1. PCA-256 ridge and kNN (AUROC + AUPRC)
    for probe in ("ridge", "knn"):
        s_now = out_of_fold_scores(X_pca, y_now, sp, probe)
        s_then = out_of_fold_scores(X_pca, y_then, sp, probe)
        for setting, sc, pos_m in (("standard", s_now, y_now > 0), ("temporal-pub", s_then, post)):
            aucs, aps = [], []
            for j in range(y_now.shape[1]):
                mask = pos_m[:, j] | neg_now[:, j]
                y = pos_m[mask, j].astype(int)
                sv = sc[mask, j]
                aucs.append(roc_auc_score(y, sv))
                aps.append(average_precision_score(y, sv))
            rows.append(
                {
                    "model": name,
                    "family": registry.FAMILY[name],
                    "repr": "pca256",
                    "probe": probe,
                    "setting": setting,
                    "auroc": float(np.mean(aucs)),
                    "auprc": float(np.mean(aps)),
                }
            )

    # 2. Full-dimensional (no PCA) ridge, with standardisation fitted inside each training fold
    #    (tests both no PCA truncation and strictly inductive preprocessing).
    Y_both = np.hstack([y_now, y_then]).astype(np.float64)
    t_cols = y_now.shape[1]
    s_both = np.zeros_like(Y_both, dtype=np.float32)
    scale_d = np.sqrt(X_raw_df.shape[1])
    for tr, te in sp:
        sc_fold = StandardScaler().fit(X_raw_df[tr])
        Xtr = sc_fold.transform(X_raw_df[tr]).astype(np.float32) / scale_d
        Xte = sc_fold.transform(X_raw_df[te]).astype(np.float32) / scale_d
        s_both[te] = ridge_full_exact(Xtr, Y_both[tr], Xte)
    s_now_f, s_then_f = s_both[:, :t_cols], s_both[:, t_cols:]
    for setting, sc, pos_m in (
        ("standard", s_now_f, y_now > 0),
        ("temporal-pub", s_then_f, post),
    ):
        aucs, aps = [], []
        for j in range(t_cols):
            mask = pos_m[:, j] | neg_now[:, j]
            y = pos_m[mask, j].astype(int)
            sv = sc[mask, j]
            aucs.append(roc_auc_score(y, sv))
            aps.append(average_precision_score(y, sv))
        rows.append(
            {
                "model": name,
                "family": registry.FAMILY[name],
                "repr": "full_no_pca",
                "probe": "ridge",
                "setting": setting,
                "auroc": float(np.mean(aucs)),
                "auprc": float(np.mean(aps)),
            }
        )
    print(f"  GO ext {name} (d={X_raw_df.shape[1]}, {time.time() - t0:.1f}s)", flush=True)
    return rows


def run_go_auprc_and_pca(workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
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

    models = sorted(registry.names())
    rows = []
    # Popularity baseline
    pop = np.log1p(ctx.popularity)
    for setting, pos_m in (("standard", y_now > 0), ("temporal-pub", post)):
        aucs, aps = [], []
        for j in range(len(saved_terms)):
            mask = pos_m[:, j] | neg_now[:, j]
            y = pos_m[mask, j].astype(int)
            sv = pop[mask]
            aucs.append(roc_auc_score(y, sv))
            aps.append(average_precision_score(y, sv))
        rows.append(
            {
                "model": "POPULARITY (gene2pubmed)",
                "family": "baseline",
                "repr": "baseline",
                "probe": "baseline",
                "setting": setting,
                "auroc": float(np.mean(aucs)),
                "auprc": float(np.mean(aps)),
            }
        )

    if workers <= 1:
        for m in models:
            rows.extend(_eval_one_go_model(m, ctx.universe, y_now, neg_now, y_then, post, sp))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(_eval_one_go_model, m, ctx.universe, y_now, neg_now, y_then, post, sp)
                for m in models
            ]
            for fut in as_completed(futs):
                rows.extend(fut.result())

    df = pd.DataFrame(rows).sort_values(["repr", "probe", "setting", "model"], ignore_index=True)

    # Ranking comparisons:
    # 1) PCA-256 vs Full (no PCA) in standard and temporal-pub (AUROC and AUPRC)
    # 2) standard vs temporal-pub under AUPRC vs AUROC
    m_df = df[df["model"].isin(models)]
    comp = []
    for metric in ("auroc", "auprc"):
        for setting in ("standard", "temporal-pub"):
            p256 = (
                m_df[
                    (m_df["repr"] == "pca256")
                    & (m_df["probe"] == "ridge")
                    & (m_df["setting"] == setting)
                ]
                .set_index("model")[metric]
                .loc[models]
            )
            full = (
                m_df[
                    (m_df["repr"] == "full_no_pca")
                    & (m_df["probe"] == "ridge")
                    & (m_df["setting"] == setting)
                ]
                .set_index("model")[metric]
                .loc[models]
            )
            comp.append(
                {
                    "comparison": f"pca256_vs_full_{setting}_{metric}",
                    "tau": float(kendalltau(p256, full).statistic),
                    "mean_a": float(p256.mean()),
                    "mean_b": float(full.mean()),
                    "max_abs_diff": float(np.abs(p256 - full).max()),
                }
            )
    for repr_name, probe in (("pca256", "ridge"), ("pca256", "knn"), ("full_no_pca", "ridge")):
        for metric in ("auroc", "auprc"):
            std = (
                m_df[
                    (m_df["repr"] == repr_name)
                    & (m_df["probe"] == probe)
                    & (m_df["setting"] == "standard")
                ]
                .set_index("model")[metric]
                .loc[models]
            )
            ctrl = (
                m_df[
                    (m_df["repr"] == repr_name)
                    & (m_df["probe"] == probe)
                    & (m_df["setting"] == "temporal-pub")
                ]
                .set_index("model")[metric]
                .loc[models]
            )
            comp.append(
                {
                    "comparison": f"std_vs_pub_{repr_name}_{probe}_{metric}",
                    "tau": float(kendalltau(std, ctrl).statistic),
                    "mean_a": float(std.mean()),
                    "mean_b": float(ctrl.mean()),
                    "max_abs_diff": float(np.abs(std - ctrl).max()),
                }
            )
    return df, pd.DataFrame(comp)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contrasts-only", action="store_true")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    means, contrasts = paired_family_contrasts()
    means.to_csv(OUT_DIR / "go_subgroup_means.tsv", sep="\t", index=False, float_format="%.4f")
    contrasts.to_csv(
        OUT_DIR / "go_family_contrasts.tsv", sep="\t", index=False, float_format="%.4f"
    )

    pd.set_option("display.width", 220)
    print("=== GO 2021 subgroup means (ridge) ===")
    piv = means[means["probe"] == "ridge"].pivot(
        index=["aspect", "group"], columns="rung", values="auroc"
    )[["standard", "temporal-pub", "all"]]
    print(piv.round(3).to_string())

    print("\n=== Paired bootstrap family contrasts (2021 cutoff, ridge) ===")
    print(
        contrasts[(contrasts["probe"] == "ridge") & (contrasts["rung"] == "temporal-pub")][
            ["aspect", "contrast", "gap_std", "gap_ctrl", "shift", "shift_lo", "shift_hi", "p_two"]
        ]
        .round(4)
        .to_string(index=False)
    )

    if not args.contrasts_only:
        df, comp = run_go_auprc_and_pca(args.workers)
        df.to_csv(OUT_DIR / "go2021_auprc_pca.tsv", sep="\t", index=False, float_format="%.4f")
        comp.to_csv(
            OUT_DIR / "go2021_auprc_pca_summary.tsv", sep="\t", index=False, float_format="%.4f"
        )
        print("\n=== GO 2021 BP AUPRC & PCA-256 sensitivity ===")
        print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
