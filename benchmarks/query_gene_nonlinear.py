"""Nonlinear pair probes (MLP and RBF SVM) on per-query-gene genetic interaction evaluation.

Checks whether the near-chance per-query performance of SL and NG in query_gene_eval.py is an
artefact of using a linear pair probe (logistic regression on [a+b, a*b, |a-b|]). Uses the exact
same splits, corrupted training negatives and query sets as query_gene_eval.py, and evaluates:

  mlp   two-layer MLP (128, 64, ReLU, L2=1e-2, early stopping) on standardised [a+b, a*b, |a-b|]
  svc   RBF SVM (C=1, balanced classes) on standardised [a+b, a*b, |a-b|] (SL default)

Outputs per-query AUROC, AUPRC (average precision) and Hits@10 to
results/query_gene_eval/nonlinear_{sl,ng}.tsv and summaries to
results/query_gene_eval/nonlinear_{per_model,summary}.tsv.

    uv run --extra probes python benchmarks/query_gene_nonlinear.py
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from genetic_interactions import SYSTEMS  # noqa: E402
from query_gene_eval import OUT_DIR, build_splits  # noqa: E402

from geneleak import models as registry  # noqa: E402
from geneleak.pairs import features  # noqa: E402
from geneleak.probes import reduce  # noqa: E402

DEFAULT_PROBES = {"sl": ["mlp", "svc"], "ng": ["mlp"]}


def fit_score_nonlinear(X, idx, train, y_train, tests: dict, probe: str) -> dict:
    scaler = StandardScaler().fit(features(X, idx, train, "pair"))
    Xt = scaler.transform(features(X, idx, train, "pair"))
    if probe == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            alpha=1e-2,
            early_stopping=True,
            n_iter_no_change=10,
            max_iter=100,
            random_state=0,
        )
        model.fit(Xt, y_train)
        return {
            k: model.predict_proba(scaler.transform(features(X, idx, pairs, "pair")))[:, 1]
            for k, pairs in tests.items()
        }
    if probe == "svc":
        model = SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=0)
        model.fit(Xt, y_train)
        return {
            k: model.decision_function(scaler.transform(features(X, idx, pairs, "pair")))
            for k, pairs in tests.items()
        }
    raise ValueError(f"unknown probe: {probe}")


def hits_at_k(y: np.ndarray, s: np.ndarray, k: int = 10) -> float:
    top = np.argsort(-s)[:k]
    return float(y[top].sum() / min(int(y.sum()), k))


def _eval_one_model(task: str, name: str, probes: list[str], splits: list[dict]) -> list[dict]:
    start = time.time()
    emb = registry.load(name)
    X = reduce(emb.to_numpy())
    idx = {g: i for i, g in enumerate(emb.index)}
    rows = []
    for probe in probes:
        for s in splits:
            tests = {q: pairs for q, (pairs, _) in s["queries"].items()}
            out = fit_score_nonlinear(X, idx, s["train"], s["y_train"], tests, probe)
            kind = "temporal" if s["name"] == "temporal" else "folds"
            for q, v in out.items():
                _, y = s["queries"][q]
                rows.append(
                    {
                        "task": task,
                        "model": name,
                        "family": registry.FAMILY.get(name, "other"),
                        "probe": probe,
                        "split": s["name"],
                        "kind": kind,
                        "query": q,
                        "n_pos": int(y.sum()),
                        "n_cand": len(y),
                        "auroc": roc_auc_score(y, v),
                        "auprc": average_precision_score(y, v),
                        "hits10": hits_at_k(y, v, 10),
                    }
                )
    print(f"  {task} {name} ({time.time() - start:.1f}s)", flush=True)
    return rows


def run_task(
    task: str, models: list[str], probes: list[str], min_pos: int, workers: int
) -> pd.DataFrame:
    genes = set(registry.load("ESM2").index)
    splits = build_splits(task, genes, min_pos)
    rows = []
    if workers <= 1:
        for name in models:
            rows.extend(_eval_one_model(task, name, probes, splits))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_one_model, task, m, probes, splits) for m in models]
            for fut in as_completed(futs):
                rows.extend(fut.result())
    return pd.DataFrame(rows).sort_values(["probe", "split", "model", "query"], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--probes", nargs="+", choices=["mlp", "svc"])
    parser.add_argument("--min-pos", type=int, default=5)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--models", nargs="*")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_list = args.models or registry.names()
    all_rows = []
    for task in args.tasks:
        probes = args.probes or DEFAULT_PROBES[task]
        df = run_task(task, model_list, probes, args.min_pos, args.workers)
        df.to_csv(OUT_DIR / f"nonlinear_{task}.tsv", sep="\t", index=False, float_format="%.4f")
        all_rows.append(df)

    full = pd.concat(all_rows, ignore_index=True)
    per_model = (
        full.groupby(["task", "kind", "probe", "family", "model"])
        .apply(
            lambda g: pd.Series(
                {
                    "auroc": np.average(g["auroc"], weights=g["n_pos"]),
                    "auprc": np.average(g["auprc"], weights=g["n_pos"]),
                    "hits10": np.average(g["hits10"], weights=g["n_pos"]),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    per_model.to_csv(
        OUT_DIR / "nonlinear_per_model.tsv", sep="\t", index=False, float_format="%.4f"
    )
    summary = (
        per_model.groupby(["task", "kind", "probe"])[["auroc", "auprc", "hits10"]]
        .agg(["min", "median", "mean", "max"])
        .reset_index()
    )
    summary.columns = [f"{a}_{b}" if b else a for a, b in summary.columns]
    summary.to_csv(OUT_DIR / "nonlinear_summary.tsv", sep="\t", index=False, float_format="%.4f")
    print("\nSummary across 43 models:")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
