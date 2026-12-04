"""Homology leakage in the negative genetic interaction benchmark: AUROC of each model on test
positives that have a homologous positive in training versus those that do not.

A test positive (a, b) is homologous if some training positive is made of a or one of its
Ensembl paralogues and b or one of its paralogues (geneleak.audit.homologous_positive_pairs);
both subsets are scored against all test negatives of the fold, with the usual-evaluation scores
of genetic_interactions.py (logistic pair probe) in the usual evaluation (Zhong et al.'s
gene-disjoint folds, `standard`) and with degree-matched negatives (`matched0`). AUROC is averaged
over the three folds weighted by positives.

    uv run --extra probes python benchmarks/ng_homology_split.py [settings...]
"""

import argparse

import numpy as np
import pandas as pd
from genetic_interactions import OUT_DIR as GI_DIR
from leakage_profile import entrez_paralogs
from sklearn.metrics import roc_auc_score

from geneleak import RESULTS_DIR
from geneleak import models as registry

OUT_DIR = RESULTS_DIR / "genetic_interactions"


def homologous_flags(train_pos, test_pos, paralogs) -> np.ndarray:
    train = {frozenset(p) for p in train_pos}
    out = []
    for a, b in test_pos:
        ca, cb = {a} | paralogs.get(a, set()), {b} | paralogs.get(b, set())
        out.append(
            any(frozenset((x, y)) in train for x in ca for y in cb if (x, y) != (a, b) and x != y)
        )
    return np.array(out, dtype=bool)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("settings", nargs="*", default=["standard", "matched0"])
    args = parser.parse_args()
    paralogs = entrez_paralogs()
    for setting in args.settings:
        split(setting, paralogs)


def split(setting: str, paralogs) -> None:
    folds = pd.read_pickle(GI_DIR / "settings_ng.pkl")[setting]
    saved = np.load(GI_DIR / "scores_ng.npz")
    models = sorted({k.split("|")[0] for k in saved.files if k.split("|")[1] == "pair"})
    rows, sizes = [], []
    for k, f in enumerate(folds):
        y = np.asarray(f["y_test"]).astype(bool)
        train_pos = [p for p, t in zip(f["train"], f["y_train"], strict=True) if t]
        test_pos = [p for p, t in zip(f["test"], y, strict=True) if t]
        hom = np.zeros(len(y), dtype=bool)
        hom[np.flatnonzero(y)] = homologous_flags(train_pos, test_pos, paralogs)
        sizes.append(
            {
                "fold": k,
                "positives": int(y.sum()),
                "homologous": int(hom.sum()),
                "negatives": int((~y).sum()),
            }
        )
        for m in models:
            s = saved[f"{m}|pair|{setting}|{k}"]
            for subset, keep in (("homologous", hom), ("not homologous", y & ~hom)):
                if keep.sum() == 0:
                    continue
                sel = keep | ~y
                rows.append(
                    {
                        "model": m,
                        "fold": k,
                        "subset": subset,
                        "n_pos": int(keep.sum()),
                        "auroc": roc_auc_score(y[sel], s[sel]),
                    }
                )
    df = pd.DataFrame(rows)
    table = (
        df.groupby(["model", "subset"])
        .apply(lambda g: np.average(g["auroc"], weights=g["n_pos"]))
        .unstack("subset")
    )
    table.insert(0, "family", table.index.map(lambda m: registry.FAMILY.get(m, "baseline")))
    table.to_csv(OUT_DIR / f"ng_homology_split_{setting}.tsv", sep="\t", float_format="%.4f")
    sizes = pd.DataFrame(sizes)
    sizes.to_csv(OUT_DIR / f"ng_homology_sizes_{setting}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(sizes.to_string(index=False))
    print(table.sort_values("homologous", ascending=False).round(3).head(12).to_string())
    print(table.groupby("family")[["homologous", "not homologous"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
