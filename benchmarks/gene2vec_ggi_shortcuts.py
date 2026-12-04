"""Shortcut baselines on the gene-gene interaction (GGI) benchmark of Gene2vec (Du et al. 2019).

The same benchmark is reused by GenePT (Chen & Zou 2025) to compare text, expression and
co-expression embeddings. Positives are gene pairs that share a GO BP term (in GOA of January
2018, 82% share one with any evidence but only 10% an experimental one); negatives are random
pairs that share none; the split is gene-disjoint. Neither paper reports a
baseline that ignores the embeddings. Two are computed here:

  popularity   log(1 + gene2pubmed articles) of each gene, summed over the pair. Uses only
               PMIDs up to 29,300,000 (about early 2018, when the benchmark was built).
  occurrence   log of how many test pairs each gene appears in, summed over the pair. Uses no
               labels, only the composition of the test file, so it measures how much the
               construction of the benchmark gives away rather than a usable predictor.

    uv run python benchmarks/gene2vec_ggi_shortcuts.py
"""

from collections import Counter

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from geneleak import RAW_DIR, RESULTS_DIR
from geneleak.sources import ncbi

GGI_URL = "https://raw.githubusercontent.com/jingcheng-du/Gene2vec/master/predictionData/{}.txt"
GGI_DIR = RAW_DIR / "gene2vec_ggi"
PMID_EARLY_2018 = 29_300_000

# AUROCs on the same test set as reported in the papers, for comparison
REPORTED = {
    "GenePT (Chen & Zou)": 0.82,
    "GGIPNN, best (Du et al.)": 0.77,
    "Gene2vec, fixed (Du et al.)": 0.72,
    "Gene2vec, scGPT, Geneformer (GenePT paper)": 0.66,
    "Random embedding (GenePT paper)": 0.51,
}


def load_split(name: str) -> tuple[list[tuple[str, str]], np.ndarray]:
    GGI_DIR.mkdir(parents=True, exist_ok=True)
    for kind in ("text", "label"):
        path = GGI_DIR / f"{name}_{kind}.txt"
        if not path.exists():
            r = requests.get(GGI_URL.format(f"{name}_{kind}"), timeout=60)
            r.raise_for_status()
            path.write_text(r.text)
    pairs = [tuple(line.split()) for line in open(GGI_DIR / f"{name}_text.txt")]
    labels = np.array([int(line) for line in open(GGI_DIR / f"{name}_label.txt")])
    return pairs, labels


def main() -> None:
    pairs, y = load_split("test")
    train_pairs, _ = load_split("train")
    shared = {g for p in train_pairs for g in p} & {g for p in pairs for g in p}
    print(f"test pairs {len(pairs)}, positives {y.sum()}, genes shared with train {len(shared)}")

    to_entrez = ncbi.symbol_to_entrez(ncbi.download_gene_info())
    counts = ncbi.publication_counts(max_pmid=PMID_EARLY_2018)
    articles = {s: counts.get(to_entrez.get(s), 0) for p in pairs for s in p}
    popularity = np.array([np.log1p(articles[a]) + np.log1p(articles[b]) for a, b in pairs])

    occ = Counter(g for p in pairs for g in p)
    occurrence = np.array([np.log(occ[a]) + np.log(occ[b]) for a, b in pairs])

    pos_genes = {g for p, label in zip(pairs, y, strict=True) if label for g in p}
    neg_genes = {g for p, label in zip(pairs, y, strict=True) if not label for g in p}
    print(
        f"distinct genes: {len(pos_genes)} in positive pairs, {len(neg_genes)} in negative pairs; "
        f"median articles {np.median([articles[g] for g in pos_genes]):.0f} vs "
        f"{np.median([articles[g] for g in neg_genes]):.0f}"
    )

    rows = [
        {
            "method": "Test-set occurrence (no labels)",
            "auroc": roc_auc_score(y, occurrence),
            "source": "this audit",
        },
        {
            "method": "Popularity, gene2pubmed to 2018",
            "auroc": roc_auc_score(y, popularity),
            "source": "this audit",
        },
    ] + [{"method": m, "auroc": a, "source": "reported"} for m, a in REPORTED.items()]
    table = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    print(table.to_string(index=False, float_format="%.3f"))

    out = RESULTS_DIR / "gene2vec_ggi"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "summary.tsv", sep="\t", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
