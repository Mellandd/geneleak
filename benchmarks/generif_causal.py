"""Causal test of temporal leakage: the same text encoder fed older or newer text.

Literature embeddings are built from text written up to some date, and GO benchmarks test on
annotations whose evidence may be in that text. Changing only the date of the text, with the
encoder fixed, isolates that effect. NCBI GeneRIFs are short statements about a gene, each
from one PubMed article, so a gene's text can be cut at any date.

Per encoder, each gene is represented by the mean embedding of its GeneRIFs:

  old        statements whose article was published before the cutoff (GOA release 204,
             2021-02-16, the first cutoff of go_ladder.py)
  new        all statements (GeneRIF additions stop in 2024)
  new-size   as many statements as `old`, drawn from all years (same amount of text)
  new-noevid all statements except those whose article is the evidence of one of the gene's
             post-cutoff test annotations (direct circularity removed)

Genes without statements get the mean of the other genes. Each representation goes through the
rungs of go_ladder.py with the same terms, genes, folds and probes, so its AUROC can be placed
among the 38 Zhong et al. embeddings (saved results of go_ladder.py at cutoff 204).

If newer text helps only because it contains the answers, the gain new - old should be large
on temporal-pub (evidence published after the cutoff) and small on temporal-pre (new
annotations whose evidence was already published), and new-noevid should lose part of it.
Contrasts are averaged over terms with a bootstrap over terms.

    uv run --extra probes --extra text python benchmarks/generif_causal.py
    uv run --extra probes --extra text python benchmarks/generif_causal.py --encoders qwen3
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import go_ladder as gl  # noqa: E402

from geneleak import INTERIM_DIR, RESULTS_DIR  # noqa: E402
from geneleak.probes import PROBES, folds, out_of_fold_scores, reduce  # noqa: E402
from geneleak.pubmed import publication_dates  # noqa: E402
from geneleak.sources import generif, goa, zhong  # noqa: E402

ENCODERS = {
    "pubmedbert": "NeuML/pubmedbert-base-embeddings",
    "qwen3": "Qwen/Qwen3-Embedding-0.6B",
}
VARIANTS = ["old", "new", "new-size", "new-noevid"]
CACHE_DIR = INTERIM_DIR / "generif"
OUT_DIR = RESULTS_DIR / "generif"
N_BOOT = 2000
CONTRASTS = [  # (name, variant a, variant b, rung): mean over terms of AUROC(a) - AUROC(b)
    ("new - old", "new", "old"),
    ("new-size - old", "new-size", "old"),
    ("new - new-size", "new", "new-size"),
    ("new - new-noevid", "new", "new-noevid"),
]


def sentences(genes: set[str]) -> pd.DataFrame:
    """GeneRIFs of the benchmark genes in a fixed cached order (the order of the embeddings)."""
    path = CACHE_DIR / "sentences.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = generif.load(genes)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def with_dates(df: pd.DataFrame) -> pd.DataFrame:
    dates = publication_dates(df["pmid"].unique())
    return df.assign(pubdate=dates.reindex(df["pmid"]).to_numpy())


def encode(texts: list[str], key: str) -> np.ndarray:
    """Unit-norm sentence embeddings (float16), cached per encoder."""
    path = CACHE_DIR / f"{key}.npy"
    if path.exists():
        E = np.load(path)
        assert len(E) == len(texts), f"{path} does not match sentences.parquet; delete both"
        return E
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        ENCODERS[key], device="cuda", model_kwargs={"torch_dtype": torch.float16}
    )
    # GeneRIFs are short (about 130 characters); a few long ones would blow up memory with
    # Qwen3's 32k default. 512 tokens is PubMedBERT's own limit.
    model.max_seq_length = min(model.max_seq_length or 512, 512)
    # Longest first keeps padding low within batches; restore the order afterwards.
    order = np.argsort([-len(t) for t in texts])
    start = time.time()
    E = model.encode(
        [texts[i] for i in order], batch_size=128, normalize_embeddings=True, show_progress_bar=True
    )
    out = np.empty_like(E, dtype=np.float16)
    out[order] = E
    print(f"encoded {len(texts)} statements with {key} in {time.time() - start:.0f}s")
    np.save(path, out)
    return out


def gene_means(E: np.ndarray, gene_pos: np.ndarray, keep: np.ndarray, n_genes: int):
    """Mean embedding per gene over the kept statements; empty genes get the overall mean."""
    rows = gene_pos[keep]
    S = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, np.flatnonzero(keep))),
        shape=(n_genes, len(E)),
    )
    counts = np.asarray(S.sum(axis=1)).ravel()
    X = np.asarray(S @ E.astype(np.float32)) / np.maximum(counts, 1)[:, None]
    X[counts == 0] = X[counts > 0].mean(axis=0)
    return X, counts


def masks(df: pd.DataFrame, ctx, cut, cutoff: pd.Timestamp, seed: int = 0) -> dict:
    """Which statements each variant keeps."""
    old = (df["pubdate"] < cutoff).to_numpy()  # undated statements count as new only

    rng = np.random.default_rng(seed)
    size = np.zeros(len(df), dtype=bool)
    n_old = pd.Series(old).groupby(df["gene"].to_numpy()).sum()
    for gene, idx in df.groupby("gene").indices.items():
        k = int(n_old.get(gene, 0))
        if k:
            size[rng.choice(idx, size=k, replace=False)] = True

    # Evidence articles of each gene's post-cutoff test positives, over the benchmark terms.
    terms = cut["terms"]["go_id"].tolist()
    evidence: dict[str, set[str]] = {}
    for j, t in enumerate(terms):
        for i in np.flatnonzero(cut["post"][:, j]):
            g = ctx.universe[i]
            evidence.setdefault(g, set()).update(ctx.support[(g, t)].pmids)
    is_evidence = np.array(
        [p in evidence.get(g, ()) for g, p in zip(df["gene"], df["pmid"], strict=True)]
    )
    return {
        "old": old,
        "new": np.ones(len(df), dtype=bool),
        "new-size": size,
        "new-noevid": ~is_evidence,
    }


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    boot = rng.choice(v, size=(N_BOOT, len(v))).mean(axis=1)
    return v.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS))
    parser.add_argument("--probes", nargs="+", default=list(PROBES), choices=list(PROBES))
    parser.add_argument("--current", type=int, default=237)
    parser.add_argument("--cutoff", type=int, default=204)
    parser.add_argument("--min-pos", type=int, default=20)
    parser.add_argument("--max-pos", type=int, default=1000)
    parser.add_argument("--min-post", type=int, default=5)
    parser.add_argument("--encode-only", action="store_true", help="cache embeddings and stop")
    args = parser.parse_args()
    args.aspect = "P"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rifs = sentences(set(zhong.load("ESM2").index))
    if args.encode_only:
        for key in args.encoders:
            encode(all_rifs["text"].tolist(), key)
        return

    releases = {r.number: r for r in goa.list_releases()}
    ctx = gl.build_context(releases[args.current], args.aspect)
    # The terms of the saved go_ladder run, so AUROCs are comparable with the 38 embeddings.
    saved = pd.read_csv(gl.OUT_DIR / f"terms_P_{args.cutoff}.tsv", sep="\t")
    cut = gl.build_cutoff(ctx, releases[args.cutoff], args, terms=saved["go_id"].tolist())
    cutoff = pd.Timestamp(releases[args.cutoff].date)
    terms = cut["terms"]["go_id"].tolist()
    counts = ["n_pos", "n_new", "n_new_post"]
    assert (cut["terms"][counts].to_numpy() == saved[counts].to_numpy()).all(), "labels changed"

    index = {g: i for i, g in enumerate(ctx.universe)}
    in_universe = all_rifs["gene"].isin(index).to_numpy()
    df = with_dates(all_rifs[in_universe].reset_index(drop=True))
    gene_pos = df["gene"].map(index).to_numpy()
    keep = masks(df, ctx, cut, cutoff)

    coverage = pd.DataFrame(
        {
            v: {
                "statements": int(m.sum()),
                "genes_with_text": int(np.unique(gene_pos[m]).size),
                "median_per_gene": float(
                    pd.Series(m)
                    .groupby(gene_pos)
                    .sum()
                    .reindex(range(len(index)), fill_value=0)
                    .median()
                ),
            }
            for v, m in keep.items()
        }
    ).T
    coverage.loc["undated", "statements"] = int(df["pubdate"].isna().sum())
    coverage.to_csv(OUT_DIR / "coverage.tsv", sep="\t")
    print(coverage)

    y_now = ctx.matrix(ctx.exp_now, terms).astype(np.float32)
    neg_now = ~ctx.matrix(ctx.any_now, terms)
    y_then = cut["pos_then"].astype(np.float32)
    random_folds = folds(len(ctx.universe))
    family_folds = folds(len(ctx.universe), groups=ctx.families)

    rows, per_term_all = [], []
    for key in args.encoders:
        # Rows of the cached order that belong to universe genes, in df's order.
        E = encode(all_rifs["text"].tolist(), key)[in_universe]
        for variant in VARIANTS:
            X, _ = gene_means(E, gene_pos, keep[variant], len(index))
            X = reduce(X)
            for probe in args.probes:
                start = time.time()
                scores = {
                    "now": out_of_fold_scores(X, y_now, random_folds, probe),
                    "now_hom": out_of_fold_scores(X, y_now, family_folds, probe),
                    "then": out_of_fold_scores(X, y_then, random_folds, probe),
                    "then_hom": out_of_fold_scores(X, y_then, family_folds, probe),
                }
                res = gl.evaluate(ctx, cut, y_now > 0, neg_now, scores)
                per_term = pd.DataFrame({r: res[r] for r in gl.RUNGS}, index=terms)
                per_term_all.append(per_term.assign(encoder=key, variant=variant, probe=probe))
                print(f"  {key} {variant} {probe} ({time.time() - start:.0f}s)", flush=True)

    per_term = pd.concat(per_term_all).rename_axis("go_id").reset_index()
    per_term.to_csv(OUT_DIR / "per_term_auroc.tsv", sep="\t", index=False, float_format="%.4f")

    # Mean AUROC and rank among the 38 embeddings of the saved go_ladder run.
    for (key, variant, probe), g in per_term.groupby(["encoder", "variant", "probe"]):
        ref = pd.read_csv(
            gl.OUT_DIR / f"P_{args.cutoff}_{probe}" / "summary_auroc.tsv", sep="\t", index_col=0
        )
        ref = ref.drop(index=gl.POPULARITY)
        ref = ref[
            ref.index.isin(zhong.methods()["name"])
        ]  # the 38, even if recent models were added
        for rung in gl.RUNGS:
            value = g[rung].mean()
            rows.append(
                {
                    "encoder": key,
                    "variant": variant,
                    "probe": probe,
                    "rung": rung,
                    "auroc": value,
                    "rank_among_38": int((ref[rung] > value).sum()) + 1,
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "summary.tsv", sep="\t", index=False, float_format="%.4f")

    rng = np.random.default_rng(0)
    effects = []
    wide = per_term.set_index(["encoder", "probe", "variant", "go_id"])
    for key in args.encoders:
        for probe in args.probes:
            w = wide.loc[(key, probe)]
            for name, a, b in CONTRASTS:
                diff = w.loc[a] - w.loc[b]
                for rung in ("standard", "temporal-pre", "temporal-pub"):
                    m, lo, hi = bootstrap_mean(diff[rung].to_numpy(), rng)
                    effects.append(
                        dict(
                            encoder=key, probe=probe, contrast=name, rung=rung, mean=m, lo=lo, hi=hi
                        )
                    )
                # Difference in differences: extra gain on evidence published after the cutoff.
                m, lo, hi = bootstrap_mean(
                    (diff["temporal-pub"] - diff["temporal-pre"]).to_numpy(), rng
                )
                effects.append(
                    dict(
                        encoder=key,
                        probe=probe,
                        contrast=name,
                        rung="pub - pre",
                        mean=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    effects = pd.DataFrame(effects)
    effects.to_csv(OUT_DIR / "effects.tsv", sep="\t", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(
        summary[summary["rung"].isin(["standard", "temporal-pre", "temporal-pub"])]
        .pivot_table(
            index=["encoder", "probe", "variant"], columns="rung", values=["auroc", "rank_among_38"]
        )
        .round(3)
    )
    print(effects.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
