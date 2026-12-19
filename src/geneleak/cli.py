"""Command line for auditing a gene benchmark and building leakage-controlled splits.

    geneleak profile-pairs   --train train.tsv --test test.tsv --popularity gene2pubmed ...
    geneleak profile-genes   --labels labels.tsv --universe genes.txt --popularity gene2pubmed ...
    geneleak split-dated-go  --gaf-now goa_human.gaf.237.gz --gaf-then goa_human.gaf.204.gz ...
    geneleak split-temporal-pairs --reports reports.tsv --cutoff 2021-01-01 -o split.tsv
    geneleak split-homology  --pairs pairs.tsv --paralogs ensembl --ids entrez -o folds.tsv
    geneleak split-ontology  --terms terms.txt --test-fraction 0.2 -o terms_split.tsv
    geneleak negatives       --positives positives.tsv -o with_negatives.tsv
    geneleak text-cutoff     --text generifs.tsv --cutoff 2021-02-16 -o text.tsv
    geneleak eval-per-query  --pairs scored_pairs.tsv --min-pos 5 --format table
    geneleak test-ranking    --usual usual_scores.tsv --controlled ctrl_scores.tsv --format table

Tables are tab-separated with a header. Pair tables have columns gene_a, gene_b and, where it
applies, label (1/0), score or pmid; label tables have gene, term; gene and term lists have one ID
per line. Gene IDs can be Entrez IDs, symbols or Ensembl IDs (--ids); popularity
("gene2pubmed") and paralogues ("ensembl") are downloaded and mapped to them when named
instead of given as files. Run `geneleak <command> -h` for the options of each command.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from geneleak import __version__, audit, noise, pairs, profile, splits
from geneleak.evidence import EXPERIMENTAL

ID_TYPES = ("entrez", "symbol", "ensembl")
OUTPUT_FORMATS = ("tsv", "table", "json")


# --- input helpers --------------------------------------------------------------------------


def _read_table(path: str, required: tuple[str, ...] = ()) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: missing required column(s): {', '.join(missing)}")
    return df


def _read_list(path: str) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def _pairs(df: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(df["gene_a"], df["gene_b"], strict=True))


def _labels(df: pd.DataFrame) -> np.ndarray:
    if "label" not in df:
        return np.ones(len(df), dtype=int)
    return df["label"].astype(float).astype(int).to_numpy()


def _from_entrez(ids: str) -> dict[str, str] | None:
    """Entrez ID -> ID of type `ids` (None means identity)."""
    if ids == "entrez":
        return None
    from geneleak.sources import ncbi

    info = ncbi.download_gene_info()
    if ids == "symbol":
        df = pd.read_csv(info, sep="\t", dtype=str, usecols=["GeneID", "Symbol"])
        return dict(zip(df["GeneID"], df["Symbol"], strict=True))
    return {e: ens for ens, e in ncbi.ensembl_to_entrez(info).items()}


def _popularity(source: str | None, ids: str) -> pd.Series | None:
    """gene -> number of articles, from gene2pubmed (downloaded) or a two-column table."""
    if source is None:
        return None
    if source != "gene2pubmed":
        df = _read_table(source)
        return pd.Series(df.iloc[:, 1].astype(float).to_numpy(), index=df.iloc[:, 0])
    from geneleak.sources import ncbi

    counts = ncbi.publication_counts()
    mapping = _from_entrez(ids)
    if mapping is not None:
        counts = counts.rename(index=mapping)
        counts = counts[~counts.index.duplicated()]
    return counts


def _paralog_pairs(source: str | None, ids: str) -> list[tuple[str, str]] | None:
    """Paralogue pairs from Ensembl (downloaded) or a table with columns gene_a, gene_b."""
    if source is None:
        return None
    if source != "ensembl":
        return _pairs(_read_table(source))
    from geneleak.sources import ensembl, ncbi

    par = ensembl.read_paralogs(ensembl.download_paralogs())
    raw = list(zip(par["gene"], par["paralog"], strict=True))
    if ids == "ensembl":
        return raw
    to_entrez = ncbi.ensembl_to_entrez(ncbi.download_gene_info())
    mapping = _from_entrez(ids) or {}
    out = []
    for a, b in raw:
        ea, eb = to_entrez.get(a), to_entrez.get(b)
        if ea and eb:
            if mapping:
                sa, sb = mapping.get(ea), mapping.get(eb)
                if sa and sb:
                    out.append((sa, sb))
            else:
                out.append((ea, eb))
    return out


def _ontology(path: str | None):
    from geneleak.sources import ontology

    return ontology.read_obo(Path(path) if path else ontology.download())


def _format_df(df: pd.DataFrame, fmt: str) -> str:
    if fmt == "tsv":
        return df.to_csv(sep="\t", index=False)
    if fmt == "json":
        records = json.loads(df.to_json(orient="records"))
        return json.dumps(records, indent=2) + "\n"
    if df.empty:
        return "\t".join(df.columns) + "\n"
    disp = df.copy()
    for col in disp.columns:
        if pd.api.types.is_float_dtype(disp[col]):
            disp[col] = disp[col].map(lambda v: "nan" if pd.isna(v) else f"{v:.4f}")
        else:
            disp[col] = disp[col].astype(str)
    widths = [max(len(str(c)), disp[c].str.len().max()) for c in disp.columns]
    header = "  ".join(str(c).ljust(w) for c, w in zip(disp.columns, widths, strict=True))
    rule = "  ".join("-" * w for w in widths)
    body = [
        "  ".join(val.ljust(w) for val, w in zip(row, widths, strict=True))
        for row in disp.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *body]) + "\n"


def _write(df: pd.DataFrame, out: str | None, fmt: str = "tsv") -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        if fmt == "tsv":
            df.to_csv(out, sep="\t", index=False)
        else:
            Path(out).write_text(_format_df(df, fmt))
        print(f"wrote {out} ({len(df)} rows)", file=sys.stderr)
    else:
        sys.stdout.write(_format_df(df, fmt))


# --- commands -------------------------------------------------------------------------------


def cmd_profile_pairs(a) -> None:
    train = _read_table(a.train, ("gene_a", "gene_b"))
    test = _read_table(a.test, ("gene_a", "gene_b"))
    par = _paralog_pairs(a.paralogs, a.ids)
    result = profile.pair_profile(
        _pairs(train),
        _labels(train),
        _pairs(test),
        _labels(test),
        popularity=_popularity(a.popularity, a.ids),
        paralogs=audit.paralog_map(par) if par is not None else None,
        multifunctionality=_annotation_counts(a.annotations),
    )
    _write(result, a.output, a.format)


def _annotation_counts(path: str | None) -> pd.Series | None:
    """gene -> number of distinct terms in a gene, term table (multifunctionality, C2)."""
    if path is None:
        return None
    return _read_table(path).groupby("gene")["term"].nunique()


def cmd_profile_genes(a) -> None:
    labels = _read_table(a.labels, ("gene", "term"))
    terms = sorted(set(labels["term"]))
    if a.negatives:
        neg_df = _read_table(a.negatives, ("gene", "term"))
        genes = sorted(set(labels["gene"]) | set(neg_df["gene"]))
    else:
        if not a.universe:
            raise SystemExit("give --negatives or --universe")
        genes = sorted(set(_read_list(a.universe)) | set(labels["gene"]))
    gi, ti = {g: i for i, g in enumerate(genes)}, {t: j for j, t in enumerate(terms)}

    def matrix(df):
        m = np.zeros((len(genes), len(terms)), dtype=bool)
        df = df[df["gene"].isin(gi) & df["term"].isin(ti)]
        m[df["gene"].map(gi).to_numpy(), df["term"].map(ti).to_numpy()] = True
        return m

    pos = matrix(labels)
    if a.negatives:
        neg = matrix(neg_df) & ~pos
    else:
        neg = ~pos
        if a.exclude:
            neg &= ~matrix(_read_table(a.exclude))
    direct = ancestors = annotated = None
    if a.annotations:
        ann = _read_table(a.annotations)
        direct = {g: set(t) for g, t in ann.groupby("gene")["term"]}
        ancestors = _ontology(a.obo).ancestors
        annotated = np.isin(genes, list(direct))
    par = _paralog_pairs(a.paralogs, a.ids)
    result = profile.gene_profile(
        pos,
        neg,
        genes,
        terms,
        popularity=_popularity(a.popularity, a.ids),
        paralogs=audit.paralog_map(par) if par is not None else None,
        direct=direct,
        ancestors=ancestors,
        annotated_any=annotated,
    )
    _write(result, a.output, a.format)


def cmd_split_dated_go(a) -> None:
    from geneleak.sources import goa

    codes = EXPERIMENTAL if a.evidence == "experimental" else set(a.evidence.split(","))
    namespace = {"P": "biological_process", "F": "molecular_function", "C": "cellular_component"}
    split, terms = splits.dated_go_split(
        goa.read_gaf(Path(a.gaf_now), aspect=a.aspect),
        goa.read_gaf(Path(a.gaf_then), aspect=a.aspect),
        _ontology(a.obo),
        pd.Timestamp(a.cutoff),
        codes,
        namespace=namespace[a.aspect],
        gene_column=a.gene_column,
        min_pos=a.min_pos,
        max_pos=a.max_pos,
        min_post=a.min_post,
        max_jaccard=a.max_jaccard if a.max_jaccard > 0 else None,
    )
    out = Path(a.output)
    _write(split, str(out))
    _write(terms, str(out.with_name(out.stem.removesuffix(".tsv") + "_terms.tsv")))


def cmd_split_temporal_pairs(a) -> None:
    from geneleak.pubmed import publication_dates

    reports = _read_table(a.reports, ("gene_a", "gene_b", "pmid"))
    split = splits.temporal_pair_split(
        reports, publication_dates(reports["pmid"]), pd.Timestamp(a.cutoff)
    )
    print(split["split"].value_counts().to_string(), file=sys.stderr)
    _write(split, a.output)


def cmd_split_homology(a) -> None:
    if bool(a.genes) == bool(a.pairs):
        raise SystemExit("give either --genes or --pairs")
    par = _paralog_pairs(a.paralogs, a.ids) or []
    if a.genes:
        genes = _read_list(a.genes)
        groups = splits.homology_groups(genes, par)
        fold = splits.gene_group_folds(genes, groups, a.folds, a.seed)
        _write(
            pd.DataFrame({"gene": fold.index, "family": groups[fold.index], "fold": fold}), a.output
        )
        return
    df = _read_table(a.pairs, ("gene_a", "gene_b"))
    pp = _pairs(df)
    genes = sorted({g for p in pp for g in p})
    groups = splits.homology_groups(genes, par)
    df["fold"] = splits.pair_group_folds(pp, groups, a.folds, a.seed)
    left_out = (df["fold"] < 0).mean()
    print(f"{left_out:.1%} of pairs cross folds and are left out", file=sys.stderr)
    _write(df, a.output)


def cmd_split_ontology(a) -> None:
    go = _ontology(a.obo)
    terms = _read_list(a.terms)
    gene_sets = None
    if a.gene_sets:
        gene_sets = splits.sets_from_long(_read_table(a.gene_sets))
    split = splits.ontology_term_split(
        terms,
        go,
        test_fraction=a.test_fraction,
        max_similarity=a.max_similarity,
        lineage=not a.no_lineage,
        gene_sets=gene_sets,
        max_gene_jaccard=a.max_gene_jaccard,
        seed=a.seed,
    )
    n = split["split"].value_counts()
    biggest = split["cluster"].value_counts().iloc[0] / len(split) if len(split) else 0.0
    print(
        f"{n.get('test', 0)} test and {n.get('train', 0)} training terms; largest cluster "
        f"{biggest:.0%} of terms",
        file=sys.stderr,
    )
    _write(split, a.output)


def cmd_negatives(a) -> None:
    pos_df = _read_table(a.positives, ("gene_a", "gene_b"))
    pos = _pairs(pos_df)
    forbidden = {frozenset(p) for p in pos}
    if a.exclude:
        forbidden |= {frozenset(p) for p in _pairs(_read_table(a.exclude))}
    neg, left = pairs.degree_matched_negatives(
        pos, lambda x, y: frozenset((x, y)) in forbidden, np.random.default_rng(a.seed)
    )
    if left:
        print(
            f"{left} gene slots could not be paired (a gene in most positives cannot be balanced)",
            file=sys.stderr,
        )
    out = pd.DataFrame(pos + neg, columns=["gene_a", "gene_b"])
    out["label"] = [1] * len(pos) + [0] * len(neg)
    _write(out, a.output)


def cmd_text_cutoff(a) -> None:
    from geneleak.pubmed import publication_dates

    text = _read_table(a.text, (a.pmid_column,))
    kept = splits.text_before_cutoff(
        text, publication_dates(text[a.pmid_column]), pd.Timestamp(a.cutoff), a.pmid_column
    )
    print(f"kept {len(kept)} of {len(text)} rows", file=sys.stderr)
    _write(kept, a.output)


def cmd_eval_per_query(a) -> None:
    df = _read_table(a.pairs, ("gene_a", "gene_b", "label", a.score_column))
    res = pairs.per_query_auroc_from_scored(
        _pairs(df),
        _labels(df),
        df[a.score_column].astype(float).to_numpy(),
        min_pos=a.min_pos,
        directed=a.directed,
    )
    if len(res):
        wmean = float(np.average(res["auroc"], weights=res["n_pos"]))
        print(
            f"{len(res)} queries ({int(res['n_pos'].sum())} positives), "
            f"weighted mean AUROC = {wmean:.4f}",
            file=sys.stderr,
        )
    else:
        print(f"0 queries with at least {a.min_pos} positives", file=sys.stderr)
    _write(res, a.output, a.format)


def _read_score_matrix(path: str) -> tuple[pd.DataFrame, pd.Series | None]:
    """Read a numeric model-score table, separating an optional leading non-numeric ID column."""
    df = pd.read_csv(path, sep="\t")
    row_ids: pd.Series | None = None
    first = df.columns[0]
    if not pd.api.types.is_numeric_dtype(df[first]):
        row_ids = df[first].astype(str)
        df = df.drop(columns=[first])
    num = df.apply(pd.to_numeric, errors="coerce")
    valid = [c for c in num.columns if num[c].notna().any()]
    if len(valid) < 3:
        raise SystemExit(f"{path}: need at least 3 numeric model columns")
    return num[valid], row_ids


def cmd_test_ranking(a) -> None:
    u_df, u_ids = _read_score_matrix(a.usual)
    c_df, c_ids = _read_score_matrix(a.controlled)
    common = [c for c in u_df.columns if c in c_df.columns]
    if len(common) < 3:
        raise SystemExit("need at least 3 shared model columns between --usual and --controlled")
    u_df, c_df = u_df[common], c_df[common]
    if a.replicates:

        def split_point(df: pd.DataFrame, ids: pd.Series | None):
            if ids is not None and (ids == "point").any():
                mask = (ids == "point").to_numpy()
                pt = df.loc[mask].iloc[0].to_numpy(dtype=float)
                reps = df.loc[~mask].to_numpy(dtype=float)
                return pt, reps
            arr = df.to_numpy(dtype=float)
            return np.nanmean(arr, axis=0), arr

        pu, ru = split_point(u_df, u_ids)
        pc, rc = split_point(c_df, c_ids)
        res = noise.compare_replicate_rankings(pu, ru, pc, rc, alpha=a.alpha)
    else:
        res = noise.compare_rankings(u_df, c_df, n_boot=a.n_boot, seed=a.seed, alpha=a.alpha)
    rows = [
        ("tau", f"{res['tau']:.4f}"),
        ("null_median", f"{res['two_median']:.4f}"),
        ("null_q05", f"{res['two_q05']:.4f}"),
        ("p_two", f"{res['p_two']:.4f}"),
        ("reproducibility", f"{res['null_median']:.4f}"),
        ("p_pairs_conservative", f"{res['p_pairs']:.4f}"),
        ("above_chance", f"{res['above_chance']:.4f}"),
        ("n_models", str(res["n_models"])),
        ("outcome", str(res["outcome"])),
    ]
    _write(pd.DataFrame(rows, columns=["metric", "value"]), a.output, a.format)


# --- parser ---------------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="geneleak", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(s, output_required=False):
        s.add_argument(
            "-o", "--output", required=output_required, help="output TSV (default: stdout)"
        )
        s.add_argument("--ids", choices=ID_TYPES, default="entrez", help="gene identifiers")

    def add_format(s):
        s.add_argument(
            "--format",
            choices=OUTPUT_FORMATS,
            default="tsv",
            help="output format: tsv (default), table or json",
        )

    s = sub.add_parser("profile-pairs", help="leakage profile of a pair benchmark")
    s.add_argument("--train", required=True, help="gene_a, gene_b, label")
    s.add_argument("--test", required=True, help="gene_a, gene_b, label")
    s.add_argument("--popularity", help="'gene2pubmed' or a table gene, n_articles")
    s.add_argument("--paralogs", help="'ensembl' or a table gene_a, gene_b")
    s.add_argument("--annotations", help="gene, term table; multifunctionality = terms per gene")
    common(s)
    add_format(s)
    s.set_defaults(func=cmd_profile_pairs)

    s = sub.add_parser("profile-genes", help="leakage profile of a gene x term benchmark")
    s.add_argument("--labels", required=True, help="positives: gene, term")
    s.add_argument("--negatives", help="explicit negatives: gene, term")
    s.add_argument("--universe", help="gene list; negatives = universe minus positives")
    s.add_argument("--exclude", help="gene, term pairs that are not negatives (e.g. any evidence)")
    s.add_argument("--popularity", help="'gene2pubmed' or a table gene, n_articles")
    s.add_argument("--paralogs", help="'ensembl' or a table gene_a, gene_b")
    s.add_argument("--annotations", help="direct annotations gene, term (for C2 and C4)")
    s.add_argument("--obo", help="ontology for C2 (default: download go-basic.obo)")
    common(s)
    add_format(s)
    s.set_defaults(func=cmd_profile_genes)

    s = sub.add_parser("split-dated-go", help="GO test dated by the publication of the evidence")
    s.add_argument("--gaf-now", required=True, help="current GAF release")
    s.add_argument("--gaf-then", required=True, help="GAF release at the cutoff")
    s.add_argument("--cutoff", required=True, help="date of the cutoff release (YYYY-MM-DD)")
    s.add_argument("--obo", help="ontology (default: download go-basic.obo)")
    s.add_argument("--aspect", choices=["P", "F", "C"], default="P")
    s.add_argument("--evidence", default="experimental", help="'experimental' or codes: IDA,IMP")
    s.add_argument("--gene-column", default="db_object_symbol", help="GAF column used as gene ID")
    s.add_argument("--min-pos", type=int, default=20)
    s.add_argument("--max-pos", type=int, default=1000)
    s.add_argument("--min-post", type=int, default=5)
    s.add_argument("--max-jaccard", type=float, default=0.5, help="0 keeps redundant terms")
    s.add_argument("-o", "--output", required=True, help="split TSV; terms go to *_terms.tsv")
    s.set_defaults(func=cmd_split_dated_go)

    s = sub.add_parser("split-temporal-pairs", help="train/test pairs by date of first report")
    s.add_argument("--reports", required=True, help="gene_a, gene_b, pmid (one row per report)")
    s.add_argument("--cutoff", required=True, help="YYYY-MM-DD")
    common(s)
    s.set_defaults(func=cmd_split_temporal_pairs)

    s = sub.add_parser("split-homology", help="folds that keep paralogue families together")
    s.add_argument("--genes", help="gene list (gene-level benchmark)")
    s.add_argument("--pairs", help="pair table (pair benchmark); adds a fold column, -1 = left out")
    s.add_argument("--paralogs", default="ensembl", help="'ensembl' or a table gene_a, gene_b")
    s.add_argument("--folds", type=int, default=5)
    s.add_argument("--seed", type=int, default=0)
    common(s)
    s.set_defaults(func=cmd_split_homology)

    s = sub.add_parser("split-ontology", help="test terms far from every training term")
    s.add_argument("--terms", required=True, help="term list")
    s.add_argument("--obo", help="ontology (default: download go-basic.obo)")
    s.add_argument("--test-fraction", type=float, default=0.2)
    s.add_argument(
        "--max-similarity",
        type=float,
        default=0.5,
        help="highest ancestor Jaccard allowed between a test and a training term",
    )
    s.add_argument(
        "--no-lineage",
        action="store_true",
        help="allow an ancestor and its descendant on opposite sides",
    )
    s.add_argument("--gene-sets", help="gene, term table to also link redundant terms")
    s.add_argument("--max-gene-jaccard", type=float, help="gene-set Jaccard that links two terms")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-o", "--output", help="output TSV (default: stdout)")
    s.set_defaults(func=cmd_split_ontology)

    s = sub.add_parser("negatives", help="degree-matched negatives for positive pairs")
    s.add_argument("--positives", required=True, help="gene_a, gene_b")
    s.add_argument("--exclude", help="pairs never used as negatives (e.g. every known positive)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-o", "--output", help="output TSV (default: stdout)")
    s.set_defaults(func=cmd_negatives)

    s = sub.add_parser("text-cutoff", help="input text published before the cutoff")
    s.add_argument("--text", required=True, help="table with a PMID column")
    s.add_argument("--cutoff", required=True, help="YYYY-MM-DD")
    s.add_argument("--pmid-column", default="pmid")
    s.add_argument("-o", "--output", help="output TSV (default: stdout)")
    s.set_defaults(func=cmd_text_cutoff)

    s = sub.add_parser("eval-per-query", help="per-query-gene AUROC from scored test pairs")
    s.add_argument("--pairs", required=True, help="TSV with gene_a, gene_b, label, score")
    s.add_argument("--score-column", default="score", help="column of model scores")
    s.add_argument("--min-pos", type=int, default=5, help="minimum positive partners per query")
    s.add_argument("--directed", action="store_true", help="treat gene_a as the only query gene")
    s.add_argument("-o", "--output", help="output path (default: stdout)")
    add_format(s)
    s.set_defaults(func=cmd_eval_per_query)

    s = sub.add_parser(
        "test-ranking", help="test ranking shift against the two-sample bootstrap null"
    )
    s.add_argument(
        "--usual", required=True, help="TSV of per-unit AUROCs (rows=terms/tasks, cols=models)"
    )
    s.add_argument("--controlled", required=True, help="same table for the controlled evaluation")
    s.add_argument(
        "--replicates",
        action="store_true",
        help="rows are precomputed bootstrap replicates (row labelled 'point' = point estimate)",
    )
    s.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates (default: 1000)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("-o", "--output", help="output path (default: stdout)")
    add_format(s)
    s.set_defaults(func=cmd_test_ranking)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
