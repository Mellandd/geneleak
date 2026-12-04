"""Leakage profile of each benchmark: the statistics of geneleak.audit on the benchmark as it is
usually evaluated (its own split and negatives).

Benchmarks:
  go    GO Biological Process with the 38 Zhong et al. embeddings: experimental annotations in
        GOA 237 (July 2026), the 162 non-redundant terms of the February 2021 cutoff, negatives
        = genes with no annotation to the term (any evidence), random gene folds
  ggi   Gene2vec gene-gene interaction benchmark, original train/test split
  sl    synthetic lethality, Zhong et al.'s pairs and folds (BioGRID 4.4.240)
  ng    negative genetic interaction, idem

Codes refer to the taxonomy (A1 temporal, B1 gene identity, B2 homology, B3 shared study,
B4 ontology redundancy, B7 duplicates, C1 popularity, C2 multifunctionality, C3 hubs,
C4 unannotated negatives). Types already measured elsewhere (A1 for GO, A3, B6) are not
repeated here.

    uv run --extra probes python benchmarks/leakage_profile.py
"""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from genetic_interactions import SYSTEMS, biogrid_pairs, first_publication, load_zhong_splits
from ggi_ranking import GOA_2018, PMID_EARLY_2018, clean, load_split
from go_ladder import build_context, build_cutoff, load_gaf

from geneleak import RESULTS_DIR, audit
from geneleak import models as registry
from geneleak.evidence import EXPERIMENTAL
from geneleak.sources import ensembl, goa, ncbi

OUT_DIR = RESULTS_DIR / "leakage_profile"
REFERENCE_YEAR = 2020  # A1 for pair benchmarks: share of positives published before it


def entrez_paralogs() -> dict[str, set[str]]:
    paralogs = ensembl.read_paralogs(ensembl.download_paralogs())
    ens2entrez = ncbi.ensembl_to_entrez(ncbi.download_gene_info())
    pairs = zip(paralogs["gene"].map(ens2entrez), paralogs["paralog"].map(ens2entrez), strict=True)
    return audit.paralog_map((a, b) for a, b in pairs if pd.notna(a) and pd.notna(b))


def direct_terms(gaf: pd.DataFrame, evidence=None) -> dict[str, set[str]]:
    if evidence is not None:
        gaf = gaf[gaf["evidence_code"].isin(evidence)]
    out = defaultdict(set)
    for g, t in zip(gaf["entrez"], gaf["go_id"], strict=True):
        out[g].add(t)
    return out


def go_profile(paralogs) -> list[dict]:
    releases = {r.number: r for r in goa.list_releases()}
    ctx = build_context(releases[237], "P")
    args = argparse.Namespace(min_pos=20, max_pos=1000, min_post=5)
    cut = build_cutoff(ctx, releases[204], args)
    terms = cut["terms"]["go_id"].tolist()
    Y = ctx.matrix(ctx.exp_now, terms)
    neg = ~ctx.matrix(ctx.any_now, terms)

    gaf = load_gaf(releases[237], ctx.sym2entrez, ctx.genes_all, "P")
    direct = direct_terms(gaf, EXPERIMENTAL)
    annotated = np.array([g in direct for g in ctx.universe])
    mf = audit.multifunctionality(direct, ctx.universe, terms, ctx.go.ancestors)
    support = [
        [ctx.support[(g, t)].pmids for g in np.array(ctx.universe)[Y[:, j]]]
        for j, t in enumerate(terms)
    ]
    stats = {
        "B2 homologous positives": audit.homologous_positives(Y, ctx.universe, paralogs),
        "B3 positives sharing an article": audit.shared_evidence(support),
        "B4 redundant terms": 1 - len(terms) / cut["n_eligible"],
        "C1 popularity AUROC": audit.term_auroc(np.log1p(ctx.popularity), Y, neg),
        "C2 multifunctionality AUROC": audit.term_auroc(mf, Y, neg),
        "C4 negatives with no experimental annotation": audit.unannotated_negatives(neg, annotated),
        "C4 negatives in 2021 that are positives in 2026": audit.latent_positives(
            cut["neg_then"], Y
        ),
    }
    return [{"benchmark": "go", "statistic": k, "value": v} for k, v in stats.items()]


def pair_stats(name, folds, paralogs, popularity, mf_counts, raw=None, dates=None, studies=None):
    """Averaged over folds: each fold is (train pairs, train labels, test pairs, test labels).
    `raw` = (train, test) pairs before deduplication, for B7 when the folds are already clean."""
    rows = defaultdict(list)
    for train, y_train, test, y_test in folds:
        train_pos = [p for p, y in zip(train, y_train, strict=True) if y]
        test_pos = [p for p, y in zip(test, y_test, strict=True) if y]
        overlap = audit.component_overlap(train, test)
        rows["B1 test pairs with no gene seen in training"].append(overlap["seen_0"])
        rows["B2 test positives with a homologous training positive"].append(
            audit.homologous_positive_pairs(train_pos, test_pos, paralogs)
        )
        if studies is not None:
            rows["B3 test positives sharing a study with training"].append(
                audit.shared_study(
                    [studies.get(tuple(sorted(p)), set()) for p in train_pos],
                    [studies.get(tuple(sorted(p)), set()) for p in test_pos],
                )
            )
        rows["C1 popularity AUROC"].append(audit.pair_score_auroc(test, y_test, popularity))
        rows["C2 multifunctionality AUROC"].append(audit.pair_score_auroc(test, y_test, mf_counts))
        rows["C3 test occurrence AUROC"].append(audit.occurrence_auroc(test, y_test))
        rows["C3 positives touching the 3 top genes"].append(audit.hub_concentration(test_pos))
        if raw is None:
            for k, v in audit.duplicate_pairs(train, test).items():
                rows[f"B7 test pairs duplicated {k}"].append(v)
        if dates is not None:
            years = [dates[tuple(sorted(p))].year for p in test_pos if tuple(sorted(p)) in dates]
            rows[f"A1 test positives published before {REFERENCE_YEAR}"].append(
                np.mean(np.array(years) < REFERENCE_YEAR)
            )
    out = [{"benchmark": name, "statistic": k, "value": float(np.mean(v))} for k, v in rows.items()]
    if raw is not None:
        dup = audit.duplicate_pairs(*raw)
        out += [
            {"benchmark": name, "statistic": f"B7 test pairs duplicated {k}", "value": v}
            for k, v in dup.items()
        ]
    return out


def ggi_profile(paralogs, genes) -> list[dict]:
    sym2entrez = ncbi.symbol_to_entrez(ncbi.download_gene_info())
    raw = {s: load_split(s) for s in ("train", "test")}
    std = {s: clean(*raw[s], sym2entrez, genes) for s in raw}
    gaf = goa.read_gaf(goa.GOA_DIR / f"goa_human.gaf.{GOA_2018}.gz", aspect="P")
    gaf["entrez"] = gaf["db_object_symbol"].map(sym2entrez)
    mf = {g: len(t) for g, t in direct_terms(gaf).items()}
    pop = np.log1p(ncbi.publication_counts(max_pmid=PMID_EARLY_2018))
    folds = [(*std["train"], *std["test"])]
    return pair_stats(
        "ggi", folds, paralogs, pop.to_dict(), mf, raw=(raw["train"][0], raw["test"][0])
    )


def interaction_profile(task, paralogs, genes, mf) -> list[dict]:
    folds = [
        (f["train"], f["y_train"], f["test"], f["y_test"]) for f in load_zhong_splits(task, genes)
    ]
    reports = biogrid_pairs(SYSTEMS[task], genes)
    studies = reports.groupby(["a", "b"])["pmid"].agg(set).to_dict()
    dates = first_publication(SYSTEMS[task], genes).to_dict()
    pop = np.log1p(ncbi.publication_counts())
    return pair_stats(task, folds, paralogs, pop.to_dict(), mf, dates=dates, studies=studies)


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    paralogs = entrez_paralogs()
    genes = set(registry.load("ESM2").index)
    releases = {r.number: r for r in goa.list_releases()}
    sym2entrez = ncbi.symbol_to_entrez(ncbi.download_gene_info())
    gaf = load_gaf(releases[237], sym2entrez, genes, "P")
    mf_now = {g: len(t) for g, t in direct_terms(gaf, EXPERIMENTAL).items()}

    rows = go_profile(paralogs) + ggi_profile(paralogs, genes)
    for task in SYSTEMS:
        rows += interaction_profile(task, paralogs, genes, mf_now)
    table = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "profile.tsv", sep="\t", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(table.pivot(index="statistic", columns="benchmark", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
