"""Export the leakage-controlled splits used in the paper to splits/ (small, committed).

  splits/go_dated/       publication-dated GO tests: GOA 237 (8 July 2026) against the cutoff
                         releases 204, 214 and 221; one long table per cutoff (term, gene, role)
                         and the selected terms with their counts
  splits/pairs/          GGI, SL and NG with degree-matched negatives on the original folds,
                         and the temporal splits of SL and NG (setting, fold, side, pair, label)
  splits/gene_families.tsv  paralogue families (Ensembl, >= 30% identity) of the 11,355 genes,
                         for family-disjoint folds

The GO splits are rebuilt with geneleak.splits.dated_go_split and checked against the term
lists of benchmarks/go_ladder.py, so the library and the paper use the same split.

    uv run python benchmarks/export_splits.py
"""

import argparse

import genetic_interactions
import ggi_ranking
import pandas as pd
from go_ladder import NAMESPACES, load_gaf

from geneleak import PROJECT_ROOT, RESULTS_DIR, splits
from geneleak import models as registry
from geneleak.evidence import EXPERIMENTAL
from geneleak.sources import ensembl, goa, ncbi, ontology

OUT = PROJECT_ROOT / "splits"
CURRENT = 237
CUTOFFS = [204, 214, 221]


def export_go(aspect: str) -> None:
    releases = {r.number: r for r in goa.list_releases()}
    sym2entrez = ncbi.symbol_to_entrez(ncbi.download_gene_info())
    go = ontology.read_obo(ontology.download())
    genes = set(registry.load("ESM2").index)
    now = load_gaf(releases[CURRENT], sym2entrez, genes, aspect)
    out = OUT / "go_dated"
    out.mkdir(parents=True, exist_ok=True)
    universe = sorted(set(now["entrez"]))
    (out / f"universe_{aspect}.txt").write_text("\n".join(universe) + "\n")
    for c in CUTOFFS:
        then = load_gaf(releases[c], sym2entrez, genes, aspect)
        split, terms = splits.dated_go_split(
            now,
            then,
            go,
            pd.Timestamp(releases[c].date),
            EXPERIMENTAL,
            namespace=NAMESPACES[aspect],
            gene_column="entrez",
        )
        saved = RESULTS_DIR / "go_ladder" / f"terms_{aspect}_{c}.tsv"
        if saved.exists():
            expected = set(pd.read_csv(saved, sep="\t")["go_id"])
            if expected != set(terms["term"]):
                raise SystemExit(f"cutoff {c}: terms differ from {saved}")
        name = f"{aspect}_{c}"
        split.to_csv(out / f"{name}.tsv.gz", sep="\t", index=False)
        terms.assign(cutoff_date=releases[c].date, current_release=CURRENT).to_csv(
            out / f"{name}_terms.tsv", sep="\t", index=False
        )
        n = split["role"].value_counts()
        print(
            f"GO {name}: {len(terms)} terms, {n['train_positive']} training positives, "
            f"{n['test_positive']} test positives, {n['test_excluded']} excluded"
        )


def export_families() -> None:
    genes = sorted(registry.load("ESM2").index)
    par = ensembl.read_paralogs(ensembl.download_paralogs())
    to_entrez = ncbi.ensembl_to_entrez(ncbi.download_gene_info())
    pairs = [
        (to_entrez[a], to_entrez[b])
        for a, b in zip(par["gene"], par["paralog"], strict=True)
        if a in to_entrez and b in to_entrez
    ]
    fam = splits.homology_groups(genes, pairs)
    fam.reset_index().to_csv(OUT / "gene_families.tsv", sep="\t", index=False)
    sizes = fam.value_counts()
    print(f"families: {len(sizes)} for {len(fam)} genes, {int((sizes > 1).sum())} with paralogues")


def _rows(setting: str, folds: list[dict]) -> list[pd.DataFrame]:
    out = []
    for k, f in enumerate(folds):
        for side in ("train", "test"):
            df = pd.DataFrame(f[side], columns=["gene_a", "gene_b"])
            out.append(df.assign(setting=setting, fold=k, side=side, label=f[f"y_{side}"]))
    return out


def export_pairs() -> None:
    out = OUT / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["setting", "fold", "side", "gene_a", "gene_b", "label"]
    genes = set(registry.load("ESM2").index)
    for task in ("sl", "ng"):
        settings = genetic_interactions.build_settings(task, genes, seeds=1)
        rows = _rows("degree_matched", settings["matched0"]) + _rows(
            "temporal", settings["temporal"]
        )
        pd.concat(rows)[cols].to_csv(out / f"{task}.tsv.gz", sep="\t", index=False)
        print(f"{task}: written")
    _, matched, _ = ggi_ranking.build_benchmarks(seeds=1)
    folds = [
        {
            "train": matched[0]["train"][0],
            "y_train": matched[0]["train"][1],
            "test": matched[0]["test"][0],
            "y_test": matched[0]["test"][1],
        }
    ]
    pd.concat(_rows("degree_matched", folds))[cols].to_csv(
        out / "ggi.tsv.gz", sep="\t", index=False
    )
    print("ggi: written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["go", "families", "pairs"], nargs="*")
    parser.add_argument("--aspects", nargs="+", default=["P"], choices=list(NAMESPACES))
    args = parser.parse_args()
    todo = args.only or ["go", "families", "pairs"]
    OUT.mkdir(exist_ok=True)
    if "go" in todo:
        for aspect in args.aspects:
            export_go(aspect)
    if "families" in todo:
        export_families()
    if "pairs" in todo:
        export_pairs()


if __name__ == "__main__":
    main()
