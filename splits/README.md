# Leakage-controlled splits

The controlled evaluations of the paper, as plain tab-separated tables. Genes are NCBI Entrez
IDs; the 11,355 genes are those with all 38 embeddings of Zhong et al. (2025). Regenerate with
`uv run python benchmarks/export_splits.py`; the GO splits are built with
`geneleak.splits.dated_go_split` and checked against the term lists of the paper's runs.

## `go_dated/`: GO tests dated by the publication of the evidence

`P_<release>.tsv.gz` has one row per (term, gene) with a role; the cutoff releases are GOA 204
(16 Feb 2021), 214 (2 Feb 2023) and 221 (9 Feb 2024), the current release is GOA 237 (8 Jul
2026), labels are experimental annotations propagated along `is_a` and `part_of`.

| role | meaning |
| --- | --- |
| `train_positive` | experimental annotation at the cutoff: the only labels to train on |
| `test_positive` | new since the cutoff, every dated supporting article published after it |
| `test_excluded` | new since the cutoff but backed by evidence already published (or undated): leave out of both classes |
| `annotated` | annotated now with any evidence: not a negative |

Negatives are the genes of `universe_P.txt` (genes with a Biological Process annotation in GOA
237) that have no row for the term. Train on `train_positive` against the rest of the universe,
score genes out of fold (random or family-disjoint gene folds), and compute AUROC per term of
`test_positive` against negatives. `P_<release>_terms.tsv` lists the terms (non-redundant,
20 to 1,000 positives, at least 5 test positives) and their counts.

Using text models: restrict their input text to articles published before the cutoff
(`geneleak text-cutoff`), or post-cutoff evidence re-enters through the input.

## `pairs/`: pair benchmarks

`ggi.tsv.gz`, `sl.tsv.gz`, `ng.tsv.gz`: columns `setting`, `fold`, `side` (train/test),
`gene_a`, `gene_b`, `label`.

- `degree_matched`: the positives of the original folds (Gene2vec's train/test split for GGI;
  Zhong et al.'s gene-disjoint folds for SL and NG) with negatives drawn by shuffling the genes
  of the positives, so each gene is as frequent among negatives as among positives. GGI
  negatives also exclude pairs sharing a Biological Process term in January 2018.
- `temporal` (SL, NG): positives first reported in BioGRID 4.4.240 before 1 January 2019 (SL)
  or 2021 (NG) for training, later ones for testing, with degree-matched negatives.

## `gene_families.tsv`

Paralogue family of every gene (connected components of Ensembl paralogue pairs with at least
30% identity; singletons have their own family). Use it as groups for family-disjoint folds
(`geneleak.splits.gene_group_folds`, `pair_group_folds`).

## Licence and sources

These files are released under CC BY 4.0 and derive from: GO and UniProt-GOA annotations
(CC BY 4.0), BioGRID 4.4.240 (MIT), the Gene2vec GGI pairs of Du et al. (2019) (MIT), the SL/NG
folds of Zhong et al. (2025), github.com/ylaboratory/gene-embedding-benchmarks (BSD 3-Clause),
and Ensembl paralogues (no restrictions). Required notices and citations are in
`THIRD_PARTY_NOTICES.md`. OMIM-derived labels are not redistributed (OMIM terms of use);
`benchmarks/omim_benchmark.py` rebuilds the OMIM evaluation from Zhong et al.'s label files.
Geneformer tasks: their Hugging Face dataset (`benchmarks/geneformer_tasks.py`).
