# geneleak: audit gene benchmarks and build leakage-controlled splits

Benchmarks of gene representations (sequence, expression, network and text models) leak: test
annotations whose evidence was published before the cutoff, hub genes and popularity that
separate the classes without biology, paralogues across folds, duplicated pairs, input text
derived from the labels. This repository contains

1. **`geneleak`**, a Python library and command line tool that measures the leakage profile of
   any gene benchmark without training a model and builds the controlled splits that remove
   each leak;
2. **the controlled splits** used in the paper ([`splits/`](splits/README.md));
3. **the code that reproduces every number of the paper** ([`benchmarks/`](benchmarks/),
   `reproduce.sh`).

## Install

```sh
uv sync                 # or: pip install -e .
uv run geneleak -h
```

Python >= 3.11. Downloads (NCBI gene2pubmed, Ensembl paralogues, go-basic.obo, PubMed dates)
are cached in `data/`, or in `$GENELEAK_DATA` when set. Set `NCBI_API_KEY` to query PubMed
faster.

## Use it on your benchmark

Each practice recommended in the paper has a command (and a function behind it). Tables are
tab-separated with a header: pairs have `gene_a`, `gene_b` and `label` or `pmid`; labels have
`gene`, `term`. Gene IDs are Entrez IDs by default (`--ids symbol` or `ensembl` otherwise).

| Practice | Command | Function |
| --- | --- | --- |
| (i) Compute the leakage profile before using a benchmark | `geneleak profile-pairs`, `geneleak profile-genes` | `profile.pair_profile`, `profile.gene_profile` |
| (ii) Date function tests by the publication of the evidence | `geneleak split-dated-go` | `splits.dated_go_split`, `splits.dated_function_split` |
| (ii) Restrict the input text of text models to the cutoff | `geneleak text-cutoff` | `splits.text_before_cutoff` |
| Date pair tests by their first report | `geneleak split-temporal-pairs` | `splits.temporal_pair_split` |
| (iii) Degree-matched negatives for pair tasks | `geneleak negatives` | `pairs.degree_matched_negatives` |
| (iii) Per-query-gene evaluation | (Python) | `pairs.query_sets`, `pairs.per_query_auroc` |
| (iv) Keep paralogue families within folds | `geneleak split-homology` | `splits.gene_group_folds`, `splits.pair_group_folds` |
| Test terms far from every training term (term generalisation) | `geneleak split-ontology` | `splits.ontology_term_split` |
| (vi) Claim a ranking change only beyond the noise of both rankings | (Python) | `noise.two_sample_taus`, `noise.summary` |

### Examples

Profile of a pair benchmark, with popularity and paralogues downloaded and mapped to symbols:

```sh
geneleak profile-pairs --train train.tsv --test test.tsv \
    --popularity gene2pubmed --paralogs ensembl --ids symbol
```

```
code  statistic                                          value  reading
B1    test pairs with no gene seen in training           1.00   1 = gene-disjoint
B2    test positives with a training positive between ...0.10   0 = no leak
B7    test pairs also in training                        0.00   0 = no leak
C1    AUROC of gene popularity (sum over the pair)       0.51   0.5 = no shortcut
C3    AUROC of how often each gene occurs in the test set 0.54  0.5 = no shortcut
```

(GGI with degree-matched negatives; with the original random negatives C3 is 0.90, i.e. the
benchmark is solved by counting how often each gene appears.)

GO test dated by the publication of the evidence, from two GOA releases:

```sh
geneleak split-dated-go --gaf-now goa_human.gaf.237.gz --gaf-then goa_human.gaf.204.gz \
    --cutoff 2021-02-16 --aspect P -o go_2021.tsv      # also writes go_2021_terms.tsv
```

Family-disjoint folds for a pair benchmark (adds a `fold` column; -1 = pair crosses folds):

```sh
geneleak split-homology --pairs pairs.tsv --paralogs ensembl --folds 5 -o pairs_folds.tsv
```

Held-out GO terms that share no lineage and at most half their ancestors with any training
term, for models that generalise across terms:

```sh
geneleak split-ontology --terms terms.txt --test-fraction 0.2 --max-similarity 0.5 -o terms.tsv
```

In Python:

```python
from geneleak import profile, splits, pairs

prof = profile.pair_profile(train_pairs, y_train, test_pairs, y_test, popularity=counts)
folds = splits.gene_group_folds(genes, splits.homology_groups(genes, paralog_pairs), n_folds=5)
negatives, _ = pairs.degree_matched_negatives(positives, reject=lambda a, b: False, rng=rng)
```

## Library layout

```
src/geneleak/
  profile.py     leakage profile of pair and gene x term benchmarks
  splits.py      dated, temporal, homology-aware and ontology-distance splits
  pairs.py       degree-matched negatives, gene-disjoint folds, per-query evaluation, pair probes
  audit.py       one statistic per leakage type of the taxonomy (used by profile.py)
  noise.py       noise criterion for ranking changes (two-sample bootstrap null)
  probes.py      linear and kNN probes on frozen embeddings
  temporal.py    annotation-date versus publication-date holdouts
  cli.py         the `geneleak` command
  sources/       GOA, GO, NCBI, Ensembl, GeneRIF, HPO, Zhong et al. readers and downloaders
```

## Reproduce the paper

The paper audits the 38 embeddings of Zhong et al. (Zenodo 16764517) plus five recent ones
(Qwen3 text embeddings of NCBI summaries and of GeneRIFs, ESM C 600M, Geneformer V2 104M and
316M) on GO function prediction, the Gene2vec gene-gene interaction benchmark, synthetic
lethality and negative genetic interactions (BioGRID), OMIM disease genes and the six
Geneformer gene classification tasks.

```sh
uv sync --all-extras        # extras: figures, text (torch from the ROCm index)
uv run pytest
./reproduce.sh              # every table and figure, in dependency order (about 10 h)
./reproduce.sh --no-gpu     # reuse cached text and protein embeddings
./reproduce.sh --from omim  # resume at a step
```

`reproduce.sh` downloads every input on first use and ends by exporting `splits/` and the
paper's figures and tables. The text encoders and Geneformer V2 run on a GPU; torch is taken
from the ROCm 6.4 index (AMD). For CUDA, change the `pytorch-rocm` index in `pyproject.toml`
and in the header of `benchmarks/encode_esmc.py`, which runs in its own environment because
the `esm` package pins an old `transformers`.

```
benchmarks/      one script per benchmark or analysis, plus data fetching and model building
figures/         figures and supplementary tables of the paper, from results/ only
pilots/          pilot 1 (share of "new" GO annotations backed by older articles)
splits/          released controlled splits
results/         summary tables of every analysis (scores and large files are not committed)
docs/review/     literature review: 15 papers scored on the 17 leakage types, search log
```

Figures and tables can be rebuilt from the committed summaries without rerunning anything:
`uv run --extra figures python figures/make_figures.py` and `uv run python figures/make_tables.py`.

## Licence

Code: MIT (`LICENSE`). Released data (`splits/`, summary tables in `results/`, `docs/review/`):
CC BY 4.0. They derive in part from GO and UniProt-GOA (CC BY 4.0), BioGRID (MIT), Gene2vec
(MIT), the folds of Zhong et al. (BSD 3-Clause) and Ensembl; the required notices and
citations are in `THIRD_PARTY_NOTICES.md`. Resources the scripts download but this repository
does not redistribute (OMIM labels, HPO, model weights and embeddings) remain under their own
terms.

