# Paper review: search log

Inclusion: papers from 2016 to 2026 that propose or compare gene representations (embeddings
or foundation models) and evaluate them on gene-level tasks (gene function or properties,
gene-gene pairs, gene-disease, perturbation of genes). Papers whose main subject is leakage in
these benchmarks are kept apart as related work, not scored in the matrix.

Each included paper is scored on the 17 types of the taxonomy (A1-D2): `yes` (controls it in
its own gene-level evaluations), `partial`, `no` (applies, not controlled), `na` (does not
apply) or `unknown` (not stated). Scores and one-line reasons are in `paper_review.tsv`.

## Round 1 (2026-10-17 and 2026-10-22): seed list

Gene2vec, BioConceptVec, Mashup, Geneformer, scGPT (bioRxiv v2), GenePT, GeneCompass,
Zhong et al. (bioRxiv v2), Kan-Tor et al. (arXiv 2412.04075).

## Round 2 (2026-11-16): web search

Queries (web search, extended mode):

1. benchmark gene embeddings foundation models gene-level tasks evaluation 2025
2. single-cell foundation model gene embeddings evaluation gene function prediction scFoundation UCE Geneformer comparison
3. large language model gene embeddings gene function protein interaction prediction scELMo GenePT alternatives evaluation
4. gene representation learning knowledge graph protein interaction network embeddings benchmark gene disease association evaluation 2024
5. scELMo embeddings from language models single-cell gene embeddings evaluation
6. gene embeddings benchmark protein network STRING embeddings gene function prediction 2025 bioRxiv text versus omics

Included and scored (6):

| Paper | Source read |
| --- | --- |
| Hedley et al. 2026, GenePT Revisited | bioRxiv 10.64898/2026.04.16.718976 (full HTML) |
| Brechtmann et al. 2023, input data modality choices | NAR Genomics and Bioinformatics, PMC10629286 |
| Liu et al. 2026, scEval | Advanced Science, PMC13170260 (gene-level tasks only; Methods partly summarised) |
| Liu et al. 2026, scELMo | Patterns, PMC12921509 |
| Zheng et al. 2025, PRISME | arXiv 2507.07367 |
| Gualdi et al. 2024, KG embeddings for gene-disease | bioRxiv 10.1101/2024.01.11.575314 |

Related work on leakage (not scored): Wu et al. 2026, "When gene summaries reveal the answers:
Gene Ontology circularity in gene embedding benchmarks", arXiv 2611.11118.

Included but not readable (pending): CellFM (Nature Communications 2025; login wall), "Guidance
for high-quality functional gene embeddings from large language models" (bioRxiv
2026.04.30.721875; access refused).

Considered and left out: DNA foundation model benchmarks (variant and genomic tasks, not
gene-level representations), METAGENE-1 (metagenomic), UCE (cell-level evaluation only).
