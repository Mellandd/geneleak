# Third-party data and notices

The code of this repository is under the MIT licence (`LICENSE`). The data files it ships
(`splits/`, the summary tables in `results/`, `docs/review/`) are released under the Creative
Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/), and are derived in part from the third-party
resources below, whose terms continue to apply to the parts derived from them.

## Redistributed in derived form

| Resource | Used in | Licence |
| --- | --- | --- |
| Gene Ontology (go-basic.obo) and GO annotations, GO Consortium | `splits/go_dated/` | CC BY 4.0 |
| UniProt-GOA human annotation releases 204, 214, 221 and 237 (EMBL-EBI) | `splits/go_dated/` | CC BY 4.0 (UniProt) |
| BioGRID 4.4.240 (synthetic lethality, negative genetic interactions) | `splits/pairs/sl.tsv.gz`, `ng.tsv.gz` | MIT |
| Gene2vec gene-gene interaction benchmark (Du et al., 2019) | `splits/pairs/ggi.tsv.gz` | MIT |
| Fold assignments of Zhong et al. (2025), gene-embedding-benchmarks | `splits/pairs/sl.tsv.gz`, `ng.tsv.gz` | BSD 3-Clause |
| Ensembl human paralogues (BioMart) | `splits/gene_families.tsv` | no restrictions |
| NCBI Gene (gene_info, gene2pubmed, GeneRIF) and PubMed dates | gene identifiers, summary tables | no NCBI restrictions |

Summary tables in `results/` contain evaluation statistics only (AUROC, ranks, counts). No
OMIM-derived gene-disease list, embedding or model weight is redistributed.

**Gene Ontology.** Gene Ontology Consortium data and data products are licensed under CC BY 4.0.
Releases used: go-basic.obo downloaded on 6 October 2026; GOA human releases 204 (16 February
2021), 214 (2 February 2023), 221 (9 February 2024) and 237 (8 July 2026). Please cite
Ashburner et al. (2000) Nat Genet 25:25-29 and The Gene Ontology Consortium (2023) Genetics
224(1):iyad031. Disclaimer: the GO Consortium provides its data as is, without warranty.

**UniProt-GOA.** Copyright UniProt Consortium. "We have chosen to apply the Creative Commons
Attribution 4.0 International (CC BY 4.0) License to all copyrightable parts of our
databases." https://ftp.uniprot.org/pub/databases/uniprot/LICENSE

**BioGRID.** Please also cite Stark et al. (2006) Nucleic Acids Res 34:D535-9 and Oughtred et
al. (2021) Protein Sci 30(1):187-200.

```
The MIT License (MIT)
Copyright © 2005 Mike Tyers Lab

Permission is hereby granted, free of charge, to any person obtaining a copy of this software, download files, and associated documentation files (the Software), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.```

**Gene2vec.** Du J, Jia P, Dai Y, et al. (2019) Gene2vec: distributed representation of genes
based on co-expression. BMC Genomics 20(Suppl 1):82.

```
MIT License

Copyright (c) 2018 Jingcheng Du

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

**gene-embedding-benchmarks.** Zhong J, Li L, Dannenfelser R, Yao V (2025) Benchmarking gene
embeddings from sequence, expression, network, and text models for functional prediction
tasks. bioRxiv 10.1101/2025.01.29.635607. Their embeddings (Zenodo 16764517, CC BY 4.0) are
downloaded by the scripts, not redistributed.

```
BSD 3-Clause License

Copyright (c) 2020, ylaboratory
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

**Ensembl.** "Ensembl imposes no restrictions on access to, or use of, the data provided and
the software used to analyse and present it." Cite Dyer et al., Ensembl 2025, Nucleic Acids
Res 53:D948-D957.

**NCBI.** NCBI places no restrictions on the use or distribution of the data in its molecular
databases; submitters may claim rights to some records. Source: NCBI Gene and PubMed, National
Library of Medicine.

## Used but not redistributed

The reproduction scripts download these resources and models; they are used under their own
terms and nothing derived from them except evaluation statistics is shipped here.

- OMIM gene-disease associations, through the label files of Zhong et al. (OMIM terms of use).
- Human Phenotype Ontology annotations (HPO terms of use).
- Geneformer gene classification tasks (Hugging Face dataset ctheodoris/Genecorpus-30M,
  Apache-2.0) and Geneformer V2 models (ctheodoris/Geneformer, Apache-2.0).
- Qwen3-Embedding-0.6B (Qwen, Apache-2.0), NeuML/pubmedbert-base-embeddings (Apache-2.0).
- ESM C 600M (EvolutionaryScale), under the licence distributed with the model weights.
- The 38 gene embeddings of Zhong et al. (Zenodo 16764517, CC BY 4.0), each produced by a
  model with its own licence.
