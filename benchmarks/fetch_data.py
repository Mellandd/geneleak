"""Download the third-party files the benchmarks read but do not fetch themselves.

Everything else (GOA, GO, NCBI, Ensembl, PubMed dates, GeneRIF, UniProt, Geneformer V2, the
Gene2vec GGI split) is downloaded and cached by the scripts that use it. Existing files are
kept, so the script is safe to rerun.

  data/raw/zhong/intersect_embeddings.tar.gz   Zhong et al. embeddings (Zenodo 16764517)
  data/raw/zhong_repo/                         their label files, splits and published results
                                               (github.com/ylaboratory/gene-embedding-benchmarks)
  data/raw/biogrid/                            BioGRID 4.4.240, human interactions
  data/raw/geneformer_tasks/                   the six Genecorpus-30M gene classification sets

    uv run python benchmarks/fetch_data.py
"""

import zipfile

from geneleak import RAW_DIR
from geneleak.sources.ncbi import _download
from geneleak.sources.zhong import ZENODO_URL

ZHONG_RAW = "https://raw.githubusercontent.com/ylaboratory/gene-embedding-benchmarks/master/"
ZHONG_FILES = {  # local name -> path in their repository
    "doid.obo": "data/obo/doid.obo",
    "doid_agr_slim.txt": "data/slim_sets/doid_agr_slim.txt",
    "omim.20231030.direct.gmt": "data/gmt/omim.20231030.direct.gmt",
    "omim.20231030.prop.gmt": "data/gmt/omim.20231030.prop.gmt",
    "sl_nested_cv_splits.pkl": "data/data_splits/gene_pair_benchmark/sl_nested_cv_splits.pkl",
    "ng_nested_cv_splits.pkl": "data/data_splits/gene_pair_benchmark/ng_nested_cv_splits.pkl",
    **{
        f"paired_gene_{t}_{op}_outerloop_avgs.tsv": (
            f"results/tsvs/paired_gene_{t}_{op}_outerloop_avgs.tsv"
        )
        for t in ("sl", "ng")
        for op in ("concat", "product", "sum")
    },
    **{
        f"gene_set_andes_{name}.tsv": f"results/tsvs/gene_set_andes_{name}.tsv"
        for name in (
            "kegg_go_rank_overlap",
            "kegg_go_rank_no_overlap",
            "disease_tissue_btoAUROC_overlap",
            "disease_tissue_btoAUROC_no_overlap",
        )
    },
    **{
        f"single_gene_{name}_AUROC.tsv": f"results/tsvs/single_gene_{name}_AUROC.tsv"
        for name in ("go", "omim", "go_pre2024", "go_post2024")
    },
}
BIOGRID_ZIP = (
    "https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-4.4.240/"
    "BIOGRID-ORGANISM-4.4.240.tab3.zip"
)
BIOGRID_HUMAN = "BIOGRID-ORGANISM-Homo_sapiens-4.4.240.tab3.txt"
GENECORPUS = (
    "https://huggingface.co/datasets/ctheodoris/Genecorpus-30M/resolve/main/"
    "example_input_files/gene_classification/"
)
GENEFORMER_TASKS = {
    "dosage_sensitivity_TFs.pickle": "dosage_sensitive_tfs/",
    "bivalent_vs_no_methyl.pickle": "bivalent_promoters/",
    "bivalent_vs_lys4_only.pickle": "bivalent_promoters/",
    "tf_regulatory_range.pickle": "tf_regulatory_range/",
    "n1_network.pickle": "notch1_network/",
    "n1_target.pickle": "notch1_network/",
}


def main() -> None:
    _download(
        ZENODO_URL.format(subset="intersect"), RAW_DIR / "zhong" / "intersect_embeddings.tar.gz"
    )
    for local, remote in ZHONG_FILES.items():
        _download(ZHONG_RAW + remote, RAW_DIR / "zhong_repo" / local)

    biogrid = RAW_DIR / "biogrid"
    if not (biogrid / BIOGRID_HUMAN).exists():
        archive = _download(BIOGRID_ZIP, biogrid / "BIOGRID-ORGANISM-4.4.240.tab3.zip")
        with zipfile.ZipFile(archive) as z:
            z.extract(BIOGRID_HUMAN, biogrid)

    for name, folder in GENEFORMER_TASKS.items():
        _download(GENECORPUS + folder + name, RAW_DIR / "geneformer_tasks" / name)
    print("third-party files in place")


if __name__ == "__main__":
    main()
