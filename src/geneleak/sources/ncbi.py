"""NCBI Gene: identifier mapping and literature counts for human genes."""

from pathlib import Path

import pandas as pd
import requests

from geneleak import RAW_DIR

GENE_INFO_URL = (
    "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"
)
GENE2PUBMED_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz"
NCBI_DIR = RAW_DIR / "ncbi"


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.rename(dest)
    return dest


def download_gene_info(dest: Path = NCBI_DIR / "Homo_sapiens.gene_info.gz") -> Path:
    return _download(GENE_INFO_URL, dest)


def publication_counts(path: Path | None = None, max_pmid: int | None = None) -> pd.Series:
    """Number of PubMed articles linked to each human gene (gene2pubmed), indexed by Entrez ID.

    Independent of GO, so it measures how studied a gene is without reusing the labels.
    PMIDs grow with time, so `max_pmid` gives an approximate date cutoff without fetching dates.
    """
    path = path or _download(GENE2PUBMED_URL, NCBI_DIR / "gene2pubmed.gz")
    counts = pd.Series(dtype="int64")
    for chunk in pd.read_csv(path, sep="\t", dtype=str, chunksize=5_000_000):
        human = chunk[chunk["#tax_id"] == "9606"]
        if max_pmid is not None:
            human = human[human["PubMed_ID"].astype("int64") <= max_pmid]
        counts = counts.add(human.groupby("GeneID").size(), fill_value=0)
    return counts.astype("int64").rename("n_pubmed")


def ensembl_to_entrez(path: Path) -> dict[str, str]:
    """Ensembl gene IDs (from dbXrefs) to Entrez Gene IDs; ambiguous Ensembl IDs are dropped."""
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=["GeneID", "dbXrefs"])
    df = df.assign(xref=df["dbXrefs"].str.split("|")).explode("xref")
    df = df[df["xref"].str.startswith("Ensembl:", na=False)]
    df = df.assign(ensembl=df["xref"].str.removeprefix("Ensembl:"))
    df = df.drop_duplicates("ensembl", keep=False)
    return dict(zip(df["ensembl"], df["GeneID"], strict=True))


def symbol_to_entrez(path: Path) -> dict[str, str]:
    """Official symbols first; unambiguous synonyms fill the gaps (older GAFs use old symbols)."""
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=["GeneID", "Symbol", "Synonyms"])
    mapping = dict(zip(df["Symbol"], df["GeneID"], strict=True))
    synonyms = df.assign(syn=df["Synonyms"].str.split("|")).explode("syn")
    synonyms = synonyms[synonyms["syn"].notna() & (synonyms["syn"] != "-")]
    unique = synonyms.drop_duplicates("syn", keep=False)
    for syn, gene_id in zip(unique["syn"], unique["GeneID"], strict=True):
        mapping.setdefault(syn, gene_id)
    return mapping
