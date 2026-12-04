"""NCBI GeneRIF: short curated statements about a gene, each tied to one PubMed article.

The file's timestamp is the last update of the statement, not its creation, so statements are
dated by the publication date of their article (see geneleak.pubmed).
"""

from pathlib import Path

import pandas as pd

from geneleak.sources.ncbi import NCBI_DIR, _download

GENERIF_URL = "https://ftp.ncbi.nlm.nih.gov/gene/GeneRIF/generifs_basic.gz"


def download(dest: Path = NCBI_DIR / "generifs_basic.gz") -> Path:
    return _download(GENERIF_URL, dest)


def load(genes: set[str] | None = None, path: Path | None = None) -> pd.DataFrame:
    """Human GeneRIFs as columns gene (Entrez ID), pmid and text, deduplicated per gene."""
    df = pd.read_csv(path or download(), sep="\t", dtype=str)
    df.columns = ["tax_id", "gene", "pmid", "updated", "text"]
    df = df[df["tax_id"] == "9606"].dropna(subset=["text"])
    if genes is not None:
        df = df[df["gene"].isin(genes)]
    # Every human GeneRIF cites exactly one article (checked on the 2026-11 file).
    assert not df["pmid"].str.contains(",").any()
    df = df.drop_duplicates(["gene", "text"])
    return df[["gene", "pmid", "text"]].reset_index(drop=True)
