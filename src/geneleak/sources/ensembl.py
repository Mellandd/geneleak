"""Human paralogues from Ensembl BioMart, grouped into families for homology-aware splits."""

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from geneleak import RAW_DIR

BIOMART_URL = "https://www.ensembl.org/biomart/martservice"
ENSEMBL_DIR = RAW_DIR / "ensembl"
PARALOG_QUERY = (
    '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
    '<Query virtualSchemaName="default" formatter="TSV" header="1" uniqueRows="1" '
    'datasetConfigVersion="0.6"><Dataset name="hsapiens_gene_ensembl" interface="default">'
    '<Attribute name="ensembl_gene_id"/><Attribute name="hsapiens_paralog_ensembl_gene"/>'
    '<Attribute name="hsapiens_paralog_subtype"/><Attribute name="hsapiens_paralog_perc_id"/>'
    '<Attribute name="hsapiens_paralog_perc_id_r1"/></Dataset></Query>'
)
COLUMNS = ["gene", "paralog", "subtype", "perc_id", "perc_id_r1"]


def download_paralogs(dest: Path = ENSEMBL_DIR / "human_paralogs.tsv") -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with requests.get(
            BIOMART_URL, params={"query": PARALOG_QUERY}, stream=True, timeout=3600
        ) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.rename(dest)
    return dest


def read_paralogs(path: Path, min_identity: float = 30.0) -> pd.DataFrame:
    """Paralogue pairs where either protein is at least `min_identity` % identical to the other."""
    df = pd.read_csv(path, sep="\t", header=0, names=COLUMNS, dtype={"gene": str, "paralog": str})
    df = df.dropna(subset=["paralog"])
    identity = df[["perc_id", "perc_id_r1"]].max(axis=1)
    return df[identity >= min_identity]


def families(pairs: list[tuple[str, str]], genes: list[str]) -> np.ndarray:
    """Connected components of the paralogue graph, as a group label per gene (singletons too)."""
    index = {g: i for i, g in enumerate(genes)}
    parent = np.arange(len(genes))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        if a in index and b in index:
            ra, rb = find(index[a]), find(index[b])
            if ra != rb:
                parent[ra] = rb
    return np.array([find(i) for i in range(len(genes))])
