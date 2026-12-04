"""Human Phenotype Ontology releases (GitHub) and gene annotations."""

from pathlib import Path

import pandas as pd
import requests

from geneleak import RAW_DIR

RELEASE_URL = (
    "https://github.com/obophenotype/human-phenotype-ontology/releases/download/{tag}/{name}"
)
HPO_DIR = RAW_DIR / "hpo"

# phenotype_to_genes.txt before the 2023 format change.
P2G_COLUMNS_2022 = ["hpo_id", "hpo_label", "entrez", "symbol", "info", "source", "disease_id"]


def download(tag: str, name: str) -> Path:
    """Download one file of an HPO release (e.g. tag 'v2022-12-15', name 'hp.obo')."""
    dest = HPO_DIR / tag / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(RELEASE_URL.format(tag=tag, name=name), timeout=300)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def read_phenotype_to_genes(path: Path) -> pd.DataFrame:
    """One row per (phenotype, gene, disease); annotations are propagated to HPO ancestors."""
    return pd.read_csv(path, sep="\t", comment="#", header=None, names=P2G_COLUMNS_2022, dtype=str)
