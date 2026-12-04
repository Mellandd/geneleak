"""Every gene embedding audited: the 38 of Zhong et al. plus recent ones built here.

Recent embeddings are built by benchmarks/build_recent_embeddings.py on the 11,355 genes that
all 38 Zhong et al. embeddings cover, and stored as data/interim/embeddings/<NAME>.npy with a
gene list. Genes a recent model lacks get the mean of the others (coverage is recorded by the
build script). Benchmarks iterate over `names()`, which includes a recent model only once it
has been built.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from geneleak import INTERIM_DIR
from geneleak.sources import zhong

RECENT_DIR = INTERIM_DIR / "embeddings"
# name -> (family, description)
RECENT = {
    "QWEN3-SUMMARY": ("text", "NCBI Gene summaries, Qwen3-Embedding-0.6B (2025)"),
    "QWEN3-GENERIF": ("text", "all GeneRIFs of the gene, Qwen3-Embedding-0.6B (2025)"),
    "ESMC-600M": ("sequence", "ESM C 600M (EvolutionaryScale, 2024), mean over residues"),
    "GF-V2-104M": ("expression (single cell)", "Geneformer V2 104M input embeddings (2024)"),
    "GF-V2-316M": ("expression (single cell)", "Geneformer V2 316M input embeddings (2024)"),
}
FAMILY = {**zhong.FAMILY, **{n: f for n, (f, _) in RECENT.items()}}


def recent_path(name: str) -> Path:
    return RECENT_DIR / f"{name}.npy"


def built_recent() -> list[str]:
    return [n for n in RECENT if recent_path(n).exists()]


def names(recent: bool = True) -> list[str]:
    """The 38 Zhong et al. methods, then the recent ones that have been built."""
    out = zhong.methods()["name"].tolist()
    return out + built_recent() if recent else out


def load(name: str) -> pd.DataFrame:
    """Embedding as a float32 frame indexed by Entrez Gene ID (str)."""
    if name not in RECENT:
        return zhong.load(name)
    genes = (RECENT_DIR / f"{name}_genes.txt").read_text().split()
    return pd.DataFrame(np.load(recent_path(name)), index=pd.Index(genes, name="entrez"))


def save_recent(name: str, emb: pd.DataFrame) -> None:
    """Store a recent embedding on the 11,355 intersect genes, filling missing genes."""
    genes = zhong.load("ESM2").index
    out = emb.reindex(genes).astype(np.float32)
    out = out.fillna(out.mean())
    RECENT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(recent_path(name), out.to_numpy())
    (RECENT_DIR / f"{name}_genes.txt").write_text("\n".join(genes))
