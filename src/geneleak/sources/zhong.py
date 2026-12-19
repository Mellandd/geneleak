"""Precomputed gene embeddings from Zhong et al. (2025), Zenodo record 16764517.

The archive holds one folder per method, `<subset>/<NAME>/<NAME>_emb.csv` (no header, one row
per gene) and `<NAME>_genelist.txt` (Entrez Gene IDs, same order). "intersect" restricts every
method to the 11,355 genes they all cover.
"""

import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from geneleak import PROJECT_ROOT, RAW_DIR

ZENODO_URL = "https://zenodo.org/api/records/16764517/files/{subset}_embeddings.tar.gz/content"
ZHONG_DIR = RAW_DIR / "zhong"
# data/embed_meta.csv from github.com/ylaboratory/gene-embedding-benchmarks
_BUNDLED_META = Path(__file__).with_name("zhong_embed_meta.csv")
_REPO_META = PROJECT_ROOT / "data" / "reference" / "zhong_embed_meta.csv"
META_PATH = _REPO_META if _REPO_META.exists() else _BUNDLED_META

_CATEGORY_TO_FAMILY = {
    "amino acid sequence": "sequence",
    "gene expression (bulk)": "expression (bulk)",
    "gene expression (single cell)": "expression (single cell)",
    "PPI": "ppi",
    "biomedical literature": "text",
}


def methods() -> pd.DataFrame:
    """The 38 benchmarked methods with their input family (MUT2VEC mixes several: 'mixed')."""
    meta = pd.read_csv(META_PATH).rename(columns={"Embeding": "name", "Category": "category"})
    meta["family"] = meta["category"].map(_CATEGORY_TO_FAMILY).fillna("mixed")
    return meta[["name", "family", "category"]]


FAMILY = dict(zip(*methods()[["name", "family"]].T.values, strict=True))


def archive_path(subset: str = "intersect") -> Path:
    return ZHONG_DIR / f"{subset}_embeddings.tar.gz"


def extract(names: list[str], subset: str = "intersect") -> None:
    """Extract only the requested methods (one pass over the archive)."""
    missing = [n for n in names if not (ZHONG_DIR / subset / n / f"{n}_emb.csv").exists()]
    if not missing:
        return
    wanted = {f"{subset}/{n}/{n}_{kind}" for n in missing for kind in ("emb.csv", "genelist.txt")}
    with tarfile.open(archive_path(subset), "r:gz") as tar:
        for member in tar:
            if member.name in wanted:
                tar.extract(member, ZHONG_DIR, filter="data")


def load(name: str, subset: str = "intersect") -> pd.DataFrame:
    """Embedding as a float32 frame indexed by Entrez Gene ID (str). Cached as .npy."""
    folder = ZHONG_DIR / subset / name
    if not (folder / f"{name}_genelist.txt").exists():
        extract([name], subset)
    cache = folder / f"{name}_emb.npy"
    genes = (folder / f"{name}_genelist.txt").read_text().split()
    if cache.exists():
        values = np.load(cache)
    else:
        values = pd.read_csv(folder / f"{name}_emb.csv", header=None).to_numpy(np.float32)
        np.save(cache, values)
    return pd.DataFrame(values, index=pd.Index(genes, name="entrez"))
