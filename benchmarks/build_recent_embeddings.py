"""Build the recent gene embeddings of geneleak.models.RECENT on the 11,355 intersect genes.

  QWEN3-SUMMARY  NCBI Gene summary of each gene (the input of GenePT), Qwen3-Embedding-0.6B
  QWEN3-GENERIF  mean of the gene's GeneRIF embeddings (all years) from generif_causal.py
  ESMC-600M      ESM C 600M, mean over residues of the longest reviewed UniProt protein of the
                 gene; encoded by encode_esmc.py in its own environment (esm pins an old
                 transformers), this script exports the sequences and collects the result
  GF-V2-*        Geneformer V2 input token embeddings (as Zhong et al. did for Geneformer),
                 Ensembl tokens mapped to Entrez; several Ensembl IDs of a gene are averaged

Downloads go to data/raw (NCBI summaries via E-utilities, UniProt via its REST API, Geneformer
weights and token dictionary from Hugging Face). The token dictionary is a pickle of a plain
dict and is read with an unpickler that refuses every global.

    uv run --extra text python benchmarks/build_recent_embeddings.py summary generif geneformer
    uv run --extra text python benchmarks/build_recent_embeddings.py esmc-export
    uv run --script benchmarks/encode_esmc.py data/interim/esmc/sequences.tsv data/interim/esmc
    uv run --extra text python benchmarks/build_recent_embeddings.py esmc-collect
"""

import argparse
import io
import pickle
import time

import numpy as np
import pandas as pd
import requests

from geneleak import INTERIM_DIR, RAW_DIR, RESULTS_DIR, models
from geneleak.sources import ncbi, zhong

ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
UNIPROT = (
    "https://rest.uniprot.org/uniprotkb/stream?query=organism_id:9606+AND+reviewed:true"
    "&format=tsv&fields=accession,xref_geneid,length,sequence"
)
HF = "https://huggingface.co/ctheodoris/Geneformer/resolve/main/"
GF_DIR = RAW_DIR / "geneformer_v2"
ESMC_DIR = INTERIM_DIR / "esmc"
OUT_DIR = RESULTS_DIR / "recent_models"
QWEN = "Qwen/Qwen3-Embedding-0.6B"


def genes() -> list[str]:
    return zhong.load("ESM2").index.tolist()


def download(url: str, dest) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)


def gene_summaries(ids: list[str]) -> pd.Series:
    path = RAW_DIR / "ncbi" / "gene_summaries.tsv"
    if path.exists():
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).set_index("gene")[
            "summary"
        ]
    out = {}
    for i in range(0, len(ids), 300):
        chunk = ids[i : i + 300]
        r = requests.post(ESUMMARY, data={"db": "gene", "id": ",".join(chunk), "retmode": "json"})
        r.raise_for_status()
        res = r.json()["result"]
        for g in chunk:
            out[g] = res.get(g, {}).get("summary", "")
        time.sleep(0.35)
    s = pd.Series(out, name="summary").rename_axis("gene")
    s.reset_index().to_csv(path, sep="\t", index=False)
    return s


def encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(QWEN, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    model.max_seq_length = 1024
    return model


def build_summary(coverage: dict) -> None:
    ids = genes()
    s = gene_summaries(ids)
    s = s[s.str.len() > 0]
    E = encoder().encode(
        s.tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=True
    )
    models.save_recent("QWEN3-SUMMARY", pd.DataFrame(E, index=s.index))
    coverage["QWEN3-SUMMARY"] = len(s)


def build_generif(coverage: dict) -> None:
    cache = INTERIM_DIR / "generif"
    rifs = pd.read_parquet(cache / "sentences.parquet")
    E = np.load(cache / "qwen3.npy").astype(np.float32)
    emb = pd.DataFrame(E).groupby(rifs["gene"].to_numpy()).mean()
    models.save_recent("QWEN3-GENERIF", emb)
    coverage["QWEN3-GENERIF"] = int(emb.index.isin(genes()).sum())


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def build_geneformer(coverage: dict) -> None:
    from safetensors.numpy import load_file

    tokens_path = GF_DIR / "token_dictionary_gc104M.pkl"
    download(HF + "geneformer/token_dictionary_gc104M.pkl", tokens_path)
    tokens = _NoGlobals(io.BytesIO(tokens_path.read_bytes())).load()
    ens2entrez = ncbi.ensembl_to_entrez(ncbi.download_gene_info())
    rows = [(tok, ens2entrez[e]) for e, tok in tokens.items() if e in ens2entrez]
    tok_ids = np.array([t for t, _ in rows])
    entrez = np.array([g for _, g in rows])
    for size in ("104M", "316M"):
        name = f"GF-V2-{size}"
        weights = GF_DIR / f"Geneformer-V2-{size}.safetensors"
        download(HF + f"Geneformer-V2-{size}/model.safetensors", weights)
        state = load_file(weights)
        key = next(k for k in state if k.endswith("word_embeddings.weight"))
        W = state[key].astype(np.float32)
        emb = pd.DataFrame(W[tok_ids]).groupby(entrez).mean()
        models.save_recent(name, emb)
        coverage[name] = int(emb.index.isin(genes()).sum())
        print(f"{name}: {key} {W.shape}, {coverage[name]} intersect genes")


def esmc_export() -> None:
    path = RAW_DIR / "uniprot" / "human_reviewed.tsv"
    download(UNIPROT, path)
    up = pd.read_csv(path, sep="\t")
    up.columns = ["accession", "geneid", "length", "sequence"]
    up = up.dropna(subset=["geneid"])
    up["gene"] = up["geneid"].str.rstrip(";").str.split(";")
    up = up.explode("gene")
    up = up[up["gene"].isin(genes())]
    # One protein per gene: the longest reviewed entry.
    best = up.sort_values("length", ascending=False).drop_duplicates("gene")
    ESMC_DIR.mkdir(parents=True, exist_ok=True)
    seqs = best.drop_duplicates("accession")[["accession", "sequence"]]
    seqs.to_csv(ESMC_DIR / "sequences.tsv", sep="\t", index=False)
    best[["gene", "accession"]].to_csv(ESMC_DIR / "gene_to_accession.tsv", sep="\t", index=False)
    print(f"{best['gene'].nunique()} genes, {len(seqs)} proteins -> {ESMC_DIR / 'sequences.tsv'}")


def esmc_collect(coverage: dict) -> None:
    raw = np.load(ESMC_DIR / "embeddings.npz")
    acc = pd.Series(range(len(raw["accession"])), index=raw["accession"])
    g2a = pd.read_csv(ESMC_DIR / "gene_to_accession.tsv", sep="\t", dtype=str)
    g2a = g2a[g2a["accession"].isin(acc.index)]
    emb = pd.DataFrame(raw["embedding"][acc[g2a["accession"]].to_numpy()], index=g2a["gene"])
    models.save_recent("ESMC-600M", emb)
    coverage["ESMC-600M"] = len(emb)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "steps",
        nargs="+",
        choices=["summary", "generif", "geneformer", "esmc-export", "esmc-collect"],
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cov_path = OUT_DIR / "coverage.tsv"
    coverage = (
        pd.read_csv(cov_path, sep="\t", index_col=0)["genes"].to_dict() if cov_path.exists() else {}
    )
    steps = {
        "summary": lambda: build_summary(coverage),
        "generif": lambda: build_generif(coverage),
        "geneformer": lambda: build_geneformer(coverage),
        "esmc-export": esmc_export,
        "esmc-collect": lambda: esmc_collect(coverage),
    }
    for step in args.steps:
        steps[step]()
    total = len(genes())
    cov = pd.DataFrame({"genes": coverage}).rename_axis("model")
    cov["share"] = cov["genes"] / total
    cov.to_csv(cov_path, sep="\t", float_format="%.4f")
    print(cov)


if __name__ == "__main__":
    main()
