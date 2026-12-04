# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["esm==3.2.3", "torch==2.9.1", "numpy", "pandas"]
#
# [tool.uv]
# override-dependencies = [
#     "pytorch-triton-rocm==3.5.1; sys_platform == 'linux' and platform_machine == 'x86_64'",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-rocm" }
# pytorch-triton-rocm = { index = "pytorch-rocm" }
#
# [[tool.uv.index]]
# name = "pytorch-rocm"
# url = "https://download.pytorch.org/whl/rocm6.4"
# explicit = true
# ///
"""Mean ESM C 600M embedding of each protein, in its own environment.

The esm package pins transformers < 4.48.2, older than the project's (Qwen3 needs >= 4.51), so
this script declares its own dependencies (PEP 723) and uv runs it in an isolated environment.
Input: TSV with accession and sequence (from build_recent_embeddings.py esmc-export). Output:
<out_dir>/embeddings.npz with accession and embedding (mean over residues, special tokens
excluded). Proteins longer than WINDOW residues are split into windows whose means are averaged
by length.

    uv run --script benchmarks/encode_esmc.py data/interim/esmc/sequences.tsv data/interim/esmc
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig

WINDOW = 2000


def embed(model, seq: str) -> np.ndarray:
    parts, weights = [], []
    for start in range(0, len(seq), WINDOW):
        chunk = seq[start : start + WINDOW]
        tensor = model.encode(ESMProtein(sequence=chunk))
        out = model.logits(tensor, LogitsConfig(sequence=True, return_embeddings=True))
        residues = out.embeddings[0, 1:-1].float()  # drop BOS and EOS
        parts.append(residues.mean(dim=0).cpu().numpy())
        weights.append(len(chunk))
    return np.average(parts, axis=0, weights=weights).astype(np.float32)


def main() -> None:
    seqs_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    seqs = pd.read_csv(seqs_path, sep="\t")
    model = ESMC.from_pretrained("esmc_600m").to("cuda").eval()
    out = np.zeros((len(seqs), 1152), dtype=np.float32)
    start = time.time()
    with torch.no_grad():
        for i, seq in enumerate(seqs["sequence"]):
            out[i] = embed(model, seq)
            if i % 1000 == 0:
                print(f"{i}/{len(seqs)} ({time.time() - start:.0f}s)", flush=True)
    np.savez(
        out_dir / "embeddings.npz",
        accession=seqs["accession"].to_numpy().astype(str),
        embedding=out,
    )
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
