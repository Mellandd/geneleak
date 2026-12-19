#!/usr/bin/env bash
# Regenerate every result table and figure from the raw data, in dependency order.
#
#   ./reproduce.sh              everything (about 10 h on 12 cores + one GPU)
#   ./reproduce.sh --no-gpu     skip the steps that encode text or proteins; reuse the cached
#                               embeddings in data/interim (GeneRIF, recent models)
#   ./reproduce.sh --from STEP  start at STEP (names below), e.g. after a failure
#
# Every input is downloaded (benchmarks/fetch_data.py and the scripts themselves) and cached in
# data/raw and data/interim; reruns reuse the cache. GPU steps need torch with ROCm (as set in
# pyproject.toml) or CUDA. Each step logs to results/logs/<step>.log.
set -euo pipefail
cd "$(dirname "$0")"

GPU=1
FROM=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-gpu) GPU=0 ;;
    --from) FROM="$2"; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

mkdir -p results/logs
uv sync --all-extras -q
PY=(uv run --extra probes --extra figures --extra reproduce --extra text python -W ignore -u)
started=$([[ -z "$FROM" ]] && echo 1 || echo 0)

step() {  # step NAME [gpu] -- command...
  local name="$1"; shift
  local needs_gpu=0
  if [[ "$1" == gpu ]]; then needs_gpu=1; shift; fi
  [[ "$1" == -- ]] && shift
  [[ "$name" == "$FROM" ]] && started=1
  if [[ $started == 0 ]]; then echo "-- skip $name"; return; fi
  if [[ $needs_gpu == 1 && $GPU == 0 ]]; then echo "-- skip $name (GPU)"; return; fi
  echo "== $name ($(date +%H:%M))"
  "$@" > "results/logs/$name.log" 2>&1 || { echo "FAILED: $name, see results/logs/$name.log" >&2; exit 1; }
}

# Third-party files the scripts do not fetch themselves
step fetch -- "${PY[@]}" benchmarks/fetch_data.py

# Pilot: share of "new" GO annotations backed only by older articles
step pilot1 -- "${PY[@]}" pilots/pilot1_publication_dates.py

# Recent embeddings (GPU): GeneRIF statements, NCBI summaries, Geneformer V2, ESM C
step generif-encode gpu -- "${PY[@]}" benchmarks/generif_causal.py --encode-only
step recent-text gpu -- "${PY[@]}" benchmarks/build_recent_embeddings.py summary generif geneformer
step esmc-export gpu -- "${PY[@]}" benchmarks/build_recent_embeddings.py esmc-export
step esmc-encode gpu -- uv run --script benchmarks/encode_esmc.py data/interim/esmc/sequences.tsv data/interim/esmc
step esmc-collect gpu -- "${PY[@]}" benchmarks/build_recent_embeddings.py esmc-collect

# GO function prediction
step go-ladder-P -- "${PY[@]}" benchmarks/go_ladder.py
step go-ladder-F -- "${PY[@]}" benchmarks/go_ladder.py --aspect F --probes ridge knn
step go-ladder-C -- "${PY[@]}" benchmarks/go_ladder.py --aspect C --probes ridge knn
step go-pooled -- "${PY[@]}" benchmarks/go_pooled.py
step go-gene-noise -- "${PY[@]}" benchmarks/go_gene_noise.py
step dose-response -- "${PY[@]}" benchmarks/temporal_dose_response.py
step generif-causal -- "${PY[@]}" benchmarks/generif_causal.py

# Pair benchmarks
step gene2vec-ggi -- "${PY[@]}" benchmarks/gene2vec_ggi_shortcuts.py
step ggi-ranking -- "${PY[@]}" benchmarks/ggi_ranking.py
step genetic-interactions -- "${PY[@]}" benchmarks/genetic_interactions.py
step query-gene -- "${PY[@]}" benchmarks/query_gene_eval.py
step query-gene-nonlinear -- "${PY[@]}" benchmarks/query_gene_nonlinear.py
step ng-homology -- "${PY[@]}" benchmarks/ng_homology_split.py

# Gene-level benchmarks
step omim -- "${PY[@]}" benchmarks/omim_benchmark.py
step geneformer-tasks -- "${PY[@]}" benchmarks/geneformer_tasks.py

# Profile, published rankings, unified analysis, robustness extensions
step leakage-profile -- "${PY[@]}" benchmarks/leakage_profile.py
step published -- "${PY[@]}" benchmarks/published_rankings.py
step unified -- "${PY[@]}" benchmarks/unified_analysis.py
step auprc-robustness -- "${PY[@]}" benchmarks/auprc_robustness.py
step go-audit-extensions -- "${PY[@]}" benchmarks/go_audit_extensions.py

# Released controlled splits (splits/), rebuilt with geneleak.splits and checked against the runs.
step export-splits -- "${PY[@]}" benchmarks/export_splits.py

# Figures and supplementary tables of the paper (results/figures, results/tables)
step figures -- "${PY[@]}" figures/make_figures.py
step tables -- "${PY[@]}" figures/make_tables.py

echo "done ($(date +%H:%M))"
