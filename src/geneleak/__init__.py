"""Tools to build leakage-controlled splits and audit gene representation benchmarks.

Downloads and caches go to ``data/`` in a repository checkout, to ``~/.cache/geneleak`` (or
``$XDG_CACHE_HOME/geneleak``) when installed as a package, or to ``$GENELEAK_DATA`` when set.
"""

import os
from pathlib import Path

__version__ = "0.1.0"


def _default_data_dir(project_root: Path) -> Path:
    if env := os.environ.get("GENELEAK_DATA"):
        return Path(env)
    if (project_root / "pyproject.toml").exists() or (project_root / "data").is_dir():
        return project_root / "data"
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_home / "geneleak"


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _default_data_dir(PROJECT_ROOT)
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
RESULTS_DIR = PROJECT_ROOT / "results"

from geneleak import audit, metrics, noise, pairs, probes, profile, splits  # noqa: E402
from geneleak.noise import (  # noqa: E402
    classify_outcome,
    compare_rankings,
    compare_replicate_rankings,
    two_sample_taus,
)
from geneleak.pairs import (  # noqa: E402
    degree_matched_negatives,
    per_query_auroc,
    per_query_auroc_from_scored,
    query_sets,
)
from geneleak.profile import gene_profile, pair_profile, strongest_shortcut  # noqa: E402
from geneleak.splits import (  # noqa: E402
    dated_function_split,
    dated_go_split,
    gene_group_folds,
    homology_groups,
    ontology_term_split,
    pair_group_folds,
    temporal_pair_split,
    text_before_cutoff,
)

__all__ = [
    "__version__",
    "DATA_DIR",
    "INTERIM_DIR",
    "PROJECT_ROOT",
    "RAW_DIR",
    "RESULTS_DIR",
    "audit",
    "classify_outcome",
    "compare_rankings",
    "compare_replicate_rankings",
    "dated_function_split",
    "dated_go_split",
    "degree_matched_negatives",
    "gene_group_folds",
    "gene_profile",
    "homology_groups",
    "metrics",
    "noise",
    "ontology_term_split",
    "pair_group_folds",
    "pair_profile",
    "pairs",
    "per_query_auroc",
    "per_query_auroc_from_scored",
    "probes",
    "profile",
    "query_sets",
    "splits",
    "strongest_shortcut",
    "temporal_pair_split",
    "text_before_cutoff",
    "two_sample_taus",
]
