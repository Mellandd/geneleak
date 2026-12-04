"""Tools to build leakage-controlled splits and audit gene representation benchmarks.

Downloads and caches go to data/ in the repository, or to $GENELEAK_DATA when it is set (useful
when the package is installed elsewhere).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("GENELEAK_DATA", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
RESULTS_DIR = PROJECT_ROOT / "results"
