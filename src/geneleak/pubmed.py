"""Publication dates for PMIDs via NCBI E-utilities, cached on disk.

Set NCBI_API_KEY to raise the rate limit from 3 to 10 requests per second.
"""

import os
import time
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import requests

from geneleak import INTERIM_DIR

ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
CACHE_PATH = INTERIM_DIR / "pubmed_dates.tsv"
BATCH_SIZE = 300


def publication_dates(pmids: Iterable[str], cache_path: Path = CACHE_PATH) -> pd.Series:
    """Map PMIDs to publication dates (`sortpubdate`, which PubMed uses for ordering).

    Returns a datetime Series indexed by PMID. PMIDs PubMed does not resolve are NaT.
    """
    wanted = sorted(set(pmids))
    cache = _load_cache(cache_path)
    missing = [p for p in wanted if p not in cache.index]
    if missing:
        fetched = _fetch(missing)
        cache = pd.concat([cache, fetched])
        _save_cache(cache, cache_path)
    return pd.to_datetime(cache.reindex(wanted), errors="coerce")


def _fetch(pmids: list[str]) -> pd.Series:
    api_key = os.environ.get("NCBI_API_KEY")
    pause = 0.11 if api_key else 0.35
    out: dict[str, str] = {}
    for i in range(0, len(pmids), BATCH_SIZE):
        chunk = pmids[i : i + BATCH_SIZE]
        data = {"db": "pubmed", "id": ",".join(chunk), "retmode": "json"}
        if api_key:
            data["api_key"] = api_key
        result = _post_with_retry(data)
        for pmid in result.get("uids", []):
            sortpubdate = result[pmid].get("sortpubdate", "")
            out[pmid] = sortpubdate[:10].replace("/", "-") if sortpubdate else ""
        # Record unresolved PMIDs too, so they are not requested again.
        for pmid in chunk:
            out.setdefault(pmid, "")
        time.sleep(pause)
    return pd.Series(out, name="pubdate", dtype=str)


def _post_with_retry(data: dict, attempts: int = 4) -> dict:
    for attempt in range(attempts):
        try:
            r = requests.post(ESUMMARY_URL, data=data, timeout=60)
            r.raise_for_status()
            return r.json()["result"]
        except (requests.RequestException, KeyError, ValueError):
            if attempt == attempts - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _load_cache(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(name="pubdate", dtype=str)
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return df.set_index("pmid")["pubdate"]


def _save_cache(cache: pd.Series, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = cache[~cache.index.duplicated(keep="last")].sort_index()
    cache.rename_axis("pmid").reset_index().to_csv(path, sep="\t", index=False)
