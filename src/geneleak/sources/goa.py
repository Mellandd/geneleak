"""Archived GOA human releases (EBI) and GAF parsing."""

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from geneleak import RAW_DIR

ARCHIVE_URL = "https://ftp.ebi.ac.uk/pub/databases/GO/goa/old/HUMAN/"
GOA_DIR = RAW_DIR / "goa"

# GAF 2.x columns; older releases may omit the last two.
GAF_COLUMNS = [
    "db",
    "db_object_id",
    "db_object_symbol",
    "qualifier",
    "go_id",
    "db_reference",
    "evidence_code",
    "with_from",
    "aspect",
    "db_object_name",
    "db_object_synonym",
    "db_object_type",
    "taxon",
    "date",
    "assigned_by",
    "annotation_extension",
    "gene_product_form_id",
]

_INDEX_ROW = re.compile(r'href="goa_human\.gaf\.(\d+)\.gz".*?(\d{4}-\d{2}-\d{2})', re.S)


@dataclass(frozen=True)
class Release:
    number: int
    date: date

    @property
    def filename(self) -> str:
        return f"goa_human.gaf.{self.number}.gz"

    @property
    def url(self) -> str:
        return ARCHIVE_URL + self.filename

    @property
    def path(self) -> Path:
        return GOA_DIR / self.filename


def list_releases() -> list[Release]:
    """Archived GOA human releases, oldest first, with the date they were published.

    The archive index is cached in data/raw/goa; if EBI does not answer, the cached copy is used.
    """
    cache = GOA_DIR / "index.html"
    try:
        html = requests.get(ARCHIVE_URL, timeout=60).text
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(html)
    except requests.RequestException:
        if not cache.exists():
            raise
        html = cache.read_text()
    releases = {
        int(num): Release(int(num), date.fromisoformat(day))
        for num, day in _INDEX_ROW.findall(html)
    }
    return [releases[n] for n in sorted(releases)]


def download(release: Release) -> Path:
    """Download a release into data/raw/goa unless it is already there."""
    if release.path.exists():
        return release.path
    release.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = release.path.with_suffix(".part")
    with requests.get(release.url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.rename(release.path)
    return release.path


def read_gaf(path: Path, aspect: str | None = None, drop_not: bool = True) -> pd.DataFrame:
    """Read a (gzipped) GAF file.

    Adds `pmids` (list of PMIDs in db_reference) and `annotation_date` (datetime).
    `aspect` is P, F or C; NOT-qualified annotations are dropped by default.
    """
    df = pd.read_csv(
        path,
        sep="\t",
        comment="!",
        header=None,
        names=GAF_COLUMNS,
        dtype=str,
        quoting=3,
    )
    if aspect is not None:
        df = df[df["aspect"] == aspect]
    if drop_not:
        df = df[~df["qualifier"].fillna("").str.contains("NOT")]
    df = df.reset_index(drop=True)
    df["pmids"] = df["db_reference"].fillna("").map(_pmids)
    df["annotation_date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    return df


def _pmids(ref: str) -> list[str]:
    return [r[5:] for r in ref.split("|") if r.startswith("PMID:")]
