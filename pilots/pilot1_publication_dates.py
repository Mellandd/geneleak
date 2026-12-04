"""Pilot 1: how much of a holdout by annotation date is supported only by older papers?

For each pair of consecutive GOA human releases (old, new), take the experimental BP pairs
added in `new` and check whether their evidence was published before `old` was released.

    uv run python pilots/pilot1_publication_dates.py                # one release per year
    uv run python pilots/pilot1_publication_dates.py --releases 200 220
"""

import argparse

import pandas as pd

from geneleak import RESULTS_DIR
from geneleak.evidence import EXPERIMENTAL
from geneleak.pubmed import publication_dates
from geneleak.sources import goa
from geneleak.temporal import added_pairs, classify_by_publication

OUT_DIR = RESULTS_DIR / "pilot1"

# Successively stricter definitions of "new" (each includes the previous filters).
FILTERS = {
    "added": [],
    "known_entities": ["known_entities"],
    "curated_after_cutoff": ["known_entities", "curated_after_cutoff"],
    "absent_before": ["known_entities", "curated_after_cutoff", "absent_before"],
}


def yearly_releases(releases: list[goa.Release]) -> list[goa.Release]:
    """The first archived release of each year."""
    by_year: dict[int, goa.Release] = {}
    for r in releases:
        by_year.setdefault(r.date.year, r)
    return [by_year[y] for y in sorted(by_year)]


def summarise(pairs: pd.DataFrame, old: goa.Release, new: goa.Release) -> list[dict]:
    rows = []
    for name, flags in FILTERS.items():
        subset = pairs[pairs[flags].all(axis=1)] if flags else pairs
        dated = subset[subset["evidence_class"] != "undated"]
        counts = dated["evidence_class"].value_counts()
        rows.append(
            {
                "old_release": old.number,
                "old_date": old.date,
                "new_release": new.number,
                "new_date": new.date,
                "filter": name,
                "pairs": len(subset),
                "undated": len(subset) - len(dated),
                "frac_pre": counts.get("pre", 0) / max(len(dated), 1),
                "frac_mixed": counts.get("mixed", 0) / max(len(dated), 1),
                "frac_post": counts.get("post", 0) / max(len(dated), 1),
                "median_age_years": dated["evidence_age_years"].median(),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--releases", type=int, nargs="+", help="GOA release numbers, in order")
    parser.add_argument("--aspect", default="P", choices=["P", "F", "C"])
    args = parser.parse_args()

    available = goa.list_releases()
    if args.releases:
        by_number = {r.number: r for r in available}
        chosen = [by_number[n] for n in args.releases]
    else:
        chosen = yearly_releases(available)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    previous = None
    for release in chosen:
        print(f"release {release.number} ({release.date})")
        gaf = goa.read_gaf(goa.download(release), aspect=args.aspect)
        if previous is not None:
            old_release, old_gaf = previous
            cutoff = pd.Timestamp(old_release.date)
            pairs = added_pairs(old_gaf, gaf, cutoff, evidence=EXPERIMENTAL)
            pubdates = publication_dates(p for ps in pairs["pmids"] for p in ps)
            pairs = classify_by_publication(pairs, pubdates, cutoff)
            pairs.to_parquet(
                OUT_DIR / f"pairs_{old_release.number}_{release.number}.parquet", index=False
            )
            rows = summarise(pairs, old_release, release)
            strict = rows[-1]
            print(
                f"  {old_release.number} -> {release.number}: {strict['pairs']} strict new pairs, "
                f"{strict['frac_pre']:.1%} supported only by pre-cutoff papers"
            )
            summary.extend(rows)
        previous = (release, gaf)

    out = pd.DataFrame(summary)
    out.to_csv(OUT_DIR / f"summary_{args.aspect}.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT_DIR / f'summary_{args.aspect}.tsv'}")


if __name__ == "__main__":
    main()
