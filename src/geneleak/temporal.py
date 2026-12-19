"""Temporal holdouts: annotation date versus publication date of the evidence (type A1)."""

from collections.abc import Collection

import pandas as pd

KEY = ["db_object_id", "go_id"]


def annotation_pairs(gaf: pd.DataFrame, evidence: Collection[str] | None = None) -> pd.DataFrame:
    """Collapse GAF lines into one row per (protein, term) pair.

    Each pair keeps the union of its PMIDs and evidence codes and its earliest annotation date.
    `evidence` restricts the lines used (e.g. geneleak.evidence.EXPERIMENTAL).
    """
    if evidence is not None:
        gaf = gaf[gaf["evidence_code"].isin(evidence)]
    grouped = gaf.groupby(KEY, sort=False)
    return pd.DataFrame(
        {
            "symbol": grouped["db_object_symbol"].first(),
            "pmids": grouped["pmids"].agg(lambda s: sorted({p for ps in s for p in ps})),
            "evidence_codes": grouped["evidence_code"].agg(lambda s: sorted(set(s))),
            "first_annotation_date": grouped["annotation_date"].min(),
        }
    ).reset_index()


def added_pairs(
    old: pd.DataFrame,
    new: pd.DataFrame,
    cutoff: pd.Timestamp,
    evidence: Collection[str] | None = None,
) -> pd.DataFrame:
    """Pairs in `new` that a holdout by annotation date would call new, with artefact flags.

    `old` and `new` are GAF frames (see sources.goa.read_gaf) and `cutoff` is the old release's
    date. A pair is "added" if it has `evidence` in `new` but not in `old`, as in Zhong et al.
    The flags mark the stricter filters from the pilot, which remove renames and re-curations:

    - known_entities: the protein and the GO term already appear in `old`.
    - curated_after_cutoff: its earliest annotation date in `new` is after `cutoff`.
    - absent_before: the pair is not in `old` with any evidence code, IEA included.
    """
    old_pairs = annotation_pairs(old, evidence)
    new_pairs = annotation_pairs(new, evidence)

    added = new_pairs[~_keys(new_pairs).isin(_keys(old_pairs))].copy()
    added["known_entities"] = added["db_object_id"].isin(old["db_object_id"]) & added["go_id"].isin(
        old["go_id"]
    )
    added["curated_after_cutoff"] = added["first_annotation_date"] > cutoff
    added["absent_before"] = ~_keys(added).isin(_keys(old))
    return added.reset_index(drop=True)


def _keys(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[KEY])


def classify_by_publication(
    pairs: pd.DataFrame, pubdates: pd.Series, cutoff: pd.Timestamp
) -> pd.DataFrame:
    """Add when each pair's evidence was published relative to `cutoff`.

    evidence_class is one of:
    - pre: every dated supporting paper was published before the cutoff (already knowable).
    - post: every dated supporting paper was published after the cutoff (genuinely new).
    - mixed: some papers before, some after.
    - undated: no supporting PMID with a known date.
    """
    out = pairs.copy()
    dates = out["pmids"].map(lambda ps: [d for d in pubdates.reindex(ps) if pd.notna(d)])
    out["oldest_pubdate"] = dates.map(lambda ds: min(ds) if ds else pd.NaT)
    out["newest_pubdate"] = dates.map(lambda ds: max(ds) if ds else pd.NaT)
    out["evidence_class"] = "undated"
    out.loc[out["newest_pubdate"] < cutoff, "evidence_class"] = "pre"
    out.loc[out["oldest_pubdate"] >= cutoff, "evidence_class"] = "post"
    both = (out["oldest_pubdate"] < cutoff) & (out["newest_pubdate"] >= cutoff)
    out.loc[both, "evidence_class"] = "mixed"
    out["evidence_age_years"] = (cutoff - out["oldest_pubdate"]).dt.days / 365.25
    return out
