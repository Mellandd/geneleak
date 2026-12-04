import gzip

import pandas as pd

from geneleak.evidence import EXPERIMENTAL
from geneleak.sources.goa import read_gaf
from geneleak.temporal import added_pairs, classify_by_publication

HEADER = "!gaf-version: 2.2\n"


def gaf_line(acc, go, ref, code, day, aspect="P", qualifier="involved_in"):
    cols = [
        "UniProtKB",
        acc,
        f"SYM_{acc}",
        qualifier,
        go,
        ref,
        code,
        "",
        aspect,
        "name",
        "",
        "protein",
        "taxon:9606",
        day,
        "UniProt",
        "",
        "",
    ]
    return "\t".join(cols) + "\n"


def write_gaf(path, lines):
    with gzip.open(path, "wt") as f:
        f.write(HEADER + "".join(lines))
    return path


def test_read_gaf_parses_pmids_and_drops_not(tmp_path):
    path = write_gaf(
        tmp_path / "a.gaf.gz",
        [
            gaf_line("P1", "GO:1", "PMID:11|GO_REF:0000024", "IDA", "20190101"),
            gaf_line("P1", "GO:2", "PMID:12", "IDA", "20190101", qualifier="NOT|involved_in"),
            gaf_line("P1", "GO:3", "PMID:13", "IDA", "20190101", aspect="F"),
        ],
    )
    df = read_gaf(path, aspect="P")
    assert list(df["go_id"]) == ["GO:1"]
    assert df.loc[0, "pmids"] == ["11"]
    assert df.loc[0, "annotation_date"] == pd.Timestamp("2019-01-01")


def test_added_pairs_and_classification(tmp_path):
    old = read_gaf(
        write_gaf(
            tmp_path / "old.gaf.gz",
            [
                gaf_line("P1", "GO:1", "PMID:1", "IDA", "20180101"),
                gaf_line("P2", "GO:2", "GO_REF:0000002", "IEA", "20180101"),
            ],
        )
    )
    new = read_gaf(
        write_gaf(
            tmp_path / "new.gaf.gz",
            [
                gaf_line("P1", "GO:1", "PMID:1", "IDA", "20180101"),  # already there
                gaf_line("P1", "GO:2", "PMID:2", "IMP", "20210301"),  # new, old paper
                gaf_line("P2", "GO:2", "PMID:3", "IDA", "20210301"),  # was IEA before, new paper
                gaf_line("P3", "GO:1", "PMID:2|PMID:3", "IDA", "20210301"),  # new protein, mixed
            ],
        )
    )
    cutoff = pd.Timestamp("2020-06-01")
    pairs = added_pairs(old, new, cutoff, evidence=EXPERIMENTAL)
    pubdates = pd.to_datetime(pd.Series({"1": "2010-01-01", "2": "2015-05-01", "3": "2021-01-01"}))
    pairs = classify_by_publication(pairs, pubdates, cutoff).set_index(["db_object_id", "go_id"])

    assert set(pairs.index) == {("P1", "GO:2"), ("P2", "GO:2"), ("P3", "GO:1")}
    assert pairs.loc[("P1", "GO:2"), "evidence_class"] == "pre"
    assert pairs.loc[("P2", "GO:2"), "evidence_class"] == "post"
    assert pairs.loc[("P3", "GO:1"), "evidence_class"] == "mixed"
    assert not pairs.loc[("P2", "GO:2"), "absent_before"]
    assert not pairs.loc[("P3", "GO:1"), "known_entities"]
    assert pairs["curated_after_cutoff"].all()
