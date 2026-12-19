import numpy as np
import pandas as pd
import pytest

from geneleak import pairs, profile, splits
from geneleak.cli import main
from geneleak.sources.ontology import Ontology

CUTOFF = pd.Timestamp("2021-01-01")


def toy_ontology() -> Ontology:
    #        R
    #      /   \
    #     A     B
    #    / \     \
    #   A1  A2    B1
    #   |
    #   A1a
    parents = {
        "A": {"R"},
        "B": {"R"},
        "A1": {"A"},
        "A2": {"A"},
        "B1": {"B"},
        "A1a": {"A1"},
    }
    names = {t: t for t in ["R", "A", "B", "A1", "A2", "B1", "A1a"]}
    return Ontology(names, {t: "biological_process" for t in names}, parents)


def test_dated_function_split_roles():
    pubdates = pd.Series(
        pd.to_datetime(["2019-05-01", "2022-03-01", "2023-01-01"]), index=["p_old", "p_new", "p2"]
    )
    split = splits.dated_function_split(
        positives_now={"T": {"g_train", "g_post", "g_pre", "g_undated"}},
        annotated_now={"T": {"g_train", "g_post", "g_pre", "g_undated", "g_iea"}},
        positives_then={"T": {"g_train"}},
        annotated_then={"T": {"g_train", "g_was_iea"}},
        evidence={
            ("g_post", "T"): {"p_new", "p2"},
            ("g_pre", "T"): {"p_old", "p_new"},
            ("g_undated", "T"): {"p_missing"},
        },
        pubdates=pubdates,
        cutoff=CUTOFF,
    )
    roles = dict(zip(split["gene"], split["role"].astype(str), strict=True))
    assert roles == {
        "g_train": "train_positive",
        "g_post": "test_positive",
        "g_pre": "test_excluded",  # one supporting article was already published
        "g_undated": "test_excluded",
        "g_iea": "annotated",
        "g_was_iea": "annotated",  # annotated at the cutoff: never a negative
    }


def test_text_and_pair_temporal_splits():
    pubdates = pd.Series(pd.to_datetime(["2015-01-01", "2023-01-01"]), index=["1", "2"])
    text = pd.DataFrame({"gene": ["x", "x", "y"], "pmid": ["1", "2", "3"]})
    assert splits.text_before_cutoff(text, pubdates, CUTOFF)["pmid"].tolist() == ["1"]

    reports = pd.DataFrame(
        {
            "gene_a": ["b", "a", "c", "d"],
            "gene_b": ["a", "b", "d", "d"],
            "pmid": ["2", "1", "2", "1"],
        }
    )
    out = splits.temporal_pair_split(reports, pubdates, CUTOFF)
    got = {(r.gene_a, r.gene_b): r.split for r in out.itertuples()}
    # (a, b) reported before and after the cutoff is known: train. Self pairs are dropped.
    assert got == {("a", "b"): "train", ("c", "d"): "test"}


def test_homology_folds_keep_families_together():
    genes = [f"g{i}" for i in range(40)]
    paralog_pairs = [("g0", "g1"), ("g1", "g2"), ("g10", "g11")]
    groups = splits.homology_groups(genes, paralog_pairs)
    assert groups["g0"] == groups["g2"] != groups["g3"]
    fold = splits.gene_group_folds(genes, groups, n_folds=4, seed=3)
    assert fold["g0"] == fold["g1"] == fold["g2"] and fold["g10"] == fold["g11"]
    assert fold.value_counts().max() - fold.value_counts().min() <= 3

    rng = np.random.default_rng(0)
    pp = [tuple(rng.choice(genes, 2, replace=False)) for _ in range(300)]
    pair_fold = splits.pair_group_folds(pp, groups, n_folds=4, seed=3)
    for (train, test), k in zip(splits.folds_to_splits(pair_fold, pp, fold), range(4), strict=True):
        test_families = {groups[g] for i in test for g in pp[i]}
        train_families = {groups[g] for i in train for g in pp[i]}
        assert test and not test_families & train_families
        assert all(pair_fold[i] == k for i in test)


def test_ontology_split_separates_related_terms():
    go = toy_ontology()
    assert splits.ancestor_jaccard("A1", "A1", go) == 1
    assert splits.ancestor_jaccard("A1a", "A1", go) == pytest.approx(3 / 4)
    terms = ["A1", "A1a", "A2", "B1"]
    out = splits.ontology_term_split(terms, go, test_fraction=0.25, max_similarity=0.5, seed=0)
    cluster = dict(zip(out["term"], out["cluster"], strict=True))
    assert cluster["A1"] == cluster["A1a"]  # lineage and similarity 0.75 link them
    assert cluster["A2"] != cluster["B1"]
    test = out[out["split"] == "test"]
    assert len(test) >= 1 and (test["nearest_train"] <= 0.5).all()
    sim = splits.nearest_term_similarity(["A1a"], ["A1", "B1"], go)
    assert sim["A1a"] == pytest.approx(3 / 4)


def test_ontology_split_links_redundant_gene_sets():
    go = toy_ontology()
    sets = {"A2": {"x", "y", "z"}, "B1": {"x", "y", "z"}}
    out = splits.ontology_term_split(
        ["A2", "B1"], go, max_similarity=0.9, gene_sets=sets, max_gene_jaccard=0.5
    )
    assert out["cluster"].nunique() == 1


def test_pair_profile_detects_hub_shortcut_and_per_query_removes_it():
    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(60)]
    hub_pos = [("hub", g) for g in genes[:30]]
    neg = [tuple(rng.choice(genes, 2, replace=False)) for _ in range(60)]
    test = hub_pos + neg
    y = np.r_[np.ones(len(hub_pos)), np.zeros(len(neg))]
    prof = profile.pair_profile(test[:5], y[:5], test, y, popularity={"hub": 1000})
    assert profile.strongest_shortcut(prof) > 0.9
    hub = prof[prof["statistic"].str.contains("most frequent")]["value"].item()
    assert hub == 1.0

    matched, left = pairs.degree_matched_negatives(hub_pos, lambda a, b: False, rng)
    # every negative must reuse the hub, which cannot pair with itself: nothing can balance it
    assert left > 0

    queries = pairs.query_sets(hub_pos, set(genes), set(), min_pos=5)
    assert list(queries) == ["hub"]
    occ = pairs.occurrence_scores
    res = pairs.per_query_auroc(queries, lambda ps: occ(ps) * 0 + rng.random(len(ps)))
    assert res["n_pos"].item() == 30


def test_gene_profile_popularity_shortcut():
    genes = [f"g{i}" for i in range(50)]
    pos = np.zeros((50, 1), bool)
    pos[:10] = True
    pop = {g: (100 if i < 10 else 1) for i, g in enumerate(genes)}
    prof = profile.gene_profile(pos, ~pos, genes, ["T"], popularity=pop)
    assert prof.loc[prof["code"] == "C1", "value"].item() == 1.0


def test_cli_end_to_end(tmp_path):
    rng = np.random.default_rng(2)
    genes = [f"g{i}" for i in range(30)]
    pos = pd.DataFrame([rng.choice(genes, 2, replace=False) for _ in range(80)])
    pos.columns = ["gene_a", "gene_b"]
    pos = pos.drop_duplicates()
    pos.to_csv(tmp_path / "pos.tsv", sep="\t", index=False)

    main(["negatives", "--positives", str(tmp_path / "pos.tsv"), "-o", str(tmp_path / "all.tsv")])
    allp = pd.read_csv(tmp_path / "all.tsv", sep="\t")
    assert set(allp["label"]) == {0, 1}

    paralogs = pd.DataFrame({"gene_a": ["g0", "g5"], "gene_b": ["g1", "g6"]})
    paralogs.to_csv(tmp_path / "par.tsv", sep="\t", index=False)
    main(
        [
            "split-homology",
            "--pairs",
            str(tmp_path / "all.tsv"),
            "--paralogs",
            str(tmp_path / "par.tsv"),
            "--folds",
            "3",
            "-o",
            str(tmp_path / "folds.tsv"),
        ]
    )
    folds = pd.read_csv(tmp_path / "folds.tsv", sep="\t")
    assert set(folds["fold"]) <= {-1, 0, 1, 2}

    train, test = folds[folds["fold"] != 0], folds[folds["fold"] == 0]
    train.to_csv(tmp_path / "train.tsv", sep="\t", index=False)
    test.to_csv(tmp_path / "test.tsv", sep="\t", index=False)
    main(
        [
            "profile-pairs",
            "--train",
            str(tmp_path / "train.tsv"),
            "--test",
            str(tmp_path / "test.tsv"),
            "--paralogs",
            str(tmp_path / "par.tsv"),
            "-o",
            str(tmp_path / "profile.tsv"),
        ]
    )
    prof = pd.read_csv(tmp_path / "profile.tsv", sep="\t")
    assert {"B1", "B2", "B7", "C3"} <= set(prof["code"])


def test_cli_profile_genes_with_out_of_universe_exclude_and_missing_columns(tmp_path):
    labels = pd.DataFrame({"gene": ["g0", "g1", "g2"], "term": ["T1", "T1", "T1"]})
    labels.to_csv(tmp_path / "labels.tsv", sep="\t", index=False)
    (tmp_path / "universe.txt").write_text("\n".join(f"g{i}" for i in range(10)))
    # Include an out-of-universe gene in --exclude to verify it is skipped rather than crashing.
    excl = pd.DataFrame({"gene": ["g3", "g_outside"], "term": ["T1", "T1"]})
    excl.to_csv(tmp_path / "exclude.tsv", sep="\t", index=False)
    pop = pd.DataFrame(
        {"gene": [f"g{i}" for i in range(10)], "n": [100 - i * 10 for i in range(10)]}
    )
    pop.to_csv(tmp_path / "pop.tsv", sep="\t", index=False)

    main(
        [
            "profile-genes",
            "--labels",
            str(tmp_path / "labels.tsv"),
            "--universe",
            str(tmp_path / "universe.txt"),
            "--exclude",
            str(tmp_path / "exclude.tsv"),
            "--popularity",
            str(tmp_path / "pop.tsv"),
            "-o",
            str(tmp_path / "gprof.tsv"),
        ]
    )
    gprof = pd.read_csv(tmp_path / "gprof.tsv", sep="\t")
    assert gprof.loc[gprof["code"] == "C1", "value"].item() == 1.0

    bad = pd.DataFrame({"a": ["g0"], "b": ["g1"]})
    bad.to_csv(tmp_path / "bad.tsv", sep="\t", index=False)
    with pytest.raises(SystemExit, match="missing required column"):
        main(["negatives", "--positives", str(tmp_path / "bad.tsv")])
