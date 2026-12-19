import numpy as np
import pandas as pd
import pytest

from geneleak import _default_data_dir, audit, pairs, probes, splits
from geneleak.sources.ontology import Ontology


def test_homologous_positive_pairs_ignores_identical_unordered_pair():
    # Even when A and B are paralogues of each other, the identical unordered pair (A, B)/(B, A)
    # in training must not count as a *homologous* (B2) hit — it is a duplicate (B7).
    paralogs = audit.paralog_map([("A", "B"), ("A", "A2")])
    assert audit.homologous_positive_pairs([("A", "B")], [("A", "B")], paralogs) == 0.0
    assert audit.homologous_positive_pairs([("B", "A")], [("A", "B")], paralogs) == 0.0
    # A genuine paralogue pair (A2, B) in training does count.
    assert audit.homologous_positive_pairs([("A2", "B")], [("A", "B")], paralogs) == 1.0


def test_audit_split_and_shortcut_statistics():
    ov = audit.component_overlap([("a", "b")], [("c", "d"), ("a", "c"), ("a", "b")])
    assert ov == {
        "seen_0": pytest.approx(1 / 3),
        "seen_1": pytest.approx(1 / 3),
        "seen_2": pytest.approx(1 / 3),
    }

    dup = audit.duplicate_pairs([("a", "b")], [("b", "a"), ("c", "d"), ("d", "c")])
    assert dup["in_train"] == pytest.approx(1 / 3)
    assert dup["within_test"] == pytest.approx(1 / 3)

    assert audit.shared_study([{"p1"}], [{"p1"}, {"p2"}]) == 0.5
    assert audit.shared_evidence([[{"p1"}, {"p1"}, {"p2"}]]) == pytest.approx(2 / 3)

    # Empty / degenerate term_auroc returns NaN without raising.
    pos = np.zeros((5, 2), dtype=bool)
    neg = np.ones((5, 2), dtype=bool)
    assert np.isnan(audit.term_auroc(np.arange(5, dtype=float), pos, neg))


def test_multifunctionality_excludes_target_and_descendants():
    go = Ontology(
        {"R": "R", "A": "A", "A1": "A1", "B": "B"},
        {t: "biological_process" for t in ("R", "A", "A1", "B")},
        {"A": {"R"}, "A1": {"A"}, "B": {"R"}},
    )
    direct = {"g1": {"A1", "B"}, "g2": {"B"}}
    mf = audit.multifunctionality(direct, ["g1", "g2"], ["A", "B"], go.ancestors)
    # For target A: g1's A1 propagates to A (excluded), leaving only B -> 1; g2 has B -> 1.
    # For target B: g1's B is excluded, leaving A1 -> 1; g2's B is excluded -> 0.
    assert mf.tolist() == [[1.0, 1.0], [1.0, 0.0]]


def test_degree_matched_negatives_returns_plain_strings():
    rng = np.random.default_rng(0)
    pos = [(f"g{i}", f"g{i + 1}") for i in range(10)]
    neg, _ = pairs.degree_matched_negatives(pos, lambda a, b: False, rng)
    assert neg
    assert all(type(a) is str and type(b) is str for a, b in neg)


def test_knn_probe_handles_small_training_set_and_oof():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 4))
    Y = (X[:, :2] > 0).astype(float)
    # Default k=50 exceeds n_train (~9) — must clamp cleanly instead of raising ValueError.
    scores = probes.out_of_fold_scores(X, Y, splits=probes.folds(len(X), n_folds=3), probe="knn")
    assert scores.shape == Y.shape
    assert np.isfinite(scores).all()

    ridge_scores = probes.out_of_fold_scores(
        X, Y, splits=probes.folds(len(X), n_folds=3), probe="ridge"
    )
    log_scores = probes.out_of_fold_scores(
        X, Y, splits=probes.folds(len(X), n_folds=3), probe="logistic"
    )
    assert ridge_scores.shape == log_scores.shape == Y.shape


def test_nearest_term_similarity_handles_empty_train():
    go = Ontology({"A": "A"}, {"A": "biological_process"}, {})
    sim = splits.nearest_term_similarity(["A"], [], go)
    assert pd.isna(sim["A"])


def test_default_data_dir_prefers_env_then_repo_then_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("GENELEAK_DATA", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pyproject.toml").write_text("[project]\nname='geneleak'\n")
    assert _default_data_dir(repo) == repo / "data"

    site = tmp_path / "site-packages"
    site.mkdir()
    assert _default_data_dir(site) == tmp_path / "xdg" / "geneleak"

    monkeypatch.setenv("GENELEAK_DATA", str(tmp_path / "custom"))
    assert _default_data_dir(repo) == tmp_path / "custom"
