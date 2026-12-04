import numpy as np
import pandas as pd

from geneleak.go_labels import non_redundant, pair_support, term_sets
from geneleak.metrics import stratified_auc
from geneleak.probes import folds
from geneleak.sources.ensembl import families
from geneleak.sources.ontology import Ontology

GO = Ontology(
    names={"GO:1": "root", "GO:2": "child", "GO:3": "grandchild"},
    namespaces={"GO:1": "biological_process", "GO:2": "biological_process"},
    parents={"GO:2": {"GO:1"}, "GO:3": {"GO:2"}},
)


def gaf(rows):
    return pd.DataFrame(rows, columns=["entrez", "go_id", "evidence_code", "pmids"])


def test_term_sets_and_support_propagate():
    df = gaf(
        [("g1", "GO:3", "IDA", ["1"]), ("g2", "GO:2", "IEP", ["2"]), ("g3", "GO:1", "IEA", [])]
    )
    assert term_sets(df, GO) == {"GO:1": {"g1", "g2", "g3"}, "GO:2": {"g1", "g2"}, "GO:3": {"g1"}}
    assert term_sets(df, GO, {"IDA"})["GO:1"] == {"g1"}
    support = pair_support(df, GO, {"IDA", "IEP"})
    assert support[("g1", "GO:1")].pmids == {"1"}
    assert support[("g2", "GO:1")].codes == {"IEP"}


def test_non_redundant_keeps_smaller_term():
    sets = {"a": {1, 2}, "b": {1, 2, 3}, "c": {7, 8, 9}}
    assert non_redundant(sets, ["a", "b", "c"]) == ["a", "c"]


def test_families_and_group_folds_keep_paralogues_together():
    genes = [f"g{i}" for i in range(10)]
    groups = families([("g0", "g1"), ("g1", "g2"), ("g5", "g6"), ("x", "g9")], genes)
    assert groups[0] == groups[1] == groups[2] and groups[5] == groups[6]
    assert len(set(groups)) == 7
    for _, test in folds(10, groups=groups, n_folds=3):
        test = set(test)
        assert {0, 1, 2} <= test or not {0, 1, 2} & test


def test_stratified_auc_ignores_between_strata_differences():
    # Within each stratum the positive scores below the negative; overall it scores above.
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    pos = np.array([True, False, True, False])
    strata = np.array([0, 0, 1, 1])
    assert stratified_auc(scores, pos, ~pos, strata) == 0.0
