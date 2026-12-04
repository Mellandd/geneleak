from geneleak.sources.ontology import read_obo

OBO = """format-version: 1.2

[Term]
id: GO:0000001
name: root process
namespace: biological_process

[Term]
id: GO:0000002
name: child
namespace: biological_process
is_a: GO:0000001 ! root process

[Term]
id: GO:0000003
name: part of child
namespace: biological_process
relationship: part_of GO:0000002 ! child
relationship: regulates GO:0000009 ! not propagated

[Term]
id: GO:0000004
name: old term
namespace: biological_process
is_obsolete: true

[Typedef]
id: part_of
name: part of
"""


def test_propagation_follows_is_a_and_part_of(tmp_path):
    path = tmp_path / "go.obo"
    path.write_text(OBO)
    go = read_obo(path)
    assert go.ancestors("GO:0000003") == {"GO:0000002", "GO:0000001"}
    assert "GO:0000004" not in go.names
    assert go.propagate({"g1": {"GO:0000003"}}) == {
        "g1": {"GO:0000003", "GO:0000002", "GO:0000001"}
    }
