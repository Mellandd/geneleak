"""Gene Ontology structure (go-basic.obo) and annotation propagation."""

from collections import defaultdict
from pathlib import Path

import requests

from geneleak import RAW_DIR

GO_BASIC_URL = "https://purl.obolibrary.org/obo/go/go-basic.obo"
GO_DIR = RAW_DIR / "go"

# Relations along which annotations propagate (true path rule).
PROPAGATING = ("is_a", "part_of")


class Ontology:
    def __init__(self, names: dict[str, str], namespaces: dict[str, str], parents: dict):
        self.names = names
        self.namespaces = namespaces
        self.parents = parents
        self._ancestors: dict[str, frozenset[str]] = {}

    def ancestors(self, term: str) -> frozenset[str]:
        """All terms reachable upwards from `term` (excluding itself)."""
        if term not in self._ancestors:
            out: set[str] = set()
            stack = list(self.parents.get(term, ()))
            while stack:
                t = stack.pop()
                if t not in out:
                    out.add(t)
                    stack.extend(self.parents.get(t, ()))
            self._ancestors[term] = frozenset(out)
        return self._ancestors[term]

    def propagate(self, annotations: dict[str, set[str]]) -> dict[str, set[str]]:
        """gene -> direct terms  ==>  gene -> direct terms plus all their ancestors."""
        return {
            gene: set(terms).union(*(self.ancestors(t) for t in terms))
            for gene, terms in annotations.items()
        }


def download(dest: Path = GO_DIR / "go-basic.obo") -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(GO_BASIC_URL, timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def read_obo(path: Path, prefix: str = "GO:") -> Ontology:
    """Terms whose ID starts with `prefix` (GO by default; "DOID:" for Disease Ontology)."""
    names, namespaces, parents = {}, {}, defaultdict(set)
    term, obsolete = None, False

    def flush():
        if term and obsolete:
            names.pop(term, None)
            namespaces.pop(term, None)
            parents.pop(term, None)

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("["):
                flush()
                term, obsolete = None, False
                continue
            key, _, value = line.partition(": ")
            if key == "id" and value.startswith(prefix):
                term = value
            elif term is None:
                continue
            elif key == "name":
                names[term] = value
            elif key == "namespace":
                namespaces[term] = value
            elif key == "is_obsolete" and value == "true":
                obsolete = True
            elif key == "is_a":
                parents[term].add(value.split(" ! ")[0])
            elif key == "relationship":
                rel, target = value.split()[:2]
                if rel in PROPAGATING:
                    parents[term].add(target)
        flush()
    return Ontology(names, namespaces, dict(parents))
