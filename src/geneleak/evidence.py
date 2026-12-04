"""GO evidence code groups.

EXPERIMENTAL mirrors the "experimental" filter used by Zhong et al. (2025), which is the
benchmark we audit. The modality groups map evidence codes to the model families for which
an annotation with that code is circular (leakage source 1 in the proposal).
"""

EXPERIMENTAL = frozenset(
    {"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"}
)

# Evidence derived from the same kind of data a model family is trained on.
CIRCULAR_BY_MODALITY = {
    "expression": frozenset({"IEP", "HEP"}),
    "ppi": frozenset({"IPI"}),
    "sequence": frozenset({"ISS", "ISO", "ISA", "ISM", "IBA", "IEA"}),
}

# Experimental codes with no obvious circularity towards any modality.
CORE_EXPERIMENTAL = EXPERIMENTAL - CIRCULAR_BY_MODALITY["expression"] - CIRCULAR_BY_MODALITY["ppi"]
