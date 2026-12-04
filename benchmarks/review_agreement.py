"""Agreement between the first review of the paper matrix and a blind second review.

The second reviewer fills docs/review/second_reviewer/formulario_<initials>.tsv (5 papers x 17
types, sampled with a fixed seed). For each filled form this script reports raw agreement and
Cohen's kappa over the five codes (yes, partial, no, na, unknown), overall and per group of
types (A-D), plus kappa on a coarser three-way coding (controlled = yes/partial, not controlled
= no/unknown, na), and lists the disagreements for discussion.

    uv run python benchmarks/review_agreement.py
"""

import pandas as pd

from geneleak import PROJECT_ROOT, RESULTS_DIR

REVIEW = PROJECT_ROOT / "docs" / "review"
CODES = ["yes", "partial", "no", "na", "unknown"]
COARSE = {"yes": "controlled", "partial": "controlled", "no": "not", "unknown": "not", "na": "na"}


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    labels = sorted(set(a) | set(b))
    table = pd.crosstab(a, b).reindex(index=labels, columns=labels, fill_value=0)
    n = table.to_numpy().sum()
    observed = table.to_numpy().trace() / n
    expected = (table.sum(axis=1) * table.sum(axis=0)).sum() / n**2
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def compare(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["paper", "type"]
    m = first.merge(second, on=keys, suffixes=("_1", "_2"))
    m["group"] = m["type"].str[0]
    rows = []
    for group, g in [("all", m), *m.groupby("group")]:
        rows.append(
            {
                "group": group,
                "n": len(g),
                "agreement": (g["status_1"] == g["status_2"]).mean(),
                "kappa": cohen_kappa(g["status_1"], g["status_2"]),
                "kappa_coarse": cohen_kappa(g["status_1"].map(COARSE), g["status_2"].map(COARSE)),
            }
        )
    diffs = m[m["status_1"] != m["status_2"]][
        ["paper", "type", "status_1", "status_2", "note_1", "note_2"]
    ]
    return pd.DataFrame(rows), diffs


def main() -> None:
    first = pd.read_csv(REVIEW / "paper_review.tsv", sep="\t")
    forms = sorted((REVIEW / "second_reviewer").glob("formulario_*.tsv"))
    if not forms:
        print("no filled forms yet (docs/review/second_reviewer/formulario_<initials>.tsv)")
        return
    out = RESULTS_DIR / "review_agreement"
    out.mkdir(parents=True, exist_ok=True)
    for path in forms:
        second = pd.read_csv(path, sep="\t", keep_default_na=False)
        bad = set(second["status"]) - set(CODES)
        if bad:
            raise SystemExit(f"{path.name}: unknown or empty codes {sorted(bad)}")
        summary, diffs = compare(first, second)
        who = path.stem.removeprefix("formulario_")
        summary.to_csv(out / f"agreement_{who}.tsv", sep="\t", index=False, float_format="%.3f")
        diffs.to_csv(out / f"disagreements_{who}.tsv", sep="\t", index=False)
        print(f"== {path.name}")
        print(summary.round(3).to_string(index=False))
        print(f"{len(diffs)} disagreements -> {out / f'disagreements_{who}.tsv'}")


if __name__ == "__main__":
    main()
