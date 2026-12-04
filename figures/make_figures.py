"""Figures of the paper, built only from the summary tables in results/.

    uv run --extra figures python figures/make_figures.py

Writes fig1-profile-review.pdf, fig2-go.pdf, fig3-pairs.pdf and fig4-ranking.pdf to
results/figures/. Widths match the OUP template (modern, large): text 506 pt, column 245 pt.

Colour: one categorical slot per model family, in a fixed order that passes the colour-vision
checks on adjacent pairs (dataviz reference palette, slots 1-6). Scatter-like panels repeat
the family in the marker shape, because six hues cannot all be told apart pairwise.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"

TEXT_W = 506.46 / 72  # inches
COL_W = 244.69 / 72

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FAMILIES = {  # display name, colour, marker; order = legend order
    "text": ("Text", "#257de0", "o"),
    "expression (single cell)": ("Single-cell", "#f47230", "s"),
    "sequence": ("Sequence", "#00b894", "^"),
    "ppi": ("Network", "#f2a600", "D"),
    "expression (bulk)": ("Bulk expression", "#ee7fac", "v"),
    "mixed": ("Mixed", "#008a17", "P"),
}
RECENT = {
    "QWEN3-SUMMARY": "Qwen3 (summaries)",
    "QWEN3-GENERIF": "Qwen3 (GeneRIFs)",
    "ESMC-600M": "ESM C",
    "GF-V2-316M": "Geneformer V2 316M",
    "GF-V2-104M": "Geneformer V2 104M",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def read(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def save(fig, name: str, width_in: float) -> None:
    """Save with a tight bounding box whose width is exactly `width_in` (fonts stay at their
    nominal size because LaTeX includes the figure unscaled)."""
    for _ in range(6):
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        w = bb.width + 2 * plt.rcParams["savefig.pad_inches"]
        if abs(w - width_in) < 0.01:
            break
        fw, fh = fig.get_size_inches()
        fig.set_size_inches(fw + (width_in - w), fh)
    fig.savefig(OUT / name)
    plt.close(fig)


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom", color=INK)


def family_handles(families=None) -> list:
    fams = families or list(FAMILIES)
    return [Line2D([], [], ls="none", marker=FAMILIES[f][2], color=FAMILIES[f][1],
                   markersize=4.5, label=FAMILIES[f][0]) for f in fams]


# --------------------------------------------------------------------------------------------
# Figure 1: leakage profile and literature review
# --------------------------------------------------------------------------------------------

def profile_matrix():
    prof = defaultdict(dict)
    for r in read(RES / "leakage_profile/profile.tsv"):
        prof[r["benchmark"]][r["statistic"]] = float(r["value"])
    omim = {r[""]: float(r["value"]) for r in read(RES / "omim/profile.tsv")}
    gf = read(RES / "geneformer_tasks/profile.tsv")

    def gfm(col):
        return mean(float(r[col]) for r in gf)

    gf_dup = mean(float(r["B7 duplicated entries"]) for r in gf)
    rows = {
        "GO": prof["go"], "GGI": prof["ggi"], "SL": prof["sl"], "NG": prof["ng"],
    }
    cols_auc = [
        ("Popularity\n(C1)", lambda b: rows[b].get("C1 popularity AUROC")),
        ("Multifunct.\n(C2)", lambda b: rows[b].get("C2 multifunctionality AUROC")),
        ("Test occ.\n(C3)", lambda b: rows[b].get("C3 test occurrence AUROC")),
    ]
    cols_share = [
        ("Top-3\nhubs (C3)", lambda b: rows[b].get("C3 positives touching the 3 top genes")),
        ("Paralog.\npos. (B2)", lambda b: rows[b].get(
            "B2 homologous positives",
            rows[b].get("B2 test positives with a homologous training positive"))),
        ("Shared\nstudy (B3)", lambda b: rows[b].get(
            "B3 positives sharing an article",
            rows[b].get("B3 test positives sharing a study with training"))),
        ("Duplicates\n(B7)", lambda b: rows[b].get("B7 test pairs duplicated within_test")),
    ]
    bench = ["GO", "GGI", "SL", "NG", "OMIM", "Geneformer"]
    auc = [[f(b) for _, f in cols_auc] for b in bench[:4]]
    share = [[f(b) for _, f in cols_share] for b in bench[:4]]
    auc.append([omim["C1 popularity AUROC"], omim["C2 multifunctionality AUROC"], None])
    share.append([None, omim["B2 homologous positives"], None, None])
    auc.append([gfm("C1 popularity AUROC"), gfm("C2 multifunctionality AUROC"), None])
    share.append([None, gfm("B2 positives with a positive paralogue"), None, gf_dup])
    return bench, [c for c, _ in cols_auc], auc, [c for c, _ in cols_share], share


def heat(ax, data, cols, rows, vmin, vmax, cmap, fmt, show_rows=True, reverse_below=None):
    import numpy as np

    arr = np.array([[np.nan if v is None else v for v in r] for r in data], dtype=float)
    ax.imshow(np.clip(arr, vmin, vmax), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="#f4f4f4", lw=0))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color="#9c9c9c")
                continue
            if reverse_below is not None and v < reverse_below:  # shortcut in reverse
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=6, color=INK2,
                        style="italic")
                continue
            dark = (min(max(v, vmin), vmax) - vmin) / (vmax - vmin) > 0.55
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=6,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(cols)), cols, fontsize=5.4)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows if show_rows else [""] * len(rows))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)


def review_matrix():
    rows = read(ROOT / "docs/review/paper_review.tsv")
    papers = {}
    for r in rows:
        papers.setdefault(r["paper"], int(r["year"]))
    order = sorted(papers, key=lambda p: (papers[p], p))
    types = sorted({r["type"] for r in rows})
    code = {"yes": 4, "partial": 3, "no": 2, "unknown": 1, "na": 0}
    m = {(r["paper"], r["type"]): code[r["status"]] for r in rows}
    return order, papers, types, [[m[(p, t)] for t in types] for p in order], rows


def fig1() -> None:
    import numpy as np

    fig = plt.figure(figsize=(TEXT_W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[3, 4, 6.4], wspace=0.17, left=0.08, right=0.99,
                          top=0.80, bottom=0.17)
    bench, c_auc, auc, c_share, share = profile_matrix()
    blues = LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
    ax1 = fig.add_subplot(gs[0])
    heat(ax1, auc, c_auc, bench, 0.5, 1.0, blues, lambda v: f"{v:.2f}", reverse_below=0.5)
    ax1.set_title("Shortcut AUROC", pad=24, color=INK)
    ax2 = fig.add_subplot(gs[1])
    heat(ax2, share, c_share, bench, 0.0, 1.0, blues, lambda v: f"{v:.2f}", show_rows=False)
    ax2.set_title("Share of positives or entries", pad=24, color=INK)
    panel_label(ax1, "a", x=-0.28, y=1.27)

    order, years, types, mat, raw = review_matrix()
    ax3 = fig.add_subplot(gs[2])
    colours = ["#ffffff", "#d9d9d9", "#f47230", "#84b9f3", "#1b64be"]
    ax3.imshow(np.array(mat).T, cmap=ListedColormap(colours), vmin=-0.5, vmax=4.5, aspect="auto")
    for i, row in enumerate(mat):  # glyphs so that partial and not stated read without colour
        for j, v in enumerate(row):
            if v in (3, 1):
                ax3.text(i, j, "½" if v == 3 else "?", ha="center", va="center", fontsize=4.6,
                         color=INK if v == 3 else INK2)
    ax3.set_xticks(range(len(order)), [f"{p} ({years[p]})" for p in order], rotation=55,
                   ha="right", rotation_mode="anchor", fontsize=5.6)
    applicable = defaultdict(int)
    controlled = defaultdict(int)
    for r in raw:
        if r["status"] not in ("na", "unknown"):
            applicable[r["type"]] += 1
        if r["status"] == "yes":
            controlled[r["type"]] += 1
    ax3.set_yticks(range(len(types)), [f"{t}  {controlled[t]}/{applicable[t]}" for t in types],
                   fontsize=5.8)
    ax3.yaxis.tick_right()
    ax3.tick_params(length=0)
    for s in ax3.spines.values():
        s.set_visible(False)
    ax3.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax3.set_yticks([y - 0.5 for y in range(1, len(types))], minor=True)
    ax3.grid(which="minor", color="white", lw=1.2)
    ax3.tick_params(which="minor", length=0)
    for y in (3.5, 10.5, 14.5):  # A | B | C | D
        ax3.axhline(y, color=INK2, lw=0.6)
    labels = ["Controlled", "Partially (½)", "Not controlled", "Not stated (?)", "Not applicable"]
    handles = [Patch(facecolor=c, edgecolor=AXIS, lw=0.4, label=l)
               for c, l in zip(colours[::-1], labels)]
    ax3.legend(handles=handles, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               frameon=False, handlelength=1.0, columnspacing=0.6, handletextpad=0.4, fontsize=5.6)
    panel_label(ax3, "b", x=-0.02, y=1.21)
    save(fig, "fig1-profile-review.pdf", TEXT_W)


# --------------------------------------------------------------------------------------------
# Figure 2: GO, publication-dated test and causal test
# --------------------------------------------------------------------------------------------

def fig2() -> None:
    rows = read(RES / "go_ladder/P_204_ridge/summary_auroc.tsv")
    fam = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.45),
                                   gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.55})
    order = list(FAMILIES) + ["baseline"]
    for i, f in enumerate(order):
        rs = fam[f]
        a = mean(float(r["standard"]) for r in rs)
        b = mean(float(r["temporal-pub"]) for r in rs)
        col = FAMILIES[f][1] if f in FAMILIES else INK2
        ax1.plot([b, a], [i, i], color=col, lw=2, solid_capstyle="round", zorder=1)
        ax1.scatter([a], [i], s=26, facecolor="white", edgecolor=col, lw=1.4, zorder=2)
        ax1.scatter([b], [i], s=26, color=col, edgecolor="white", lw=0.8, zorder=3)
        ax1.text(a + 0.006, i, f"{a:.2f}", va="center", fontsize=6, color=INK2)
        ax1.text(b - 0.006, i, f"{b:.2f}", va="center", ha="right", fontsize=6, color=INK2)
    names = [FAMILIES[f][0] if f in FAMILIES else "Popularity baseline" for f in order]
    names = [f"{n} ({len(fam[f])})" if f in FAMILIES else n for n, f in zip(names, order)]
    ax1.set_yticks(range(len(order)), names)
    ax1.invert_yaxis()
    ax1.set_xlim(0.50, 0.87)
    ax1.set_xlabel("Mean AUROC (162 BP terms, 2021 cutoff, ridge)")
    ax1.grid(axis="x", color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", length=0)
    ax1.spines["left"].set_visible(False)
    ax1.legend(handles=[
        Line2D([], [], ls="none", marker="o", markerfacecolor="white", markeredgecolor=INK2,
               label="Usual evaluation"),
        Line2D([], [], ls="none", marker="o", color=INK2, label="Publication-dated test")],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
        handletextpad=0.2, borderaxespad=0.1)
    panel_label(ax1, "a", x=-0.36, y=1.08)

    eff = {(r["encoder"], r["probe"], r["contrast"], r["rung"]): r
           for r in read(RES / "generif/effects.tsv")}
    combos = [(e, p) for e in ("pubmedbert", "qwen3") for p in ("ridge", "logistic", "knn")]
    enc = {"pubmedbert": "PubMedBERT", "qwen3": "Qwen3"}
    y = 0
    yt, yl = [], []
    for e, p in combos:
        pre = eff[(e, p, "new - old", "temporal-pre")]
        pub = eff[(e, p, "new - old", "temporal-pub")]
        noev = eff[(e, p, "new - new-noevid", "temporal-pub")]
        for r, off, col in ((pre, -0.18, "#9c9c9c"), (pub, 0.18, "#257de0")):
            m, lo, hi = float(r["mean"]), float(r["lo"]), float(r["hi"])
            ax2.barh(y + off, m, height=0.34, color=col, edgecolor="white", lw=0.5)
            ax2.errorbar(m, y + off, xerr=[[m - lo], [hi - m]], color=INK, lw=0.7, capsize=1.5)
        left = float(pub["mean"]) - float(noev["mean"])
        ax2.scatter([left], [y + 0.18], marker="|", s=40, color=INK, lw=1.2, zorder=4)
        yt.append(y)
        yl.append(f"{enc[e]}, {p if p != 'knn' else 'kNN'}")
        y += 1
    ax2.set_yticks(yt, yl)
    ax2.invert_yaxis()
    ax2.axvline(0, color=AXIS, lw=0.6)
    ax2.set_xlabel("AUROC gain of newer text over older text, same encoder")
    ax2.grid(axis="x", color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.legend(handles=[
        Patch(color="#9c9c9c", label="Evidence published before the cutoff"),
        Patch(color="#257de0", label="Evidence published after the cutoff"),
        Line2D([], [], ls="none", marker="|", color=INK, markersize=6,
               label="Gain left after removing the 208 evidence sentences")],
        loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, frameon=False,
        handlelength=1.0, borderaxespad=0.1)
    ax2.set_xlim(-0.006, 0.06)
    panel_label(ax2, "b", x=-0.30, y=1.08)
    save(fig, "fig2-go.pdf", TEXT_W)


# --------------------------------------------------------------------------------------------
# Figure 3: pair benchmarks
# --------------------------------------------------------------------------------------------

def per_query_means(task: str, split: str = "folds") -> dict:
    agg = defaultdict(lambda: [0.0, 0.0])
    fam = {}
    for r in read(RES / f"query_gene_eval/per_query_{task}.tsv"):
        if r["kind"] != split or r["probe"] not in ("pair", "baseline"):
            continue
        w = float(r["n_pos"])
        agg[r["model"]][0] += w * float(r["auroc"])
        agg[r["model"]][1] += w
        fam[r["model"]] = r["family"]
    return {m: (fam[m], s / w) for m, (s, w) in agg.items()}


def fig3() -> None:
    data = {}
    g = read(RES / "ggi_ranking/auroc_mean.tsv")
    data["GGI"] = (
        {r["model"]: (r["family"], float(r["standard"])) for r in g if r["probe"] == "pair"},
        {r["model"]: (r["family"], float(r["matched"])) for r in g if r["probe"] == "pair"},
        max(float(r["standard"]) for r in g if r["family"] == "baseline"),
        max(float(r["matched"]) for r in g if r["family"] == "baseline"),
        "Matched\nnegatives",
    )
    for task, name in (("sl", "SL"), ("ng", "NG")):
        rows = read(RES / f"genetic_interactions/auroc_{task}.tsv")
        usual = {r["model"]: (r["family"], float(r["auroc"])) for r in rows
                 if r["probe"] == "pair" and r["kind"] == "standard"}
        base_usual = max(float(r["auroc"]) for r in rows
                         if r["family"] == "baseline" and r["kind"] == "standard")
        pq = per_query_means(task)
        ctrl = {m: v for m, v in pq.items() if v[0] != "baseline"}
        base_ctrl = max(v[1] for v in pq.values() if v[0] == "baseline")
        data[name] = (usual, ctrl, base_usual, base_ctrl, "Per query\ngene")
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 2.1), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    rng = random.Random(0)
    for ax, (name, (usual, ctrl, bu, bc, lab)) in zip(axes, data.items()):
        for x, d in ((0, usual), (1, ctrl)):
            for m, (f, v) in sorted(d.items()):
                if f not in FAMILIES:
                    continue
                ax.scatter(x + rng.uniform(-0.17, 0.17), v, s=7, marker=FAMILIES[f][2],
                           color=FAMILIES[f][1], edgecolor="white", lw=0.3, zorder=2)
        ax.plot([0, 1], [bu, bc], color=INK, lw=0.8, zorder=3)
        ax.scatter([0, 1], [bu, bc], marker="*", s=40, color=INK, edgecolor="white", lw=0.4,
                   zorder=4)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xticks([0, 1], ["Usual", lab], fontsize=5.8)
        ax.set_xlim(-0.45, 1.45)
        ax.set_title(name, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AUROC")
    axes[0].set_ylim(0.4, 0.95)
    handles = family_handles() + [Line2D([], [], ls="none", marker="*", color=INK,
                                         markersize=6, label="Best shortcut")]
    fig.legend(handles=handles, ncol=4, loc="upper center", bbox_to_anchor=(0.53, 0.0),
               frameon=False, handletextpad=0.1, columnspacing=0.6, fontsize=5.8)
    save(fig, "fig3-pairs.pdf", COL_W)


# --------------------------------------------------------------------------------------------
# Figure 4: ranking change and profile vs change
# --------------------------------------------------------------------------------------------

def spearman(x, y) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = k + 1.0
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def fig4() -> None:
    fam = {r["model"]: r["family"] for r in read(RES / "go_ladder/P_204_ridge/summary_auroc.tsv")}
    ranks = read(RES / "go_ladder/P_204_ridge/ranks.tsv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.9),
                                   gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.45})
    n = len(ranks)
    for r in sorted(ranks, key=lambda r: r["model"] in RECENT):
        f = fam[r["model"]]
        a, b = int(r["standard"]), int(r["temporal-pub"])
        recent = r["model"] in RECENT
        ax1.plot([0, 1], [a, b], color=FAMILIES[f][1], lw=1.4 if recent else 0.7,
                 alpha=1 if recent else 0.75, zorder=3 if recent else 2,
                 solid_capstyle="round")
        ax1.scatter([0, 1], [a, b], s=8 if recent else 4, marker=FAMILIES[f][2],
                    color=FAMILIES[f][1], zorder=4, edgecolor="white", lw=0.3)
        if recent:
            ax1.text(1.05, b, f"{RECENT[r['model']]} ({a}→{b})", va="center", fontsize=5.8,
                     color=INK)
    ax1.set_ylim(n + 1, 0)
    ax1.set_xlim(-0.08, 1.9)
    ax1.set_xticks([0, 1], ["Usual", "Publication-\ndated"])
    ax1.set_yticks([1, 10, 20, 30, 40])
    ax1.set_ylabel("Rank among 43 models (GO, 2021, ridge)")
    ax1.spines["bottom"].set_visible(False)
    ax1.tick_params(axis="x", length=0)
    ax1.legend(handles=family_handles(), loc="lower right", frameon=False, fontsize=5.8,
               handletextpad=0.1, borderaxespad=0.0, bbox_to_anchor=(1.0, 0.0))
    panel_label(ax1, "a", x=-0.12)

    rows = read(RES / "unified/profile_vs_change.tsv")
    by = defaultdict(list)
    shortcut = {}
    for r in rows:
        by[r["benchmark"]].append(float(r["change"]))
        shortcut[r["benchmark"]] = float(r["shortcut_auroc"])
    names = {"Geneformer tasks": "Geneformer"}
    label = {"reordered": "Reordered", "stable": "Stable", "within noise": "Within noise",
             "dissolved": "Dissolved"}
    outcome = {r["benchmark"]: label.get(r["outcome"], "Within noise")
               for r in read(RES / "unified/per_benchmark.tsv")}
    per_query = {r["benchmark"]: r for r in read(RES / "unified/per_benchmark_per_query.tsv")}
    style = {"Reordered": ("o", "#257de0", "#257de0"), "Stable": ("s", "#00b894", "#00b894"),
             "Within noise": ("o", "white", INK2), "Dissolved": ("X", "#f47230", "#f47230")}
    xs, ys = [], []
    offsets = {"GO": (0.008, -0.045), "Geneformer tasks": (-0.01, 0.035), "OMIM": (0.012, 0.0),
               "NG": (-0.012, 0.0), "GGI": (-0.012, 0.0), "SL": (-0.012, 0.0)}
    align = {"NG": "right", "SL": "right", "Geneformer tasks": "center", "GGI": "right"}
    for b, ch in by.items():
        x, y = shortcut[b], mean(ch)
        xs.append(x)
        ys.append(y)
        mk, fc, ec = style[outcome[b]]
        ax2.scatter(x, y, marker=mk, s=40, facecolor=fc, edgecolor=ec, lw=1.0, zorder=3)
        dx, dy = offsets.get(b, (0.01, 0))
        ax2.text(x + dx, y + dy, names.get(b, b), fontsize=6.3, va="center",
                 ha=align.get(b, "left"), color=INK)
        if b in ("SL", "NG"):  # same benchmark scored per query gene (sensitivity)
            q = per_query[b]
            mk, fc, ec = style[label.get(q["outcome"], "Within noise")]
            yq = float(q["change"])
            ax2.plot([x, x], [y, yq], color=INK2, lw=0.5, ls=(0, (2, 1.5)), zorder=2)
            ax2.scatter(x, yq, marker=mk, s=18, facecolor=fc, edgecolor=ec, lw=0.8, zorder=3,
                        alpha=0.6)
    rho = spearman(xs, ys)
    ax2.text(0.03, 0.95, f"Spearman ρ = {rho:.2f}, n = {len(xs)}", transform=ax2.transAxes,
             fontsize=6.5, va="top", color=INK)
    ax2.set_xlabel("AUROC of the best label-free shortcut")
    ax2.set_ylabel("Ranking change, 1 − τ")
    ax2.set_xlim(0.5, 0.95)
    ax2.set_ylim(0, 0.92)
    ax2.grid(color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(handles=[Line2D([], [], ls="none", marker=style[k][0], markerfacecolor=style[k][1],
                               markeredgecolor=style[k][2], markersize=5, label=k)
                        for k in ("Reordered", "Stable", "Within noise", "Dissolved")],
               loc="upper left", bbox_to_anchor=(0.0, 0.89), frameon=False,
               title="Outcome of the main control", title_fontsize=6,
               fontsize=6)
    panel_label(ax2, "b", x=-0.14)
    save(fig, "fig4-ranking.pdf", TEXT_W)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    print("written to", OUT)


if __name__ == "__main__":
    main()
