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
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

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
    "expression (bulk)": ("Bulk expr.", "#ee7fac", "v"),
    "mixed": ("Mixed", "#008a17", "P"),
}
TEXT_PRE_2021 = {
    "BIOCONCEPTVEC-CBOW",
    "BIOCONCEPTVEC-FASTTEXT",
    "BIOCONCEPTVEC-GLOVE",
    "BIOCONCEPTVEC-SKIP-GRAM",
}
TEXT_POST_2021 = {
    "GENEPT-ADA",
    "GENEPT-MODEL3",
    "QWEN3-SUMMARY",
    "QWEN3-GENERIF",
}

plt.rcParams.update(
    {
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
    }
)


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
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="right",
        va="bottom",
        color=INK,
    )


def family_handles(families=None) -> list:
    fams = families or list(FAMILIES)
    return [
        Line2D(
            [],
            [],
            ls="none",
            marker=FAMILIES[f][2],
            color=FAMILIES[f][1],
            markersize=4.5,
            label=FAMILIES[f][0],
        )
        for f in fams
    ]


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
        "GO": prof["go"],
        "GGI": prof["ggi"],
        "SL": prof["sl"],
        "NG": prof["ng"],
    }
    cols_auc = [
        ("Popularity\n(C1)", lambda b: rows[b].get("C1 popularity AUROC")),
        ("Multifunct.\n(C2)", lambda b: rows[b].get("C2 multifunctionality AUROC")),
        ("Test occ.\n(C3)", lambda b: rows[b].get("C3 test occurrence AUROC")),
    ]
    cols_share = [
        ("Top-3\nhubs (C3)", lambda b: rows[b].get("C3 positives touching the 3 top genes")),
        (
            "Paralog.\npos. (B2)",
            lambda b: rows[b].get(
                "B2 homologous positives",
                rows[b].get("B2 test positives with a homologous training positive"),
            ),
        ),
        (
            "Shared\nstudy (B3)",
            lambda b: rows[b].get(
                "B3 positives sharing an article",
                rows[b].get("B3 test positives sharing a study with training"),
            ),
        ),
        ("Duplicates\n(B7)", lambda b: rows[b].get("B7 test pairs duplicated within_test")),
    ]
    # Ordered from strongest label-free shortcut to weakest (matches Fig. 4b).
    bench = ["SL", "GGI", "NG", "GO", "Geneformer", "OMIM"]
    auc, share = [], []
    for b in bench:
        if b in rows:
            auc.append([f(b) for _, f in cols_auc])
            share.append([f(b) for _, f in cols_share])
        elif b == "OMIM":
            auc.append([omim["C1 popularity AUROC"], omim["C2 multifunctionality AUROC"], None])
            share.append([None, omim["B2 homologous positives"], None, None])
        else:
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
                ax.text(
                    j, i, fmt(v), ha="center", va="center", fontsize=6, color=INK2, style="italic"
                )
                continue
            dark = (min(max(v, vmin), vmax) - vmin) / (vmax - vmin) > 0.55
            ax.text(
                j, i, fmt(v), ha="center", va="center", fontsize=6, color="white" if dark else INK
            )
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
    outer = fig.add_gridspec(
        1, 2, width_ratios=[7.1, 6.5], wspace=0.14, left=0.08, right=0.95, top=0.79, bottom=0.17
    )
    left = outer[0].subgridspec(1, 2, width_ratios=[3, 4], wspace=0.05)

    bench, c_auc, auc, c_share, share = profile_matrix()
    blues = LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
    )
    ax1 = fig.add_subplot(left[0])
    heat(ax1, auc, c_auc, bench, 0.5, 1.0, blues, lambda v: f"{v:.2f}", reverse_below=0.5)
    ax1.set_title("Shortcut AUROC", pad=22, color=INK)
    ax2 = fig.add_subplot(left[1])
    heat(ax2, share, c_share, bench, 0.0, 1.0, blues, lambda v: f"{v:.2f}", show_rows=False)
    ax2.set_title("Share of positives or entries", pad=22, color=INK)

    order, years, types, mat, raw = review_matrix()
    ax3 = fig.add_subplot(outer[1])
    colours = ["#ffffff", "#d9d9d9", "#f47230", "#84b9f3", "#1b64be"]
    ax3.imshow(np.array(mat).T, cmap=ListedColormap(colours), vmin=-0.5, vmax=4.5, aspect="auto")
    for i, row in enumerate(mat):  # glyphs so that partial and not stated read without colour
        for j, v in enumerate(row):
            if v in (3, 1):
                ax3.text(
                    i,
                    j,
                    "½" if v == 3 else "?",
                    ha="center",
                    va="center",
                    fontsize=4.6,
                    color=INK if v == 3 else INK2,
                )
    ax3.set_xticks(
        range(len(order)),
        [f"{p} ({years[p]})" for p in order],
        rotation=55,
        ha="right",
        rotation_mode="anchor",
        fontsize=5.5,
    )
    applicable = defaultdict(int)
    controlled = defaultdict(int)
    for r in raw:
        if r["status"] not in ("na", "unknown"):
            applicable[r["type"]] += 1
        if r["status"] == "yes":
            controlled[r["type"]] += 1
    ax3.set_yticks(
        range(len(types)), [f"{t}  {controlled[t]}/{applicable[t]}" for t in types], fontsize=5.7
    )
    ax3.yaxis.tick_right()
    ax3.tick_params(length=0)
    for s in ax3.spines.values():
        s.set_visible(False)
    ax3.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax3.set_yticks([y - 0.5 for y in range(1, len(types))], minor=True)
    ax3.grid(which="minor", color="white", lw=1.2)
    ax3.tick_params(which="minor", length=0)
    for y in (3.5, 10.5, 14.5):  # A | B | C | D
        ax3.axhline(y, color=INK, lw=0.75)
    # Subtle group labels on the left side of the review matrix
    for y_mid, g_lbl in ((1.5, "Pretrain"), (7.0, "Split"), (12.4, "Shortcut"), (15.6, "Proc.")):
        ax3.text(
            -0.68,
            y_mid,
            g_lbl,
            ha="right",
            va="center",
            fontsize=4.8,
            color=INK2,
            rotation=90,
        )
    labels = ["Controlled", "Partially (½)", "Not controlled", "Not stated (?)", "Not applicable"]
    handles = [
        Patch(facecolor=c, edgecolor=AXIS, lw=0.4, label=lbl)
        for c, lbl in zip(colours[::-1], labels, strict=True)
    ]
    ax3.legend(
        handles=handles,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.48, 1.15),
        frameon=False,
        handlelength=0.9,
        columnspacing=0.55,
        handletextpad=0.35,
        fontsize=5.4,
    )
    # Aligned panel labels at exact same vertical level
    panel_label(ax1, "a", x=-0.26, y=1.24)
    panel_label(ax3, "b", x=-0.06, y=1.24)
    save(fig, "fig1-profile-review.pdf", TEXT_W)


# --------------------------------------------------------------------------------------------
# Figure 2: GO (BP and MF by family & text vintage) and causal GeneRIF test
# --------------------------------------------------------------------------------------------


def _go_groups(path: Path) -> dict[str, list[dict]]:
    rows = read(path)
    out = defaultdict(list)
    for r in rows:
        m = r["model"]
        if m in TEXT_POST_2021:
            out["text_post"].append(r)
        elif m in TEXT_PRE_2021:
            out["text_pre"].append(r)
        else:
            out[r["family"]].append(r)
    return out


def fig2() -> None:
    bp = _go_groups(RES / "go_ladder/P_204_ridge/summary_auroc.tsv")
    mf = _go_groups(RES / "go_ladder/F_204_ridge/summary_auroc.tsv")

    fig = plt.figure(figsize=(TEXT_W, 2.72))
    outer = fig.add_gridspec(
        1, 2, width_ratios=[1.36, 1.0], wspace=0.38, left=0.14, right=0.99, top=0.88, bottom=0.25
    )
    left = outer[0].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.16)
    ax_bp = fig.add_subplot(left[0])
    ax_mf = fig.add_subplot(left[1], sharey=ax_bp)
    ax_c = fig.add_subplot(outer[1])

    order = [
        ("text_post", "Text, post-2021 (4)", "#6aa9f0", True),
        ("text_pre", "Text, pre-2021 (4)", "#1757ac", False),
        ("sequence", "Sequence (19)", FAMILIES["sequence"][1], False),
        (
            "expression (single cell)",
            "Single-cell (9)",
            FAMILIES["expression (single cell)"][1],
            False,
        ),
        ("ppi", "Network (3)", FAMILIES["ppi"][1], False),
        ("expression (bulk)", "Bulk expr. (3)", FAMILIES["expression (bulk)"][1], False),
        ("mixed", "Mixed (1)", FAMILIES["mixed"][1], False),
        ("baseline", "Popularity baseline", INK2, False),
    ]

    for ax, grp, show_y in (
        (ax_bp, bp, True),
        (ax_mf, mf, False),
    ):
        for i, (key, _, col, is_post) in enumerate(order):
            rs = grp[key]
            a = mean(float(r["standard"]) for r in rs)
            b = mean(float(r["temporal-pub"]) for r in rs)
            ls = (0, (2.2, 1.4)) if is_post else "-"
            ax.plot([b, a], [i, i], color=col, lw=1.8, ls=ls, solid_capstyle="round", zorder=1)
            ax.scatter([a], [i], s=22, facecolor="white", edgecolor=col, lw=1.2, zorder=2)
            ax.scatter([b], [i], s=22, color=col, edgecolor="white", lw=0.7, zorder=3)
            ax.text(a + 0.012, i, f"{a:.2f}", va="center", ha="left", fontsize=5.5, color=INK2)
            ax.text(b - 0.012, i, f"{b:.2f}", va="center", ha="right", fontsize=5.5, color=INK2)
        ax.axhline(6.5, color=GRID, lw=0.8, ls="--", zorder=0)
        ax.set_xlim(0.43, 0.96)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        if not show_y:
            plt.setp(ax.get_yticklabels(), visible=False)
    ax_bp.set_yticks(range(len(order)), [lbl for _, lbl, _, _ in order], fontsize=6.2)
    ax_bp.invert_yaxis()

    # Shared x-axis label and clean legend below panels a and b (aligned with panel c)
    pos_bp = ax_bp.get_position()
    pos_mf = ax_mf.get_position()
    x_mid_ab = (pos_mf.x1 - pos_bp.x0) / (2.0 * pos_bp.width)
    ax_bp.text(
        x_mid_ab,
        -0.155,
        "Mean AUROC (2021 cutoff, ridge)",
        transform=ax_bp.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color=INK2,
    )
    ax_bp.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                markerfacecolor="white",
                markeredgecolor=INK2,
                markersize=4.5,
                label="Usual",
            ),
            Line2D(
                [], [], ls="none", marker="o", color=INK2, markersize=4.5, label="Publication-dated"
            ),
            Line2D(
                [],
                [],
                ls=(0, (2.2, 1.4)),
                lw=1.5,
                color="#6aa9f0",
                label="Post-2021 text",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(x_mid_ab, -0.255),
        ncol=3,
        frameon=False,
        handletextpad=0.28,
        columnspacing=0.85,
        fontsize=5.8,
    )

    # Panel c: within-encoder causal test with dark-blue (208 evidence sentences) anchored at 0
    eff = {
        (r["encoder"], r["probe"], r["contrast"], r["rung"]): r
        for r in read(RES / "generif/effects.tsv")
    }
    combos = [(e, p) for e in ("pubmedbert", "qwen3") for p in ("ridge", "logistic", "knn")]
    enc = {"pubmedbert": "PubMedBERT", "qwen3": "Qwen3"}
    y_pos = [0, 1, 2, 3.35, 4.35, 5.35]  # clean gap separating PubMedBERT and Qwen3
    yt, yl = [], []
    for y, (e, p) in zip(y_pos, combos, strict=True):
        pre = eff[(e, p, "new - old", "temporal-pre")]
        pub = eff[(e, p, "new - old", "temporal-pub")]
        noev = eff[(e, p, "new - new-noevid", "temporal-pub")]

        # Grey control bar (annotations backed by pre-cutoff evidence)
        m_pre, lo_pre, hi_pre = float(pre["mean"]), float(pre["lo"]), float(pre["hi"])
        ax_c.barh(y - 0.19, m_pre, height=0.31, color="#b8b8b8", edgecolor="white", lw=0.4)
        ax_c.errorbar(
            m_pre,
            y - 0.19,
            xerr=[[m_pre - lo_pre], [hi_pre - m_pre]],
            color=INK,
            lw=0.65,
            capsize=1.3,
        )

        # Two-tone stacked bar for post-cutoff evidence:
        # [0 .. ev_part] = 208 evidence sentences (anchored at 0 for direct comparison);
        # [ev_part .. m_pub] = remaining newer text
        m_pub, lo_pub, hi_pub = float(pub["mean"]), float(pub["lo"]), float(pub["hi"])
        ev_part = float(noev["mean"])
        resid = max(0.0, m_pub - ev_part)
        pct = round(100.0 * ev_part / m_pub)
        ax_c.barh(y + 0.19, ev_part, height=0.35, color="#1b64be", edgecolor="white", lw=0.4)
        ax_c.barh(
            y + 0.19, resid, left=ev_part, height=0.35, color="#9bc4f7", edgecolor="white", lw=0.4
        )
        ax_c.text(
            0.0018,
            y + 0.19,
            f"{pct}%",
            va="center",
            ha="left",
            fontsize=5.2,
            color="white",
            fontweight="bold",
        )
        ax_c.errorbar(
            m_pub,
            y + 0.19,
            xerr=[[m_pub - lo_pub], [hi_pub - m_pub]],
            color=INK,
            lw=0.7,
            capsize=1.4,
            zorder=4,
        )
        yt.append(y)
        yl.append(f"{enc[e]}, {p if p != 'knn' else 'kNN'}")

    ax_c.set_yticks(yt, yl, fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.axvline(0, color=AXIS, lw=0.6)
    ax_c.text(
        0.5,
        -0.155,
        "AUROC gain of newer over older text",
        transform=ax_c.transAxes,
        ha="center",
        va="top",
        fontsize=6.5,
        color=INK2,
    )
    ax_c.grid(axis="x", color=GRID, lw=0.5)
    ax_c.set_axisbelow(True)
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_xlim(-0.006, 0.060)
    ax_c.legend(
        handles=[
            Patch(color="#b8b8b8", label="Pre-cutoff evidence (control)"),
            Patch(color="#1b64be", label="Post-cutoff: 208 evidence sent. (0.03%)"),
            Patch(color="#9bc4f7", label="Post-cutoff: remaining newer text"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, -0.255),
        ncol=1,
        frameon=False,
        handlelength=0.95,
        labelspacing=0.22,
        fontsize=5.6,
    )

    # Panel letters a, b, c flush with each subplot's left edge, inline with its title
    for ax, letter, title in (
        (ax_bp, "a", "Biological Process (162)"),
        (ax_mf, "b", "Molecular Function (28)"),
        (ax_c, "c", "Within-encoder causal test (GeneRIF)"),
    ):
        ax.text(
            0.0,
            1.04,
            letter,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
            color=INK,
        )
        title_trans = offset_copy(ax.transAxes, fig=fig, x=9.5, y=0.6, units="points")
        ax.text(
            0.0,
            1.04,
            title,
            transform=title_trans,
            fontsize=6.9,
            ha="left",
            va="bottom",
            color=INK,
        )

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
        None,
    )
    nl_rows = {
        (r["task"].upper(), r["kind"], r["probe"]): float(r["auroc_median"])
        for r in read(RES / "query_gene_eval/nonlinear_summary.tsv")
    }
    for task, name in (("sl", "SL"), ("ng", "NG")):
        rows = read(RES / f"genetic_interactions/auroc_{task}.tsv")
        usual = {
            r["model"]: (r["family"], float(r["auroc"]))
            for r in rows
            if r["probe"] == "pair" and r["kind"] == "standard"
        }
        base_usual = max(
            float(r["auroc"]) for r in rows if r["family"] == "baseline" and r["kind"] == "standard"
        )
        pq = per_query_means(task)
        ctrl = {m: v for m, v in pq.items() if v[0] != "baseline"}
        base_ctrl = max(v[1] for v in pq.values() if v[0] == "baseline")
        mlp_med = nl_rows.get((name, "folds", "mlp"))
        data[name] = (usual, ctrl, base_usual, base_ctrl, "Per query\ngene", mlp_med)

    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 2.35), sharey=True, gridspec_kw={"wspace": 0.14})
    rng = random.Random(0)
    for ax, (name, (usual, ctrl, bu, bc, lab, mlp_med)) in zip(axes, data.items(), strict=True):
        for x, d in ((0, usual), (1, ctrl)):
            vals = []
            for _m, (f, v) in sorted(d.items()):
                if f not in FAMILIES:
                    continue
                vals.append(v)
                ax.scatter(
                    x + rng.uniform(-0.18, 0.18),
                    v,
                    s=7.5,
                    marker=FAMILIES[f][2],
                    color=FAMILIES[f][1],
                    edgecolor="white",
                    lw=0.25,
                    alpha=0.88,
                    zorder=2,
                )
            med = median(vals)
            ax.plot([x - 0.25, x + 0.25], [med, med], color=INK, lw=1.2, zorder=4)
        # Nonlinear MLP median marker in SL and NG per-query panels
        if mlp_med is not None:
            ax.scatter(
                [1.26],
                [mlp_med],
                marker="D",
                s=18,
                facecolor="white",
                edgecolor=INK,
                lw=0.9,
                zorder=5,
            )
        ax.plot([0, 1], [bu, bc], color=INK, lw=0.85, zorder=5)
        ax.scatter(
            [0, 1],
            [bu, bc],
            marker="*",
            s=56,
            color=INK,
            edgecolor="white",
            lw=0.55,
            zorder=6,
        )
        # Crisp numeric labels for shortcut AUROC
        ax.text(0.08, bu + 0.016, f"{bu:.2f}", fontsize=5.6, ha="left", va="bottom", color=INK)
        if name == "GGI":
            ax.text(1.0, bc - 0.052, f"{bc:.2f}", fontsize=5.6, ha="center", va="top", color=INK)
        elif name == "NG":
            ax.text(1.08, bc + 0.056, f"{bc:.2f}", fontsize=5.6, ha="left", va="bottom", color=INK)
        else:
            ax.text(1.08, bc + 0.018, f"{bc:.2f}", fontsize=5.6, ha="left", va="bottom", color=INK)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xticks([0, 1], ["Usual", lab], fontsize=5.8)
        ax.set_xlim(-0.46, 1.48)
        ax.set_title(name, pad=4, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AUROC")
    axes[0].set_ylim(0.42, 0.97)
    handles = family_handles() + [
        Line2D([], [], ls="none", marker="*", color=INK, markersize=6, label="Best shortcut"),
        Line2D([], [], color=INK, lw=1.2, label="Model median"),
        Line2D(
            [],
            [],
            ls="none",
            marker="D",
            markerfacecolor="white",
            markeredgecolor=INK,
            markersize=4,
            label="MLP median",
        ),
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.52, -0.02),
        frameon=False,
        handletextpad=0.25,
        columnspacing=0.65,
        labelspacing=0.35,
        fontsize=5.6,
    )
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
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def fig4() -> None:
    fam = {r["model"]: r["family"] for r in read(RES / "go_ladder/P_204_ridge/summary_auroc.tsv")}
    ranks = read(RES / "go_ladder/P_204_ridge/ranks.tsv")

    # Curated representative movers: post-2021 text (still exposed), rising sequence & single-cell,
    # and falling pre-2021 text, network & mixed models. Value = (display label, y_text_offset).
    spotlight = {
        "QWEN3-SUMMARY": ("Qwen3 summaries*", 0.6),
        "QWEN3-GENERIF": ("Qwen3 GeneRIFs*", 2.6),
        "ESM2": ("ESM2", 4.7),
        "ESMC-600M": ("ESM C", 8.0),
        "SCGPT-HUMAN": ("scGPT-Human", 13.8),
        "GENEPT-ADA": ("GenePT-Ada*", 16.2),
        "GF-V2-316M": ("Geneformer V2 316M", 18.6),
        "BIOCONCEPTVEC-GLOVE": ("BioConceptVec-GloVe", 32.8),
        "MUT2VEC": ("Mut2Vec", 35.6),
        "MASHUP": ("Mashup", 39.2),
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(TEXT_W, 2.95), gridspec_kw={"width_ratios": [1.08, 1.05], "wspace": 0.42}
    )
    n = len(ranks)
    for r in sorted(ranks, key=lambda x: x["model"] in spotlight):
        m = r["model"]
        f = fam[m]
        a, b = int(r["standard"]), int(r["temporal-pub"])
        hi = m in spotlight
        is_post = m in TEXT_POST_2021
        col = "#6aa9f0" if (hi and is_post) else FAMILIES[f][1]
        ls = (0, (2.2, 1.4)) if (hi and is_post) else "-"
        ax1.plot(
            [0, 1],
            [a, b],
            color=col,
            lw=1.45 if hi else 0.55,
            ls=ls,
            alpha=1.0 if hi else 0.28,
            zorder=4 if hi else 2,
            solid_capstyle="round",
        )
        ax1.scatter(
            [0, 1],
            [a, b],
            s=11 if hi else 3.5,
            marker=FAMILIES[f][2],
            color=col,
            alpha=1.0 if hi else 0.4,
            zorder=5 if hi else 2,
            edgecolor="white",
            lw=0.3,
        )
        if hi:
            lbl, y_txt = spotlight[m]
            # Short leader line when text is nudged slightly for readability
            if abs(y_txt - b) > 0.35:
                ax1.plot([1.02, 1.08], [b, y_txt], color=AXIS, lw=0.5, zorder=3)
            ax1.text(
                1.10,
                y_txt,
                f"{lbl} ({a}→{b})",
                va="center",
                fontsize=5.5,
                color=INK,
            )
    ax1.set_ylim(n + 1.5, -0.5)
    ax1.set_xlim(-0.08, 2.30)
    ax1.set_xticks([0, 1], ["Usual", "Publication-\ndated"])
    ax1.set_yticks([1, 10, 20, 30, 40])
    ax1.set_ylabel("Rank among 43 models (GO BP, 2021, ridge)")
    ax1.spines["bottom"].set_visible(False)
    ax1.tick_params(axis="x", length=0)
    ax1.legend(
        handles=family_handles(),
        loc="center left",
        frameon=False,
        fontsize=5.4,
        handletextpad=0.2,
        labelspacing=0.26,
        borderaxespad=0.0,
        bbox_to_anchor=(0.51, 0.40),
    )
    ax1.text(
        1.10,
        43.3,
        "*post-2021 text input",
        fontsize=5.1,
        color=INK2,
        style="italic",
        va="center",
    )
    panel_label(ax1, "a", x=-0.12, y=1.03)

    # Panel b: shortcut strength vs ranking change, distinguishing q_6 & q_33 cleanly
    rows = read(RES / "unified/profile_vs_change.tsv")
    by = defaultdict(list)
    shortcut = {}
    for r in rows:
        by[r["benchmark"]].append(float(r["change"]))
        shortcut[r["benchmark"]] = float(r["shortcut_auroc"])
    names = {"Geneformer tasks": "Geneformer"}
    label_map = {
        "reordered": "Reordered",
        "stable": "Stable",
        "within noise": "Within noise",
        "dissolved": "Dissolved",
    }
    outcome = {
        r["benchmark"]: label_map.get(r["outcome"], "Within noise")
        for r in read(RES / "unified/per_benchmark.tsv")
    }
    # Check primary 6-test outcome so GGI's q_6 < 0.05 (q_33 = 0.09) is shown honestly
    primary_reordered = {
        r["benchmark"]
        for r in read(RES / "unified/tests.tsv")
        if r.get("is_primary") == "True" and r.get("outcome_primary") == "reordered"
    }
    per_query = {r["benchmark"]: r for r in read(RES / "unified/per_benchmark_per_query.tsv")}

    style = {
        "Reordered (q₆, q₃₃)": ("o", "#1b64be", "#1b64be"),
        "Reordered (q₆ only)": ("o", "#b9d7fb", "#1b64be"),
        "Stable": ("s", "#00b894", "#00b894"),
        "Within noise": ("o", "white", INK2),
        "Dissolved": ("X", "#f47230", "#f47230"),
    }
    xs, ys = [], []
    offsets = {
        "GO": (0.012, -0.042),
        "Geneformer tasks": (0.0, 0.042),
        "OMIM": (0.014, 0.0),
        "NG": (-0.014, 0.0),
        "GGI": (-0.014, 0.0),
        "SL": (-0.014, 0.0),
    }
    align = {"NG": "right", "SL": "right", "Geneformer tasks": "center", "GGI": "right"}
    for b, ch in by.items():
        x, y = shortcut[b], mean(ch)
        xs.append(x)
        ys.append(y)
        out_b = outcome[b]
        if out_b == "Reordered":
            key = "Reordered (q₆, q₃₃)"
        elif b in primary_reordered:
            key = "Reordered (q₆ only)"
        else:
            key = out_b
        mk, fc, ec = style[key]
        ax2.scatter(x, y, marker=mk, s=44, facecolor=fc, edgecolor=ec, lw=1.1, zorder=3)
        dx, dy = offsets.get(b, (0.01, 0))
        ax2.text(
            x + dx,
            y + dy,
            names.get(b, b),
            fontsize=6.3,
            va="center",
            ha=align.get(b, "left"),
            color=INK,
        )
        if b in ("SL", "NG"):  # same benchmark scored per query gene (sensitivity)
            q = per_query[b]
            q_out = label_map.get(q["outcome"], "Within noise")
            mk, fc, ec = style[q_out]
            yq = float(q["change"])
            ax2.plot([x, x], [y, yq], color=INK2, lw=0.6, ls=(0, (2, 1.5)), zorder=2)
            ax2.scatter(
                x, yq, marker=mk, s=18, facecolor=fc, edgecolor=ec, lw=0.8, zorder=3, alpha=0.65
            )
            if b == "NG":
                ax2.text(
                    x - 0.010,
                    yq + 0.008,
                    "per query",
                    fontsize=5.2,
                    color=INK2,
                    style="italic",
                    ha="right",
                    va="center",
                )
    rho = spearman(xs, ys)
    ax2.text(
        0.03,
        0.96,
        f"Spearman ρ = {rho:.2f} (n = {len(xs)})",
        transform=ax2.transAxes,
        fontsize=6.4,
        va="top",
        color=INK,
    )
    ax2.set_xlabel("AUROC of the best label-free shortcut")
    ax2.set_ylabel("Ranking change, 1 − τ")
    ax2.set_xlim(0.50, 0.95)
    ax2.set_ylim(0, 0.92)
    ax2.grid(color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    legend_order = [
        ("Reordered (q₆, q₃₃)", "Reordered ($q_6$, $q_{33} < 0.05$)"),
        ("Reordered (q₆ only)", "Reordered ($q_6 < 0.05$, $q_{33} = 0.09$)"),
        ("Stable", "Stable"),
        ("Within noise", "Within noise"),
        ("Dissolved", "Dissolved"),
    ]
    ax2.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="none",
                marker=style[k][0],
                markerfacecolor=style[k][1],
                markeredgecolor=style[k][2],
                markersize=5,
                label=lbl,
            )
            for k, lbl in legend_order
        ],
        loc="upper left",
        bbox_to_anchor=(0.0, 0.89),
        frameon=False,
        title="Outcome of main control",
        title_fontsize=5.8,
        labelspacing=0.3,
        fontsize=5.6,
    )
    panel_label(ax2, "b", x=-0.14, y=1.03)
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
