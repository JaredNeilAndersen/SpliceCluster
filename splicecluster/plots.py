"""Plot source-aligned comparisons from exported tables without rerunning clustering."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import PathPatch, Rectangle, Patch
from matplotlib.path import Path as MplPath
from sklearn.decomposition import PCA

BLUE = "#19699a"
ORANGE = "#c55a28"
INK = "#173044"
TEAL = "#178774"
POP = {
    "CD14+ Monocyte": ("#d66c22", "Monocyte"),
    "Dendritic": ("#8159b2", "Dendritic"),
    "CD19+ B": ("#2278ae", "B cell"),
    "CD8+/CD45RA+ Naive Cytotoxic": ("#c44783", "Naïve cytotoxic"),
    "CD4+/CD25 T Reg": ("#248865", "T reg"),
    "CD8+ Cytotoxic T": ("#976151", "Cytotoxic T"),
    "CD34+": ("#11a2ac", "CD34+"),
    "CD56+ NK": ("#b6332f", "NK"),
}


def style():
    return plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.titlepad": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.edgecolor": "#c7d0d6",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def finish(fig, stem):
    fig.savefig(str(stem) + ".png", dpi=155, bbox_inches="tight", facecolor="white")
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pbmc(root, title="Zheng PBMC test subset"):
    root = Path(root)
    c = pd.read_csv(root / "cell_assignments_and_coordinates.csv.gz", index_col=0)
    m = json.loads((root / "metrics.json").read_text())
    flow = pd.read_csv(root / "majority_flow.csv", index_col=0)
    order = [g for g in POP if g in flow.index] + [g for g in flow.index if g not in POP]
    colors = [POP.get(g, ("#656b78", g))[0] for g in order]
    short = [POP.get(g, ("#656b78", g))[1] for g in order]
    flow = flow.loc[order, order]
    with style():
        fig, axes = plt.subplots(
            2, 2, figsize=(11.6, 8.0), gridspec_kw={"height_ratios": [1.18, 1]}
        )
        fig.subplots_adjust(
            top=0.85, bottom=0.11, left=0.13, right=0.965, hspace=0.55, wspace=0.42
        )
        fig.text(0.04, 0.955, title, fontsize=18, weight="bold")
        fig.text(
            0.04,
            0.913,
            f"{m['changed_majority']:,} of {len(c):,} barcodes changed majority label   ·   "
            f"{m['retained_majority']:,} retained their label   ·   {m['n_known']:,} known references",
            fontsize=11,
        )
        for ax, side, name in zip(
            axes[0], ["scanpy", "splicecluster"], ["Scanpy baseline", "SpliceCluster at t = 3"]
        ):
            group = c[side + "_majority_population"]
            xy = c[[side + "_umap1", side + "_umap2"]].to_numpy()
            if side == "scanpy":
                ref = xy.copy()
            else:
                from .workflows import align_embedding

                xy = align_embedding(xy, ref)
            ax.scatter(
                *xy.T,
                c=group.map(dict(zip(order, colors))),
                s=4,
                alpha=0.7,
                lw=0,
                rasterized=True,
            )
            ax.scatter(
                *xy[c.changed_majority].T,
                facecolors="none",
                edgecolors=INK,
                s=21,
                lw=0.65,
                rasterized=True,
            )
            ax.set_title(f"{name}    /    ARI {m[side]['ari']:.4f}", loc="left")
            ax.set_axis_off()
        fig.legend(
            handles=[Patch(color=b, label=a) for a, b in zip(short, colors)],
            loc="center",
            ncol=min(8, len(order)),
            bbox_to_anchor=(0.52, 0.484),
            frameon=False,
        )
        ax = axes[1, 0]
        mat = flow.to_numpy().copy()
        np.fill_diagonal(mat, 0)
        ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=max(1, mat.max() * 1.25))
        for (i, j), v in np.ndenumerate(flow.to_numpy()):
            ax.text(
                j,
                i,
                f"{v:,}",
                ha="center",
                va="center",
                fontsize=9 if len(order) < 7 else 7,
                color="white" if mat[i, j] > 0.65 * mat.max() else INK,
                weight="bold" if i == j else "normal",
            )
        ax.set_xticks(range(len(order)), short, rotation=25, ha="right")
        ax.set_yticks(range(len(order)), short)
        ax.set_title("From baseline rows to projected columns", loc="left")
        ax = axes[1, 1]
        left, right = mat.sum(1), mat.sum(0)
        ax.barh(short, -left, color=ORANGE, label="Lost")
        ax.barh(short, right, color=BLUE, label="Gained")
        ax.axvline(0, color=INK, lw=0.8)
        ax.invert_yaxis()
        lim = max(left.max(), right.max(), 1) * 1.3
        ax.set_xlim(-lim, lim)
        for j, (x, y) in enumerate(zip(left, right)):
            ax.text(-x - lim * 0.03, j, str(x), ha="right", va="center")
            ax.text(y + lim * 0.03, j, str(y), ha="left", va="center")
        ax.set_title("Cells lost and gained by majority label", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False)
        fig.text(
            0.04,
            -0.015,
            "Rings mark the same reassigned cells in two rigidly aligned UMAPs. The diagonal counts retained cells. ARI uses the reference labels.",
            fontsize=9,
        )
        finish(fig, root / "pbmc_movement")


def ribbon(ax, tab, color):
    # Link widths are proportional to barcode counts at BOTH ends.
    n = tab.to_numpy().sum()
    gap = 0.014
    scale = (1 - gap * (max(tab.shape) - 1)) / n

    def layout(values, x):
        size = values.sum() * scale + (len(values) - 1) * gap
        y = (1 + size) / 2
        top = {}
        for name, count in values.items():
            top[name] = y
            low = y - count * scale
            ax.add_patch(Rectangle((x, low), 0.026, count * scale, fc=INK if x == 0 else color))
            y = low - gap
        # Keep labels readable even if adjacent ribbons are one cell wide.
        centers = np.array([top[k] - v * scale / 2 for k, v in values.items()])
        for j in range(1, len(centers)):
            centers[j] = min(centers[j], centers[j - 1] - 0.047)
        if centers[-1] < 0.015:
            centers[-1] = 0.015
            for j in range(len(centers) - 2, -1, -1):
                centers[j] = max(centers[j], centers[j + 1] + 0.047)
        for (name, count), center in zip(values.items(), centers):
            ax.text(
                -0.022 if x == 0 else 1.022,
                center,
                str(name),
                va="center",
                ha="right" if x == 0 else "left",
                fontsize=7,
            )
        return top

    l = layout(tab.sum(1), 0)
    r = layout(tab.sum(0), 0.974)
    for i in tab.index:
        for j in tab.columns:
            w = tab.loc[i, j] * scale
            if w <= 0:
                continue
            a, b = l[i], r[j]
            v = [
                (0.026, a),
                (0.43, a),
                (0.57, b),
                (0.974, b),
                (0.974, b - w),
                (0.57, b - w),
                (0.43, a - w),
                (0.026, a - w),
                (0.026, a),
            ]
            ax.add_patch(
                PathPatch(MplPath(v, [1, 4, 4, 4, 2, 4, 4, 4, 79]), fc=color, lw=0, alpha=0.51)
            )
            l[i] -= w
            r[j] -= w
    ax.set(xlim=(-0.13, 1.13), ylim=(-0.02, 1.02))
    ax.axis("off")


def marker_plot(ref, output):
    src = pd.read_csv(ref)
    with style():
        fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
        for key, dx, color, shape in [
            ("Scanpy", -0.1, ORANGE, "x"),
            ("SpliceCluster", 0.1, BLUE, "^"),
        ]:
            ax.scatter(np.arange(len(src)) + dx, src[key], c=color, marker=shape, label=key, s=38)
        ax.set_yscale("log")
        ax.set_ylim(2, 1e-32)
        ax.axhline(0.05, ls="--", color="#8f9294", lw=0.9)
        ax.set_xticks(
            np.arange(len(src)), [a + "\n" + b for a, b in zip(src.gene, src.program)], fontsize=8
        )
        ax.set_title(
            "GC marker associations   /   archived Figure 3f plotting values", loc="left"
        )
        ax.set_ylabel("Reported P value")
        ax.legend(frameon=False)
        finish(fig, Path(output) / "Fig3f_recorded_pvalues")


def embedding(ax, c, space, field, name, lim=None):
    v = c[field].to_numpy()
    lim = lim or max(abs(v).max(), 1e-6)
    points = ax.scatter(
        c[space + "_x"],
        c[space + "_y"],
        c=v,
        cmap="RdBu_r",
        s=7,
        lw=0,
        vmin=-lim,
        vmax=lim,
        rasterized=True,
    )
    ax.set_title(name, loc="left")
    ax.axis("off")
    ax.figure.colorbar(points, ax=ax, shrink=0.74, aspect=22)


def gc_figures(root):
    root = Path(root)
    meta = json.loads((root / "run.json").read_text())
    sim = "SIMULATED" in meta["source"]
    prefix = ("SIMULATED TEST" if sim else "GC B cells") + "   /   " + meta["profile"] + "   /   "
    summary = pd.read_csv(root / "summary.csv")
    with style():
        for key, desc, num, pos, neg in [
            ("DZLZ", "Dark zone − light zone", 3, "DZ", "LZ"),
            ("PM", "Plasma − memory", 4, "Plasma", "Memory"),
        ]:
            folder = root / key
            c = pd.read_csv(
                folder / "cells.csv.gz",
                index_col=0,
                dtype={"baseline": str, "projected": str, "delta": str},
            )
            d = pd.read_csv(folder / "delta.csv.gz", index_col=0)
            heat = pd.read_csv(folder / "heatmap_z.csv", index_col=0)
            if not d.index.equals(c.index):
                raise AssertionError("Delta and score barcodes differ.")
            if key == "DZLZ":
                fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
                fig.suptitle(prefix + "Program contrasts at t = 3", weight="bold")
                for row, code, label in zip(axes, ["DZLZ", "PM"], ["DZ − LZ", "Plasma − memory"]):
                    data = pd.read_csv(root / code / "cells.csv.gz", index_col=0)
                    for ax, space, lab in zip(
                        row,
                        ["baseline", "projected", "delta"],
                        ["Baseline", "Projected expression", "Δ genes"],
                    ):
                        embedding(ax, data, space, "axis", label + " • " + lab, 1.5)
                finish(fig, root / "Fig1b_matched_axis")
            fig, axs = plt.subplots(
                1,
                3 if num == 4 else 2,
                figsize=(12 if num == 4 else 10, 4.4),
                layout="constrained",
            )
            fig.suptitle(prefix + desc, weight="bold")
            embedding(axs[0], c, "baseline", "axis", "Baseline UMAP • Δ contrast")
            if key == "PM":
                for ax, module in zip(axs[1:], [pos, neg]):
                    embedding(ax, c, "delta", module + "_program", f"Δ UMAP • {module} score")
            else:
                z = pd.read_csv(folder / "standardized_delta.csv.gz", index_col=0)
                xy = c[["baseline_x", "baseline_y"]].to_numpy()
                p = PCA(n_components=2, random_state=0).fit_transform(z.to_numpy())
                shift = 0.6 * p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-9)
                take = np.random.default_rng(0).choice(len(xy), min(len(xy), 1500), replace=False)
                ax = axs[1]
                ax.scatter(*xy.T, s=3, c="0.84")
                ax.quiver(
                    *xy[take].T,
                    *shift[take].T,
                    angles="xy",
                    scale_units="xy",
                    scale=1,
                    color=INK,
                    alpha=0.55,
                    width=0.0018,
                )
                ax.set_aspect("equal", adjustable="box")
                ax.set_title("Illustrative Δ-feature arrows", loc="left")
                ax.axis("off")
            finish(fig, folder / f"Fig{num}ab_scores")
            fig, ax = plt.subplots(
                figsize=(9, max(4, 0.27 * len(heat) + 1.5)), layout="constrained"
            )
            lim = max(abs(heat.to_numpy()).max(), 0.01)
            im = ax.imshow(heat.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-lim, vmax=lim)
            ax.set_xticks(
                range(heat.shape[1]), heat.columns, rotation=55, ha="right", fontstyle="italic"
            )
            ax.set_yticks(range(len(heat)), heat.index)
            ax.set_title(prefix + desc + " • mean Δ by cluster", loc="left")
            ax.set_ylabel("Δ cluster in descending axis order")
            fig.colorbar(im, ax=ax, label="Gene z score across cluster means")
            finish(fig, folder / f"Fig{num}c_heatmap")
            fig, axs = plt.subplots(1, 2, figsize=(10, 5.7), layout="constrained")
            fig.suptitle(prefix + desc + " • baseline to Δ clusters", weight="bold")
            for ax, tail, clr, name in zip(axs, ["high", "low"], [ORANGE, BLUE], [pos, neg]):
                k = c[c["tail"] == tail]
                ct = pd.crosstab(k.baseline, k.delta)
                ct = ct.reindex(sorted(ct.index, key=int), axis=0).reindex(
                    sorted(ct.columns, key=int), axis=1
                )
                ribbon(ax, ct, clr)
                ax.set_title(f"{name} end • {tail} decile (n = {len(k)})")
            finish(fig, folder / f"Fig{num}d_flows")
            s = (
                summary.query("axis == @key")
                .set_index("partition")
                .loc[["baseline", "projected", "delta"]]
            )
            enrich = pd.read_csv(folder / "delta_enrichment.csv", index_col=0).sort_values(
                "enrichment", ascending=False
            )
            fig, axs = plt.subplots(
                1,
                2,
                figsize=(11, 3.9),
                layout="constrained",
                gridspec_kw={"width_ratios": [1.6, 1]},
            )
            fig.suptitle(prefix + desc, weight="bold")
            axs[0].bar(np.arange(len(enrich)), enrich.enrichment, color=BLUE)
            axs[0].set_xticks(np.arange(len(enrich)), enrich.index, fontsize=8)
            axs[0].set_xlabel("Δ cluster")
            axs[0].axhline(1, lw=0.9, ls="--", c=INK)
            axs[0].set_title("Upper-decile enrichment (fold)", loc="left")
            axs[1].bar(["Baseline", "Projected", "Δ"], s.r2, color=[INK, BLUE, TEAL])
            axs[1].set_ylim(0, 1)
            axs[1].set_title("Axis variance explained (R²)", loc="left")
            for i, val in enumerate(s.r2):
                axs[1].text(i, val + 0.02, f"{val:.3f}", ha="center")
            finish(fig, folder / f"Fig{num}e_enrichment")
            genes = (
                ["Rel", "Il21r", "Bcl6", "Mcm2"]
                if key == "DZLZ"
                else ["Irf4", "Ighg1", "Bach2", "Cr2"]
            )
            fig, axs = plt.subplots(2, 2, figsize=(11, 6.3), layout="constrained")
            fig.suptitle(prefix + desc + " • signed change by Δ cluster", weight="bold")
            order = [str(j) for j in heat.index]
            for ax, g in zip(axs.ravel(), genes):
                if g not in d:
                    ax.text(0.5, 0.5, g + " absent after filtering", ha="center")
                    ax.axis("off")
                    continue
                ax.axhline(0, c="#a9b5bf", lw=0.75)
                vals = [d.loc[c.delta.eq(j), g].to_numpy() for j in order]
                for i, v in enumerate(vals):
                    if len(v) > 1 and np.ptp(v) > 0:
                        parts = ax.violinplot(v, positions=[i], widths=0.88, showextrema=False)
                        for patch in parts["bodies"]:
                            patch.set_facecolor(BLUE)
                            patch.set_alpha(0.7)
                    ax.plot(i, np.median(v), "_", color=INK, ms=6)
                ax.set_xticks(range(len(order)), order, fontsize=8)
                ax.set_title(g, loc="left", fontstyle="italic")
                ax.set_ylabel("Δ at t = 3")
            finish(fig, folder / "S3_marker_violins")
            if (folder / "paired_geometry.csv").exists():
                w = pd.read_csv(folder / "paired_geometry.csv")
                w = w.loc[w.n.eq(500 if 500 in w.n.values else w.n.max())]
                fig, axs = plt.subplots(1, 5, figsize=(13, 3.8), layout="constrained")
                fig.suptitle(
                    prefix + desc + f" • matched subsamples of {int(w.n.iloc[0])}", weight="bold"
                )
                for ax, (metric, sub) in zip(axs, w.groupby("metric")):
                    mat = sub[["baseline", "projected", "delta"]].to_numpy()
                    ax.plot(np.arange(3), mat.T, color="#aac2ce", alpha=0.6, lw=0.8)
                    ax.plot(np.arange(3), mat.mean(0), color=TEAL, marker="o", ms=4)
                    ax.set_xticks(np.arange(3), ["Base", "Proj.", "Δ"])
                    ax.set_title(
                        metric.replace("pairwise_distance_entropy", "Distance entropy")
                        .replace("homology_entropy", "Log H0 entropy")
                        .replace("_", " ")
                        .capitalize()
                        .replace("auc", "AUC"),
                        fontsize=9,
                    )
                finish(fig, folder / "S3_matched_geometry")
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
        fig.suptitle(prefix + "Within-graph variation of the program score", weight="bold")
        for ax, col, label in zip(
            axs,
            ["energy", "energy_per_weight"],
            ["Laplacian energy", "Energy per unit edge weight"],
        ):
            t = summary.pivot(index="axis", columns="partition", values=col)
            t[["baseline", "projected", "delta"]].plot.bar(
                ax=ax, color=[INK, BLUE, TEAL], rot=0, legend=False
            )
            ax.set_xlabel("")
            ax.set_title(label, loc="left")
            ax.legend(frameon=False, fontsize=8)
        finish(fig, root / "S3_graph_smoothness")
