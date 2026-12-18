"""Germinal-center analyses. Separate direct velocity, clipped change and projected expression."""

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from anndata import AnnData
from .workflows import program_summary, _matrix
from .benchmark import names, write_json, runtime
from .programs import PROGRAMS

EXPECTED_GENES = {
    "DZLZ": "Mki67 Top2a Hmgb2 Mcm2 Mcm4 Mcm5 Mcm6 Rrm2 Aicda Bcl6 Foxo1 Rel Irf4 Il21r".split(),
    "PM": "Irf4 Ighg1 Ighg2b Ighg2c Ighg3 Bach2 Cr2 Ms4a1".split(),
}
HISTORICAL = {"DZLZ": [0.1852, 0.2484, 0.4035], "PM": [0.1510, 0.2531, 0.5030]}


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


def prepare(a):
    """Prepare a raw merged 10x/velocyto object or validate an existing processed one."""
    names(a)
    if ("velocity" in a.layers) != ("Ms" in a.layers):
        raise ValueError("Supply both Ms and velocity or a raw object with neither field.")
    if "velocity" not in a.layers:
        import scvelo as scv

        for k in ["spliced", "unspliced"]:
            if k not in a.layers:
                raise KeyError(f"Missing {k}. A 10x matrix alone cannot reconstruct velocity.")
            _matrix(a.layers[k], a.shape, nonnegative=True)
        _matrix(a.X, a.shape, nonnegative=True)
        if "log1p" in a.uns:
            raise ValueError("Provide unprocessed 10x counts or processed X, Ms and velocity.")
        a = a.copy()
        # scVelo 0.3.4 no longer takes log= or n_top_genes= here.
        scv.pp.filter_and_normalize(a, min_shared_counts=20)
        if a.n_vars < 32:
            raise ValueError("Insufficient shared counts for 30 PCs.")
        if a.n_vars > 5000:
            sc.pp.highly_variable_genes(a, flavor="cell_ranger", n_top_genes=5000, subset=True)
        sc.pp.log1p(a)
        sc.pp.pca(a, n_comps=30, svd_solver="arpack", random_state=0)
        sc.pp.neighbors(a, n_neighbors=30, n_pcs=30, random_state=0)
        scv.pp.moments(a, n_pcs=30, n_neighbors=30)
        scv.tl.velocity(a, mode="stochastic")
    # Limit the export to the fields needed to recompute every partition.
    x = _matrix(a.X, a.shape, nonnegative=True)
    ms = _matrix(a.layers["Ms"], a.shape, nonnegative=True)
    v = _matrix(a.layers["velocity"], a.shape)
    if not v.nnz:
        raise ValueError("The velocity matrix is empty.")
    out = AnnData(
        X=x.copy(),
        obs=pd.DataFrame(index=a.obs_names.copy()),
        var=pd.DataFrame(index=a.var_names.copy()),
        layers={"Ms": ms, "velocity": v},
    )
    if "highly_variable" in a.var:
        out.var["highly_variable"] = a.var["highly_variable"].astype(bool)
    out.uns["provenance"] = (
        a.uns.get("provenance", {}).copy() if isinstance(a.uns.get("provenance"), dict) else {}
    )
    return out


def graph(coords, ids, k, resolution):
    a = AnnData(X=sparse.csr_matrix((len(ids), 1)), obs=pd.DataFrame(index=ids.copy()))
    a.obsm["X_features"] = np.array(coords, dtype="f4", order="C", copy=True)
    sc.pp.neighbors(a, n_neighbors=k, use_rep="X_features", metric="cosine", random_state=0)
    W = a.obsp["connectivities"].copy()
    sc.tl.leiden(
        a,
        resolution=resolution,
        flavor="leidenalg",
        directed=True,
        use_weights=True,
        n_iterations=-1,
        random_state=0,
    )
    sc.tl.umap(a, min_dist=0.3, random_state=0)
    return a.obs.leiden.to_numpy(str), a.obsm["X_umap"].copy(), W


def expression_graph(x, ids, mask):
    w = AnnData(x[:, mask].copy())
    n = min(50, min(w.shape) - 1)
    if n < 2:
        raise ValueError("Too few PCs for the expression graph.")
    sc.pp.pca(w, n_comps=n, svd_solver="arpack", random_state=0)
    return graph(w.obsm["X_pca"][:, :30], ids, 30, 1.0)


def tails(score):
    lo, hi = np.quantile(score, [0.10, 0.90])
    if lo >= hi:
        raise ValueError("Coincident tail thresholds cannot define two disjoint groups.")
    return np.where(score >= hi, "high", np.where(score <= lo, "low", "middle"))


def axis_data(a, key, profile):
    cfg = PROGRAMS[key]
    present = {k: [g for g in group if g in a.var_names] for k, group in cfg["programs"].items()}
    order = list(dict.fromkeys(g for group in present.values() for g in group))
    idx = a.var_names.get_indexer(order)
    raw = dense(a.layers["velocity"][:, idx]) * 3.0
    if profile == "figure" and key == "DZLZ":
        # Historical analysis cell 44, no global compute_projected_counts in that kernel.
        x = dense(a.X[:, idx])
        raw = np.maximum(x + raw, 0) - x
    elif profile not in {"figure", "geometry"}:
        raise ValueError("profile must be figure or geometry")
    delta = pd.DataFrame(raw, index=a.obs_names.copy(), columns=order)
    sd = delta.std(ddof=1)
    z = ((delta - delta.mean()) / (sd + 1e-9)).fillna(0.0)
    scores = pd.DataFrame(index=delta.index)
    rows = []
    for k, genes in present.items():
        for gene in cfg["programs"][k]:
            rows.append((k, gene, gene in genes, sd.get(gene, np.nan)))
        if genes:
            scores[k] = z[genes].mean(1)
        if k in (cfg["axis_positive"], cfg["axis_negative"]) and (
            not genes or not (sd[genes] > 0).any()
        ):
            raise ValueError(f"No varying matched genes for {k}. Check gene names and filtering.")
    scores["axis"] = scores[cfg["axis_positive"]].astype(float) - scores[
        cfg["axis_negative"]
    ].astype(float)
    scores["tail"] = tails(scores["axis"])
    return scores, delta, z, pd.DataFrame(rows, columns=["program", "gene", "present", "sd_delta"])


def energy(W, x):
    x = np.asarray(x, dtype=float)
    v = float(x @ (W.sum(axis=1).A1 * x - W @ x))
    return v, v / float(W.sum())


def analyze(a, out, *, profile="figure", geometry=None):
    """Use clean X, Ms and velocity. Rebuild all graphs and export per-cell evidence."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names(a)
    if a.n_obs < 31:
        raise ValueError("The GC protocol needs at least 31 cells.")
    if geometry and profile != "geometry":
        raise ValueError("Use the geometry profile for paired geometry.")
    if "highly_variable" not in a.var:
        sc.pp.highly_variable_genes(a, flavor="seurat", n_top_genes=min(a.n_vars, 3000))
    mask = a.var.highly_variable.to_numpy(bool)
    projected = (a.layers["Ms"] + a.layers["velocity"] * 3.0).tocsr()
    np.maximum(projected.data, 0, out=projected.data)
    projected.eliminate_zeros()
    ids = a.obs_names
    states = {
        "baseline": expression_graph(a.X, ids, mask),
        "projected": expression_graph(projected, ids, mask),
    }
    meta = {
        "profile": profile,
        "geometry": geometry,
        "n_cells": a.n_obs,
        "n_genes": a.n_vars,
        "hvg_count": int(mask.sum()),
        "t": 3.0,
        "source": str(a.uns.get("provenance", {}).get("source", "user-supplied")),
    }
    summaries = []
    for key in ("DZLZ", "PM"):
        dest = out / key
        dest.mkdir(exist_ok=True)
        scores, delta, z, coverage = axis_data(a, key, profile)
        coverage.to_csv(dest / "gene_coverage.csv", index=False)
        delta.to_csv(dest / "delta.csv.gz", index_label="cell_id")
        z.to_csv(dest / "standardized_delta.csv.gz", index_label="cell_id")
        states["delta"] = graph(z.to_numpy(), ids, 15, 0.8)
        for i, (label, (clusters, xy, W)) in enumerate(states.items()):
            scores[label] = clusters
            scores[[label + "_x", label + "_y"]] = xy
            r2, table = program_summary(scores["axis"], clusters, top_quantile=0.90)
            table.sort_values("mean", ascending=False).to_csv(dest / (label + "_enrichment.csv"))
            e, norm = energy(W, scores["axis"])
            summaries.append((key, label, len(table), r2, e, norm))
        if not scores.index.equals(ids):
            raise AssertionError("Barcode order changed.")
        scores.to_csv(dest / "cells.csv.gz", index_label="cell_id")
        means = (
            delta.groupby(scores.delta)
            .mean()
            .reindex(scores.groupby("delta")["axis"].mean().sort_values(ascending=False).index)
        )
        means.to_csv(dest / "cluster_mean_delta.csv")
        heat = ((means - means.mean()) / (means.std(ddof=1) + 1e-9)).fillna(0)
        heat.to_csv(dest / "heatmap_z.csv")
        for dest_key in ("delta", "projected"):
            for tail in ("high", "low", "all"):
                take = scores if tail == "all" else scores.loc[scores["tail"].eq(tail)]
                ct = pd.crosstab(take.baseline, take[dest_key])
                if ct.to_numpy().sum() != len(take):
                    raise AssertionError("Lost barcodes during flow counting.")
                ct.to_csv(dest / f"to_{dest_key}_{tail}.csv")
        meta[key] = {
            "genes": list(delta),
            "match_recorded_features": list(delta) == EXPECTED_GENES[key],
            "tail_counts": scores["tail"].value_counts().to_dict(),
        }
        if geometry:
            from .geometry import paired_geometry, axis_geometry

            j = a.var_names.get_indexer(z.columns)
            paired_geometry(
                key,
                dense(a.layers["Ms"][:, j]),
                dense(projected[:, j]),
                z.to_numpy("f4"),
                ids,
                dest,
                geometry,
            )
            axis_geometry(key, z.to_numpy("f4"), scores["axis"], ids, dest, geometry)
    summary = pd.DataFrame(
        summaries, columns=["axis", "partition", "communities", "r2", "energy", "energy_per_weight"]
    )
    summary.to_csv(out / "summary.csv", index=False)
    write_json(out / "run.json", meta)
    write_json(out / "versions.json", runtime())
    return summary
