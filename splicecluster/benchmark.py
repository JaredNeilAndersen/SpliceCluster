"""Figure 2 protocol and paired barcode audit, independent of cluster numbering."""

from pathlib import Path
from importlib.metadata import version
import json
import platform
import numpy as np
import pandas as pd
from anndata import AnnData
from sklearn.metrics import adjusted_rand_score
import scanpy as sc
from .workflows import kinetic_velocity, project_expression, reference_metrics, _matrix, _cluster

UNKNOWN = (
    "unknown",
    "unk",
    "unassigned",
    "na",
    "n/a",
    "none",
    "other",
    "misc",
    "",
    "nan",
    "null",
    "-",
)
PAIR = "protected_same_hvg__nn15__r0p75__s0__t3_target0p05"
REF = "bulk_labels"


def runtime():
    packages = [
        "SpliceCluster",
        "scanpy",
        "anndata",
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "scikit-misc",
        "igraph",
        "leidenalg",
        "scvelo",
        "umap-learn",
        "pynndescent",
    ]
    from . import __version__

    return {
        "python": platform.python_version(),
        **{p: version(p) for p in packages[1:]},
        "SpliceCluster": __version__,
    }


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def names(a):
    if not (a.obs_names.is_unique and a.var_names.is_unique):
        raise ValueError("Cell and gene identifiers must be unique.")
    if a.n_obs < 16 or a.n_vars < 3:
        raise ValueError("The reference run needs at least 16 cells and 3 genes.")


def hvg_counts(a, X):
    """Match historical_log in the selected Figure 2 run, including input scale."""
    x = AnnData(X=X.copy(), var=pd.DataFrame(index=a.var_names.copy()))
    sc.pp.normalize_total(x, target_sum=1e4)
    sc.pp.log1p(x)
    sc.pp.highly_variable_genes(
        x, flavor="seurat_v3", n_top_genes=min(2000, x.n_vars), check_values=False
    )
    return x.var.highly_variable.to_numpy(bool)


def embed(a, matrix, mask):
    # The denominator includes every gene, before slicing to the shared mask.
    depth = np.asarray(matrix.sum(axis=1)).ravel().astype(np.float64)
    if np.any(depth <= 0):
        raise ValueError("Remove empty cells before clustering.")
    x = matrix[:, mask].multiply((1e4 / depth)[:, None]).tocsr().astype("f4")
    np.log1p(x.data, out=x.data)
    w = AnnData(X=x.toarray().astype("f8"))
    sc.pp.scale(w, max_value=10)
    sc.pp.pca(w, n_comps=min(50, w.n_vars - 1, w.n_obs - 1), svd_solver="arpack", random_state=0)
    pcs = w.obsm["X_pca"].copy()
    del x, w
    return _cluster(a, pcs, "X_pca", n_neighbors=15, resolution=0.75, metric="euclidean", seed=0)


def audit(cells, out):
    """Apply one known-reference vote per cluster and trace all barcodes."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if not cells.index.is_unique or cells.index.hasnans:
        raise ValueError("Missing or duplicated barcodes.")
    y = cells[REF].astype("string").fillna("").str.strip()
    known = ~y.str.casefold().isin(UNKNOWN)
    if y[known].nunique() < 2:
        raise ValueError("At least two reference types are required for this benchmark.")
    cells = cells.copy()
    cells.index.name = "cell_id"
    stats = {"n_cells": len(y), "n_known": int(known.sum())}
    for side in ("scanpy", "splicecluster"):
        raw = cells[side + "_cluster"]
        if raw.isna().any():
            raise ValueError("Missing Leiden assignments.")
        labels = raw.astype(str)
        score, table, tab = reference_metrics(labels, y, unknown=UNKNOWN)
        table.index.name = "community"
        table.to_csv(out / (side + "_communities.csv"))
        tab.to_csv(out / (side + "_reference_counts.csv"))
        cells[side + "_majority_population"] = labels.map(table.majority).fillna("Unknown")
        stats[side] = {**score, "clusters": int(labels.nunique())}
    before = cells.scanpy_majority_population
    after = cells.splicecluster_majority_population
    cells["changed_majority"] = before != after
    changes = int(cells.changed_majority.sum())
    stats.update(
        changed_majority=changes,
        retained_majority=len(cells) - changes,
        partition_ari=float(adjusted_rand_score(cells.scanpy_cluster, cells.splicecluster_cluster)),
    )
    flow = pd.crosstab(before, after)
    pops = sorted(set(before) | set(after))
    flow = flow.reindex(index=pops, columns=pops, fill_value=0)
    flow.to_csv(out / "majority_flow.csv")
    pd.crosstab(cells.scanpy_cluster, cells.splicecluster_cluster).to_csv(out / "cluster_flow.csv")
    totals = pd.DataFrame(
        {"before": flow.sum(axis=1), "after": flow.sum(axis=0), "retained": np.diag(flow)}
    )
    totals["gained"] = totals.after - totals.retained
    totals["lost"] = totals.before - totals.retained
    totals["net"] = totals.after - totals.before
    if not (totals.gained.sum() == totals.lost.sum() == changes and totals.net.sum() == 0):
        raise RuntimeError("Unbalanced per-cell flow accounting.")
    totals.to_csv(out / "gains_losses.csv", index_label="population")
    cells.to_csv(
        out / "cell_assignments_and_coordinates.csv.gz", compression={"method": "gzip", "mtime": 0}
    )
    write_json(out / "metrics.json", stats)
    return cells, stats


def run(a, out, *, t=3.0, target=0.05):
    """Run the Figure 2 recipe, starting from X (counts) and matched S,U layers."""
    names(a)
    if not 0 < target <= 0.20:
        raise ValueError("Use a target median fractional change in (0, 0.20].")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X = _matrix(a.X, nonnegative=True)
    S, U = a.layers["spliced"], a.layers["unspliced"]
    V = kinetic_velocity(a, clip_quantile=0.99)
    if V.nnz == 0:
        raise ValueError("No nonzero velocity after fit validation and weighting.")
    kws = dict(projection_base=S, add_unspliced=U, target_median_change=target)
    X0, _ = project_expression(X, V, t=0.0, **kws)
    Xt, diagnostics = project_expression(X, V, t=t, **kws)
    if (X0 != X).nnz:
        raise AssertionError("Zero-step expression differs from baseline.")
    mask = hvg_counts(a, X)
    pd.Series(a.var_names[mask], name="gene").to_csv(out / "shared_hvgs.csv", index=False)
    baseline = embed(a, X, mask)
    zero = embed(a, X0, mask)
    ari0 = adjusted_rand_score(baseline.obs.leiden, zero.obs.leiden)
    if ari0 != 1.0:
        raise AssertionError(
            f"Zero-step partition failed, ARI = {ari0}. Check threading and package versions."
        )
    del zero, X0
    projected = embed(a, Xt, mask)
    df = a.obs[[REF]].copy()
    df["fractional_l1"] = np.asarray(abs(Xt - X).sum(1)).ravel() / np.asarray(X.sum(1)).ravel()
    for side, obj in (("scanpy", baseline), ("splicecluster", projected)):
        if not obj.obs_names.equals(a.obs_names):
            raise AssertionError("The barcode order changed.")
        df[side + "_cluster"] = obj.obs.leiden.to_numpy(str)
        df[[side + "_umap1", side + "_umap2"]] = obj.obsm["X_umap"]
    df, stats = audit(df, out)
    stats.update(
        t0_ari=ari0,
        projection=diagnostics,
        n_hvgs=int(mask.sum()),
        n_velocity_genes=int(np.count_nonzero(V.getnnz(axis=0))),
        target=float(target),
        n_genes=a.n_vars,
        n_changed_expression=int((df.fractional_l1 > 0).sum()),
    )
    write_json(out / "metrics.json", stats)
    write_json(out / "versions.json", runtime())
    return df, stats
