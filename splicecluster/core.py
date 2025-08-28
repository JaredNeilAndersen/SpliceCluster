"""
SpliceCluster core utilities
===========================

This module bundles a velocity-aware single-cell workflow into a single file:
- filter_high_velocity_genes
- compute_dynamics_over_time_range (with PCA gene masking that can include velocity genes)
- calculate_velocity_angles (edge-wise by default)
- modify_edge_weights_by_velocity_angles_fast (angle-based reweighting of kNN graph)
- use_velocity_time (activate a chosen time's PCA/graph/UMAP)
- _to_bool_array (internal helper)

All functions operate on a Scanpy AnnData with layers 'spliced' and 'unspliced'.

Notes
-----
* We avoid removing cells in intermediate copies to keep shapes aligned when
  writing embeddings back to the original AnnData.
* Lists of genes are stored in `adata.uns` (not `.obsm`) to avoid shape errors.
* Per-time neighbors are stored in `adata.uns['neighbors_time_{i}']` and can be
  activated later with `use_velocity_time`.
"""
from __future__ import annotations
from typing import Optional, Union, Iterable

import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
from anndata import AnnData
from sklearn.metrics import silhouette_score
import scipy.sparse as sp

__all__ = [
    "filter_high_velocity_genes",
    "compute_dynamics_over_time_range",
    "calculate_velocity_angles",
    "modify_edge_weights_by_velocity_angles_fast",
    "use_velocity_time",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_bool_array(arr: Union[Iterable, np.ndarray, pd.Series], n_vars: int) -> np.ndarray:
    """Coerce *arr* to a boolean NumPy array of length *n_vars*.
    Raises if lengths mismatch.
    """
    a = np.asarray(arr).astype(bool)
    if a.size != n_vars:
        raise ValueError(f"Boolean mask length {a.size} != n_vars {n_vars}")
    return a


# ---------------------------------------------------------------------------
# 1) Select high-velocity genes & PCA on them
# ---------------------------------------------------------------------------

def filter_high_velocity_genes(
    adata: AnnData,
    velocity_threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    add_to_hvg: bool = False,
    velocity_mode: str = "stochastic",
    min_cells: int = 3,
    target_sum: float = 1e4,
) -> None:
    """Identify high-velocity genes and write PCA + gene list back to `adata`.

    *Gene-level* filtering only (no cell filtering) preserves `n_obs` so we can
    safely attach cell embeddings back to the original AnnData.

    Writes
    ------
    - `adata.obsm['velocity_pca']`        : (cells × PCs) PCA on selected genes
    - `adata.uns['velocity_genes']`       : list of selected genes
    - If `add_to_hvg=True`, marks those genes in `adata.var['highly_variable']`.
    """
    # Work on a copy, but **do not remove cells**
    ad = adata.copy()

    # Gene filtering + normalization
    sc.pp.filter_genes(ad, min_cells=min_cells)
    sc.pp.normalize_total(ad, target_sum=target_sum)
    sc.pp.log1p(ad)

    # Velocity on the copy (creates layers['velocity'] in the copy)
    scv.tl.velocity(ad, mode=velocity_mode)

    V = ad.layers["velocity"]
    if not isinstance(V, np.ndarray):
        V = V.toarray()

    # Per-gene variability of velocity across cells
    vel_std = V.std(axis=0)

    if top_n is not None:
        idx = np.argsort(-vel_std)[:top_n]
    elif velocity_threshold is not None:
        idx = np.where(vel_std > velocity_threshold)[0]
    else:
        raise ValueError("Provide either 'top_n' or 'velocity_threshold'.")

    selected_genes_copy = ad.var_names[idx]
    # Intersect with original gene set to avoid KeyError
    selected_genes = [g for g in selected_genes_copy if g in adata.var_names]

    # PCA on the selected genes (still same cells)
    ad = ad[:, selected_genes].copy()
    sc.pp.pca(ad)

    # Write back
    adata.obsm["velocity_pca"] = ad.obsm["X_pca"]
    adata.uns["velocity_genes"] = np.array(selected_genes)

    if add_to_hvg:
        if "highly_variable" not in adata.var.columns:
            adata.var["highly_variable"] = False
        adata.var.loc[selected_genes, "highly_variable"] = True


# ---------------------------------------------------------------------------
# 2) Compute velocity-adjusted tcounts across times and pick best time
# ---------------------------------------------------------------------------

def compute_dynamics_over_time_range(
    adata: AnnData,
    t: int = 1,
    n_pcs: int = 30,
    n_neighbors: int = 30,
    cluster_key: str = "clusters",
    replace_pca_in_adata: bool = False,
    pca_gene_mask: Optional[Union[str, np.ndarray]] = None,
    include_velocity_genes: bool = True,
) -> AnnData:
    """Recover velocity parameters and sweep time points 1..t.

    For each time *i* builds velocity-adjusted counts, runs PCA on a masked set
    of genes (optionally forcing inclusion of previously selected velocity genes),
    computes neighbors/UMAP, and stores a silhouette score.

    Writes
    ------
    - `obsm['X_pca_time_{i}']`, `obsm['X_umap_time_{i}']`
    - `uns['neighbors_time_{i}']` (connectivities, distances)
    - `uns['silhouette_time_{i}']`
    - Best summary: `obs['umap_best_1/2']`, `uns['best_silhouette_time/score']`
    - Optionally sets `obsm['X_pca']` to the best-time PCA when
      `replace_pca_in_adata=True`.
    """
    # Build the gene mask used for PCA
    if pca_gene_mask is None:
        hv = adata.var.get("highly_variable", None)
        mask = np.ones(adata.n_vars, bool) if hv is None else _to_bool_array(hv, adata.n_vars)
    elif isinstance(pca_gene_mask, str):
        if pca_gene_mask not in adata.var.columns:
            raise KeyError(f"{pca_gene_mask!r} not found in adata.var")
        mask = _to_bool_array(adata.var[pca_gene_mask], adata.n_vars)
    else:
        mask = _to_bool_array(pca_gene_mask, adata.n_vars)

    if include_velocity_genes and "velocity_genes" in adata.uns:
        vmask = adata.var_names.isin(adata.uns["velocity_genes"])  # boolean
        mask = np.logical_or(mask, vmask)

    # Recover dynamics parameters if missing
    if "fit_beta" not in adata.var.keys():
        scv.tl.recover_dynamics(adata)

    # Aliases (cells × genes)
    tSplice   = pd.DataFrame.sparse.from_spmatrix(adata.layers["spliced"])
    tUnsplice = pd.DataFrame.sparse.from_spmatrix(adata.layers["unspliced"])

    beta  = pd.DataFrame(adata.var["fit_beta"]).T.values
    alpha = pd.DataFrame(adata.var["fit_alpha"]).T.values
    gamma = pd.DataFrame(adata.var["fit_gamma"]).T.values

    best_sil, best_time, best_umap, best_pca = -1.0, None, None, None

    for i in range(1, t + 1):
        # Rate equations (cells × genes)
        dudt = (alpha - tUnsplice.values * beta) * i
        dsdt = (tUnsplice.values * beta - tSplice.values * gamma) * i
        tcounts = np.nan_to_num((tSplice.values + dsdt) + (tUnsplice.values + dudt))

        # Temporary AnnData with same obs/var
        ad_tmp = AnnData(X=tcounts)
        ad_tmp.obs_names, ad_tmp.var_names = adata.obs_names, adata.var_names
        ad_tmp.obs = adata.obs.copy()

        # PCA using masked genes
        ad_mask = ad_tmp[:, mask].copy()
        sc.pp.pca(ad_mask, n_comps=n_pcs)
        ad_tmp.obsm["X_pca"] = ad_mask.obsm["X_pca"]

        # Neighbors + UMAP
        sc.pp.neighbors(ad_tmp, n_neighbors=n_neighbors, n_pcs=n_pcs)
        sc.tl.umap(ad_tmp)

        # Persist per-time results
        adata.obsm[f"X_pca_time_{i}"]  = ad_tmp.obsm["X_pca"].copy()
        adata.obsm[f"X_umap_time_{i}"] = ad_tmp.obsm["X_umap"].copy()
        adata.uns[f"neighbors_time_{i}"] = {
            "connectivities": ad_tmp.obsp["connectivities"].copy(),
            "distances": ad_tmp.obsp["distances"].copy(),
        }

        if cluster_key in ad_tmp.obs.columns:
            sil = silhouette_score(ad_tmp.obsm["X_umap"], ad_tmp.obs[cluster_key])
            adata.uns[f"silhouette_time_{i}"] = sil
            if sil > best_sil:
                best_sil, best_time = sil, i
                best_umap, best_pca = ad_tmp.obsm["X_umap"].copy(), ad_tmp.obsm["X_pca"].copy()
        else:
            adata.uns[f"silhouette_time_{i}"] = np.nan

    if best_umap is not None:
        adata.obs["umap_best_1"], adata.obs["umap_best_2"] = best_umap[:, 0], best_umap[:, 1]
        adata.uns["best_silhouette_score"], adata.uns["best_silhouette_time"] = best_sil, best_time
        if replace_pca_in_adata and best_pca is not None:
            adata.obsm["X_pca"] = best_pca

    return adata


# ---------------------------------------------------------------------------
# 3) Activate a chosen time's PCA/graph/UMAP as the current state
# ---------------------------------------------------------------------------

def use_velocity_time(
    adata: AnnData,
    time: Union[int, str],
    n_pcs: int = 30,
    n_neighbors: int = 30,
    use_stored_neighbors: bool = True,
    set_umap: bool = True,
) -> AnnData:
    """Make a chosen time the active embedding/graph.

    time='best' picks `uns['best_silhouette_time']`.
    Copies PCA/UMAP and either reuses stored neighbors or recomputes them.
    """
    if isinstance(time, str) and time == "best":
        if "best_silhouette_time" not in adata.uns:
            raise ValueError("No best time stored; run compute_dynamics_over_time_range first.")
        time = int(adata.uns["best_silhouette_time"])  # type: ignore

    key_pca, key_umap, key_nei = f"X_pca_time_{time}", f"X_umap_time_{time}", f"neighbors_time_{time}"
    if key_pca not in adata.obsm:
        raise KeyError(f"{key_pca} not found in adata.obsm")

    # Make this PCA active
    adata.obsm["X_pca"] = adata.obsm[key_pca].copy()

    # Use stored neighbors if desired, else rebuild
    if use_stored_neighbors and key_nei in adata.uns:
        ng = adata.uns[key_nei]
        adata.obsp["connectivities"] = ng["connectivities"].copy()
        adata.obsp["distances"] = ng["distances"].copy()
    else:
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)

    # UMAP
    if set_umap:
        if key_umap in adata.obsm:
            adata.obsm["X_umap"] = adata.obsm[key_umap].copy()
        else:
            sc.tl.umap(adata)

    adata.uns["selected_velocity_time"] = int(time)
    return adata


# ---------------------------------------------------------------------------
# 4) Velocity angle computation & fast edge reweighting
# ---------------------------------------------------------------------------

def _row_normalize_csr(mat: sp.csr_matrix) -> sp.csr_matrix:
    """Row-normalize a CSR matrix in-place-safe manner."""
    mat = mat.tocsr(copy=True)
    rowsum = np.array(mat.sum(axis=1)).ravel()
    rowsum[rowsum == 0] = 1.0
    mat.data /= np.repeat(rowsum, np.diff(mat.indptr))
    return mat


def calculate_velocity_angles(
    adata: AnnData,
    cell_indices: Optional[np.ndarray] = None,
    edges_only: bool = True,
    store_key: str = "velocity_edge_angles",
    ensure_velocity: bool = True,
    velocity_mode: str = "stochastic",
) -> sp.csr_matrix:
    """Compute pairwise RNA-velocity angles (radians) between cells.

    By default computes **only on existing edges** of the current neighbor graph
    (`adata.obsp['connectivities']`) and stores a CSR matrix of angles under
    `adata.uns[store_key]`.

    If `ensure_velocity=True` and `layers['velocity']` is missing, scVelo velocity
    is computed in-place on `adata`.
    """
    if ensure_velocity and ("velocity" not in adata.layers or adata.layers["velocity"] is None):
        scv.tl.velocity(adata, mode=velocity_mode)

    if "velocity" not in adata.layers:
        raise ValueError("No velocity layer found; ensure spliced/unspliced exist and run scv.tl.velocity first.")

    V = adata.layers["velocity"]
    if not isinstance(V, np.ndarray):
        V = V.toarray()

    n = adata.n_obs
    if cell_indices is None:
        cell_indices = np.arange(n)
    else:
        cell_indices = np.asarray(cell_indices)

    if edges_only:
        if "connectivities" not in adata.obsp:
            raise ValueError("Neighbor graph not found in adata.obsp['connectivities'].")
        G = adata.obsp["connectivities"].tocsr()
        indptr, indices = G.indptr, G.indices

        rows = []
        cols = []
        vals = []
        # Precompute norms for selected cells
        norms = np.linalg.norm(V, axis=1)
        for i in cell_indices:
            vi = V[i]
            ni = norms[i]
            start, end = indptr[i], indptr[i + 1]
            for jj in range(start, end):
                j = indices[jj]
                if j == i:
                    continue
                vj = V[j]
                nj = norms[j]
                if ni == 0.0 or nj == 0.0:
                    angle = np.pi / 2  # undefined → orthogonal
                else:
                    cos = float(np.dot(vi, vj) / (ni * nj))
                    cos = max(-1.0, min(1.0, cos))
                    angle = float(np.arccos(cos))
                rows.append(i); cols.append(j); vals.append(angle)
        angle_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    else:
        # Full all-pairs (careful: O(n^2))
        rows, cols, vals = [], [], []
        norms = np.linalg.norm(V, axis=1)
        for i in cell_indices:
            vi = V[i]; ni = norms[i]
            for j in cell_indices:
                if j == i:
                    continue
                vj = V[j]; nj = norms[j]
                if ni == 0.0 or nj == 0.0:
                    angle = np.pi / 2
                else:
                    cos = float(np.dot(vi, vj) / (ni * nj))
                    cos = max(-1.0, min(1.0, cos))
                    angle = float(np.arccos(cos))
                rows.append(i); cols.append(j); vals.append(angle)
        angle_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))

    adata.uns[store_key] = angle_mat
    return angle_mat


def modify_edge_weights_by_velocity_angles_fast(
    adata: AnnData,
    angles: Optional[sp.csr_matrix] = None,
    angle_store_key: str = "velocity_edge_angles",
    min_scale: float = 0.05,
    renormalize_rows: bool = True,
) -> None:
    """Rescale kNN edge weights using velocity-angle alignment.

    Scaling uses `scale = 1 - angle/pi`, so 0°→1 (keep), 180°→0 (suppress).
    A floor of `min_scale` is applied to avoid disconnecting the graph entirely.

    If `angles` is None, tries `adata.uns[angle_store_key]`.
    """
    if "connectivities" not in adata.obsp:
        raise ValueError("Neighbor graph not found in adata.obsp['connectivities'].")

    W = adata.obsp["connectivities"].tocsr()

    if angles is None:
        if angle_store_key not in adata.uns:
            raise ValueError("Angle matrix not provided and not found in adata.uns.")
        angles = adata.uns[angle_store_key]
    angles = angles.tocsr()

    if W.shape != angles.shape:
        raise ValueError("Angle matrix shape does not match connectivities.")

    # Build a dict of (i, j) -> scale for edges present in W
    # Efficient approach: map over W's nonzeros
    Wi, Wj = W.nonzero()
    angle_vals = angles[Wi, Wj].A.ravel()  # radians
    # Convert to scale in [min_scale, 1]
    scale = 1.0 - (angle_vals / np.pi)
    scale = np.clip(scale, min_scale, 1.0)

    # Multiply edge weights in-place
    W.data *= scale

    # Optional row normalization to keep degrees comparable
    if renormalize_rows:
        W = _row_normalize_csr(W)

    adata.obsp["connectivities"] = W


# ---------------------------------------------------------------------------
# End of module
# ---------------------------------------------------------------------------
