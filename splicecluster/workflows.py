"""SpliceCluster projection, clustering, and gene-program analysis.

The portable API includes kinetic_velocity, project_expression, cluster_pair,
cluster_goi, reference_metrics, and program_summary. SOURCE_GROUPS lists the
preserved notebook function groups. Use source_functions(group, namespace=...)
with the data and settings required by the original helpers.
"""

from inspect import signature

import numpy as np
import pandas as pd
from scipy import sparse


def _matrix(values, shape=None, *, nonnegative=False):
    matrix = sparse.csr_matrix(values, dtype=np.float32)
    if shape is not None and matrix.shape != shape:
        raise ValueError(f"Expected matrix shape {shape}, got {matrix.shape}.")
    if not np.isfinite(matrix.data).all():
        raise ValueError("The matrix contains nonfinite values.")
    if nonnegative and (matrix.data < 0).any():
        raise ValueError("Abundance matrices must be nonnegative.")
    return matrix


def kinetic_velocity(adata, *, spliced="spliced", unspliced="unspliced",
                     beta="fit_beta", gamma="fit_gamma", weight_by_r2=True,
                     clip_quantile=0.99):
    """Calculate and regularize U*beta - S*gamma for each gene."""
    S = _matrix(adata.layers[spliced], adata.shape, nonnegative=True)
    U = _matrix(adata.layers[unspliced], adata.shape, nonnegative=True)
    b = pd.to_numeric(adata.var[beta], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    g = pd.to_numeric(adata.var[gamma], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(b) & np.isfinite(g) & (b >= 0) & (g >= 0)
    if not valid.any():
        raise ValueError("No genes have valid fitted beta and gamma values.")
    quality = np.ones(adata.n_vars, dtype=np.float32)
    r2 = next((key for key in ("fit_r2", "velocity_r2") if key in adata.var), None)
    if weight_by_r2 and r2 is not None:
        quality = pd.to_numeric(adata.var[r2], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        quality = np.clip(np.where(np.isfinite(quality), quality, 0), 0, 1)
    b = (np.where(valid, b, 0) * quality).astype(np.float32)
    g = (np.where(valid, g, 0) * quality).astype(np.float32)
    velocity = (U.multiply(b) - S.multiply(g)).tocsc()
    velocity.sum_duplicates()
    velocity.eliminate_zeros()
    if clip_quantile is not None:
        if not 0 < clip_quantile <= 1:
            raise ValueError("clip_quantile must be in (0, 1].")
        for start, stop in zip(velocity.indptr[:-1], velocity.indptr[1:]):
            if stop > start:
                column = velocity.data[start:stop]
                limit = np.quantile(np.abs(column), clip_quantile)
                np.clip(column, -limit, limit, out=column)
    return _matrix(velocity)


def project_expression(baseline, velocity, *, t=3.0, projection_base=None,
                       add_unspliced=None, target_median_change=0.05):
    """Project expression and return the matrix plus adaptive-step diagnostics."""
    baseline = _matrix(baseline, nonnegative=True)
    if not np.isfinite(t) or t < 0:
        raise ValueError("t must be finite and nonnegative.")
    if target_median_change is not None and (
        not np.isfinite(target_median_change) or target_median_change <= 0
    ):
        raise ValueError("target_median_change must be positive or None.")
    depth = np.asarray(baseline.sum(axis=1, dtype=np.float64)).ravel()
    if baseline.shape[0] == 0 or (depth <= 0).any():
        raise ValueError("Remove zero-count cells before projection.")
    if t == 0:
        return baseline.copy(), dict(t=0.0, alpha=0.0, proposed_median=0.0, realized_median=0.0)

    velocity = _matrix(velocity, baseline.shape)
    start = baseline if projection_base is None else _matrix(
        projection_base, baseline.shape, nonnegative=True
    )
    proposed = (start + velocity.multiply(t)).tocsr()
    np.maximum(proposed.data, 0, out=proposed.data)
    proposed.eliminate_zeros()
    if add_unspliced is not None:
        proposed = proposed + _matrix(add_unspliced, baseline.shape, nonnegative=True)
    delta = proposed - baseline
    proposed_fraction = np.asarray(abs(delta).sum(axis=1, dtype=np.float64)).ravel() / depth
    median = float(np.median(proposed_fraction))
    alpha = 1.0
    if target_median_change is not None and median > 0:
        alpha = min(1.0, target_median_change / median)
    projected = (baseline + delta.multiply(alpha)).tocsr()
    np.maximum(projected.data, 0, out=projected.data)
    projected.eliminate_zeros()
    realized_fraction = np.asarray(abs(projected - baseline).sum(axis=1, dtype=np.float64)).ravel() / depth
    return _matrix(projected, nonnegative=True), dict(
        t=float(t), alpha=float(alpha), proposed_median=median,
        realized_median=float(np.median(realized_fraction)),
    )


def _cluster(adata, coordinates, key, *, n_neighbors, resolution, metric, seed):
    import scanpy as sc
    from anndata import AnnData

    if adata.n_obs < 4 or not adata.obs_names.is_unique:
        raise ValueError("Clustering requires at least four cells with unique IDs.")
    if n_neighbors < 2 or resolution <= 0:
        raise ValueError("Use at least two neighbors and a positive resolution.")
    if not np.isfinite(coordinates).all():
        raise ValueError("The clustering representation contains nonfinite values.")
    state = AnnData(X=sparse.csr_matrix((adata.n_obs, 1)), obs=adata.obs.copy())
    state.obsm[key] = np.array(coordinates, dtype=np.float32, order="C", copy=True)
    sc.pp.neighbors(state, use_rep=key, n_neighbors=min(n_neighbors, state.n_obs - 1),
                    metric=metric, random_state=seed)
    leiden = dict(resolution=resolution, random_state=seed, directed=True,
                  n_iterations=-1, use_weights=True, key_added="leiden")
    if "flavor" in signature(sc.tl.leiden).parameters:
        leiden["flavor"] = "leidenalg"
    sc.tl.leiden(state, **leiden)

    # Preserve the graph used for Leiden if UMAP modifies its sparse buffer.
    graph = state.obsp["connectivities"].copy()
    try:
        sc.tl.umap(state, random_state=seed)
    finally:
        state.obsp["connectivities"] = graph
    return state


def cluster_pair(adata, baseline, projected, *, n_hvgs=2000, hvg_mask=None,
                 n_pcs=50, n_neighbors=15, resolution=1.0, seed=0,
                 target_sum=10_000):
    """Freeze the baseline HVGs and apply the same settings to both states."""
    import scanpy as sc
    from anndata import AnnData

    baseline = _matrix(baseline, adata.shape, nonnegative=True)
    projected = _matrix(projected, adata.shape, nonnegative=True)
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("target_sum must be finite and positive.")
    if not adata.var_names.is_unique:
        raise ValueError("Use unique gene IDs before selecting HVGs.")
    if hvg_mask is None:
        hvg_mask = np.ones(adata.n_vars, dtype=bool)
        if n_hvgs < adata.n_vars:
            hvg_input = AnnData(X=baseline)
            sc.pp.highly_variable_genes(hvg_input, flavor="seurat_v3", n_top_genes=n_hvgs)
            hvg_mask = hvg_input.var["highly_variable"].to_numpy(dtype=bool)
    hvg_mask = np.asarray(hvg_mask, dtype=bool)
    if hvg_mask.shape != (adata.n_vars,):
        raise ValueError("hvg_mask must contain one Boolean per input gene.")
    components = min(n_pcs, int(hvg_mask.sum()) - 1, adata.n_obs - 1)
    if components < 1:
        raise ValueError("PCA requires at least two selected genes and two cells.")

    states = {}
    for name, matrix in (("baseline", baseline), ("projected", projected)):
        depth = np.asarray(matrix.sum(axis=1, dtype=np.float64)).ravel()
        scale = np.divide(target_sum, depth, out=np.zeros_like(depth), where=depth > 0)
        normalized = matrix[:, hvg_mask].multiply(scale[:, None]).tocsr().astype(np.float32)
        np.log1p(normalized.data, out=normalized.data)
        work = AnnData(X=normalized.toarray().astype(np.float64))
        sc.pp.scale(work, max_value=10)
        sc.pp.pca(work, n_comps=components, svd_solver="arpack", random_state=seed)
        pcs = work.obsm["X_pca"]
        del work, normalized
        states[name] = _cluster(adata, pcs, "X_pca", n_neighbors=n_neighbors,
                                resolution=resolution, metric="euclidean", seed=seed)
        states[name].uns["hvg_names"] = adata.var_names[hvg_mask].tolist()
    return states


def cluster_goi(adata, delta, programs, *, contrasts=None, n_neighbors=15,
                resolution=0.8, seed=0):
    """Cluster standardized changes for the union of the supplied gene sets."""
    delta = _matrix(delta, adata.shape)
    if not programs or not adata.var_names.is_unique or adata.n_obs < 4:
        raise ValueError("GOI analysis needs gene sets, unique genes, and at least four cells.")
    requested = {name: list(dict.fromkeys(genes)) for name, genes in programs.items()}
    present = {name: [gene for gene in genes if gene in adata.var_names]
               for name, genes in requested.items()}
    missing = {name: [gene for gene in genes if gene not in adata.var_names]
               for name, genes in requested.items()}
    empty = [name for name, genes in present.items() if not genes]
    if empty:
        raise ValueError(f"No matching var_names for these programs: {empty}")
    genes = list(dict.fromkeys(gene for group in present.values() for gene in group))
    raw = delta[:, adata.var_names.get_indexer(genes)].toarray().astype(np.float64)
    sd = raw.std(axis=0, ddof=1)
    if not (sd > 0).any():
        raise ValueError("The selected genes have no variation in projected change.")
    z = np.divide(raw - raw.mean(axis=0), sd + 1e-9,
                  out=np.zeros_like(raw), where=sd > 0)
    state = _cluster(adata, z, "X_delta_goi", n_neighbors=n_neighbors,
                     resolution=resolution, metric="cosine", seed=seed)
    columns = {gene: i for i, gene in enumerate(genes)}
    scores = {name: z[:, [columns[g] for g in group]].mean(axis=1)
              for name, group in present.items()}
    for name, values in scores.items():
        state.obs[f"score_{name}"] = values
    for name, (positive, negative) in (contrasts or {}).items():
        state.obs[f"contrast_{name}"] = scores[positive] - scores[negative]
    state.uns["goi_genes"] = genes
    state.uns["program_genes"] = present
    state.uns["missing_program_genes"] = missing
    return state


def reference_metrics(clusters, reference, *, unknown=("unknown", "")):
    """Summarize agreement on cells with known reference labels."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    labels = pd.Series(clusters, dtype="string").reset_index(drop=True)
    truth = pd.Series(reference, dtype="string").reset_index(drop=True).str.strip()
    if len(labels) != len(truth):
        raise ValueError("Cluster and reference labels must describe the same cells in order.")
    use = labels.notna() & truth.notna() & ~truth.str.casefold().isin(
        {str(label).casefold() for label in unknown}
    )
    labels, truth = labels[use], truth[use]
    if len(truth) < 2:
        raise ValueError("At least two cells with reference labels are required.")
    table = pd.crosstab(labels, truth)
    majority = table.idxmax(axis=1)
    per_cluster = pd.DataFrame({"majority": majority, "n": table.sum(axis=1),
                                "purity": table.max(axis=1) / table.sum(axis=1)})
    per_cluster["one_vs_rest_ari"] = [
        adjusted_rand_score(truth == majority.loc[cluster], labels == cluster)
        for cluster in table.index
    ]
    summary = dict(n_known=len(truth), ari=adjusted_rand_score(truth, labels),
                   nmi=normalized_mutual_info_score(truth, labels),
                   purity=float(table.max(axis=1).sum() / len(truth)))
    return summary, per_cluster, table


def program_summary(score, clusters, *, top_quantile=0.90):
    """Return ANOVA R² and top-tail enrichment for a program or contrast."""
    if not 0 < top_quantile < 1:
        raise ValueError("top_quantile must be in (0, 1).")
    frame = pd.DataFrame({"score": np.asarray(score, dtype=float),
                          "cluster": np.asarray(clusters, dtype=object)})
    frame = frame.loc[np.isfinite(frame["score"]) & frame["cluster"].notna()].copy()
    if frame.empty:
        raise ValueError("No finite scores with cluster labels.")
    frame["top"] = frame["score"] >= frame["score"].quantile(top_quantile)
    by_cluster = frame.groupby("cluster", observed=True).agg(
        n=("score", "size"), mean=("score", "mean"), top_fraction=("top", "mean")
    )
    by_cluster["enrichment"] = by_cluster["top_fraction"] / frame["top"].mean()
    grand_mean = frame["score"].mean()
    total = ((frame["score"] - grand_mean) ** 2).sum()
    between = (by_cluster["n"] * (by_cluster["mean"] - grand_mean) ** 2).sum()
    return (float(between / total) if total > 0 else np.nan), by_cluster

from importlib import import_module as _import_module
from types import FunctionType as _FunctionType, SimpleNamespace as _SimpleNamespace


class _SourceScope(dict):
    """Resolve a source group's original imports only when a function uses them."""

    def __init__(self, imports, namespace):
        super().__init__(namespace or {})
        self.imports = imports

    def __missing__(self, name):
        if name not in self.imports:
            raise KeyError(name)
        module, attribute = self.imports[name]
        imported = _import_module(module)
        value = getattr(imported, attribute) if attribute else imported
        self[name] = value
        return value


def source_functions(group, namespace=None, *, through_line=None):
    """Return the original functions from one source group.

    Pass a mapping of settings and data used by contextual notebook helpers.
    For a running original notebook, namespace=globals() supplies that context.
    Each call builds an isolated scope. through_line selects definitions up to
    that source-export line, retaining the original order of redefinitions.
    """
    if group not in _SOURCE_GROUPS:
        raise ValueError(f"Unknown source group {group!r}. Choose from {SOURCE_GROUPS}.")
    scope = _SourceScope(_SOURCE_IMPORTS[group], namespace)
    scope.setdefault("__name__", __name__)
    scope.setdefault("__builtins__", __builtins__)
    # These two names are defaults in the original label-audit functions.
    # Callers can supply the vectors explicitly or in their notebook context.
    scope.setdefault("REFERENCE", None)
    scope.setdefault("KNOWN", None)
    functions = {}
    for line, define in _SOURCE_GROUPS[group]:
        if through_line is not None and line > through_line:
            break
        function = _FunctionType(define.__code__, scope)()
        scope[function.__name__] = function
        functions[function.__name__] = function
    return _SimpleNamespace(**functions)


# Source export lines: legacy_dz_lz:39
def _define_001__normalize_bc():
    def _normalize_bc(ix: pd.Index) -> pd.Index:
        s = ix.astype(str)
        s = pd.Index([x.split(":")[-1] for x in s])     # drop sample prefixes "sample:BC"
        s = pd.Index([x.replace(".", "-") for x in s])  # dots -> dashes
        return s
    return _normalize_bc


# Source export lines: legacy_dz_lz:45
def _define_002__ensure_dash1():
    def _ensure_dash1(ix: pd.Index) -> pd.Index:
        out = []
        for x in ix.astype(str):
            out.append(x if x.endswith("-1") else x + "-1")
        return pd.Index(out)
    return _ensure_dash1


# Source export lines: legacy_dz_lz:145
def _define_003__present():
    def _present(adata, genes):
        g = [x for x in genes if x in adata.var_names]
        if not g:
            lower = {x.lower(): x for x in adata.var_names}
            for x in genes:
                xl = x.lower()
                if xl in lower:
                    g.append(lower[xl])
        return list(dict.fromkeys(g))
    return _present


# Source export lines: legacy_dz_lz:155
def _define_004_freeze_baseline_for_splicecluster():
    def freeze_baseline_for_splicecluster(
        adata,
        n_hvg=3000,
        n_pcs=30,
        n_neighbors=30,
        umap_min_dist=0.3,
        leiden_res=1.0,
        baseline_umap_key="X_umap_baseline",
        baseline_cluster_key="leiden_baseline",
    ):
        """
    Baseline clustering/UMAP (Scanpy) stored under stable keys.
    """
        # HVGs for baseline embedding (does not delete genes)
        if "highly_variable" not in adata.var:
            sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat", subset=False)

        sc.pp.pca(adata, n_comps=max(50, n_pcs), use_highly_variable=True, svd_solver="arpack")
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs, metric="cosine")
        sc.tl.umap(adata, min_dist=umap_min_dist)
        sc.tl.leiden(adata, resolution=leiden_res, key_added=baseline_cluster_key)

        adata.obsm[baseline_umap_key] = adata.obsm["X_umap"].copy()
        # baseline PCA is already in X_pca
        return baseline_cluster_key, baseline_umap_key
    return freeze_baseline_for_splicecluster


# Source export lines: legacy_dz_lz:181
def _define_005_compute_projected_expression():
    def compute_projected_expression(
        adata,
        t,
        base_layer_prefer=("Ms",),  # use Ms if present; else fallback to adata.X
        velocity_layer="velocity",
        clip_negative=True,
    ):
        """
    Compute projected expression matrix: Xhat(t) = X0 + t*V
    Returns Xhat as numpy array or sparse matrix matching adata shape.
    """
        X0 = None
        for k in base_layer_prefer:
            if k in adata.layers:
                X0 = adata.layers[k]
                break
        if X0 is None:
            X0 = adata.X

        V = adata.layers[velocity_layer]
        if X0.shape != V.shape:
            raise ValueError(f"Shape mismatch: X0 {X0.shape} vs V {V.shape}")

        if sp.issparse(X0) or sp.issparse(V):
            X0s = X0.tocsr() if sp.issparse(X0) else sp.csr_matrix(X0)
            Vs  = V.tocsr()  if sp.issparse(V)  else sp.csr_matrix(V)
            Xhat = (X0s + (t * Vs)).tocsr()
            if clip_negative:
                Xhat.data = np.clip(Xhat.data, 0, None)
            return Xhat
        else:
            Xhat = np.asarray(X0) + (t * np.asarray(V))
            if clip_negative:
                Xhat = np.clip(Xhat, 0, None)
            return Xhat
    return compute_projected_expression


# Source export lines: legacy_dz_lz:217
def _define_006_project_and_cluster_adaptive():
    def project_and_cluster_adaptive(
        adata,
        t,
        proj_layer_key=None,
        pca_key=None,
        umap_key=None,
        neighbors_key=None,
        cluster_key=None,
        n_pcs=30,
        n_neighbors=30,
        umap_min_dist=0.3,
        leiden_res=1.0,
    ):
        """
    Minimal projected-expression clustering:
    - compute Xhat(t) = X0 + t*V
    - PCA/neighbors/UMAP/leiden on Xhat
    - store results under stable keys
    """
        t_alias = str(int(t)) if float(t).is_integer() else str(t).replace(".", "p")
        proj_layer_key = proj_layer_key or f"X_proj_t{t_alias}"
        pca_key        = pca_key        or f"X_pca_t{t_alias}"
        umap_key       = umap_key       or f"X_umap_time_{t_alias}"
        neighbors_key  = neighbors_key  or f"neighbors_t{t_alias}"
        cluster_key    = cluster_key    or f"leiden_t{t_alias}"

        # compute projected expression and store in layer
        adata.layers[proj_layer_key] = compute_projected_expression(adata, t)

        # run scanpy on a temporary copy so we don't overwrite baseline neighbors/umap
        ad = adata.copy()
        ad.X = ad.layers[proj_layer_key]

        # PCA on projected
        use_hvg = "highly_variable" in ad.var
        sc.pp.pca(ad, n_comps=max(50, n_pcs), use_highly_variable=use_hvg, svd_solver="arpack")
        adata.obsm[pca_key] = ad.obsm["X_pca"].copy()

        # neighbors on projected PCA
        sc.pp.neighbors(ad, n_neighbors=n_neighbors, n_pcs=n_pcs, metric="cosine")
        # copy graph to adata under keyed obsp/uns
        adata.uns[neighbors_key] = ad.uns["neighbors"].copy()
        adata.obsp[f"{neighbors_key}_distances"] = ad.obsp["distances"].copy()
        adata.obsp[f"{neighbors_key}_connectivities"] = ad.obsp["connectivities"].copy()

        # UMAP and Leiden on projected graph
        sc.tl.umap(ad, min_dist=umap_min_dist)
        sc.tl.leiden(ad, resolution=leiden_res, key_added="leiden_tmp")

        adata.obsm[umap_key] = ad.obsm["X_umap"].copy()
        adata.obs[cluster_key] = ad.obs["leiden_tmp"].copy()

        return cluster_key, umap_key
    return project_and_cluster_adaptive


# Source export lines: legacy_dz_lz:301
def _define_007_delta_df_from_velocity():
    def delta_df_from_velocity(adata, genes, t):
        genes = _present(adata, genes)
        if not genes:
            return pd.DataFrame(index=adata.obs_names)
        V = adata.layers["velocity"]
        if sp.issparse(V):
            V = V.tocsr()
        cols = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
        v_mat = V[:, cols].toarray() if hasattr(V, "toarray") else V[:, cols]
        return pd.DataFrame(t * v_mat, index=adata.obs_names, columns=genes)
    return delta_df_from_velocity


# Source export lines: legacy_dz_lz:312
def _define_008_delta_module_score():
    def delta_module_score(ddf):
        if ddf.empty:
            return pd.Series(np.nan, index=adata.obs_names)
        Z = (ddf - ddf.mean(axis=0)) / (ddf.std(axis=0, ddof=1) + 1e-9)
        return Z.mean(axis=1)
    return delta_module_score


# Source export lines: legacy_dz_lz:318
def _define_009_run_delta_goi_clustering():
    def run_delta_goi_clustering(
        adata,
        goi_genes,
        t=3.0,
        rep_key="X_delta_DZLZ_goi_t3",
        neighbors_key="neighbors_delta_DZLZ_t3",
        cluster_key="leiden_delta_DZLZ_t3",
        umap_key="X_umap_delta_DZLZ_t3",
        n_neighbors=15,
        leiden_res=0.8,
        umap_min_dist=0.3,
    ):
        goi = _present(adata, goi_genes)
        ddf = delta_df_from_velocity(adata, goi, t)
        Z = (ddf - ddf.mean(axis=0)) / (ddf.std(axis=0, ddof=1) + 1e-9)
        adata.obsm[rep_key] = Z.values

        sc.pp.neighbors(adata, use_rep=rep_key, n_neighbors=n_neighbors, metric="cosine", key_added=neighbors_key)
        sc.tl.leiden(adata, neighbors_key=neighbors_key, key_added=cluster_key, resolution=leiden_res)
        sc.tl.umap(adata, neighbors_key=neighbors_key, min_dist=umap_min_dist)
        adata.obsm[umap_key] = adata.obsm["X_umap"].copy()
        return goi, ddf
    return run_delta_goi_clustering


# Source export lines: legacy_dz_lz:361
def _define_010_rank_module_score():
    def rank_module_score(adata, genes):
        """
    Rank-based within-gene-set score (UCell-like, lightweight).
    Reviewer-friendly alternative to mean expression.
    """
        genes = _present(adata, genes)
        if not genes:
            return pd.Series(np.nan, index=adata.obs_names)
        X = sc.get.obs_df(adata, keys=genes, use_raw=(adata.raw is not None))
        R = X.rank(axis=1, method="average")
        Rn = (R - 1) / (R.shape[1] - 1 + 1e-9)
        return Rn.mean(axis=1)
    return rank_module_score


# Source export lines: legacy_dz_lz:466, legacy_dz_lz:2379, legacy_dz_lz:2997, legacy_dz_lz:3094
def _define_011_present():
    def present(adata, genes):
        g = [x for x in genes if x in adata.var_names]
        if not g:
            lower = {x.lower(): x for x in adata.var_names}
            for x in genes:
                xl = x.lower()
                if xl in lower:
                    g.append(lower[xl])
        return list(dict.fromkeys(g))
    return present


# Source export lines: legacy_dz_lz:487
def _define_012_delta_df_from_velocity():
    def delta_df_from_velocity(adata, genes, t):
        genes = present(adata, genes)
        V = adata.layers["velocity"]
        if sp.issparse(V):
            V = V.tocsr()
        cols = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
        v_mat = V[:, cols].toarray() if hasattr(V, "toarray") else V[:, cols]
        return pd.DataFrame(t * v_mat, index=adata.obs_names, columns=genes)
    return delta_df_from_velocity


# Source export lines: legacy_dz_lz:496
def _define_013_zscore_cols():
    def zscore_cols(df):
        return (df - df.mean(axis=0)) / (df.std(axis=0, ddof=1) + 1e-9)
    return zscore_cols


# Source export lines: legacy_dz_lz:499
def _define_014_delta_module_score():
    def delta_module_score(ddf):
        if ddf.empty:
            return pd.Series(np.nan, index=adata.obs_names)
        return zscore_cols(ddf).mean(axis=1)
    return delta_module_score


# Source export lines: legacy_dz_lz:504, legacy_dz_lz:2539
def _define_015_anova_r2():
    def anova_r2(values, clusters):
        x = np.asarray(values, dtype=float)
        g = pd.Series(clusters).astype(str).values
        m = np.isfinite(x) & pd.notna(g)
        x, g = x[m], g[m]
        if x.size == 0:
            return np.nan
        grand = x.mean()
        sst = ((x - grand) ** 2).sum()
        if sst == 0:
            return np.nan
        ssb = 0.0
        for c in np.unique(g):
            xc = x[g == c]
            ssb += xc.size * (xc.mean() - grand) ** 2
        return float(ssb / sst)
    return anova_r2


# Source export lines: legacy_dz_lz:749
def _define_016__present():
    def _present(adata, genes):
        """Return genes present in adata.var_names, with a case-insensitive rescue pass."""
        gset = []
        for g in genes:
            if g in adata.var_names:
                gset.append(g)
        if not gset:
            lower = {g.lower(): g for g in adata.var_names}
            for g in genes:
                gl = g.lower()
                if gl in lower:
                    gset.append(lower[gl])
        return list(dict.fromkeys(gset))  # de-dup, keep order
    return _present


# Source export lines: legacy_dz_lz:763
def _define_017__get_expr_df():
    def _get_expr_df(adata, genes, use_raw_if_available=True):
        """Get baseline expression for genes as a DataFrame (prefers adata.raw if present)."""
        keys = [g for g in genes if g in adata.var_names]
        if not keys:
            return pd.DataFrame(index=adata.obs_names)
        try:
            if use_raw_if_available and (adata.raw is not None):
                return sc.get.obs_df(adata, keys=keys, use_raw=True)
        except Exception:
            pass
        return sc.get.obs_df(adata, keys=keys, use_raw=False)
    return _get_expr_df


# Source export lines: legacy_dz_lz:775
def _define_018__try_projected_matrix():
    def _try_projected_matrix(adata, t):
        """
    Try to obtain projected counts matrix used for the t-step.
    If you have compute_projected_counts defined in your environment, we will call it.
    Otherwise returns None and we fall back to t*velocity for Δ.
    """
        try:
            if "compute_projected_counts" in globals():
                Xp = compute_projected_counts(
                    adata, t,
                    total_mode="S_plus_U",
                    weight_by_r2=True,
                    cap_delta_quantile=0.99
                )
                if sp.issparse(Xp) or isinstance(Xp, np.ndarray):
                    return Xp
        except Exception:
            pass
        return None
    return _try_projected_matrix


# Source export lines: legacy_dz_lz:795
def _define_019__delta_by_gene():
    def _delta_by_gene(adata, genes, t):
        """
    Return (delta_df, base_df, proj_df) for selected genes.

    Preferred path:
    - Compute projected matrix Xproj (n_cells x n_genes_total) and extract selected genes.

    Fallback path:
    - If adata.layers['velocity'] exists, approximate projected = baseline + t * velocity
    - else projected == baseline (Δ = 0)
    """
        genes = _present(adata, genes)
        if not genes:
            empty = pd.DataFrame(index=adata.obs_names)
            return empty, empty, empty

        base_df = _get_expr_df(adata, genes, use_raw_if_available=True)

        Xproj = _try_projected_matrix(adata, t)
        if Xproj is not None:
            idxs = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
            sub = Xproj[:, idxs].toarray() if sp.issparse(Xproj) else Xproj[:, idxs]
            proj_df = pd.DataFrame(sub, index=adata.obs_names, columns=genes)
        else:
            if "velocity" not in adata.layers:
                proj_df = base_df.copy()
            else:
                V = adata.layers["velocity"]
                if sp.issparse(V):
                    V = V.tocsr()
                cols = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
                v_mat = V[:, cols].toarray() if hasattr(V, "toarray") else V[:, cols]
                proj_df = base_df + (t * pd.DataFrame(v_mat, index=adata.obs_names, columns=genes))
                proj_df = proj_df.clip(lower=0)

        delta_df = proj_df.reindex_like(base_df) - base_df
        return delta_df, base_df, proj_df
    return _delta_by_gene


# Source export lines: legacy_dz_lz:833
def _define_020__anova_r2_by_cluster():
    def _anova_r2_by_cluster(values, clusters):
        """Proportion of variance explained by cluster means (simple ANOVA R²)."""
        x = np.asarray(values, dtype=float)
        mask = np.isfinite(x) & pd.Series(clusters).notna().to_numpy()
        x = x[mask]
        g = pd.Series(clusters).to_numpy()[mask]
        if x.size == 0:
            return np.nan
        grand = x.mean()
        ssb = 0.0
        for c in pd.unique(g):
            xc = x[g == c]
            if xc.size:
                ssb += xc.size * (xc.mean() - grand) ** 2
        sst = ((x - grand) ** 2).sum()
        return float(ssb / sst) if sst > 0 else np.nan
    return _anova_r2_by_cluster


# Source export lines: legacy_dz_lz:850
def _define_021__composite_delta():
    def _composite_delta(ddf):
        """Per-cell composite Δ: z-score per gene (column), then mean across genes."""
        if ddf.empty:
            return pd.Series(index=adata.obs_names, dtype=float)
        z = (ddf - ddf.mean(axis=0)) / (ddf.std(axis=0, ddof=1) + 1e-9)
        return z.mean(axis=1)
    return _composite_delta


# Source export lines: legacy_dz_lz:1123
def _define_022__present():
    def _present(adata, genes):
        """Return genes present in adata.var_names (case-insensitive rescue)."""
        gset = [g for g in genes if g in adata.var_names]
        if not gset:
            lower = {g.lower(): g for g in adata.var_names}
            for g in genes:
                gl = g.lower()
                if gl in lower:
                    gset.append(lower[gl])
        return list(dict.fromkeys(gset))
    return _present


# Source export lines: legacy_dz_lz:1134
def _define_023__get_expr_df():
    def _get_expr_df(adata, genes, use_raw_if_available=True):
        """Baseline expression (prefers adata.raw if present)."""
        keys = [g for g in genes if g in adata.var_names]
        if not keys:
            return pd.DataFrame(index=adata.obs_names)
        try:
            if use_raw_if_available and (adata.raw is not None):
                return sc.get.obs_df(adata, keys=keys, use_raw=True)
        except Exception:
            pass
        return sc.get.obs_df(adata, keys=keys, use_raw=False)
    return _get_expr_df


# Source export lines: legacy_dz_lz:1146
def _define_024__try_projected_matrix():
    def _try_projected_matrix(adata, t):
        """
    If you have compute_projected_counts defined in your environment,
    return the full projected matrix. Otherwise return None.
    """
        try:
            if "compute_projected_counts" in globals():
                Xp = compute_projected_counts(
                    adata, t,
                    total_mode="S_plus_U",
                    weight_by_r2=True,
                    cap_delta_quantile=0.99
                )
                if sp.issparse(Xp) or isinstance(Xp, np.ndarray):
                    return Xp
        except Exception:
            pass
        return None
    return _try_projected_matrix


# Source export lines: legacy_dz_lz:1165
def _define_025__delta_by_gene():
    def _delta_by_gene(adata, genes, t):
        """Return (delta_df, base_df, proj_df) for selected genes."""
        genes = _present(adata, genes)
        if not genes:
            empty = pd.DataFrame(index=adata.obs_names)
            return empty, empty, empty

        base_df = _get_expr_df(adata, genes, use_raw_if_available=True)

        Xproj = _try_projected_matrix(adata, t)
        if Xproj is not None:
            idxs = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
            sub = Xproj[:, idxs].toarray() if sp.issparse(Xproj) else Xproj[:, idxs]
            proj_df = pd.DataFrame(sub, index=adata.obs_names, columns=genes)
        else:
            # fallback: first-order projection via velocity
            if "velocity" not in adata.layers:
                proj_df = base_df.copy()
            else:
                V = adata.layers["velocity"]
                if sp.issparse(V):
                    V = V.tocsr()
                cols = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
                v_mat = V[:, cols].toarray() if hasattr(V, "toarray") else V[:, cols]
                proj_df = base_df + (t * pd.DataFrame(v_mat, index=adata.obs_names, columns=genes))
                proj_df = proj_df.clip(lower=0)

        delta_df = proj_df.reindex_like(base_df) - base_df
        return delta_df, base_df, proj_df
    return _delta_by_gene


# Source export lines: legacy_dz_lz:1195
def _define_026__zscore_cols():
    def _zscore_cols(df):
        """Column-wise z-score with small epsilon."""
        return (df - df.mean(axis=0)) / (df.std(axis=0, ddof=1) + 1e-9)
    return _zscore_cols


# Source export lines: legacy_dz_lz:1199
def _define_027__composite_delta():
    def _composite_delta(ddf, adata):
        """Composite Δ per cell: mean of per-gene z-scored Δ."""
        if ddf.empty:
            return pd.Series(index=adata.obs_names, dtype=float)
        return _zscore_cols(ddf).mean(axis=1)
    return _composite_delta


# Source export lines: legacy_dz_lz:1209
def _define_028_ensure_baseline():
    def ensure_baseline(adata, baseline_umap_key, baseline_cluster_key):
        """
    Ensure baseline UMAP + baseline Leiden exist.
    - If freeze_baseline_for_splicecluster() exists, use it.
    - Else build baseline with standard scanpy.
    """
        if baseline_umap_key in adata.obsm_keys() and baseline_cluster_key in adata.obs:
            print("✅ Baseline already present:", baseline_umap_key, baseline_cluster_key)
            return

        if "freeze_baseline_for_splicecluster" in globals():
            print("Using freeze_baseline_for_splicecluster() to create baseline...")
            # Adjust these arguments to match your function signature if needed.
            freeze_baseline_for_splicecluster(
                adata,
                umap_key="X_umap",                 # if your baseline UMAP already exists as X_umap
                hvg_key="highly_variable",
                cluster_key=baseline_cluster_key
            )
            # If baseline UMAP key isn't present but X_umap is, copy it
            if baseline_umap_key not in adata.obsm_keys() and "X_umap" in adata.obsm_keys():
                adata.obsm[baseline_umap_key] = adata.obsm["X_umap"].copy()
            return

        print("Building baseline with Scanpy (fallback)...")
        if "highly_variable" not in adata.var:
            sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat", subset=False)

        # If your adata is already logged/normalized, you may want to skip these.
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        sc.pp.pca(adata, n_comps=50, use_highly_variable=True)
        sc.pp.neighbors(adata, n_neighbors=30, n_pcs=30, metric="cosine")
        sc.tl.umap(adata, min_dist=0.3)
        sc.tl.leiden(adata, resolution=1.0, key_added=baseline_cluster_key)

        adata.obsm[baseline_umap_key] = adata.obsm["X_umap"].copy()
        print("✅ Baseline created:", baseline_umap_key, baseline_cluster_key)
    return ensure_baseline


# Source export lines: legacy_dz_lz:1255
def _define_029_ensure_projected_t():
    def ensure_projected_t(adata, t, t_alias, t_umap_key_guess, t_label_key_guess):
        """
    Optional: run your adaptive projection method at t to create projected UMAP/clusters.
    Returns (t_label_key_out, t_umap_key_out).
    """
        if (t_label_key_guess in adata.obs) and (t_umap_key_guess in adata.obsm_keys()):
            print("✅ Projected t already present:", t_umap_key_guess, t_label_key_guess)
            return t_label_key_guess, t_umap_key_guess

        if "project_and_cluster_adaptive" in globals():
            print("Running project_and_cluster_adaptive() for comparison UMAP/clusters...")
            lbl = project_and_cluster_adaptive(
                adata,
                t=t,
                total_mode="S_plus_U",
                weight_by_r2=True,
                cap_delta_quantile=0.99,
                target_median_change=0.02,
                hard_cap=0.50,
                reuse_baseline_hvg=True,
            )

            t_label_key_out = lbl if isinstance(lbl, str) else t_label_key_guess

            t_umap_key_out = t_umap_key_guess
            if t_umap_key_out not in adata.obsm_keys():
                for k in adata.obsm_keys():
                    kl = k.lower()
                    if ("umap" in kl) and (t_alias in kl or f"time_{t_alias}" in kl or f"t{t_alias}" in kl):
                        t_umap_key_out = k
                        break

            print("✅ Projected t label key:", t_label_key_out)
            print("✅ Projected t umap key:", t_umap_key_out)
            return t_label_key_out, t_umap_key_out

        print("No project_and_cluster_adaptive() found; skipping projected-t comparison.")
        return t_label_key_guess, t_umap_key_guess
    return ensure_projected_t


# Source export lines: legacy_dz_lz:1805
def _define_030_choose_projection_baseline():
    def choose_projection_baseline(adata):
        """
    Choose the baseline matrix X0 to project with velocity.
    Prefer Ms if present (stable + aligned to scVelo moments),
    else use adata.X.
    Returns (X0, source_name).
    """
        if "Ms" in adata.layers:
            X0 = adata.layers["Ms"]
            src = "layers['Ms']"
        else:
            X0 = adata.X
            src = "adata.X"
        return X0, src
    return choose_projection_baseline


# Source export lines: legacy_dz_lz:1820
def _define_031_to_dense_if_needed():
    def to_dense_if_needed(X):
        return X.toarray() if sp.issparse(X) else np.asarray(X)
    return to_dense_if_needed


# Source export lines: legacy_dz_lz:2036
def _define_032__present():
    def _present(adata, genes):
        gset = [g for g in genes if g in adata.var_names]
        if not gset:
            lower = {g.lower(): g for g in adata.var_names}
            for g in genes:
                gl = g.lower()
                if gl in lower:
                    gset.append(lower[gl])
        return list(dict.fromkeys(gset))
    return _present


# Source export lines: legacy_dz_lz:2046
def _define_033__get_expr_df():
    def _get_expr_df(adata, genes, use_raw_if_available=True):
        keys = [g for g in genes if g in adata.var_names]
        if not keys:
            return pd.DataFrame(index=adata.obs_names)
        try:
            if use_raw_if_available and (adata.raw is not None):
                return sc.get.obs_df(adata, keys=keys, use_raw=True)
        except Exception:
            pass
        return sc.get.obs_df(adata, keys=keys, use_raw=False)
    return _get_expr_df


# Source export lines: legacy_dz_lz:2057
def _define_034__delta_by_gene_velocity():
    def _delta_by_gene_velocity(adata, genes, t, baseline_layer_prefer=("Ms",)):
        """
    Compute Δ = Xhat(t) - X0 for selected genes using velocity fallback:
      Xhat(t) ≈ X0 + t*V  => Δ ≈ t*V
    BUT we still return base_df and proj_df for convenience.
    Choose X0 from layers['Ms'] if present; else adata.X.
    """
        genes = _present(adata, genes)
        if not genes:
            empty = pd.DataFrame(index=adata.obs_names)
            return empty, empty, empty

        # pick baseline X0 for the same scale/space as velocity if possible
        X0_src = None
        for k in baseline_layer_prefer:
            if k in adata.layers:
                X0_src = k
                break

        base_df = _get_expr_df(adata, genes, use_raw_if_available=True)

        if "velocity" not in adata.layers:
            # no velocity -> no change
            proj_df = base_df.copy()
            delta_df = proj_df - base_df
            return delta_df, base_df, proj_df

        # Δ ≈ t * velocity for those genes
        V = adata.layers["velocity"]
        if sp.issparse(V):
            V = V.tocsr()
        cols = [int(np.where(adata.var_names == g)[0][0]) for g in genes]
        v_mat = V[:, cols].toarray() if hasattr(V, "toarray") else V[:, cols]
        delta_df = pd.DataFrame(t * v_mat, index=adata.obs_names, columns=genes)

        # For a “projected” view in the same units as base_df, do proj = base + Δ (clip >=0)
        proj_df = (base_df.reindex(columns=genes).astype(float) + delta_df).clip(lower=0)

        return delta_df, base_df.reindex(columns=genes), proj_df
    return _delta_by_gene_velocity


# Source export lines: legacy_dz_lz:2097
def _define_035__zscore_cols():
    def _zscore_cols(df):
        return (df - df.mean(axis=0)) / (df.std(axis=0, ddof=1) + 1e-9)
    return _zscore_cols


# Source export lines: legacy_dz_lz:2100
def _define_036__composite_delta():
    def _composite_delta(ddf, adata):
        if ddf.empty:
            return pd.Series(index=adata.obs_names, dtype=float)
        return _zscore_cols(ddf).mean(axis=1)
    return _composite_delta


# Source export lines: legacy_dz_lz:2325
def _define_037__normalize_bc():
    def _normalize_bc(ix):
        # strip common suffixes
        s = ix.astype(str)
        s = pd.Index([x.split(":")[-1] for x in s])     # drop "sample:barcode" patterns
        s = pd.Index([x.replace(".","-") for x in s])   # sometimes dots
        return s
    return _normalize_bc


# Source export lines: legacy_dz_lz:2336
def _define_038__ensure_dash1():
    def _ensure_dash1(ix):
        out = []
        for x in ix:
            if x.endswith("-1"):
                out.append(x)
            else:
                out.append(x + "-1")
        return pd.Index(out)
    return _ensure_dash1


# Source export lines: legacy_dz_lz:2571, legacy_dz_lz:2739
def _define_039_purity_enrichment():
    def purity_enrichment(adata, score_col, cluster_key, top_q=0.90):
        """
    For each cluster: purity and enrichment of cells in the top-q tail of score_col.
    Robust to obs_names being barcodes (string index).
    """
        s = adata.obs[score_col].astype(float)
        thr = np.nanquantile(s, top_q)

        is_top = (s >= thr)
        base_rate = float(is_top.mean())

        rows = []
        # groups gives index labels (obs_names), not integer positions
        for cl, idx_labels in adata.obs.groupby(cluster_key).groups.items():
            idx_labels = list(idx_labels)
            # label-based indexing
            p = float(is_top.loc[idx_labels].mean())
            enr = (p / base_rate) if base_rate > 0 else np.nan
            rows.append((str(cl), len(idx_labels), p, enr))

        df = pd.DataFrame(rows, columns=["cluster", "n", f"purity_top{int((1-top_q)*100)}%", "enrichment"])
        return df.sort_values("enrichment", ascending=False), thr, base_rate
    return purity_enrichment


# Source export lines: legacy_dz_lz:2598
def _define_040_purity_enrichment():
    def purity_enrichment(adata, score_col, cluster_key, top_q=0.90):
        s = adata.obs[score_col].astype(float)
        thr = np.nanquantile(s, top_q)
        is_top = s >= thr
        base_rate = float(np.mean(is_top))
        out = []
        for cl, idx in adata.obs.groupby(cluster_key).groups.items():
            idx = list(idx)
            p = float(np.mean(is_top.iloc[idx]))
            enr = (p / base_rate) if base_rate > 0 else np.nan
            out.append((str(cl), len(idx), p, enr))
        df = pd.DataFrame(out, columns=["cluster","n","purity_top","enrichment"])
        return df.sort_values("enrichment", ascending=False), thr, base_rate
    return purity_enrichment


# Source export lines: legacy_dz_lz:2625
def _define_041_cluster_mean_variance():
    def cluster_mean_variance(df, clusters):
        # df: cells x genes
        g = pd.Series(clusters).astype(str)
        means = df.groupby(g).mean()
        # average variance across genes of cluster means
        return float(means.var(axis=0).mean())
    return cluster_mean_variance


# Source export lines: legacy_dz_lz:2645
def _define_042_graph_smoothness():
    def graph_smoothness(connectivities, values):
        # connectivities: sparse matrix (cells x cells), typically adata.obsp['connectivities']
        v = np.asarray(values, dtype=float)
        v = np.nan_to_num(v, nan=0.0)
        C = connectivities.tocsr() if sp.issparse(connectivities) else sp.csr_matrix(connectivities)
        # sum w_ij (v_i - v_j)^2 = v^T L v, where L = D - W
        d = np.asarray(C.sum(axis=1)).ravel()
        L = sp.diags(d) - C
        return float(v.T @ (L @ v))
    return graph_smoothness


# Source export lines: legacy_dz_lz:2664
def _define_043_plot_cluster_axis_gene_trends():
    def plot_cluster_axis_gene_trends(ddf, cluster_key, cluster_order, genes):
        # ddf: cells x genes (Δ)
        means = ddf.groupby(cluster_key).mean().loc[cluster_order, genes]
        plt.figure(figsize=(9,4))
        for g in genes:
            plt.plot(np.arange(len(cluster_order)), means[g].values, marker="o", label=g)
        plt.xticks(np.arange(len(cluster_order)), cluster_order, rotation=90)
        plt.ylabel("Mean Δ (t*velocity)")
        plt.title("Marker Δ trends along Δ-cluster axis")
        plt.legend(ncol=3, fontsize=8)
        plt.tight_layout()
        plt.show()
    return plot_cluster_axis_gene_trends


# Source export lines: legacy_dz_lz:2682
def _define_044_show_splicecluster_keys():
    def show_splicecluster_keys(adata):
        print("\n=== obsm (embeddings / reps) ===")
        for k in sorted(list(adata.obsm_keys())):
            if any(s in k.lower() for s in ["umap", "pca", "delta", "time", "proj"]):
                shape = getattr(adata.obsm[k], "shape", None)
                print(f"  {k}  shape={shape}")

        print("\n=== obs (clusters + composite Δ scores) ===")
        for k in sorted(list(adata.obs.columns)):
            kl = k.lower()
            if ("leiden" in kl) or ("compdelta" in kl) or ("dz" in kl) or ("lz" in kl) or ("plasma" in kl) or ("memory" in kl):
                print(f"  {k}")

        print("\n=== uns (neighbors keys) ===")
        for k in sorted(list(adata.uns.keys())):
            if "neighbors" in k.lower():
                print(f"  {k}")

        print("\n=== obsp (graphs) ===")
        for k in sorted(list(adata.obsp.keys())):
            if any(s in k.lower() for s in ["connect", "dist", "neighbors"]):
                shape = getattr(adata.obsp[k], "shape", None)
                print(f"  {k}  shape={shape}")
    return show_splicecluster_keys


# Source export lines: legacy_dz_lz:2718, assembled_goi:4951
def _define_045_anova_r2():
    def anova_r2(values, clusters):
        """ANOVA eta^2 / R^2: fraction of variance explained by cluster means."""
        x = np.asarray(values, dtype=float)
        g = pd.Series(clusters).astype(str).values
        m = np.isfinite(x) & pd.notna(g)
        x, g = x[m], g[m]
        if x.size == 0:
            return np.nan
        grand = x.mean()
        sst = ((x - grand) ** 2).sum()
        if sst == 0:
            return np.nan
        ssb = 0.0
        for c in np.unique(g):
            xc = x[g == c]
            ssb += xc.size * (xc.mean() - grand) ** 2
        return float(ssb / sst)
    return anova_r2


# Source export lines: legacy_dz_lz:2763
def _define_046_graph_smoothness():
    def graph_smoothness(connectivities, values):
        """
    Graph Laplacian energy: v^T (D-W) v = sum_ij w_ij (v_i - v_j)^2.
    Lower means smoother along graph neighborhoods.
    """
        v = np.asarray(values, dtype=float)
        v = np.nan_to_num(v, nan=0.0)
        C = connectivities.tocsr() if sp.issparse(connectivities) else sp.csr_matrix(connectivities)
        d = np.asarray(C.sum(axis=1)).ravel()
        L = sp.diags(d) - C
        return float(v.T @ (L @ v))
    return graph_smoothness


# Source export lines: legacy_dz_lz:2775, assembled_goi:5008
def _define_047_cluster_order_by_axis():
    def cluster_order_by_axis(adata, cluster_key, axis_col):
        return (adata.obs.groupby(cluster_key)[axis_col]
                .mean().sort_values(ascending=False).index.astype(str).tolist())
    return cluster_order_by_axis


# Source export lines: legacy_dz_lz:2779, assembled_goi:5012
def _define_048_plot_enrichment_bar():
    def plot_enrichment_bar(df, title, top_n=12):
        d = df.head(top_n).copy()
        plt.figure(figsize=(8, 3))
        plt.bar(np.arange(len(d)), d["enrichment"].values)
        plt.axhline(1.0, linestyle="--")
        plt.xticks(np.arange(len(d)), d["cluster"].values, rotation=90)
        plt.ylabel("Enrichment vs global")
        plt.title(title)
        plt.tight_layout()
        plt.show()
    return plot_enrichment_bar


# Source export lines: legacy_dz_lz:2790, assembled_goi:5023
def _define_049_plot_r2_bars():
    def plot_r2_bars(name, r2_dict):
        keys = list(r2_dict.keys())
        vals = [r2_dict[k] for k in keys]
        plt.figure(figsize=(6, 3))
        plt.bar(np.arange(len(keys)), vals)
        plt.xticks(np.arange(len(keys)), keys, rotation=0)
        plt.ylim(0, max(0.05, np.nanmax(vals) * 1.1))
        plt.ylabel("ANOVA R² (η²)")
        plt.title(f"{name}: variance in Δ-axis explained by clustering")
        plt.tight_layout()
        plt.show()
    return plot_r2_bars


# Source export lines: legacy_dz_lz:2802, assembled_goi:5035
def _define_050_plot_smoothness_bars():
    def plot_smoothness_bars(name, sm_dict):
        keys = list(sm_dict.keys())
        vals = [sm_dict[k] for k in keys]
        plt.figure(figsize=(6, 3))
        plt.bar(np.arange(len(keys)), vals)
        plt.xticks(np.arange(len(keys)), keys, rotation=0)
        plt.ylabel("Graph Laplacian energy (lower = smoother)")
        plt.title(f"{name}: Δ-axis smoothness on graphs")
        plt.tight_layout()
        plt.show()
    return plot_smoothness_bars


# Source export lines: legacy_dz_lz:2813
def _define_051_plot_marker_trends_by_cluster_means():
    def plot_marker_trends_by_cluster_means(adata, cluster_key, cluster_order, score_cols, title):
        """
    Plots mean of score_cols across clusters ordered by axis.
    Good for composites like compDelta_DZ_program_t3, etc.
    """
        g = adata.obs[cluster_key].astype(str)
        means = adata.obs[score_cols].groupby(g).mean().loc[cluster_order]
        plt.figure(figsize=(9, 3.5))
        x = np.arange(len(cluster_order))
        for col in score_cols:
            plt.plot(x, means[col].values, marker="o", label=col)
        plt.xticks(x, cluster_order, rotation=90)
        plt.ylabel("Mean score")
        plt.title(title)
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.show()
    return plot_marker_trends_by_cluster_means


# Source export lines: legacy_dz_lz:2834
def _define_052_make_quant_figure_set():
    def make_quant_figure_set(
        adata,
        name,
        axis_col,
        delta_cluster_key,
        delta_neighbors_connectivities_key,
        baseline_cluster_key="leiden_baseline",
        projected_cluster_key="leiden_t3",
        baseline_umap_key="X_umap_baseline",
        delta_umap_key=None,
        projected_umap_key="X_umap_time_3",
        composite_cols=None,
        top_q=0.90,
    ):
        """
    Generates quant + supporting plots for a SpliceCluster Δ-axis.

    composite_cols: list of columns in adata.obs to plot as trends (e.g. DZ, LZ, axis)
    delta_umap_key: e.g. 'X_umap_delta_DZLZ_t3' or 'X_umap_delta_PM_t3'
    """

        # --- 0) sanity
        for k in [axis_col, delta_cluster_key, baseline_cluster_key, projected_cluster_key]:
            if k not in adata.obs:
                raise KeyError(f"Missing obs['{k}']")
        if baseline_umap_key not in adata.obsm:
            raise KeyError(f"Missing obsm['{baseline_umap_key}']")
        if delta_umap_key is not None and delta_umap_key not in adata.obsm:
            raise KeyError(f"Missing obsm['{delta_umap_key}']")
        if projected_umap_key not in adata.obsm:
            print(f"Note: obsm['{projected_umap_key}'] not found; projected UMAP plots will be skipped.")

        # --- 1) R² / η² comparisons
        r2 = {
            "baseline clusters": anova_r2(adata.obs[axis_col], adata.obs[baseline_cluster_key]),
            "Δ-clusters":        anova_r2(adata.obs[axis_col], adata.obs[delta_cluster_key]),
            "projected clusters":anova_r2(adata.obs[axis_col], adata.obs[projected_cluster_key]),
        }
        print(f"\n=== {name}: ANOVA R² for axis '{axis_col}' ===")
        for k, v in r2.items():
            print(f"{k:>18}: {v:.4f}" if v==v else f"{k:>18}: NA")
        plot_r2_bars(name, r2)

        # --- 2) Purity/enrichment for top commitment cells (on Δ-clusters)
        df_pur, thr, base_rate = purity_enrichment(
            adata, score_col=axis_col, cluster_key=delta_cluster_key, top_q=top_q
        )
        print(f"\n=== {name}: Top-{int((1-top_q)*100)}% purity/enrichment by Δ-cluster ===")
        print(f"Global top rate: {base_rate:.3f} | threshold: {thr:.4g}")
        display(df_pur.head(12)) if "display" in globals() else print(df_pur.head(12).to_string(index=False))
        plot_enrichment_bar(df_pur, f"{name}: enrichment of top-{int((1-top_q)*100)}% axis cells (Δ-clusters)", top_n=12)

        # --- 3) Smoothness: baseline graph vs Δ graph
        # baseline graph is adata.obsp['connectivities'] by convention
        if "connectivities" in adata.obsp:
            sm_base = graph_smoothness(adata.obsp["connectivities"], adata.obs[axis_col])
        else:
            sm_base = np.nan

        if delta_neighbors_connectivities_key in adata.obsp:
            sm_delta = graph_smoothness(adata.obsp[delta_neighbors_connectivities_key], adata.obs[axis_col])
        else:
            raise KeyError(f"Missing obsp['{delta_neighbors_connectivities_key}']")

        sm = {"baseline graph": sm_base, "Δ graph": sm_delta}
        print(f"\n=== {name}: Smoothness (lower = smoother) ===")
        for k, v in sm.items():
            print(f"{k:>12}: {v:.4g}" if v==v else f"{k:>12}: NA")
        plot_smoothness_bars(name, sm)

        # --- 4) Trend plots along ordered Δ-clusters
        order = cluster_order_by_axis(adata, delta_cluster_key, axis_col)
        if composite_cols is None:
            composite_cols = [axis_col]
        plot_marker_trends_by_cluster_means(
            adata, delta_cluster_key, order, composite_cols,
            title=f"{name}: mean scores along Δ-clusters ordered by axis"
        )

        # --- 5) Supporting UMAPs (axis and clusters)
        sc.pl.embedding(
            adata, basis=baseline_umap_key, color=[delta_cluster_key, axis_col],
            cmap="coolwarm", vcenter=0,
            title=[f"{name}: baseline UMAP (Δ-clusters)", f"{name}: baseline UMAP (axis)"],
            s=15
        )

        if delta_umap_key is not None:
            sc.pl.embedding(
                adata, basis=delta_umap_key, color=[delta_cluster_key, axis_col],
                cmap="coolwarm", vcenter=0,
                title=[f"{name}: Δ-space UMAP (Δ-clusters)", f"{name}: Δ-space UMAP (axis)"],
                s=20
            )

        if projected_umap_key in adata.obsm:
            sc.pl.embedding(
                adata, basis=projected_umap_key, color=[projected_cluster_key, axis_col],
                cmap="coolwarm", vcenter=0,
                title=[f"{name}: projected UMAP (projected clusters)", f"{name}: projected UMAP (axis)"],
                s=15
            )

        return {"r2": r2, "purity": df_pur, "smoothness": sm, "cluster_order": order}
    return make_quant_figure_set


# Source export lines: legacy_dz_lz:3015, legacy_dz_lz:3112
def _define_053_rank_module_score():
    def rank_module_score(adata, genes, use_raw_if_available=True):
        genes = present(adata, genes)
        if not genes:
            return pd.Series(np.nan, index=adata.obs_names)

        X = sc.get.obs_df(adata, keys=genes, use_raw=(use_raw_if_available and adata.raw is not None))
        R = X.rank(axis=1, method="average")
        Rn = (R - 1) / (R.shape[1] - 1 + 1e-9)
        return Rn.mean(axis=1)
    return rank_module_score


# Source export lines: figure2_marker_pilot:373
def _define_054_as_csr_float32():
    def as_csr_float32(
        matrix,
        *,
        copy=False,
    ):
        if (
            sp.isspmatrix_csr(matrix)
            and matrix.dtype == np.float32
        ):
            return (
                matrix.copy()
                if copy
                else matrix
            )

        if sp.issparse(matrix):
            output = matrix.tocsr()

            if output.dtype != np.float32:
                output = output.astype(
                    np.float32
                )
            elif copy:
                output = output.copy()

            return output

        return sp.csr_matrix(
            np.asarray(
                matrix,
                dtype=np.float32,
            )
        )
    return as_csr_float32


# Source export lines: figure2_marker_pilot:408
def _define_055_count_source():
    def count_source(
        adata,
    ):
        for candidate in [
            "counts",
            "raw_counts",
            "X_raw",
            "spliced",
        ]:
            if candidate in adata.layers:
                print(
                    f"[count source] "
                f"adata.layers[{candidate!r}]"
                )
                return (
                    adata.layers[
                        candidate
                    ],
                    candidate,
                )

        print("[count source] adata.X")
        return adata.X, None
    return count_source


# Source export lines: figure2_marker_pilot:433
def _define_056_row_l1_sparse():
    def row_l1_sparse(
        matrix,
    ):
        matrix = matrix.tocsr()

        result = np.zeros(
            matrix.shape[0],
            dtype=np.float64,
        )

        for row in range(
            matrix.shape[0]
        ):
            start = matrix.indptr[
                row
            ]
            end = matrix.indptr[
                row + 1
            ]

            if start != end:
                result[row] = np.abs(
                    matrix.data[
                        start:end
                    ]
                ).sum(
                    dtype=np.float64
                )

        return result
    return row_l1_sparse


# Source export lines: figure2_marker_pilot:465
def _define_057_known_reference_arrays():
    def known_reference_arrays(
        adata,
    ):
        reference = adata.obs[
            REFERENCE_LABEL_KEY
        ].astype("string")

        normalized = (
            reference.fillna("")
            .str.strip()
            .str.lower()
        )

        known = ~(
            reference.isna()
            | normalized.isin(
                UNKNOWN_REFERENCE_TOKENS
            )
        )

        return (
            reference.astype(
                str
            ).to_numpy(),
            known.to_numpy(),
        )
    return known_reference_arrays


# Source export lines: figure2_marker_pilot:500
def _define_058_natural_sort():
    def natural_sort(
        values,
    ):
        def sort_key(value):
            value = str(value)

            try:
                return (
                    0,
                    int(value),
                )
            except ValueError:
                return (
                    1,
                    value,
                )

        return sorted(
            [
                str(value)
                for value in values
            ],
            key=sort_key,
        )
    return natural_sort


# Source export lines: figure2_marker_pilot:526
def _define_059_majority_map_clusters():
    def majority_map_clusters(
        labels,
    ):
        labels = np.asarray(
            labels
        ).astype(str)

        prediction = np.full(
            labels.shape,
            "Unassigned",
            dtype=object,
        )

        mapping = {}
        audit_rows = []

        for cluster in natural_sort(
            np.unique(labels)
        ):
            members = labels == cluster
            known_members = (
                members
                & REFERENCE_KNOWN
            )

            n_cells = int(
                members.sum()
            )
            n_known = int(
                known_members.sum()
            )

            known_fraction = (
                n_known / n_cells
                if n_cells
                else 0.0
            )

            if n_known == 0:
                assigned = "Unknown"
                dominant_fraction = 0.0
                dominant_count = 0
            else:
                counts = pd.Series(
                    REFERENCE_LABELS[
                        known_members
                    ]
                ).value_counts()

                assigned = str(
                    counts.index[0]
                )
                dominant_count = int(
                    counts.iloc[0]
                )
                dominant_fraction = (
                    dominant_count
                    / n_known
                )

            if assigned not in POPULATION_COLORS:
                assigned = (
                    "Mixed / unresolved"
                )

            mapping[
                str(cluster)
            ] = assigned

            prediction[
                members
            ] = assigned

            audit_rows.append(
                {
                    "cluster": str(
                        cluster
                    ),
                    "assigned_population": (
                        assigned
                    ),
                    "n_cells": n_cells,
                    "n_known": n_known,
                    "known_fraction": (
                        known_fraction
                    ),
                    "dominant_count": (
                        dominant_count
                    ),
                    "cluster_purity": (
                        dominant_fraction
                    ),
                }
            )

        return (
            prediction.astype(str),
            mapping,
            pd.DataFrame(
                audit_rows
            ),
        )
    return majority_map_clusters


# Source export lines: figure2_marker_pilot:630
def _define_060_evaluate_clustering():
    def evaluate_clustering(
        labels,
    ):
        labels = np.asarray(
            labels
        ).astype(str)

        prediction, mapping, cluster_audit = (
            majority_map_clusters(
                labels
            )
        )

        y_true = REFERENCE_LABELS[
            REFERENCE_KNOWN
        ]

        cluster_known = labels[
            REFERENCE_KNOWN
        ]

        y_pred = prediction[
            REFERENCE_KNOWN
        ]

        global_ari = (
            adjusted_rand_score(
                y_true,
                cluster_known,
            )
        )

        global_nmi = (
            normalized_mutual_info_score(
                y_true,
                cluster_known,
            )
        )

        weighted_cluster_purity = (
            cluster_audit[
                "dominant_count"
            ].sum()
            / int(
                REFERENCE_KNOWN.sum()
            )
        )

        populations = sorted(
            np.unique(
                y_true
            )
        )

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                y_true,
                y_pred,
                labels=populations,
                zero_division=0,
            )
        )

        per_population_rows = []
        one_vs_rest_values = []

        for index, population in enumerate(
            populations
        ):
            value = adjusted_rand_score(
                y_true == population,
                y_pred == population,
            )

            one_vs_rest_values.append(
                value
            )

            per_population_rows.append(
                {
                    "cell_type": (
                        population
                    ),
                    "purity": float(
                        precision[
                            index
                        ]
                    ),
                    "recall": float(
                        recall[
                            index
                        ]
                    ),
                    "f1": float(
                        f1[
                            index
                        ]
                    ),
                    "support": int(
                        support[
                            index
                        ]
                    ),
                    "one_vs_rest_ari": float(
                        value
                    ),
                }
            )

        metrics = {
            "global_ari": float(
                global_ari
            ),
            "global_nmi": float(
                global_nmi
            ),
            "weighted_cluster_purity": float(
                weighted_cluster_purity
            ),
            "mean_one_vs_rest_ari": float(
                np.mean(
                    one_vs_rest_values
                )
            ),
            "n_clusters": int(
                np.unique(
                    labels
                ).size
            ),
            "min_cluster_size": int(
                pd.Series(
                    labels
                ).value_counts().min()
            ),
            "median_cluster_size": float(
                pd.Series(
                    labels
                ).value_counts().median()
            ),
            "max_cluster_size": int(
                pd.Series(
                    labels
                ).value_counts().max()
            ),
        }

        return (
            metrics,
            pd.DataFrame(
                per_population_rows
            ),
            cluster_audit,
            prediction,
            mapping,
        )
    return evaluate_clustering


# Source export lines: figure2_marker_pilot:787
def _define_061_safe_slug():
    def safe_slug(
        text,
    ):
        return (
            str(text)
            .replace(" ", "_")
            .replace("/", "_")
            .replace("+", "plus")
            .replace("→", "_to_")
            .replace(".", "p")
            .replace("-", "m")
        )
    return safe_slug


# Source export lines: figure2_marker_pilot:800
def _define_062_baseline_run_id():
    def baseline_run_id(
        baseline_id,
    ):
        return (
            f"baseline__"
        f"{baseline_id}"
        )
    return baseline_run_id


# Source export lines: figure2_marker_pilot:809
def _define_063_projected_run_id():
    def projected_run_id(
        baseline_id,
        treatment_id,
    ):
        return (
            f"splicecluster__"
        f"{baseline_id}"
        f"__{treatment_id}"
        )
    return projected_run_id


# Source export lines: figure2_marker_pilot:853
def _define_064_normalize_fixed_hvgs():
    def normalize_fixed_hvgs(
        full_counts,
        hvg_mask,
    ):
        full_counts = as_csr_float32(
            full_counts,
            copy=False,
        )

        library_size = np.asarray(
            full_counts.sum(
                axis=1
            )
        ).ravel().astype(
            np.float64
        )

        row_scale = np.ones_like(
            library_size,
            dtype=np.float64,
        )

        nonzero = library_size > 0

        row_scale[
            nonzero
        ] = (
            TARGET_SUM
            / library_size[
                nonzero
            ]
        )

        hvg_counts = full_counts[
            :,
            hvg_mask,
        ].tocsr(
            copy=True
        )

        normalized = hvg_counts.multiply(
            row_scale[
                :,
                None,
            ]
        ).tocsr()

        normalized.data = np.log1p(
            normalized.data
        ).astype(
            np.float32,
            copy=False,
        )

        return normalized
    return normalize_fixed_hvgs


# Source export lines: figure2_marker_pilot:910
def _define_065_select_modern_hvgs():
    def select_modern_hvgs(
        adata,
        raw_counts,
    ):
        if HVG_MASK_PATH.exists():
            with np.load(
                HVG_MASK_PATH,
                allow_pickle=False,
            ) as bundle:
                mask = bundle[
                    "hvg_mask"
                ].astype(bool)

            print(
                "Using cached modern HVG mask."
            )
            return mask

        temporary = sc.AnnData(
            X=as_csr_float32(
                raw_counts,
                copy=True,
            )
        )

        temporary.obs_names = (
            adata.obs_names.copy()
        )

        temporary.var_names = (
            adata.var_names.copy()
        )

        used_flavor = HVG_FLAVOR

        try:
            sc.pp.highly_variable_genes(
                temporary,
                flavor=HVG_FLAVOR,
                n_top_genes=N_HVGS,
                subset=False,
            )

        except Exception as error:
            warnings.warn(
                "Modern seurat_v3 HVG selection failed. "
            "Falling back to cell_ranger on normalized/log data. "
            f"Original error: {error}"
            )

            used_flavor = (
                "cell_ranger_fallback"
            )

            temporary.X = as_csr_float32(
                raw_counts,
                copy=True,
            )

            sc.pp.normalize_total(
                temporary,
                target_sum=TARGET_SUM,
            )

            sc.pp.log1p(
                temporary
            )

            sc.pp.highly_variable_genes(
                temporary,
                flavor="cell_ranger",
                n_top_genes=N_HVGS,
                subset=False,
            )

        mask = temporary.var[
            "highly_variable"
        ].astype(bool).to_numpy()

        if int(
            mask.sum()
        ) != N_HVGS:
            raise RuntimeError(
                f"Expected {N_HVGS} HVGs, "
            f"found {int(mask.sum())}."
            )

        np.savez_compressed(
            HVG_MASK_PATH,
            hvg_mask=mask,
        )

        pd.DataFrame(
            {
                "gene": adata.var_names[
                    mask
                ].astype(str),
                "hvg_method": used_flavor,
            }
        ).to_csv(
            HVG_TABLE_PATH,
            index=False,
        )

        metadata = {
            "count_source_layer": (
                RAW_SOURCE_LAYER
            ),
            "n_hvgs": N_HVGS,
            "requested_flavor": (
                HVG_FLAVOR
            ),
            "used_flavor": (
                used_flavor
            ),
            "modern_scanpy_graph": True,
            "legacy_umap_pruning": False,
        }

        (
            OUTPUT_DIR
            / "modern_preprocessing_metadata.json"
        ).write_text(
            json.dumps(
                metadata,
                indent=2,
            ),
            encoding="utf-8",
        )

        del temporary
        gc.collect()

        return mask
    return select_modern_hvgs


# Source export lines: figure2_marker_pilot:1046
def _define_066_pca_from_normalized_hvgs():
    def pca_from_normalized_hvgs(
        normalized_hvg,
    ):
        dense = normalized_hvg.toarray().astype(
            np.float32,
            copy=False,
        )

        working = sc.AnnData(
            X=dense
        )

        sc.pp.scale(
            working,
            max_value=10,
        )

        sc.pp.pca(
            working,
            n_comps=N_PCS,
            svd_solver="arpack",
            random_state=(
                GRAPH_RANDOM_STATE
            ),
        )

        pca = np.array(
            working.obsm[
                "X_pca"
            ],
            dtype=np.float32,
            order="C",
            copy=True,
        )

        pca.setflags(
            write=True
        )

        del working
        del dense
        gc.collect()

        return pca
    return pca_from_normalized_hvgs


# Source export lines: figure2_marker_pilot:1136
def _define_067_compute_splicecluster_projected_counts():
    def compute_splicecluster_projected_counts(
        adata,
        t,
        *,
        total_mode,
        weight_by_r2,
        cap_delta_quantile,
    ):
        S = as_csr_float32(
            adata.layers[
                "spliced"
            ],
            copy=False,
        )

        U = as_csr_float32(
            adata.layers[
                "unspliced"
            ],
            copy=False,
        )

        beta = np.asarray(
            adata.var[
                "fit_beta"
            ],
            dtype=np.float32,
        )

        gamma = np.asarray(
            adata.var[
                "fit_gamma"
            ],
            dtype=np.float32,
        )

        finite = (
            np.isfinite(
                beta
            )
            & np.isfinite(
                gamma
            )
        )

        if weight_by_r2:
            if "fit_r2" in adata.var:
                r2_source = adata.var[
                    "fit_r2"
                ]
            elif "velocity_r2" in adata.var:
                r2_source = adata.var[
                    "velocity_r2"
                ]
            else:
                warnings.warn(
                    "No fit_r2 or velocity_r2 column was found; "
                "projection will not be weighted by fit quality."
                )
                r2_source = np.ones(
                    adata.n_vars,
                    dtype=np.float32,
                )

            r2 = np.clip(
                np.asarray(
                    r2_source,
                    dtype=np.float32,
                ),
                0,
                1,
            )
        else:
            r2 = np.ones(
                adata.n_vars,
                dtype=np.float32,
            )

        finite_columns = np.flatnonzero(
            finite
        )

        nonfinite_columns = np.flatnonzero(
            ~finite
        )

        S_finite = S[
            :,
            finite,
        ]

        U_finite = U[
            :,
            finite,
        ]

        delta_finite = (
            U_finite
            @ sp.diags(
                beta[
                    finite
                ],
                dtype=np.float32,
            )
            - S_finite
            @ sp.diags(
                gamma[
                    finite
                ],
                dtype=np.float32,
            )
        ).tocsr()

        if weight_by_r2:
            delta_finite = (
                delta_finite
                @ sp.diags(
                    r2[
                        finite
                    ],
                    dtype=np.float32,
                )
            ).tocsr()

        if (
            0.5
            < cap_delta_quantile
            < 1.0
        ):
            delta_csc = delta_finite.tocsc(
                copy=True
            )

            for gene in range(
                delta_csc.shape[1]
            ):
                start = delta_csc.indptr[
                    gene
                ]
                end = delta_csc.indptr[
                    gene + 1
                ]

                if start == end:
                    continue

                values = delta_csc.data[
                    start:end
                ]

                cap = np.quantile(
                    np.abs(
                        values
                    ),
                    cap_delta_quantile,
                )

                if cap > 0:
                    np.clip(
                        values,
                        -cap,
                        cap,
                        out=values,
                    )

            del delta_finite

            delta_finite = (
                delta_csc.tocsr()
            )

            del delta_csc
            gc.collect()

        projected_finite = (
            S_finite
            + float(t)
            * delta_finite
        ).tocsr()

        if projected_finite.data.size:
            invalid = ~np.isfinite(
                projected_finite.data
            )

            projected_finite.data[
                invalid
            ] = 0.0

            projected_finite.data[
                projected_finite.data
                < 0
            ] = 0.0

            projected_finite.eliminate_zeros()

        projected_coo = (
            projected_finite.tocoo(
                copy=False
            )
        )

        projected_full = sp.coo_matrix(
            (
                projected_coo.data,
                (
                    projected_coo.row,
                    finite_columns[
                        projected_coo.col
                    ],
                ),
            ),
            shape=(
                adata.n_obs,
                adata.n_vars,
            ),
            dtype=np.float32,
        ).tocsr()

        if nonfinite_columns.size:
            fallback = S[
                :,
                nonfinite_columns,
            ].tocoo(
                copy=False
            )

            fallback_full = sp.coo_matrix(
                (
                    fallback.data,
                    (
                        fallback.row,
                        nonfinite_columns[
                            fallback.col
                        ],
                    ),
                ),
                shape=(
                    adata.n_obs,
                    adata.n_vars,
                ),
                dtype=np.float32,
            ).tocsr()

            projected_full = (
                projected_full
                + fallback_full
            ).tocsr()

            del fallback_full

        if total_mode == "S_plus_U":
            projected_full = (
                projected_full
                + U
            ).tocsr()

        elif total_mode != "S_only":
            raise ValueError(
                "total_mode must be "
            "'S_only' or 'S_plus_U'."
            )

        del S_finite
        del U_finite
        del delta_finite
        del projected_finite
        gc.collect()

        return projected_full
    return compute_splicecluster_projected_counts


# Source export lines: figure2_marker_pilot:1408
def _define_068_adaptive_scale_for_target():
    def adaptive_scale_for_target(
        raw_median_change,
        target_median_change,
        hard_cap,
    ):
        if raw_median_change <= 1e-12:
            return 1.0

        scale = min(
            1.0,
            max(
                0.0,
                float(
                    target_median_change
                )
                / float(
                    raw_median_change
                ),
            ),
        )

        scale = max(
            scale,
            float(
                target_median_change
            )
            / max(
                float(
                    raw_median_change
                ),
                float(
                    hard_cap
                ),
            ),
        )

        return float(
            scale
        )
    return adaptive_scale_for_target


# Source export lines: figure2_marker_pilot:1449
def _define_069_treatment_pca_path():
    def treatment_pca_path(
        treatment_id,
    ):
        return (
            CACHE_DIR
            / f"{treatment_id}_pca.npy"
        )
    return treatment_pca_path


# Source export lines: figure2_marker_pilot:1458
def _define_070_treatment_metadata_path():
    def treatment_metadata_path(
        treatment_id,
    ):
        return (
            OUTPUT_DIR
            / f"{treatment_id}_projection_metadata.json"
        )
    return treatment_metadata_path


# Source export lines: figure2_marker_pilot:1467
def _define_071_prepare_treatment_pca():
    def prepare_treatment_pca(
        treatment,
    ):
        treatment_id = treatment[
            "treatment_id"
        ]

        pca_path = treatment_pca_path(
            treatment_id
        )

        metadata_path = treatment_metadata_path(
            treatment_id
        )

        if (
            pca_path.exists()
            and metadata_path.exists()
        ):
            print(
                "Using cached treatment PCA:",
                treatment_id,
            )

            return json.loads(
                metadata_path.read_text(
                    encoding="utf-8"
                )
            )

        projected_raw = (
            compute_splicecluster_projected_counts(
                adata,
                NOMINAL_T,
                total_mode=(
                    treatment[
                        "total_mode"
                    ]
                ),
                weight_by_r2=(
                    treatment[
                        "weight_by_r2"
                    ]
                ),
                cap_delta_quantile=(
                    treatment[
                        "cap_delta_quantile"
                    ]
                ),
            )
        )

        raw_delta = (
            projected_raw
            - RAW_SOURCE
        ).tocsr()

        raw_fractional_change = (
            row_l1_sparse(
                raw_delta
            )
            / (
                np.asarray(
                    RAW_SOURCE.sum(
                        axis=1
                    )
                ).ravel().astype(
                    np.float64
                )
                + 1e-8
            )
        )

        raw_median = float(
            np.median(
                raw_fractional_change
            )
        )

        adaptive_scale = (
            adaptive_scale_for_target(
                raw_median,
                treatment[
                    "target_median_change"
                ],
                ADAPTIVE_HARD_CAP,
            )
        )

        final_counts = (
            RAW_SOURCE
            + raw_delta.multiply(
                adaptive_scale
            )
        ).tocsr()

        realized_delta = (
            final_counts
            - RAW_SOURCE
        ).tocsr()

        realized_fractional_change = (
            row_l1_sparse(
                realized_delta
            )
            / (
                np.asarray(
                    RAW_SOURCE.sum(
                        axis=1
                    )
                ).ravel().astype(
                    np.float64
                )
                + 1e-8
            )
        )

        normalized_hvg = (
            normalize_fixed_hvgs(
                final_counts,
                HVG_MASK,
            )
        )

        pca = pca_from_normalized_hvgs(
            normalized_hvg
        )

        np.save(
            pca_path,
            pca,
        )

        metadata = {
            **treatment,
            "nominal_t": NOMINAL_T,
            "adaptive_hard_cap": (
                ADAPTIVE_HARD_CAP
            ),
            "raw_median_fractional_change": (
                raw_median
            ),
            "adaptive_scale": (
                adaptive_scale
            ),
            "realized_median_fractional_change": float(
                np.median(
                    realized_fractional_change
                )
            ),
            "realized_p90_fractional_change": float(
                np.percentile(
                    realized_fractional_change,
                    90,
                )
            ),
            "realized_p99_fractional_change": float(
                np.percentile(
                    realized_fractional_change,
                    99,
                )
            ),
        }

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
            ),
            encoding="utf-8",
        )

        del projected_raw
        del raw_delta
        del raw_fractional_change
        del final_counts
        del realized_delta
        del realized_fractional_change
        del normalized_hvg
        del pca
        gc.collect()

        print(
            "Created treatment PCA:",
            treatment_id,
            metadata,
        )

        return metadata
    return prepare_treatment_pca


# Source export lines: figure2_marker_pilot:1688
def _define_072_run_cache_path():
    def run_cache_path(
        run_id,
    ):
        return (
            CACHE_DIR
            / f"run__{run_id}.npz"
        )
    return run_cache_path


# Source export lines: figure2_marker_pilot:1697
def _define_073_load_cached_run():
    def load_cached_run(
        run_id,
    ):
        path = run_cache_path(
            run_id
        )

        if not path.exists():
            return None

        with np.load(
            path,
            allow_pickle=False,
        ) as bundle:
            return {
                "labels": bundle[
                    "labels"
                ].astype(str),
                "population": bundle[
                    "population"
                ].astype(str),
                "umap": bundle[
                    "umap"
                ].astype(
                    np.float32
                ),
            }
    return load_cached_run


# Source export lines: figure2_marker_pilot:1726
def _define_074_save_cached_run():
    def save_cached_run(
        run_id,
        *,
        labels,
        population,
        umap,
    ):
        np.savez_compressed(
            run_cache_path(
                run_id
            ),
            labels=np.asarray(
                labels
            ).astype(str),
            population=np.asarray(
                population
            ).astype(str),
            umap=np.asarray(
                umap,
                dtype=np.float32,
            ),
        )
    return save_cached_run


# Source export lines: figure2_marker_pilot:1750
def _define_075_build_modern_scanpy_graph():
    def build_modern_scanpy_graph(
        pca,
        *,
        n_neighbors,
    ):
        working = sc.AnnData(
            X=sp.csr_matrix(
                (
                    pca.shape[0],
                    1,
                ),
                dtype=np.float32,
            )
        )

        pca_working = np.array(
            pca[
                :,
                :N_PCS,
            ],
            dtype=np.float32,
            order="C",
            copy=True,
        )

        pca_working.setflags(
            write=True
        )

        working.obsm[
            "X_pca"
        ] = pca_working

        sc.pp.neighbors(
            working,
            n_neighbors=int(
                n_neighbors
            ),
            n_pcs=N_PCS,
            use_rep="X_pca",
            method="umap",
            metric="euclidean",
            random_state=(
                GRAPH_RANDOM_STATE
            ),
        )

        # Current Scanpy behavior: UMAP is computed for visualization, but no
        # legacy post-UMAP connectivity pruning is applied before Leiden.
        sc.tl.umap(
            working,
            random_state=(
                GRAPH_RANDOM_STATE
            ),
        )

        return working
    return build_modern_scanpy_graph


# Source export lines: figure2_marker_pilot:1809
def _define_076_leiden_labels():
    def leiden_labels(
        working,
        *,
        resolution,
    ):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=(
                    "In the future, the default backend "
                "for leiden"
                ),
                category=FutureWarning,
            )

            sc.tl.leiden(
                working,
                resolution=float(
                    resolution
                ),
                key_added=(
                    "_pilot_leiden"
                ),
                random_state=(
                    LEIDEN_SEED
                ),
                flavor="leidenalg",
                n_iterations=-1,
            )

        return (
            working.obs[
                "_pilot_leiden"
            ]
            .astype(str)
            .to_numpy()
            .copy()
        )
    return leiden_labels


# Source export lines: figure2_marker_pilot:1849
def _define_077_record_run():
    def record_run(
        *,
        run_id,
        method,
        baseline_id,
        treatment_id,
        n_neighbors,
        resolution,
        labels,
        umap,
    ):
        (
            metrics,
            per_population,
            cluster_audit,
            population_prediction,
            mapping,
        ) = evaluate_clustering(
            labels
        )

        bundle = {
            "run_id": run_id,
            "method": method,
            "baseline_id": baseline_id,
            "treatment_id": treatment_id,
            "n_neighbors": int(
                n_neighbors
            ),
            "resolution": float(
                resolution
            ),
            "labels": np.asarray(
                labels
            ).astype(str),
            "population": np.asarray(
                population_prediction
            ).astype(str),
            "umap": np.asarray(
                umap,
                dtype=np.float32,
            ),
            "mapping": mapping,
            "metrics": metrics,
        }

        RUN_BUNDLES[
            run_id
        ] = bundle

        row = {
            "run_id": run_id,
            "method": method,
            "baseline_id": baseline_id,
            "treatment_id": treatment_id,
            "n_neighbors": int(
                n_neighbors
            ),
            "resolution": float(
                resolution
            ),
        }

        row.update(
            metrics
        )

        GLOBAL_ROWS.append(
            row
        )

        per_population = (
            per_population.copy()
        )

        per_population[
            "run_id"
        ] = run_id

        per_population[
            "method"
        ] = method

        per_population[
            "baseline_id"
        ] = baseline_id

        per_population[
            "treatment_id"
        ] = treatment_id

        PER_POPULATION_FRAMES.append(
            per_population
        )

        cluster_audit = (
            cluster_audit.copy()
        )

        cluster_audit[
            "run_id"
        ] = run_id

        cluster_audit[
            "method"
        ] = method

        cluster_audit[
            "baseline_id"
        ] = baseline_id

        cluster_audit[
            "treatment_id"
        ] = treatment_id

        PER_CLUSTER_FRAMES.append(
            cluster_audit
        )
    return record_run


# Source export lines: figure2_marker_pilot:1969
def _define_078_run_group():
    def run_group(
        *,
        state_id,
        method,
        pca_path,
        configurations,
    ):
        """
    Build one graph and UMAP per unique neighbor count, then obtain all
    requested Leiden resolutions from that graph.
    """
        pca = np.load(
            pca_path,
            mmap_mode="r",
        )

        configurations = [
            dict(config)
            for config
            in configurations
        ]

        for n_neighbors in sorted(
            {
                int(
                    config[
                        "n_neighbors"
                    ]
                )
                for config
                in configurations
            }
        ):
            group_configs = [
                config
                for config
                in configurations
                if int(
                    config[
                        "n_neighbors"
                    ]
                ) == n_neighbors
            ]

            cached = {
                config[
                    "run_id"
                ]: load_cached_run(
                    config[
                        "run_id"
                    ]
                )
                for config
                in group_configs
            }

            if all(
                value is not None
                for value
                in cached.values()
            ):
                print(
                    "Using cached run group:",
                    state_id,
                    "neighbors=",
                    n_neighbors,
                )

                for config in group_configs:
                    data = cached[
                        config[
                            "run_id"
                        ]
                    ]

                    record_run(
                        run_id=(
                            config[
                                "run_id"
                            ]
                        ),
                        method=method,
                        baseline_id=(
                            config[
                                "baseline_id"
                            ]
                        ),
                        treatment_id=(
                            config[
                                "treatment_id"
                            ]
                        ),
                        n_neighbors=(
                            n_neighbors
                        ),
                        resolution=(
                            config[
                                "resolution"
                            ]
                        ),
                        labels=data[
                            "labels"
                        ],
                        umap=data[
                            "umap"
                        ],
                    )

                continue

            print(
                "Building modern Scanpy graph:",
                state_id,
                "neighbors=",
                n_neighbors,
            )

            working = (
                build_modern_scanpy_graph(
                    pca,
                    n_neighbors=(
                        n_neighbors
                    ),
                )
            )

            shared_umap = np.asarray(
                working.obsm[
                    "X_umap"
                ],
                dtype=np.float32,
            ).copy()

            for config in group_configs:
                labels = leiden_labels(
                    working,
                    resolution=(
                        config[
                            "resolution"
                        ]
                    ),
                )

                (
                    _,
                    _,
                    _,
                    population_prediction,
                    _,
                ) = evaluate_clustering(
                    labels
                )

                save_cached_run(
                    config[
                        "run_id"
                    ],
                    labels=labels,
                    population=(
                        population_prediction
                    ),
                    umap=shared_umap,
                )

                record_run(
                    run_id=(
                        config[
                            "run_id"
                        ]
                    ),
                    method=method,
                    baseline_id=(
                        config[
                            "baseline_id"
                        ]
                    ),
                    treatment_id=(
                        config[
                            "treatment_id"
                        ]
                    ),
                    n_neighbors=(
                        n_neighbors
                    ),
                    resolution=(
                        config[
                            "resolution"
                        ]
                    ),
                    labels=labels,
                    umap=shared_umap,
                )

            del working
            gc.collect()

        del pca
        gc.collect()
    return run_group


# Source export lines: figure2_marker_pilot:3047
def _define_079_marker_role_label():
    def marker_role_label(
        gene,
        old_markers,
        new_markers,
    ):
        in_old = gene in old_markers
        in_new = gene in new_markers

        if in_old and in_new:
            return "shared"

        if in_old:
            return "original"

        return "new"
    return marker_role_label


# Source export lines: figure2_marker_pilot:3064
def _define_080_plot_transition_marker_dotplot():
    def plot_transition_marker_dotplot(
        old_type,
        new_type,
    ):
        old_markers = (
            present_markers_by_population.get(
                old_type,
                [],
            )
        )

        new_markers = (
            present_markers_by_population.get(
                new_type,
                [],
            )
        )

        genes = list(
            dict.fromkeys(
                old_markers
                + new_markers
            )
        )

        if len(genes) < 2:
            return None

        columns = [
            marker_to_column[
                gene
            ]
            for gene in genes
        ]

        original_reference = (
            boundary_cells[
                "reference_concordant_robust"
            ]
            & (
                boundary_cells[
                    "baseline_population"
                ] == old_type
            )
        ).to_numpy()

        new_reference = (
            boundary_cells[
                "reference_concordant_robust"
            ]
            & (
                boundary_cells[
                    "baseline_population"
                ] == new_type
            )
        ).to_numpy()

        boundary_group = (
            boundary_cells[
                "boundary_supported"
            ]
            & (
                boundary_cells[
                    "baseline_population"
                ] == old_type
            )
            & (
                boundary_cells[
                    "splicecluster_population"
                ] == new_type
            )
        ).to_numpy()

        groups = [
            (
                f"Robust {old_type}",
                original_reference,
            ),
            (
                "Boundary reassigned",
                boundary_group,
            ),
            (
                f"Robust {new_type}",
                new_reference,
            ),
        ]

        group_sizes = [
            int(
                mask.sum()
            )
            for _, mask in groups
        ]

        if (
            group_sizes[0]
            < MIN_ROBUST_REFERENCE_CELLS
            or group_sizes[1]
            < MIN_BOUNDARY_CELLS_PER_TRANSITION
            or group_sizes[2]
            < MIN_ROBUST_REFERENCE_CELLS
        ):
            return None

        mean_z = np.vstack(
            [
                marker_z[
                    mask
                ][
                    :,
                    columns
                ].mean(
                    axis=0
                )
                for _, mask in groups
            ]
        )

        fraction_expressed = np.vstack(
            [
                marker_expressed[
                    mask
                ][
                    :,
                    columns
                ].mean(
                    axis=0
                )
                for _, mask in groups
            ]
        )

        roles = [
            marker_role_label(
                gene,
                old_markers,
                new_markers,
            )
            for gene in genes
        ]

        gene_labels = [
            (
                f"{gene}\n"
            f"({role})"
            )
            for gene, role
            in zip(
                genes,
                roles,
            )
        ]

        figure_width = max(
            8,
            0.55
            * len(
                genes
            )
            + 3.5,
        )

        figure, axis = plt.subplots(
            figsize=(
                figure_width,
                4.6,
            )
        )

        x_positions = np.tile(
            np.arange(
                len(
                    genes
                )
            ),
            len(
                groups
            ),
        )

        y_positions = np.repeat(
            np.arange(
                len(
                    groups
                )
            ),
            len(
                genes
            ),
        )

        dot_sizes = (
            25
            + 330
            * fraction_expressed.ravel()
        )

        scatter = axis.scatter(
            x_positions,
            y_positions,
            s=dot_sizes,
            c=mean_z.ravel(),
            cmap="coolwarm",
            vmin=-1.5,
            vmax=1.5,
            edgecolors="black",
            linewidths=0.25,
        )

        axis.set_xticks(
            np.arange(
                len(
                    genes
                )
            )
        )

        axis.set_xticklabels(
            gene_labels,
            rotation=45,
            ha="right",
        )

        axis.set_yticks(
            np.arange(
                len(
                    groups
                )
            )
        )

        axis.set_yticklabels(
            [
                f"{label} (n={size})"
                for (
                    label,
                    _
                ), size
                in zip(
                    groups,
                    group_sizes,
                )
            ]
        )

        axis.invert_yaxis()

        axis.set_title(
            (
                f"Boundary-cell marker comparison\n"
            f"{old_type} → {new_type}"
            )
        )

        axis.set_xlabel(
            "Marker genes and marker role"
        )

        axis.set_ylabel(
            "Cell group"
        )

        colorbar = figure.colorbar(
            scatter,
            ax=axis,
            pad=0.02,
        )

        colorbar.set_label(
            "Mean gene z-score"
        )

        size_handles = []

        for fraction in [
            0.25,
            0.50,
            0.75,
            1.00,
        ]:
            size_handles.append(
                axis.scatter(
                    [],
                    [],
                    s=(
                        25
                        + 330
                        * fraction
                    ),
                    facecolor="white",
                    edgecolor="black",
                    linewidth=0.5,
                    label=(
                        f"{fraction:.0%}"
                    ),
                )
            )

        axis.legend(
            handles=size_handles,
            title=(
                "Cells expressing gene"
            ),
            frameon=False,
            loc="center left",
            bbox_to_anchor=(
                1.12,
                0.5,
            ),
        )

        axis.spines[
            "top"
        ].set_visible(
            False
        )

        axis.spines[
            "right"
        ].set_visible(
            False
        )

        figure.tight_layout()

        summary_rows = []

        for group_index, (
            group_label,
            _
        ) in enumerate(
            groups
        ):
            for gene_index, gene in enumerate(
                genes
            ):
                summary_rows.append(
                    {
                        "original_type": (
                            old_type
                        ),
                        "new_type": (
                            new_type
                        ),
                        "group": (
                            group_label
                        ),
                        "group_n": (
                            group_sizes[
                                group_index
                            ]
                        ),
                        "gene": gene,
                        "marker_role": (
                            roles[
                                gene_index
                            ]
                        ),
                        "mean_z": float(
                            mean_z[
                                group_index,
                                gene_index,
                            ]
                        ),
                        "fraction_expressed": float(
                            fraction_expressed[
                                group_index,
                                gene_index,
                            ]
                        ),
                    }
                )

        return (
            figure,
            pd.DataFrame(
                summary_rows
            ),
        )
    return plot_transition_marker_dotplot


# Source export lines: figure2_marker_pilot:3823
def _define_081_population_metric_plot():
    def population_metric_plot(
        baseline_id,
        treatment_id,
    ):
        base_run = baseline_run_id(
            baseline_id
        )

        splice_run = projected_run_id(
            baseline_id,
            treatment_id,
        )

        baseline_table = (
            PER_POPULATION_METRICS[
                PER_POPULATION_METRICS[
                    "run_id"
                ] == base_run
            ]
            .set_index(
                "cell_type"
            )
        )

        splice_table = (
            PER_POPULATION_METRICS[
                PER_POPULATION_METRICS[
                    "run_id"
                ] == splice_run
            ]
            .set_index(
                "cell_type"
            )
        )

        observed = set(
            baseline_table.index
        ) | set(
            splice_table.index
        )

        order = [
            population
            for population
            in POPULATION_ORDER
            if population in observed
            and population
            not in AMBIGUOUS_POPULATIONS
        ]

        for population in sorted(
            observed
        ):
            if (
                population
                not in order
                and population
                not in AMBIGUOUS_POPULATIONS
            ):
                order.append(
                    population
                )

        plot_order = order[
            ::-1
        ]

        y = np.arange(
            len(
                plot_order
            )
        )

        height = 0.36

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(
                14,
                max(
                    6,
                    0.48
                    * len(
                        plot_order
                    ),
                ),
            ),
            sharey=True,
        )

        for axis, metric, title in [
            (
                axes[0],
                "purity",
                "Population purity",
            ),
            (
                axes[1],
                "one_vs_rest_ari",
                "One-vs-rest ARI",
            ),
        ]:
            for row_index, population in enumerate(
                plot_order
            ):
                color = POPULATION_COLORS.get(
                    population,
                    "#808080",
                )

                baseline_value = float(
                    baseline_table.loc[
                        population,
                        metric,
                    ]
                )

                splice_value = float(
                    splice_table.loc[
                        population,
                        metric,
                    ]
                )

                axis.barh(
                    y[
                        row_index
                    ]
                    - height / 2,
                    baseline_value,
                    height=height,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=1.6,
                    label=(
                        "Baseline"
                        if row_index == 0
                        else None
                    ),
                )

                axis.barh(
                    y[
                        row_index
                    ]
                    + height / 2,
                    splice_value,
                    height=height,
                    color=color,
                    alpha=0.85,
                    label=(
                        "SpliceCluster"
                        if row_index == 0
                        else None
                    ),
                )

            axis.set_xlim(
                0,
                1,
            )

            axis.set_xlabel(
                title
            )

            axis.spines[
                "top"
            ].set_visible(
                False
            )

            axis.spines[
                "right"
            ].set_visible(
                False
            )

        axes[0].set_yticks(
            y
        )

        axes[0].set_yticklabels(
            plot_order
        )

        axes[1].legend(
            frameon=False,
            loc="lower right",
        )

        figure.suptitle(
            (
                f"{baseline_id}: baseline versus {treatment_id}\n"
            "External-reference population metrics"
            ),
            fontsize=13,
        )

        figure.tight_layout(
            rect=[
                0,
                0,
                1,
                0.94,
            ]
        )

        stem = (
            f"population_metrics__"
        f"{baseline_id}__"
        f"{treatment_id}"
        )

        figure.savefig(
            PLOT_DIR
            / f"{stem}.pdf",
            bbox_inches="tight",
        )

        figure.savefig(
            PLOT_DIR
            / f"{stem}.png",
            dpi=500,
            bbox_inches="tight",
        )

        plt.show()
    return population_metric_plot


# Source export lines: figure2_marker_pilot:4092
def _define_082_cluster_purity_panel():
    def cluster_purity_panel(
        baseline_id,
        treatment_id,
    ):
        runs = [
            (
                "Baseline",
                baseline_run_id(
                    baseline_id
                ),
            ),
            (
                "SpliceCluster",
                projected_run_id(
                    baseline_id,
                    treatment_id,
                ),
            ),
        ]

        figure, axes = plt.subplots(
            2,
            1,
            figsize=(
                14,
                8.5,
            ),
        )

        for axis, (
            title,
            run_id,
        ) in zip(
            axes,
            runs,
        ):
            table = PER_CLUSTER_METRICS[
                PER_CLUSTER_METRICS[
                    "run_id"
                ] == run_id
            ].copy()

            table[
                "_cluster_numeric"
            ] = pd.to_numeric(
                table[
                    "cluster"
                ],
                errors="coerce",
            )

            table = table.sort_values(
                [
                    "_cluster_numeric",
                    "cluster",
                ]
            ).reset_index(
                drop=True
            )

            colors = [
                POPULATION_COLORS.get(
                    population,
                    "#808080",
                )
                for population
                in table[
                    "assigned_population"
                ]
            ]

            positions = np.arange(
                table.shape[0]
            )

            axis.bar(
                positions,
                table[
                    "cluster_purity"
                ],
                color=colors,
            )

            axis.set_xticks(
                positions
            )

            axis.set_xticklabels(
                table[
                    "cluster"
                ],
                rotation=90,
            )

            axis.set_ylim(
                0,
                1,
            )

            axis.set_ylabel(
                "Cluster purity"
            )

            axis.set_title(
                f"{title}: cluster-level purity"
            )

            axis.spines[
                "top"
            ].set_visible(
                False
            )

            axis.spines[
                "right"
            ].set_visible(
                False
            )

        legend_populations = [
            population
            for population
            in POPULATION_ORDER
            if population
            in set(
                PER_CLUSTER_METRICS[
                    "assigned_population"
                ]
            )
        ]

        handles = [
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="",
                markersize=8,
                markerfacecolor=(
                    POPULATION_COLORS[
                        population
                    ]
                ),
                markeredgecolor="none",
                label=population,
            )
            for population
            in legend_populations
        ]

        figure.legend(
            handles=handles,
            frameon=False,
            loc="center left",
            bbox_to_anchor=(
                0.995,
                0.5,
            ),
        )

        axes[-1].set_xlabel(
            "Leiden cluster"
        )

        figure.suptitle(
            (
                f"{baseline_id}: baseline versus "
            f"{treatment_id}"
            ),
            fontsize=13,
        )

        figure.tight_layout(
            rect=[
                0,
                0,
                0.86,
                0.95,
            ]
        )

        stem = (
            f"cluster_purity__"
        f"{baseline_id}__"
        f"{treatment_id}"
        )

        figure.savefig(
            PLOT_DIR
            / f"{stem}.pdf",
            bbox_inches="tight",
        )

        figure.savefig(
            PLOT_DIR
            / f"{stem}.png",
            dpi=500,
            bbox_inches="tight",
        )

        plt.show()
    return cluster_purity_panel


# Source export lines: figure2_marker_pilot:4305
def _define_083_draw_population_umap():
    def draw_population_umap(
        axis,
        coordinates,
        populations,
        *,
        title,
        point_size=2.5,
        alpha=0.75,
        add_population_labels=True,
    ):
        coordinates = np.asarray(
            coordinates,
            dtype=float,
        )

        populations = np.asarray(
            populations
        ).astype(str)

        observed = [
            population
            for population
            in POPULATION_ORDER
            if np.any(
                populations
                == population
            )
        ]

        for population in observed:
            selected = (
                populations
                == population
            )

            axis.scatter(
                coordinates[
                    selected,
                    0,
                ],
                coordinates[
                    selected,
                    1,
                ],
                s=point_size,
                alpha=alpha,
                linewidths=0,
                rasterized=True,
                color=POPULATION_COLORS[
                    population
                ],
            )

            if add_population_labels:
                center = np.median(
                    coordinates[
                        selected
                    ],
                    axis=0,
                )

                text = axis.text(
                    center[0],
                    center[1],
                    population,
                    fontsize=7,
                    ha="center",
                    va="center",
                    color="black",
                )

                text.set_path_effects(
                    [
                        path_effects.Stroke(
                            linewidth=2.2,
                            foreground="white",
                        ),
                        path_effects.Normal(),
                    ]
                )

        axis.set_title(
            title
        )

        axis.set_xticks([])
        axis.set_yticks([])

        for spine in axis.spines.values():
            spine.set_visible(
                False
            )

        axis.set_aspect(
            "equal",
            adjustable="datalim",
        )
    return draw_population_umap


# Source export lines: figure2_marker_pilot:4404
def _define_084_paired_population_umap():
    def paired_population_umap(
        baseline_id,
        treatment_id,
    ):
        baseline_bundle = RUN_BUNDLES[
            baseline_run_id(
                baseline_id
            )
        ]

        splice_bundle = RUN_BUNDLES[
            projected_run_id(
                baseline_id,
                treatment_id,
            )
        ]

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(
                13,
                5.8,
            ),
        )

        draw_population_umap(
            axes[0],
            baseline_bundle[
                "umap"
            ],
            baseline_bundle[
                "population"
            ],
            title=(
                f"Baseline\n{baseline_id}"
            ),
        )

        draw_population_umap(
            axes[1],
            splice_bundle[
                "umap"
            ],
            splice_bundle[
                "population"
            ],
            title=(
                f"SpliceCluster\n"
            f"{treatment_id}"
            ),
        )

        observed = set(
            baseline_bundle[
                "population"
            ]
        ) | set(
            splice_bundle[
                "population"
            ]
        )

        legend_order = [
            population
            for population
            in POPULATION_ORDER
            if population
            in observed
        ]

        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                markersize=7,
                markerfacecolor=(
                    POPULATION_COLORS[
                        population
                    ]
                ),
                markeredgecolor="none",
                label=population,
            )
            for population
            in legend_order
        ]

        figure.legend(
            handles=handles,
            frameon=False,
            loc="center left",
            bbox_to_anchor=(
                0.99,
                0.5,
            ),
        )

        figure.suptitle(
            (
                "Majority-mapped biological populations\n"
            "Identical population colors across baseline "
            "and SpliceCluster"
            ),
            fontsize=13,
        )

        figure.tight_layout(
            rect=[
                0,
                0,
                0.83,
                0.91,
            ]
        )

        stem = (
            f"paired_umap__"
        f"{baseline_id}__"
        f"{treatment_id}"
        )

        figure.savefig(
            PLOT_DIR
            / f"{stem}.pdf",
            bbox_inches="tight",
        )

        figure.savefig(
            PLOT_DIR
            / f"{stem}.png",
            dpi=500,
            bbox_inches="tight",
        )

        plt.show()
    return paired_population_umap


# Source export lines: figure2_alternatives:118, figure2_search:149, assembled_figure2:952
def _define_085_supports_argument():
    def supports_argument(function, name):
        return name in inspect.signature(function).parameters
    return supports_argument


# Source export lines: figure2_alternatives:153, figure2_search:184, figure2_replot:111, assembled_replot:145, assembled_figure2:987, assembled_figure2:2320
def _define_086_natural_key():
    def natural_key(value):
        return [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', str(value))]
    return natural_key


# Source export lines: figure2_alternatives:157, figure2_search:188, assembled_figure2:991
def _define_087_digest_json():
    def digest_json(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()
    return digest_json


# Source export lines: figure2_alternatives:161, figure2_search:192, figure2_replot:114, assembled_replot:148, assembled_figure2:995, assembled_figure2:2323
def _define_088_write_json():
    def write_json(path, value):
        path = Path(path)
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
        temporary.replace(path)
    return write_json


# Source export lines: figure2_alternatives:168, figure2_search:199, assembled_figure2:1002
def _define_089_csr32():
    def csr32(matrix, copy=False):
        if sp.issparse(matrix):
            return sp.csr_matrix(matrix, dtype=np.float32, copy=copy)
        return sp.csr_matrix(np.asarray(matrix, dtype=np.float32), copy=copy)
    return csr32


# Source export lines: figure2_alternatives:174, figure2_search:205, assembled_figure2:1008
def _define_090_row_l1():
    def row_l1(matrix):
        matrix = matrix.tocsr()
        out = np.zeros(matrix.shape[0], dtype=np.float64)
        for i in range(matrix.shape[0]):
            out[i] = np.abs(matrix.data[matrix.indptr[i]:matrix.indptr[i+1]]).sum(dtype=np.float64)
        return out
    return row_l1


# Source export lines: figure2_alternatives:182, figure2_search:213, assembled_figure2:1016
def _define_091_graph_digest():
    def graph_digest(matrix):
        matrix = matrix.tocsr()
        h = hashlib.sha256()
        for a in (np.asarray(matrix.shape), matrix.indptr, matrix.indices, matrix.data):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()
    return graph_digest


# Source export lines: figure2_alternatives:190, figure2_search:221, assembled_figure2:1024
def _define_092_normalize_fixed_hvgs():
    def normalize_fixed_hvgs(counts, mask):
        library = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
        scale = np.divide(TARGET_SUM, library, out=np.zeros_like(library), where=library > 0)
        result = counts[:, mask].multiply(scale[:, None]).tocsr().astype(np.float32)
        np.log1p(result.data, out=result.data)
        return result
    return normalize_fixed_hvgs


# Source export lines: figure2_alternatives:262
def _define_093_evaluate_labels():
    def evaluate_labels(labels, reference=REFERENCE, known=KNOWN):
        labels = np.asarray(labels, dtype=str)
        reference = np.asarray(reference, dtype=str)
        known = np.asarray(known, dtype=bool)
        if labels.shape != reference.shape or known.shape != labels.shape:
            raise ValueError('Label/reference shape mismatch.')
        y, z = reference[known], labels[known]
        if len(y) < 2:
            raise ValueError('Not enough reference labels to evaluate.')
        populations = sorted(np.unique(y).tolist())
        clusters = sorted(np.unique(labels).tolist(), key=natural_key)
        mapping, rows = {}, []
        for c in clusters:
            member = labels == c
            n_all, n_known = int(member.sum()), int((member & known).sum())
            counts = pd.Series(reference[member & known]).value_counts()
            if n_known:
                # Stable tie rule: count descending, then population name.
                ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                p, n_majority = str(ordered[0][0]), int(ordered[0][1])
                purity = n_majority / n_known
                binary_ari = adjusted_rand_score(y == p, z == c)
                recall = n_majority / int((y == p).sum())
            else:
                p, n_majority, purity, binary_ari, recall = 'Unknown', 0, np.nan, np.nan, np.nan
            mapping[c] = p
            rows.append(dict(cluster=c, majority_label=p, n_cells=n_all, n_known=n_known,
                known_fraction=n_known/n_all, majority_count=n_majority,
                cluster_purity=purity, purity_all_cells=n_majority/n_all,
                cluster_ari_1vr=binary_ari, majority_label_recall=recall))
        cluster_table = pd.DataFrame(rows)
        predicted = np.array([mapping[c] for c in labels], dtype=str)
        population_rows, representative_rows = [], []
        for p in populations:
            truth = y == p
            call = predicted[known] == p
            tp = int((truth & call).sum())
            precision = tp / int(call.sum()) if call.any() else 0.0
            recall = tp / int(truth.sum())
            population_rows.append(dict(cell_type=p, support=int(truth.sum()),
                purity=precision, recall=recall,
                ari_1vr=adjusted_rand_score(truth, call), n_predicted=int(call.sum())))
            candidates = cluster_table.loc[cluster_table.majority_label.eq(p)].copy()
            if candidates.empty:
                representative_rows.append(dict(cell_type=p, cluster=None,
                    cluster_purity=np.nan, cluster_ari_1vr=np.nan, n_cells=0,
                    n_known=0, majority_count=0, majority_label_recall=np.nan))
            else:
                best = candidates.sort_values(['cluster_ari_1vr', 'majority_count'],
                    ascending=[False, False], kind='stable').iloc[0]
                representative_rows.append(dict(cell_type=p, **{k: best[k] for k in
                    ['cluster', 'cluster_purity', 'cluster_ari_1vr', 'n_cells',
                     'n_known', 'majority_count', 'majority_label_recall']}))
        population_table = pd.DataFrame(population_rows)
        representative_table = pd.DataFrame(representative_rows)
        focus = population_table.loc[population_table.cell_type.isin(FIGURE_TYPES)]
        tcells = population_table.loc[population_table.cell_type.isin(TCELL_TYPES)]
        global_metrics = dict(global_ari=adjusted_rand_score(y, z),
            global_nmi=normalized_mutual_info_score(y, z),
            weighted_purity=cluster_table.majority_count.sum()/len(y),
            n_clusters=len(clusters), min_cluster_size=int(cluster_table.n_cells.min()),
            macro_population_ari=float(population_table.ari_1vr.mean()),
            focus_ari=float(focus.ari_1vr.mean()) if len(focus) else np.nan,
            tcell_ari=float(tcells.ari_1vr.mean()) if len(tcells) else np.nan)
        return global_metrics, cluster_table, population_table, representative_table, mapping
    return evaluate_labels


# Source export lines: figure2_alternatives:329, figure2_search:416, assembled_figure2:1219
def _define_094_save_run_metrics():
    def save_run_metrics(run_id, labels, run_meta):
        m, clusters, populations, representatives, mapping = evaluate_labels(labels)
        for name, frame in [('clusters', clusters), ('populations', populations),
                            ('representatives', representatives)]:
            frame.to_csv(TABLE_DIR / f'{run_id}__{name}.csv', index=False)
        return dict(run_id=run_id, **run_meta, **m)
    return save_run_metrics


# Source export lines: figure2_alternatives:337
def _define_095_select_hvgs():
    def select_hvgs(profile):
        cache = CACHE_DIR / f'hvgs__{profile}.npy'
        if USE_CACHE and cache.exists():
            return np.load(cache).astype(bool)
        work = ad.AnnData(X=RAW_SOURCE.copy())
        work.var_names = adata.var_names.copy()
        if profile == 'historical_log':
            sc.pp.normalize_total(work, target_sum=TARGET_SUM)
            sc.pp.log1p(work)
        elif profile != 'counts':
            raise ValueError(profile)
        sc.pp.highly_variable_genes(work, flavor='seurat_v3',
            n_top_genes=min(N_HVGS, adata.n_vars), check_values=(profile == 'counts'))
        mask = work.var['highly_variable'].to_numpy(dtype=bool)
        if mask.sum() < 3:
            raise RuntimeError('Too few HVGs were selected.')
        np.save(cache, mask)
        pd.DataFrame({'gene': adata.var_names[mask]}).to_csv(
            TABLE_DIR / f'baseline_HVGs__{profile}.csv', index=False)
        del work
        gc.collect()
        return mask
    return select_hvgs


# Source export lines: figure2_alternatives:361, figure2_search:449, assembled_figure2:1252
def _define_096_pca_from_counts():
    def pca_from_counts(counts, mask):
        normalized = normalize_fixed_hvgs(counts, mask)
        # Match July's scaled dense float64 calculations, limited to selected genes.
        dense = normalized.toarray().astype(np.float64, copy=False)
        del normalized
        work = ad.AnnData(X=dense)
        sc.pp.scale(work, max_value=SCALE_MAX)
        n_components = min(N_PCS, work.n_vars-1, work.n_obs-1)
        sc.pp.pca(work, n_comps=n_components, svd_solver='arpack', random_state=SEED)
        pca = np.asarray(work.obsm['X_pca'], dtype=np.float32).copy()
        if not np.isfinite(pca).all():
            raise ValueError('PCA contains nonfinite coordinates.')
        del work, dense
        gc.collect()
        return pca
    return pca_from_counts


# Source export lines: figure2_alternatives:378, figure2_search:466, assembled_figure2:1269
def _define_097_clipped_kinetic_delta():
    def clipped_kinetic_delta():
        beta = pd.to_numeric(adata.var['fit_beta'], errors='coerce').to_numpy(dtype=np.float32)
        gamma = pd.to_numeric(adata.var['fit_gamma'], errors='coerce').to_numpy(dtype=np.float32)
        valid = np.isfinite(beta) & np.isfinite(gamma) & (beta >= 0) & (gamma >= 0)
        beta = np.where(valid, beta, 0.0)
        gamma = np.where(valid, gamma, 0.0)
        quality_source = 'unit_weights'
        quality = np.ones(adata.n_vars, dtype=np.float32)
        if WEIGHT_BY_R2:
            quality_source = next((k for k in ['fit_r2', 'velocity_r2'] if k in adata.var), None)
            if quality_source is None:
                # Match the July pilot when optional fit-quality annotations are absent.
                quality_source = 'unit_weights_no_r2_available'
            else:
                quality = pd.to_numeric(adata.var[quality_source], errors='coerce').to_numpy(dtype=np.float32)
                quality = np.nan_to_num(quality, nan=0.0, posinf=0.0, neginf=0.0)
                quality = np.clip(quality, 0.0, 1.0)
        delta = (U.multiply(beta*quality) - S.multiply(gamma*quality)).tocsc()
        delta.sum_duplicates()
        delta.eliminate_zeros()
        if not 0.5 < CAP_DELTA_QUANTILE < 1:
            raise ValueError('CAP_DELTA_QUANTILE must be between 0.5 and 1.')
        for gene in range(delta.shape[1]):
            lo, hi = delta.indptr[gene:gene+2]
            if hi > lo:
                values = delta.data[lo:hi]
                cap = np.quantile(np.abs(values), CAP_DELTA_QUANTILE)
                np.clip(values, -cap, cap, out=values)
        info = dict(finite_kinetic_genes=int(valid.sum()),
                    nonzero_quality_genes=int((quality > 0).sum()), quality_source=quality_source,
                    cap_nonzero_absolute_quantile=CAP_DELTA_QUANTILE)
        return delta.tocsr(), info
    return clipped_kinetic_delta


# Source export lines: figure2_alternatives:412, figure2_search:500, assembled_figure2:1303
def _define_098_project_counts():
    def project_counts(treatment, kinetic_delta):
        t, target = float(treatment['t']), float(treatment['target'])
        if t < 0 or not 0 < target <= LEGACY_ADAPTIVE_HARD_CAP:
            raise ValueError('Use nonnegative t and 0 < target <= adaptive hard-cap parameter.')
        if t == 0:
            return RAW_SOURCE, dict(**treatment, adaptive_scale=0.0, realized_median=0.0,
                                    realized_p90=0.0, realized_p99=0.0, realized_max=0.0)
        proposed = (S + kinetic_delta.multiply(t)).tocsr()
        np.maximum(proposed.data, 0.0, out=proposed.data)
        proposed.eliminate_zeros()
        if TOTAL_MODE == 'S_plus_U':
            proposed = (proposed + U).tocsr()
        elif TOTAL_MODE != 'S_only':
            raise ValueError('TOTAL_MODE must be S_only or S_plus_U.')
        displacement = (proposed - RAW_SOURCE).tocsr()
        denominator = np.asarray(RAW_SOURCE.sum(axis=1)).ravel().astype(np.float64) + 1e-8
        fractional = row_l1(displacement) / denominator
        raw_median = float(np.median(fractional))
        if raw_median <= 1e-12:
            alpha = 1.0
        else:
            alpha = min(1.0, max(0.0, target/raw_median))
            alpha = max(alpha, target/max(raw_median, LEGACY_ADAPTIVE_HARD_CAP))
        if not 0 <= alpha <= 1:
            raise RuntimeError(f'Invalid adaptive scale: {alpha}')
        final = (RAW_SOURCE + displacement.multiply(alpha)).tocsr()
        np.maximum(final.data, 0.0, out=final.data)
        final.eliminate_zeros()
        realized = row_l1((final - RAW_SOURCE).tocsr()) / denominator
        info = dict(**treatment, adaptive_scale=float(alpha), raw_median=raw_median,
                    realized_median=float(np.median(realized)),
                    realized_p90=float(np.quantile(realized, .9)),
                    realized_p99=float(np.quantile(realized, .99)),
                    realized_max=float(realized.max()), total_mode=TOTAL_MODE)
        if not np.isfinite(final.data).all():
            raise ValueError('Projected counts contain nonfinite values.')
        return final, info
    return project_counts


# Source export lines: figure2_alternatives:451, figure2_search:539, assembled_figure2:1342
def _define_099_representation_path():
    def representation_path(profile, treatment_id):
        return CACHE_DIR / f'pca__{profile}__{treatment_id}.npy'
    return representation_path


# Source export lines: figure2_alternatives:455
def _define_100_prepare_representations():
    def prepare_representations():
        masks = {p: select_hvgs(p) for p in sorted({f['hvg'] for f in FAMILIES})}
        for p, mask in masks.items():
            path = representation_path(p, 'baseline')
            if not (USE_CACHE and path.exists()):
                np.save(path, pca_from_counts(RAW_SOURCE, mask))
        incomplete = [t for t in TREATMENTS if not (USE_CACHE
            and all(representation_path(p, t['id']).exists() for p in masks)
            and (TABLE_DIR / f'projection__{t["id"]}.json').exists())]
        if incomplete:
            kinetic, kinetic_info = clipped_kinetic_delta()
            write_json(TABLE_DIR / 'kinetic_parameters.json', kinetic_info)
            print('Kinetic weighting:', kinetic_info['quality_source'], flush=True)
            for treatment in incomplete:
                projected, info = project_counts(treatment, kinetic)
                for p, mask in masks.items():
                    path = representation_path(p, treatment['id'])
                    if not (USE_CACHE and path.exists()):
                        np.save(path, pca_from_counts(projected, mask))
                write_json(TABLE_DIR / f'projection__{treatment["id"]}.json', info)
                print('Projection ready:', treatment['id'], '| median change:',
                      f'{info["realized_median"]:.4f}', flush=True)
                del projected
                gc.collect()
            del kinetic
            gc.collect()
        return masks
    return prepare_representations


# Source export lines: figure2_alternatives:484, figure2_search:579, assembled_figure2:1382
def _define_101_graph_key():
    def graph_key(profile, treatment_id, n_neighbors):
        return f'{profile}__{treatment_id}__nn{n_neighbors}'
    return graph_key


# Source export lines: figure2_alternatives:488, figure2_search:583, assembled_figure2:1386
def _define_102_make_graph_object():
    def make_graph_object(pca, graph=None, distances=None, neighbors_info=None):
        work = ad.AnnData(X=sp.csr_matrix((pca.shape[0], 1), dtype=np.float32))
        work.obs_names = adata.obs_names.copy()
        work.obsm['X_pca'] = np.array(pca, dtype=np.float32, order='C', copy=True)
        if graph is not None:
            work.obsp['connectivities'] = graph.copy()
            work.obsp['distances'] = distances.copy()
            work.uns['neighbors'] = copy.deepcopy(neighbors_info)
        return work
    return make_graph_object


# Source export lines: figure2_alternatives:499, figure2_search:594, assembled_figure2:1397
def _define_103_neighbors_compatible():
    def neighbors_compatible(work, n_neighbors, n_pcs):
        kwargs = dict(n_neighbors=int(n_neighbors), n_pcs=int(n_pcs),
                      use_rep='X_pca', method='umap', metric='euclidean', random_state=SEED)
        if supports_argument(sc.pp.neighbors, 'transformer'):
            kwargs['transformer'] = NEIGHBOR_TRANSFORMER
        elif NEIGHBOR_TRANSFORMER is not None:
            raise ValueError('This Scanpy version uses its built-in neighbor backend. '
                         'Keep NEIGHBOR_TRANSFORMER=None in the configuration cell.')
        sc.pp.neighbors(work, **kwargs)
    return neighbors_compatible


# Source export lines: figure2_alternatives:510
def _define_104_get_graph():
    def get_graph(profile, treatment_id, n_neighbors):
        key = graph_key(profile, treatment_id, n_neighbors)
        prefix = CACHE_DIR / f'graph__{key}'
        connect_path = prefix.with_name(prefix.name + '__connectivities.npz')
        distance_path = prefix.with_name(prefix.name + '__distances.npz')
        meta_path = prefix.with_suffix('.json')
        if USE_CACHE and all(p.exists() for p in [connect_path, distance_path, meta_path]):
            return (sp.load_npz(connect_path).tocsr(), sp.load_npz(distance_path).tocsr(),
                    json.loads(meta_path.read_text()))
        pca = np.load(representation_path(profile, treatment_id))
        work = make_graph_object(pca)
        neighbors_compatible(work, n_neighbors, pca.shape[1])
        graph = work.obsp['connectivities'].tocsr(copy=True)
        distances = work.obsp['distances'].tocsr(copy=True)
        if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
            raise ValueError('Invalid neighbor graph weights.')
        difference = (graph - graph.T).tocsr()
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-6:
            raise ValueError('Expected a symmetric UMAP connectivity graph.')
        info = dict(key=key, neighbors=work.uns['neighbors'],
                    original_digest=graph_digest(graph), stored_entries=int(graph.nnz),
                    positive_entries=int(np.count_nonzero(graph.data)))
        sp.save_npz(connect_path, graph)
        sp.save_npz(distance_path, distances)
        write_json(meta_path, info)
        del work, pca
        gc.collect()
        print('Graph ready:', key, flush=True)
        return graph, distances, info
    return get_graph


# Source export lines: figure2_alternatives:541, figure2_search:638, assembled_figure2:1441
def _define_105_effective_graph():
    def effective_graph(original, family):
        graph = original.copy()
        if family['graph'] == 'legacy_pruned':
            epochs = UMAP_EPOCHS or (500 if graph.shape[0] <= 10000 else 200)
            if graph.data.size:
                cutoff = float(graph.data.max()) / epochs
                graph.data[graph.data < cutoff] = 0.0
            # Historical buffer parity: retain explicit zero entries.
        elif family['graph'] != 'protected':
            raise ValueError(family['graph'])
        return graph
    return effective_graph


# Source export lines: figure2_alternatives:554
def _define_106_get_labels():
    def get_labels(graph, family, resolution, seed, run_id):
        path = CACHE_DIR / f'labels__{run_id}.npy'
        if USE_CACHE and path.exists():
            labels = np.load(path, allow_pickle=False)
            if labels.shape != (adata.n_obs,):
                raise ValueError(f'Cached labels have the wrong shape: {run_id}')
            return labels
        if family['flavor'] == 'igraph' and not supports_argument(sc.tl.leiden, 'flavor'):
            labels = native_igraph_labels(graph, resolution, seed, family['iterations'])
        else:
            work = ad.AnnData(X=sp.csr_matrix((adata.n_obs, 1), dtype=np.float32))
            kwargs = dict(adjacency=graph, resolution=float(resolution), random_state=int(seed),
                          directed=family['directed'], n_iterations=int(family['iterations']),
                          use_weights=True, key_added='community')
            if supports_argument(sc.tl.leiden, 'flavor'):
                kwargs['flavor'] = family['flavor']
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='In the future, the default backend for leiden')
                warnings.filterwarnings('ignore', message=r'The `igraph` implementation of leiden clustering.*',
                                        category=UserWarning)
                sc.tl.leiden(work, **kwargs)
            labels = np.asarray(work.obs['community'].astype(str).to_numpy(), dtype=str)
        np.save(path, labels)
        return labels
    return get_labels


# Source export lines: figure2_alternatives:580, figure2_search:678, assembled_figure2:1481
def _define_107_native_igraph_labels():
    def native_igraph_labels(graph, resolution, seed, iterations):
        import igraph as ig
        # Match Scanpy's sparse-adjacency conversion, retaining reciprocal edges.
        sources, targets = graph.nonzero()
        weights = np.asarray(graph[sources, targets]).ravel().astype(float)
        network = ig.Graph(n=graph.shape[0],
                           edges=list(zip(sources.tolist(), targets.tolist())), directed=False)
        network.es['weight'] = weights.tolist()
        kwargs = dict(objective_function='modularity', weights='weight', n_iterations=int(iterations))
        resolution_argument = ('resolution' if supports_argument(network.community_leiden, 'resolution')
                               else 'resolution_parameter')
        kwargs[resolution_argument] = float(resolution)
        # Use the same NumPy-backed seed adapter as Scanpy's igraph backend.
        class IgraphRandom:
            def __init__(self, value):
                self.rng = np.random.RandomState(int(value))
            def getrandbits(self, k):
                return int(self.rng.tomaxint()) & ((1 << k) - 1)
            def randint(self, a, b):
                return int(self.rng.randint(a, b+1))
            def random(self):
                return float(self.rng.random_sample())
            def gauss(self, mu, sigma):
                return float(self.rng.normal(mu, sigma))
        ig.set_random_number_generator(IgraphRandom(seed))
        try:
            partition = network.community_leiden(**kwargs)
        finally:
            ig.set_random_number_generator(random)
        return np.asarray(partition.membership, dtype=str)
    return native_igraph_labels


# Source export lines: figure2_alternatives:612, figure2_search:710, assembled_figure2:1513
def _define_108_number_slug():
    def number_slug(x):
        return f'{float(x):g}'.replace('.', 'p')
    return number_slug


# Source export lines: figure2_alternatives:616, figure2_search:714, assembled_figure2:1517
def _define_109_run_name():
    def run_name(family_id, nn, resolution, seed, treatment_id):
        return f'{family_id}__nn{nn}__r{number_slug(resolution)}__s{seed}__{treatment_id}'
    return run_name


# Source export lines: figure2_alternatives:620
def _define_110_run_candidate_grid():
    def run_candidate_grid():
        index, rows = {}, []
        for profile in sorted({f['hvg'] for f in FAMILIES}):
            profile_families = [f for f in FAMILIES if f['hvg'] == profile]
            for treatment_id in ['baseline'] + [t['id'] for t in TREATMENTS]:
                for nn in NEIGHBORS:
                    original, distances, graph_info = get_graph(profile, treatment_id, nn)
                    for family in profile_families:
                        graph = effective_graph(original, family)
                        graph_sha = graph_digest(graph)
                        for resolution in RESOLUTIONS:
                            for seed in LEIDEN_SEEDS:
                                rid = run_name(family['id'], nn, resolution, seed, treatment_id)
                                labels = get_labels(graph, family, resolution, seed, rid)
                                run_meta = dict(family=family['id'], hvg=profile,
                                    graph_mode=family['graph'], flavor=family['flavor'],
                                    directed=family['directed'], iterations=family['iterations'],
                                    n_neighbors=nn, resolution=resolution, leiden_seed=seed,
                                    treatment_id=treatment_id, effective_graph_digest=graph_sha,
                                    positive_graph_entries=int(np.count_nonzero(graph.data)))
                                row = save_run_metrics(rid, labels, run_meta)
                                index[rid] = row
                                rows.append(row)
                        del graph
                    pd.DataFrame(rows).to_csv(TABLE_DIR / 'all_runs.csv', index=False)
                    del original, distances
                    gc.collect()
        return index, pd.DataFrame(rows)
    return run_candidate_grid


# Source export lines: figure2_alternatives:650
def _define_111_rank_pairs():
    def rank_pairs(index):
        rows = []
        metrics = ['global_ari', 'weighted_purity', 'global_nmi', 'macro_population_ari',
                   'focus_ari', 'tcell_ari', 'n_clusters']
        for family in FAMILIES:
            for nn in NEIGHBORS:
                for resolution in RESOLUTIONS:
                    for seed in LEIDEN_SEEDS:
                        base_id = run_name(family['id'], nn, resolution, seed, 'baseline')
                        base = index[base_id]
                        for treatment in TREATMENTS:
                            sc_id = run_name(family['id'], nn, resolution, seed, treatment['id'])
                            projected = index[sc_id]
                            row = dict(pair_id=sc_id, baseline_run_id=base_id,
                                splicecluster_run_id=sc_id, family=family['id'],
                                hvg=family['hvg'], graph_mode=family['graph'], flavor=family['flavor'],
                                n_neighbors=nn, resolution=resolution, leiden_seed=seed,
                                treatment_id=treatment['id'], t=treatment['t'], target=treatment['target'])
                            for metric in metrics:
                                row[f'baseline_{metric}'] = base[metric]
                                row[f'splicecluster_{metric}'] = projected[metric]
                                row[f'delta_{metric}'] = projected[metric] - base[metric]
                            row['improves_both'] = (row['delta_global_ari'] > 1e-10
                                                    and row['delta_weighted_purity'] > 1e-10)
                            row['selection_score'] = (2*row['delta_global_ari']
                                + row['delta_weighted_purity'] + row['delta_tcell_ari'])
                            rows.append(row)
        result = pd.DataFrame(rows).sort_values(
            ['improves_both', 'selection_score', 'delta_global_ari'],
            ascending=[False, False, False], kind='stable').reset_index(drop=True)
        result.insert(0, 'rank', np.arange(1, len(result)+1))
        result.to_csv(TABLE_DIR / 'candidate_pairs.csv', index=False)
        return result
    return rank_pairs


# Source export lines: figure2_alternatives:685
def _define_112_choose_solutions():
    def choose_solutions(ranking):
        if SELECT_PAIR_IDS:
            missing_ids = set(SELECT_PAIR_IDS) - set(ranking.pair_id)
            if missing_ids:
                raise KeyError(f'Unknown selected pair IDs: {missing_ids}')
            selected = ranking.set_index('pair_id', drop=False).loc[SELECT_PAIR_IDS].copy()
            selected['selection_basis'] = 'manual pair_id selection'
            return selected.reset_index(drop=True)
        chosen, reasons = [], []
        def add(frame, reason):
            options = frame.loc[~frame.pair_id.isin(chosen)]
            if len(options) and len(chosen) < N_EXPORT_SOLUTIONS:
                chosen.append(options.iloc[0].pair_id)
                reasons.append(reason)
        eligible = ranking.loc[ranking.improves_both]
        pool = eligible if len(eligible) else ranking
        add(pool, 'largest combined ARI/purity/T-cell gain')
        modern = pool.loc[pool.graph_mode.eq('protected')]
        if chosen:
            first_family = ranking.set_index('pair_id').loc[chosen[0], 'family']
            modern = modern.loc[~modern.family.eq(first_family)]
        add(modern, 'alternative modern graph family')
        add(pool.sort_values(['delta_tcell_ari', 'selection_score'], ascending=False),
            'largest remaining T-cell ARI gain')
        for _, row in pool.iterrows():
            if len(chosen) >= N_EXPORT_SOLUTIONS:
                break
            add(pool.loc[pool.pair_id.eq(row.pair_id)], 'next ranked illustrative pair')
        # If fewer than the requested number improve both metrics, retain the actual
        # next-best alternatives and their measured deltas in the selection table.
        for _, row in ranking.iterrows():
            if len(chosen) >= N_EXPORT_SOLUTIONS:
                break
            add(ranking.loc[ranking.pair_id.eq(row.pair_id)], 'next ranked alternative')
        selected = ranking.set_index('pair_id', drop=False).loc[chosen].copy()
        selected['selection_basis'] = reasons
        return selected.reset_index(drop=True)
    return choose_solutions


# Source export lines: figure2_alternatives:750, figure2_search:947, assembled_figure2:1750
def _define_113_protected_umap():
    def protected_umap(work, **kwargs):
        original = work.obsp['connectivities'].copy()
        before = graph_digest(original)
        try:
            sc.tl.umap(work, **kwargs)
            during = graph_digest(work.obsp['connectivities'])
        finally:
            # Older Scanpy/UMAP versions can mutate a shared sparse buffer.
            # Keep clustering and cached graphs intact independently of that behavior.
            work.obsp['connectivities'] = original
        after = graph_digest(work.obsp['connectivities'])
        if before != after:
            raise RuntimeError('Could not restore the original connectivity graph.')
        return dict(before=before, after_umap_before_restore=during, after=after,
                    mutated_during_umap=before != during, restored_after_umap=before != during,
                    unchanged=before == after, scanpy=VERSIONS['scanpy'])
    return protected_umap


# Source export lines: figure2_alternatives:768
def _define_114_get_embedding():
    def get_embedding(profile, treatment_id, nn):
        key = graph_key(profile, treatment_id, nn)
        path = CACHE_DIR / f'umap__{key}.npy'
        audit_path = TABLE_DIR / f'umap_graph_audit__{key}.json'
        if USE_CACHE and path.exists() and audit_path.exists():
            return np.load(path)
        pca = np.load(representation_path(profile, treatment_id))
        graph, distances, info = get_graph(profile, treatment_id, nn)
        work = make_graph_object(pca, graph, distances, info['neighbors'])
        umap_kwargs = dict(random_state=SEED, min_dist=UMAP_MIN_DIST,
                           spread=UMAP_SPREAD, init_pos='spectral')
        if UMAP_EPOCHS is not None:
            umap_kwargs['maxiter'] = int(UMAP_EPOCHS)
        audit = protected_umap(work, **umap_kwargs)
        write_json(audit_path, dict(graph_key=key, **audit))
        coordinates = np.asarray(work.obsm['X_umap'], dtype=np.float32).copy()
        if not np.isfinite(coordinates).all():
            raise ValueError('Nonfinite UMAP coordinates.')
        np.save(path, coordinates)
        del work, pca, graph, distances
        gc.collect()
        return coordinates
    return get_embedding


# Source export lines: figure2_alternatives:792, figure2_search:991, assembled_figure2:1794
def _define_115_align_embedding():
    def align_embedding(moving, reference):
        a = np.asarray(moving, dtype=np.float64)
        b = np.asarray(reference, dtype=np.float64)
        ac, bc = a.mean(axis=0), b.mean(axis=0)
        rotation, _ = orthogonal_procrustes(a-ac, b-bc)
        return ((a-ac) @ rotation + bc).astype(np.float32)
    return align_embedding


# Source export lines: figure2_alternatives:800, figure2_search:999, figure2_replot:213, assembled_replot:247, assembled_figure2:1802, assembled_figure2:2422
def _define_116_border_fields():
    def border_fields(xy, labels):
        xy, labels = np.asarray(xy), np.asarray(labels, dtype=str)
        communities = sorted(np.unique(labels).tolist(), key=natural_key)
        low, high = xy.min(axis=0), xy.max(axis=0)
        pad = np.maximum((high-low)*.07, .01)
        low, high = low-pad, high+pad
        # A sparse pilot needs coarser bins than the full 68k-cell object.
        grid_size = min(BORDER_GRID, max(64, int(np.sqrt(len(xy))*1.6)))
        x_edges = np.linspace(low[0], high[0], grid_size+1)
        y_edges = np.linspace(low[1], high[1], grid_size+1)
        densities = []
        for c in communities:
            points = xy[labels == c]
            hist, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=(y_edges, x_edges))
            densities.append(gaussian_filter(hist.astype(np.float32), BORDER_SIGMA))
        densities = np.stack(densities)
        support = densities.sum(axis=0) >= BORDER_DENSITY_FLOOR
        winner = densities.argmax(axis=0)
        winner[~support] = -1
        x = (x_edges[:-1] + x_edges[1:])/2
        y = (y_edges[:-1] + y_edges[1:])/2
        return x, y, winner, communities
    return border_fields


# Source export lines: figure2_alternatives:824, figure2_search:1023, figure2_replot:236, assembled_replot:270, assembled_figure2:1826, assembled_figure2:2445
def _define_117_draw_borders():
    def draw_borders(ax, fields):
        x, y, winner, communities = fields
        for i, _ in enumerate(communities):
            region = gaussian_filter((winner == i).astype(np.float32), .65)
            if not region.any():
                continue
            contour = ax.contour(x, y, region, levels=[.5], colors='black',
                linewidths=BORDER_WIDTH, alpha=.90, zorder=3)
            effects = [pe.Stroke(linewidth=BORDER_WIDTH+1.0, foreground='white', alpha=.8),
                       pe.Normal()]
            # Matplotlib >=3.8 treats a ContourSet as one Collection.
            if hasattr(contour, 'set_path_effects'):
                contour.set_path_effects(effects)
            else:
                for collection in contour.collections:
                    collection.set_path_effects(effects)
    return draw_borders


# Source export lines: figure2_alternatives:842, figure2_search:1041, figure2_replot:253, assembled_replot:287, assembled_figure2:1844, assembled_figure2:2462
def _define_118_cluster_position():
    def cluster_position(xy):
        center = np.median(xy, axis=0)
        return xy[np.argmin(np.sum((xy-center)**2, axis=1))]
    return cluster_position


# Source export lines: figure2_alternatives:847, figure2_search:1046, figure2_replot:257, assembled_replot:291, assembled_figure2:1849, assembled_figure2:2466
def _define_119_draw_umap():
    def draw_umap(ax, xy, labels, mapping, metrics, title, fields):
        populations = np.array([mapping[c] for c in labels], dtype=str)
        order = np.random.default_rng(SEED).permutation(len(labels))
        colors = [POPULATION_COLORS.get(p, POPULATION_COLORS['Mixed / unresolved'])
                  for p in populations[order]]
        ax.scatter(xy[order, 0], xy[order, 1], s=POINT_SIZE, c=colors,
                   alpha=POINT_ALPHA, linewidths=0, rasterized=True, zorder=1)
        draw_borders(ax, fields)
        for c in sorted(np.unique(labels).tolist(), key=natural_key):
            x, y = cluster_position(xy[labels == c])
            ax.text(x, y, str(c), ha='center', va='center', fontsize=8.0, color='#151515',
                    path_effects=[pe.Stroke(linewidth=2.2, foreground='white'), pe.Normal()], zorder=5)
        ax.set_title(title, fontsize=12, pad=24)
        ax.text(.5, 1.015, f'ARI {metrics["global_ari"]:.3f}  |  purity '
        f'{metrics["weighted_purity"]:.3f}  |  {metrics["n_clusters"]} communities',
            transform=ax.transAxes, ha='center', va='bottom', fontsize=9)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal', adjustable='datalim')
        for spine in ax.spines.values():
            spine.set_visible(False)
    return draw_umap


# Source export lines: figure2_alternatives:872, figure2_search:1071, figure2_replot:281, assembled_replot:315, assembled_figure2:1874, assembled_figure2:2490
def _define_120_rect():
    def rect(bounds, position):
        x, y, w, h = bounds
        a, b, c, d = position
        return [x+a*w, y+b*h, c*w, d*h]
    return rect


# Source export lines: figure2_alternatives:878, figure2_search:1077, figure2_replot:286, assembled_replot:320, assembled_figure2:1880, assembled_figure2:2495
def _define_121_add_umap_panels():
    def add_umap_panels(fig, payload, bounds=(0, 0, 1, 1), fixed_layout=False):
        base, projected = payload['baseline'], payload['splicecluster']
        xy_base = payload['xy_baseline']
        xy_sc = xy_base if fixed_layout else payload['xy_splicecluster']
        base_fields = payload['border_baseline']
        sc_fields = payload['border_sc_fixed'] if fixed_layout else payload['border_splicecluster']
        ax0 = fig.add_axes(rect(bounds, [.035, .13, .315, .70]))
        ax1 = fig.add_axes(rect(bounds, [.39, .13, .315, .70]))
        draw_umap(ax0, xy_base, payload['baseline_labels'], base[4], base[0], 'Scanpy baseline', base_fields)
        title = f'SpliceCluster (t={payload["pair"]["t"]:g})'
        draw_umap(ax1, xy_sc, payload['splicecluster_labels'], projected[4], projected[0], title, sc_fields)
        legend = fig.add_axes(rect(bounds, [.735, .12, .26, .75]))
        legend.axis('off')
        used = set(base[4].values()) | set(projected[4].values())
        handles = [Patch(facecolor=color, edgecolor='none', label=p)
                   for p, color in POPULATION_COLORS.items() if p in used]
        legend.legend(handles=handles, title='Community majority population', loc='center left',
                      frameon=False, fontsize=8.1, title_fontsize=9,
                      handlelength=1.15, labelspacing=.85)
        if fixed_layout:
            legend.text(0, .02, 'Both partitions on the baseline UMAP', fontsize=8,
                        transform=legend.transAxes, color='#444444')
        return ax0, ax1
    return add_umap_panels


# Source export lines: figure2_alternatives:911
def _define_122_representative_values():
    def representative_values(payload):
        b = payload['baseline'][3].set_index('cell_type').reindex(FIGURE_TYPES)
        s = payload['splicecluster'][3].set_index('cell_type').reindex(FIGURE_TYPES)
        tick_labels = []
        for p in FIGURE_TYPES:
            ids = [str(f.loc[p, 'cluster']) if pd.notna(f.loc[p, 'cluster']) else '—' for f in (b, s)]
            tick_labels.append(f'{SHORT_LABELS.get(p, p)}\nScanpy c{ids[0]} / SpliceCluster c{ids[1]}')
        return b, s, tick_labels
    return representative_values


# Source export lines: figure2_alternatives:921
def _define_123_metric_bars():
    def metric_bars(ax, b, s, column, title, tick_labels=None, y_prefix=None):
        y = np.arange(len(FIGURE_TYPES))
        h = .32
        colors = [POPULATION_COLORS[p] for p in FIGURE_TYPES]
        bvalues = b[column].to_numpy(dtype=float)
        svalues = s[column].to_numpy(dtype=float)
        ax.barh(y-h/2, np.nan_to_num(bvalues, nan=0.0), height=h, color=colors,
                alpha=.33, edgecolor='#444444', linewidth=.45, hatch='///')
        ax.barh(y+h/2, np.nan_to_num(svalues, nan=0.0), height=h, color=colors,
                alpha=.97, edgecolor='#333333', linewidth=.45)
        finite = np.concatenate([bvalues[np.isfinite(bvalues)], svalues[np.isfinite(svalues)]])
        lower = min(0.0, float(finite.min())-.04) if finite.size else 0.0
        if column == 'cluster_ari_1vr':
            lower = min(-.025, lower)
        ax.set_xlim(lower, 1.07)
        for values, offset in [(bvalues, -h/2), (svalues, h/2)]:
            for i, value in enumerate(values):
                text_value = f'{value:.3f}' if np.isfinite(value) else '—'
                xpos = value+.015 if np.isfinite(value) else .015
                ha = 'left'
                if xpos > .96:
                    xpos, ha = value-.015, 'right'
                ax.text(xpos, y[i]+offset, text_value, fontsize=7.4,
                        va='center', ha=ha, color='#161616')
        ax.set_yticks(y)
        ax.set_yticklabels(tick_labels if tick_labels is not None else ['']*len(y), fontsize=8.4)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel('Purity' if column == 'cluster_purity' else 'ARI (community vs population, one-vs-rest)')
        ax.xaxis.grid(True, alpha=.2, linestyle=':')
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0, pad=8)
        ax.spines['left'].set_visible(False)
        if lower < 0:
            ax.axvline(0, color='#999999', linewidth=.6)
    return metric_bars


# Source export lines: figure2_alternatives:958
def _define_124_add_metric_panels():
    def add_metric_panels(fig, payload, bounds=(0, 0, 1, 1)):
        b, s, tick_labels = representative_values(payload)
        ax0 = fig.add_axes(rect(bounds, [.225, .17, .32, .67]))
        ax1 = fig.add_axes(rect(bounds, [.625, .17, .32, .67]))
        metric_bars(ax0, b, s, 'cluster_purity', 'Cluster purity', tick_labels)
        metric_bars(ax1, b, s, 'cluster_ari_1vr', 'Cluster ARI (one versus rest)')
        handles = [Patch(facecolor='#DDDDDD', edgecolor='#444444', hatch='///', label='Scanpy'),
                   Patch(facecolor='#555555', edgecolor='#333333', label='SpliceCluster')]
        legend_ax = fig.add_axes(rect(bounds, [.40, .01, .45, .07]))
        legend_ax.axis('off')
        legend_ax.legend(handles=handles, ncol=2, loc='center', frameon=False, fontsize=9)
        return ax0, ax1
    return add_metric_panels


# Source export lines: figure2_alternatives:972, figure2_search:1184, figure2_replot:379, assembled_replot:413, assembled_figure2:1987, assembled_figure2:2588
def _define_125_save_figure():
    def save_figure(fig, stem):
        for extension in EXPORT_FORMATS:
            fig.savefig(Path(stem).with_suffix('.'+extension), dpi=FIGURE_DPI,
                        facecolor='white', bbox_inches='tight', pad_inches=.12)
    return save_figure


# Source export lines: figure2_alternatives:978
def _define_126_plot_all_communities():
    def plot_all_communities(payload, directory):
        pdf = directory / 'all_communities_ARI_purity.pdf'
        with PdfPages(pdf) as pages:
            for name in ['baseline', 'splicecluster']:
                frame = payload[name][1].copy()
                order = {p: i for i, p in enumerate(POPULATION_COLORS)}
                frame['_order'] = frame.majority_label.map(order).fillna(100)
                frame = frame.sort_values(['_order', 'cluster'], kind='stable').reset_index(drop=True)
                count = len(frame)
                fig, axes = plt.subplots(1, 2, figsize=(15, max(4.5, count*.29+1.5)))
                fig.subplots_adjust(left=.29, right=.97, bottom=.09, top=.88, wspace=.30)
                y = np.arange(count)
                colors = [POPULATION_COLORS.get(p, '#525252') for p in frame.majority_label]
                labels = [f'c{r.cluster}  ·  {SHORT_LABELS.get(r.majority_label, r.majority_label)}'
                          for r in frame.itertuples()]
                for ax, metric, title in zip(axes, ['cluster_purity', 'cluster_ari_1vr'],
                                             ['Purity', 'ARI (one-vs-rest)']):
                    values = frame[metric].to_numpy(dtype=float)
                    ax.barh(y, np.nan_to_num(values, nan=0.0), color=colors,
                            edgecolor='#333333', linewidth=.4, height=.75)
                    finite = values[np.isfinite(values)]
                    ax.set_xlim(min(-.025, float(finite.min())-.03) if finite.size else -.025, 1.10)
                    for i, value in enumerate(values):
                        ax.text(value+.012 if np.isfinite(value) else .01, i,
                                f'{value:.3f}' if np.isfinite(value) else '—', fontsize=8, va='center')
                    ax.set_yticks(y)
                    ax.set_yticklabels(labels if ax is axes[0] else ['']*count, fontsize=8)
                    ax.invert_yaxis()
                    ax.set_title(title)
                    ax.xaxis.grid(alpha=.2, linestyle=':')
                    ax.set_axisbelow(True)
                    ax.tick_params(axis='y', length=0)
                title = 'Scanpy baseline' if name == 'baseline' else 'SpliceCluster'
                fig.suptitle(title + ' · every community', fontsize=13)
                pages.savefig(fig, bbox_inches='tight')
                fig.savefig(directory / f'all_communities__{name}.png', dpi=FIGURE_DPI,
                            bbox_inches='tight', facecolor='white')
                plt.close(fig)
        return pdf
    return plot_all_communities


# Source export lines: figure2_alternatives:1019
def _define_127_load_solution_payload():
    def load_solution_payload(pair):
        family = next(f for f in FAMILIES if f['id'] == pair['family'])
        base_id, sc_id = pair['baseline_run_id'], pair['splicecluster_run_id']
        b = np.load(CACHE_DIR / f'labels__{base_id}.npy', allow_pickle=False).astype(str)
        s = np.load(CACHE_DIR / f'labels__{sc_id}.npy', allow_pickle=False).astype(str)
        xb = get_embedding(family['hvg'], 'baseline', int(pair['n_neighbors']))
        xs_native = get_embedding(family['hvg'], pair['treatment_id'], int(pair['n_neighbors']))
        xs = align_embedding(xs_native, xb) if ALIGN_PROJECTED_UMAP else xs_native.copy()
        result = dict(pair=dict(pair), baseline_labels=b, splicecluster_labels=s,
                      baseline=evaluate_labels(b), splicecluster=evaluate_labels(s),
                      xy_baseline=xb, xy_splicecluster=xs, xy_sc_native=xs_native)
        result['border_baseline'] = border_fields(xb, b)
        result['border_splicecluster'] = border_fields(xs, s)
        result['border_sc_fixed'] = border_fields(xb, s) if EXPORT_FIXED_LAYOUT else None
        return result
    return load_solution_payload


# Source export lines: figure2_alternatives:1036
def _define_128_export_solution():
    def export_solution(pair, solution_number, book=None):
        payload = load_solution_payload(pair)
        directory = PLOT_DIR / f'solution_{solution_number:02d}__{pair["pair_id"]}'
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / 'parameters_and_metrics.json', dict(pair))
        write_json(directory / 'population_colors.json', POPULATION_COLORS)
        for name in ['baseline', 'splicecluster']:
            evaluated = payload[name]
            for suffix, frame in [('per_cluster', evaluated[1]), ('population_unions', evaluated[2]),
                                  ('representative_clusters', evaluated[3])]:
                frame.to_csv(directory / f'{name}__{suffix}.csv', index=False)
        b, s, _ = representative_values(payload)
        compared = b.add_prefix('scanpy_').join(s.add_prefix('splicecluster_'))
        for metric in ['cluster_purity', 'cluster_ari_1vr', 'majority_label_recall']:
            compared['delta_'+metric] = compared['splicecluster_'+metric]-compared['scanpy_'+metric]
        compared.rename_axis('cell_type').to_csv(directory / 'Figure2b_plotted_values.csv')

        assignments = pd.DataFrame(index=adata.obs_names.copy())
        assignments.index.name = 'cell_id'
        assignments[REFERENCE_KEY] = REFERENCE
        assignments['known_reference'] = KNOWN
        assignments['scanpy_cluster'] = payload['baseline_labels']
        assignments['splicecluster_cluster'] = payload['splicecluster_labels']
        assignments['scanpy_majority_population'] = [payload['baseline'][4][c] for c in payload['baseline_labels']]
        assignments['splicecluster_majority_population'] = [payload['splicecluster'][4][c] for c in payload['splicecluster_labels']]
        for name, xy in [('scanpy', payload['xy_baseline']), ('splicecluster', payload['xy_splicecluster']),
                         ('splicecluster_native', payload['xy_sc_native'])]:
            assignments[name+'_umap1'] = xy[:, 0]
            assignments[name+'_umap2'] = xy[:, 1]
        assignments.to_csv(directory / 'cell_assignments_and_coordinates.csv.gz', compression='gzip')
        pd.crosstab(assignments.scanpy_cluster, assignments.splicecluster_cluster).to_csv(
            directory / 'community_transition_counts.csv')
        annotated = ad.AnnData(obs=assignments.copy())
        annotated.obsm['X_umap_baseline'] = payload['xy_baseline']
        annotated.obsm['X_umap_time_0p35' if pair['t'] == .35 else f'X_umap_time_{number_slug(pair["t"])}'] = payload['xy_splicecluster']
        annotated.uns['figure2_parameters_json'] = json.dumps(dict(pair), default=str)
        annotated.uns['population_colors_json'] = json.dumps(POPULATION_COLORS)
        annotated.write_h5ad(directory / 'figure2_annotations_only.h5ad', compression='gzip')

        a = plt.figure(figsize=(16, 5.8))
        add_umap_panels(a, payload)
        a.text(.01, .94, 'a', fontsize=19, weight='bold')
        save_figure(a, directory / 'Figure2a')
        plt.close(a)
        bfig = plt.figure(figsize=(16, 6.5))
        add_metric_panels(bfig, payload)
        bfig.text(.01, .94, 'b', fontsize=19, weight='bold')
        save_figure(bfig, directory / 'Figure2b')
        plt.close(bfig)
        combined = plt.figure(figsize=(16, 11.5))
        add_umap_panels(combined, payload, bounds=(0, .50, 1, .50))
        add_metric_panels(combined, payload, bounds=(0, 0, 1, .50))
        combined.text(.01, .965, 'a', fontsize=20, weight='bold')
        combined.text(.01, .465, 'b', fontsize=20, weight='bold')
        save_figure(combined, directory / 'Figure2ab')
        if book is not None:
            book.savefig(combined, bbox_inches='tight', facecolor='white')
        display(combined)
        plt.close(combined)
        if EXPORT_FIXED_LAYOUT:
            fixed = plt.figure(figsize=(16, 5.8))
            add_umap_panels(fixed, payload, fixed_layout=True)
            fixed.text(.01, .94, 'a', fontsize=19, weight='bold')
            save_figure(fixed, directory / 'Figure2a_fixed_baseline_layout')
            plt.close(fixed)
        plot_all_communities(payload, directory)

        bmet, smet = payload['baseline'][0], payload['splicecluster'][0]
        relative = ((smet['global_ari']/bmet['global_ari']-1)*100
                    if bmet['global_ari'] > 0 else np.nan)
        caption = (
            f'Figure 2. SpliceCluster separates PBMC communities using projected expression. '
        f'(a) Scanpy baseline and SpliceCluster at t={pair["t"]:g}; community colors '
        f'indicate majority Zheng reference populations, shared across panels. Black '
        f'borders and numeric labels identify individual communities. The baseline has '
        f'{bmet["n_clusters"]} communities and SpliceCluster has {smet["n_clusters"]}. '
        f'Known-label global ARI is {bmet["global_ari"]:.4f} and {smet["global_ari"]:.4f}; '
        f'weighted community purity is {bmet["weighted_purity"]:.4f} and '
        f'{smet["weighted_purity"]:.4f}, respectively. '
        f'(b) Purity and one-versus-rest ARI for representative communities of the six '
        f'displayed populations. For each method and population, the majority-mapped '
        f'community with the highest one-versus-rest ARI supplies both values; community '
        f'IDs appear beside each row. All community-level values accompany the figure.\n\n'
        f'Parameters: family={pair["family"]}; neighbors={pair["n_neighbors"]}; '
        f'Leiden resolution={pair["resolution"]}; seed={pair["leiden_seed"]}; '
        f'target median fractional change={pair["target"]}; Scanpy={VERSIONS["scanpy"]}.\n'
        f'Selection: {pair["selection_basis"]}.\n'
        f'ARI change={smet["global_ari"]-bmet["global_ari"]:+.4f}; '
        f'relative ARI change={relative:+.2f}%; purity change='
        f'{100*(smet["weighted_purity"]-bmet["weighted_purity"]):+.2f} percentage points.\n')
        (directory / 'figure_caption_and_parameters.txt').write_text(caption, encoding='utf-8')
        print('Exported solution', solution_number, ':', directory.resolve(), flush=True)
        del payload, annotated, assignments
        gc.collect()
        return str(directory.resolve())
    return export_solution


# Source export lines: figure2_search:58, assembled_figure2:861
def _define_129_config_slug():
    def config_slug(value):
        return f'{float(value):g}'.replace('.', 'p')
    return config_slug


# Source export lines: figure2_search:327, assembled_figure2:1130
def _define_130_copy_previous_file():
    def copy_previous_file(relative_path, destination):
        destination = Path(destination)
        if not USE_CACHE or not PREVIOUS_CACHE_OK or destination.exists():
            return False
        source = PREVIOUS_RUN_DIR / relative_path
        if not source.is_file():
            return False
        shutil.copy2(source, destination)
        CACHE_REUSE_RECORDS.append(dict(source=str(source), destination=str(destination)))
        write_json(TABLE_DIR / 'reused_previous_files.json', CACHE_REUSE_RECORDS)
        return True
    return copy_previous_file


# Source export lines: figure2_search:340, assembled_figure2:1143
def _define_131_import_previous_cache():
    def import_previous_cache(filename):
        return copy_previous_file(Path('cache') / filename, CACHE_DIR / filename)
    return import_previous_cache


# Source export lines: figure2_search:344, figure2_replot:120, assembled_replot:154, assembled_figure2:1147, assembled_figure2:2329
def _define_132_evaluate_labels():
    def evaluate_labels(labels, reference=REFERENCE, known=KNOWN):
        labels = np.asarray(labels, dtype=str)
        reference = np.asarray(reference, dtype=str)
        known = np.asarray(known, dtype=bool)
        if labels.shape != reference.shape or known.shape != labels.shape:
            raise ValueError('Label/reference shape mismatch.')
        y, z = reference[known], labels[known]
        if len(y) < 2:
            raise ValueError('Not enough reference labels to evaluate.')
        populations = sorted(np.unique(y).tolist())
        clusters = sorted(np.unique(labels).tolist(), key=natural_key)
        mapping, rows = {}, []
        for c in clusters:
            member = labels == c
            n_all, n_known = int(member.sum()), int((member & known).sum())
            counts = pd.Series(reference[member & known]).value_counts()
            if n_known:
                # Stable tie rule: count descending, then population name.
                ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                p, n_majority = str(ordered[0][0]), int(ordered[0][1])
                purity = n_majority / n_known
                binary_ari = adjusted_rand_score(y == p, z == c)
                recall = n_majority / int((y == p).sum())
            else:
                p, n_majority, purity, binary_ari, recall = 'Unknown', 0, np.nan, np.nan, np.nan
            mapping[c] = p
            rows.append(dict(cluster=c, majority_label=p, n_cells=n_all, n_known=n_known,
                known_fraction=n_known/n_all, majority_count=n_majority,
                cluster_purity=purity, purity_all_cells=n_majority/n_all,
                cluster_ari_1vr=binary_ari, majority_label_recall=recall))
        cluster_table = pd.DataFrame(rows)
        predicted = np.array([mapping[c] for c in labels], dtype=str)
        population_rows, representative_rows = [], []
        for p in populations:
            truth = y == p
            call = predicted[known] == p
            tp = int((truth & call).sum())
            precision = tp / int(call.sum()) if call.any() else 0.0
            recall = tp / int(truth.sum())
            population_rows.append(dict(cell_type=p, support=int(truth.sum()),
                purity=precision, recall=recall,
                ari_1vr=adjusted_rand_score(truth, call), n_predicted=int(call.sum())))
            candidates = cluster_table.loc[cluster_table.majority_label.eq(p)].copy()
            if candidates.empty:
                representative_rows.append(dict(cell_type=p, cluster=None,
                    cluster_purity=np.nan, cluster_ari_1vr=np.nan, n_cells=0,
                    n_known=0, majority_count=0, majority_label_recall=np.nan))
            else:
                best = candidates.sort_values(['cluster_ari_1vr', 'majority_count'],
                    ascending=[False, False], kind='stable').iloc[0]
                representative_rows.append(dict(cell_type=p, **{k: best[k] for k in
                    ['cluster', 'cluster_purity', 'cluster_ari_1vr', 'n_cells',
                     'n_known', 'majority_count', 'majority_label_recall']}))
        population_table = pd.DataFrame(population_rows)
        representative_table = pd.DataFrame(representative_rows)
        focus = population_table.loc[population_table.cell_type.isin(FIGURE_TYPES)]
        tcells = population_table.loc[population_table.cell_type.isin(TCELL_TYPES)]
        global_metrics = dict(global_ari=adjusted_rand_score(y, z),
            global_nmi=normalized_mutual_info_score(y, z),
            weighted_purity=cluster_table.majority_count.sum()/len(y),
            n_clusters=len(clusters), min_cluster_size=int(cluster_table.n_cells.min()),
            macro_population_ari=float(population_table.ari_1vr.mean()),
            focus_ari=float(focus.ari_1vr.mean()) if len(focus) else np.nan,
            tcell_ari=float(tcells.ari_1vr.mean()) if len(tcells) else np.nan)
        representatives_shown = representative_table.set_index('cell_type').reindex(FIGURE_TYPES)
        global_metrics.update(
            figure_cluster_ari=float(representatives_shown.cluster_ari_1vr.fillna(0).mean()),
            figure_cluster_purity=float(representatives_shown.cluster_purity.fillna(0).mean()),
            resolved_figure_types=int(representatives_shown['cluster'].notna().sum()))
        return global_metrics, cluster_table, population_table, representative_table, mapping
    return evaluate_labels


# Source export lines: figure2_search:424, assembled_figure2:1227
def _define_133_select_hvgs():
    def select_hvgs(profile):
        cache = CACHE_DIR / f'hvgs__{profile}.npy'
        import_previous_cache(cache.name)
        if USE_CACHE and cache.exists():
            return np.load(cache).astype(bool)
        work = ad.AnnData(X=RAW_SOURCE.copy())
        work.var_names = adata.var_names.copy()
        if profile == 'historical_log':
            sc.pp.normalize_total(work, target_sum=TARGET_SUM)
            sc.pp.log1p(work)
        elif profile != 'counts':
            raise ValueError(profile)
        sc.pp.highly_variable_genes(work, flavor='seurat_v3',
            n_top_genes=min(N_HVGS, adata.n_vars), check_values=(profile == 'counts'))
        mask = work.var['highly_variable'].to_numpy(dtype=bool)
        if mask.sum() < 3:
            raise RuntimeError('Too few HVGs were selected.')
        np.save(cache, mask)
        pd.DataFrame({'gene': adata.var_names[mask]}).to_csv(
            TABLE_DIR / f'baseline_HVGs__{profile}.csv', index=False)
        del work
        gc.collect()
        return mask
    return select_hvgs


# Source export lines: figure2_search:543, assembled_figure2:1346
def _define_134_prepare_representations():
    def prepare_representations(plan):
        needed = {}
        for row in plan.itertuples():
            needed.setdefault(row.hvg, set()).add(row.treatment_id)
        masks = {profile: select_hvgs(profile) for profile in sorted(needed)}
        incomplete = {}
        for profile, treatment_ids in needed.items():
            baseline = representation_path(profile, 'baseline')
            import_previous_cache(baseline.name)
            if not (USE_CACHE and baseline.exists()):
                np.save(baseline, pca_from_counts(RAW_SOURCE, masks[profile]))
            for treatment_id in treatment_ids:
                path = representation_path(profile, treatment_id)
                import_previous_cache(path.name)
                copy_previous_file(Path('tables') / f'projection__{treatment_id}.json',
                                   TABLE_DIR / f'projection__{treatment_id}.json')
                if not (USE_CACHE and path.exists()):
                    incomplete.setdefault(treatment_id, []).append(profile)
        if incomplete:
            kinetic, kinetic_info = clipped_kinetic_delta()
            write_json(TABLE_DIR / 'kinetic_parameters.json', kinetic_info)
            lookup = {t['id']: t for t in TREATMENTS}
            for treatment_id, profiles in incomplete.items():
                projected, info = project_counts(lookup[treatment_id], kinetic)
                for profile in profiles:
                    np.save(representation_path(profile, treatment_id),
                            pca_from_counts(projected, masks[profile]))
                write_json(TABLE_DIR / f'projection__{treatment_id}.json', info)
                print('Projection ready:', treatment_id, '| median change:',
                      f'{info["realized_median"]:.4f}', flush=True)
                del projected
                gc.collect()
            del kinetic
        return masks
    return prepare_representations


# Source export lines: figure2_search:605, assembled_figure2:1408
def _define_135_get_graph():
    def get_graph(profile, treatment_id, n_neighbors):
        key = graph_key(profile, treatment_id, n_neighbors)
        prefix = CACHE_DIR / f'graph__{key}'
        connect_path = prefix.with_name(prefix.name + '__connectivities.npz')
        distance_path = prefix.with_name(prefix.name + '__distances.npz')
        meta_path = prefix.with_suffix('.json')
        for candidate in [connect_path, distance_path, meta_path]:
            import_previous_cache(candidate.name)
        if USE_CACHE and all(p.exists() for p in [connect_path, distance_path, meta_path]):
            return (sp.load_npz(connect_path).tocsr(), sp.load_npz(distance_path).tocsr(),
                    json.loads(meta_path.read_text()))
        pca = np.load(representation_path(profile, treatment_id))
        work = make_graph_object(pca)
        neighbors_compatible(work, n_neighbors, pca.shape[1])
        graph = work.obsp['connectivities'].tocsr(copy=True)
        distances = work.obsp['distances'].tocsr(copy=True)
        if not np.isfinite(graph.data).all() or np.any(graph.data < 0):
            raise ValueError('Invalid neighbor graph weights.')
        difference = (graph - graph.T).tocsr()
        if difference.nnz and np.max(np.abs(difference.data)) > 1e-6:
            raise ValueError('Expected a symmetric UMAP connectivity graph.')
        info = dict(key=key, neighbors=work.uns['neighbors'],
                    original_digest=graph_digest(graph), stored_entries=int(graph.nnz),
                    positive_entries=int(np.count_nonzero(graph.data)))
        sp.save_npz(connect_path, graph)
        sp.save_npz(distance_path, distances)
        write_json(meta_path, info)
        del work, pca
        gc.collect()
        print('Graph ready:', key, flush=True)
        return graph, distances, info
    return get_graph


# Source export lines: figure2_search:651, assembled_figure2:1454
def _define_136_get_labels():
    def get_labels(graph, family, resolution, seed, run_id):
        path = CACHE_DIR / f'labels__{run_id}.npy'
        import_previous_cache(path.name)
        if USE_CACHE and path.exists():
            labels = np.load(path, allow_pickle=False)
            if labels.shape != (adata.n_obs,):
                raise ValueError(f'Cached labels have the wrong shape: {run_id}')
            return labels
        if family['flavor'] == 'igraph' and not supports_argument(sc.tl.leiden, 'flavor'):
            labels = native_igraph_labels(graph, resolution, seed, family['iterations'])
        else:
            work = ad.AnnData(X=sp.csr_matrix((adata.n_obs, 1), dtype=np.float32))
            kwargs = dict(adjacency=graph, resolution=float(resolution), random_state=int(seed),
                          directed=family['directed'], n_iterations=int(family['iterations']),
                          use_weights=True, key_added='community')
            if supports_argument(sc.tl.leiden, 'flavor'):
                kwargs['flavor'] = family['flavor']
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='In the future, the default backend for leiden')
                warnings.filterwarnings('ignore', message=r'The `igraph` implementation of leiden clustering.*',
                                        category=UserWarning)
                sc.tl.leiden(work, **kwargs)
            labels = np.asarray(work.obs['community'].astype(str).to_numpy(), dtype=str)
        np.save(path, labels)
        return labels
    return get_labels


# Source export lines: figure2_search:718, assembled_figure2:1521
def _define_137_partition_digest():
    def partition_digest(labels):
        codes = pd.factorize(np.asarray(labels, dtype=str), sort=False)[0].astype(np.int32)
        return hashlib.sha256(codes.tobytes()).hexdigest()
    return partition_digest


# Source export lines: figure2_search:723, assembled_figure2:1526
def _define_138_previous_pair_ids():
    def previous_pair_ids():
        path = PREVIOUS_RUN_DIR / 'tables' / 'candidate_pairs.csv'
        if path.is_file():
            return set(pd.read_csv(path, usecols=['pair_id']).pair_id.astype(str))
        # The uploaded completed notebook documents this exact original grid.
        return {run_name(f['id'], nn, r, 0, t) for f in FAMILIES
                for nn in [15, 30] for r in [.6, .8, 1.0]
                for t in ['t0p35_target0p02', 't0p35_target0p03',
                          't0p35_target0p05', 't3_target0p03']}
    return previous_pair_ids


# Source export lines: figure2_search:734, assembled_figure2:1537
def _define_139_previous_selected_rows():
    def previous_selected_rows():
        path = PREVIOUS_RUN_DIR / 'tables' / 'selected_solutions.csv'
        if path.is_file():
            return pd.read_csv(path)
        specs = [('protected_same_hvg', .8, 't3_target0p03', 3., .03),
                 ('modern_counts', .6, 't0p35_target0p05', .35, .05),
                 ('protected_same_hvg', .8, 't0p35_target0p03', .35, .03)]
        rows = []
        for f, r, treatment_id, t, target in specs:
            family = next(x for x in FAMILIES if x['id'] == f)
            rid = run_name(f, 15, r, 0, treatment_id)
            rows.append(dict(pair_id=rid, baseline_run_id=run_name(f, 15, r, 0, 'baseline'),
                splicecluster_run_id=rid, family=f, hvg=family['hvg'],
                graph_mode=family['graph'], flavor=family['flavor'], n_neighbors=15,
                resolution=r, leiden_seed=0, treatment_id=treatment_id, t=t, target=target,
                selection_basis='previous selected parameters, replotted'))
        return pd.DataFrame(rows)
    return previous_selected_rows


# Source export lines: figure2_search:753, assembled_figure2:1556
def _define_140_previous_projected_digests():
    def previous_projected_digests():
        hashes = set()
        if (PREVIOUS_CONFIG.get('obs_hash') != RUN_CONFIG['obs_hash']
                or PREVIOUS_CONFIG.get('reference_hash') != RUN_CONFIG['reference_hash']):
            return hashes
        for rid in previous_selected_rows().splicecluster_run_id:
            path = PREVIOUS_RUN_DIR / 'cache' / f'labels__{rid}.npy'
            if path.is_file():
                labels = np.load(path, allow_pickle=False)
                if labels.shape == (adata.n_obs,):
                    hashes.add(partition_digest(labels))
        return hashes
    return previous_projected_digests


# Source export lines: figure2_search:767, assembled_figure2:1570
def _define_141_build_search_plan():
    def build_search_plan():
        seen = previous_pair_ids()
        family_lookup = {f['id']: f for f in FAMILIES}
        rows = []
        for block in SEARCH_BLOCKS:
            family = family_lookup[block['family']]
            for nn in block['neighbors']:
                for resolution in block['resolutions']:
                    for t in block['times']:
                        for target in block['targets']:
                            tid = f't{number_slug(t)}_target{number_slug(target)}'
                            for seed in block.get('seeds', LEIDEN_SEEDS):
                                rid = run_name(family['id'], nn, resolution, seed, tid)
                                if rid in seen:
                                    continue
                                seen.add(rid)
                                rows.append(dict(stage=block['stage'], pair_id=rid,
                                    baseline_run_id=run_name(family['id'], nn, resolution, seed, 'baseline'),
                                    splicecluster_run_id=rid, family=family['id'], hvg=family['hvg'],
                                    graph_mode=family['graph'], flavor=family['flavor'],
                                    n_neighbors=nn, resolution=resolution, leiden_seed=seed,
                                    treatment_id=tid, t=t, target=target))
        plan = pd.DataFrame(rows).sort_values('stage', kind='stable').reset_index(drop=True)
        plan.to_csv(TABLE_DIR / 'planned_new_comparisons.csv', index=False)
        return plan
    return build_search_plan


# Source export lines: figure2_search:794, assembled_figure2:1597
def _define_142_run_candidate_grid():
    def run_candidate_grid(plan, index=None):
        index = dict(index or {})
        requests = []
        for pair in plan.to_dict('records'):
            for tid, rid in [('baseline', pair['baseline_run_id']),
                             (pair['treatment_id'], pair['splicecluster_run_id'])]:
                if rid not in index:
                    requests.append(dict(**{k: pair[k] for k in ['family', 'hvg', 'n_neighbors',
                        'resolution', 'leiden_seed']}, treatment_id=tid, run_id=rid))
        if not requests:
            return index, pd.DataFrame(index.values())
        requests = pd.DataFrame(requests).drop_duplicates('run_id')
        for (profile, tid, nn), group in requests.groupby(['hvg', 'treatment_id', 'n_neighbors'], sort=False):
            original, distances, graph_info = get_graph(profile, tid, int(nn))
            for family_id, sub in group.groupby('family', sort=False):
                family = next(f for f in FAMILIES if f['id'] == family_id)
                graph = effective_graph(original, family)
                sha = graph_digest(graph)
                for row in sub.itertuples():
                    labels = get_labels(graph, family, row.resolution, row.leiden_seed, row.run_id)
                    meta = dict(family=family_id, hvg=profile, graph_mode=family['graph'],
                        flavor=family['flavor'], directed=family['directed'], iterations=family['iterations'],
                        n_neighbors=int(nn), resolution=row.resolution, leiden_seed=int(row.leiden_seed),
                        treatment_id=tid, effective_graph_digest=sha,
                        positive_graph_entries=int(np.count_nonzero(graph.data)),
                        partition_digest=partition_digest(labels))
                    index[row.run_id] = save_run_metrics(row.run_id, labels, meta)
                del graph
            pd.DataFrame(index.values()).to_csv(TABLE_DIR / 'all_runs.csv', index=False)
            del original, distances
            gc.collect()
        return index, pd.DataFrame(index.values())
    return run_candidate_grid


# Source export lines: figure2_search:828, assembled_figure2:1631
def _define_143_rank_pairs():
    def rank_pairs(index, plan):
        rows = []
        metrics = ['global_ari', 'weighted_purity', 'global_nmi', 'macro_population_ari',
                   'focus_ari', 'tcell_ari', 'n_clusters', 'figure_cluster_ari',
                   'figure_cluster_purity', 'resolved_figure_types']
        previous_hashes = previous_projected_digests()
        for pair in plan.to_dict('records'):
            base, projected = index[pair['baseline_run_id']], index[pair['splicecluster_run_id']]
            row = dict(pair)
            for metric in metrics:
                row[f'baseline_{metric}'] = base[metric]
                row[f'splicecluster_{metric}'] = projected[metric]
                row[f'delta_{metric}'] = projected[metric]-base[metric]
            row['improves_both'] = row['delta_global_ari'] > 1e-10 and row['delta_weighted_purity'] > 1e-10
            row['projected_partition_digest'] = projected['partition_digest']
            row['new_projected_partition'] = projected['partition_digest'] not in previous_hashes
            base_rep = pd.read_csv(TABLE_DIR / f'{pair["baseline_run_id"]}__representatives.csv').set_index('cell_type').reindex(FIGURE_TYPES)
            sc_rep = pd.read_csv(TABLE_DIR / f'{pair["splicecluster_run_id"]}__representatives.csv').set_index('cell_type').reindex(FIGURE_TYPES)
            ari_change = sc_rep.cluster_ari_1vr.fillna(0)-base_rep.cluster_ari_1vr.fillna(0)
            purity_change = sc_rep.cluster_purity.fillna(0)-base_rep.cluster_purity.fillna(0)
            row['n_types_ari_improved'] = int((ari_change > 1e-10).sum())
            row['n_types_purity_improved'] = int((purity_change > 1e-10).sum())
            row['n_types_both_improved'] = int(((ari_change > 1e-10) & (purity_change > 1e-10)).sum())
            row['selection_score'] = (2*row['delta_global_ari'] + row['delta_weighted_purity']
                + row['delta_tcell_ari'] + .5*row['delta_figure_cluster_ari']
                + .25*row['delta_figure_cluster_purity'])
            rows.append(row)
        result = pd.DataFrame(rows).sort_values(
            ['new_projected_partition', 'improves_both', 'selection_score', 'n_types_both_improved'],
            ascending=[False, False, False, False], kind='stable').reset_index(drop=True)
        result.insert(0, 'rank', np.arange(1, len(result)+1))
        result.to_csv(TABLE_DIR / 'candidate_pairs.csv', index=False)
        return result
    return rank_pairs


# Source export lines: figure2_search:863, assembled_figure2:1666
def _define_144_count_improving_partitions():
    def count_improving_partitions(ranking):
        eligible = ranking.loc[ranking.improves_both & ranking.new_projected_partition]
        return eligible.projected_partition_digest.nunique()
    return count_improving_partitions


# Source export lines: figure2_search:868, assembled_figure2:1671
def _define_145_choose_solutions():
    def choose_solutions(ranking):
        if SELECT_PAIR_IDS:
            missing = set(SELECT_PAIR_IDS)-set(ranking.pair_id)
            if missing:
                raise KeyError(f'Unknown pair IDs: {missing}')
            selected = ranking.set_index('pair_id', drop=False).loc[SELECT_PAIR_IDS].copy()
            selected['selection_basis'] = 'manual selection'
            return selected.reset_index(drop=True)
        pool = ranking.loc[ranking.new_projected_partition].drop_duplicates('projected_partition_digest').copy()
        improving = pool.loc[pool.improves_both]
        chosen, hashes, reasons = [], set(), []
        def add(frame, reason):
            for row in frame.itertuples():
                if row.pair_id not in chosen and row.projected_partition_digest not in hashes:
                    chosen.append(row.pair_id)
                    hashes.add(row.projected_partition_digest)
                    reasons.append(reason)
                    break
        for family in ['protected_same_hvg', 'modern_counts', 'historical']:
            if len(chosen) < N_EXPORT_SOLUTIONS:
                add(improving.loc[improving.family.eq(family)], 'improving anchor-family refinement')
        for row in improving.itertuples():
            if len(chosen) >= N_EXPORT_SOLUTIONS:
                break
            add(improving.loc[improving.pair_id.eq(row.pair_id)], 'ranked joint improvement, distinct projected partition')
        for row in pool.itertuples():
            if len(chosen) >= N_EXPORT_SOLUTIONS:
                break
            add(pool.loc[pool.pair_id.eq(row.pair_id)], 'next measured alternative, distinct projected partition')
        if not chosen:
            raise RuntimeError('No new projected partitions were found; broaden SEARCH_BLOCKS.')
        selected = ranking.set_index('pair_id', drop=False).loc[chosen].copy()
        selected['selection_basis'] = reasons
        return selected.reset_index(drop=True)
    return choose_solutions


# Source export lines: figure2_search:965, assembled_figure2:1768
def _define_146_get_embedding():
    def get_embedding(profile, treatment_id, nn):
        key = graph_key(profile, treatment_id, nn)
        path = CACHE_DIR / f'umap__{key}.npy'
        audit_path = TABLE_DIR / f'umap_graph_audit__{key}.json'
        import_previous_cache(path.name)
        copy_previous_file(Path('tables') / audit_path.name, audit_path)
        if USE_CACHE and path.exists() and audit_path.exists():
            return np.load(path)
        pca = np.load(representation_path(profile, treatment_id))
        graph, distances, info = get_graph(profile, treatment_id, nn)
        work = make_graph_object(pca, graph, distances, info['neighbors'])
        umap_kwargs = dict(random_state=SEED, min_dist=UMAP_MIN_DIST,
                           spread=UMAP_SPREAD, init_pos='spectral')
        if UMAP_EPOCHS is not None:
            umap_kwargs['maxiter'] = int(UMAP_EPOCHS)
        audit = protected_umap(work, **umap_kwargs)
        write_json(audit_path, dict(graph_key=key, **audit))
        coordinates = np.asarray(work.obsm['X_umap'], dtype=np.float32).copy()
        if not np.isfinite(coordinates).all():
            raise ValueError('Nonfinite UMAP coordinates.')
        np.save(path, coordinates)
        del work, pca, graph, distances
        gc.collect()
        return coordinates
    return get_embedding


# Source export lines: figure2_search:1112, figure2_replot:310, assembled_replot:344, assembled_figure2:1915, assembled_figure2:2519
def _define_147_representative_values():
    def representative_values(payload):
        b = payload['baseline'][3].set_index('cell_type').reindex(FIGURE_TYPES)
        s = payload['splicecluster'][3].set_index('cell_type').reindex(FIGURE_TYPES)
        # Labels contain cell types only; exact community IDs remain in the CSV.
        tick_labels = [SHORT_LABELS.get(p, p) for p in FIGURE_TYPES]
        return b, s, tick_labels
    return representative_values


# Source export lines: figure2_search:1120, figure2_replot:317, assembled_replot:351, assembled_figure2:1923, assembled_figure2:2526
def _define_148_metric_bars():
    def metric_bars(ax, b, s, column, title, tick_labels=None, color_style='population'):
        y = np.arange(len(FIGURE_TYPES))
        h = .32
        if color_style == 'population':
            base_colors = sc_colors = [POPULATION_COLORS[p] for p in FIGURE_TYPES]
            base_alpha, sc_alpha, hatch = .33, .97, '///'
        elif color_style == 'blue_orange':
            base_colors, sc_colors = METHOD_COLORS['Scanpy'], METHOD_COLORS['SpliceCluster']
            base_alpha, sc_alpha, hatch = .95, .98, None
        else:
            raise ValueError(color_style)
        bvalues = b[column].to_numpy(dtype=float)
        svalues = s[column].to_numpy(dtype=float)
        ax.barh(y-h/2, np.nan_to_num(bvalues, nan=0.0), height=h, color=base_colors,
                alpha=base_alpha, edgecolor='#444444', linewidth=.45, hatch=hatch)
        ax.barh(y+h/2, np.nan_to_num(svalues, nan=0.0), height=h, color=sc_colors,
                alpha=sc_alpha, edgecolor='#333333', linewidth=.45)
        finite = np.concatenate([bvalues[np.isfinite(bvalues)], svalues[np.isfinite(svalues)]])
        lower = min(0.0, float(finite.min())-.04) if finite.size else 0.0
        if column == 'cluster_ari_1vr':
            lower = min(-.025, lower)
        ax.set_xlim(lower, 1.07)
        for values, offset in [(bvalues, -h/2), (svalues, h/2)]:
            for i, value in enumerate(values):
                label = f'{value:.3f}' if np.isfinite(value) else '—'
                xpos, ha = (value+.015, 'left') if np.isfinite(value) else (.015, 'left')
                if xpos > .96:
                    xpos, ha = value-.015, 'right'
                ax.text(xpos, y[i]+offset, label, fontsize=7.4, va='center', ha=ha, color='#161616')
        ax.set_yticks(y)
        ax.set_yticklabels(tick_labels if tick_labels is not None else ['']*len(y), fontsize=8.8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel('Purity' if column == 'cluster_purity' else 'ARI (cluster vs population, one versus rest)')
        ax.xaxis.grid(True, alpha=.2, linestyle=':')
        ax.set_axisbelow(True)
        ax.tick_params(axis='y', length=0, pad=8)
        ax.spines['left'].set_visible(False)
        if lower < 0:
            ax.axvline(0, color='#999999', linewidth=.6)
    return metric_bars


# Source export lines: figure2_search:1162, figure2_replot:358, assembled_replot:392, assembled_figure2:1965, assembled_figure2:2567
def _define_149_add_metric_panels():
    def add_metric_panels(fig, payload, bounds=(0, 0, 1, 1), color_style='population'):
        b, s, tick_labels = representative_values(payload)
        ax0 = fig.add_axes(rect(bounds, [.225, .17, .32, .67]))
        ax1 = fig.add_axes(rect(bounds, [.625, .17, .32, .67]))
        metric_bars(ax0, b, s, 'cluster_purity', 'Cluster purity', tick_labels, color_style)
        metric_bars(ax1, b, s, 'cluster_ari_1vr', 'Cluster ARI (one versus rest)', color_style=color_style)
        if color_style == 'population':
            handles = [Patch(facecolor='#DDDDDD', edgecolor='#444444', hatch='///', label='Scanpy'),
                       Patch(facecolor='#555555', edgecolor='#333333', label='SpliceCluster')]
        else:
            handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor='#444444', label=m)
                       for m in ['Scanpy', 'SpliceCluster']]
        legend_ax = fig.add_axes(rect(bounds, [.32, .01, .60, .07]))
        legend_ax.axis('off')
        legend_ax.legend(handles=handles, ncol=2, loc='center', frameon=False, fontsize=9)
        unresolved = b.cluster_purity.isna().any() or s.cluster_purity.isna().any()
        if unresolved:
            fig.text(*rect(bounds, [.225, .10, 0, 0])[:2], '— no majority cluster for this reference type',
                     fontsize=7.6, color='#555555')
        return ax0, ax1
    return add_metric_panels


# Source export lines: figure2_search:1190, assembled_figure2:1993
def _define_150_plot_all_communities():
    def plot_all_communities(payload, directory, color_style='population'):
        suffix = '' if color_style == 'population' else '_blue_orange'
        pdf = directory / f'all_communities_ARI_purity{suffix}.pdf'
        with PdfPages(pdf) as pages:
            for name in ['baseline', 'splicecluster']:
                frame = payload[name][1].copy()
                order = {p: i for i, p in enumerate(POPULATION_COLORS)}
                frame['_order'] = frame.majority_label.map(order).fillna(100)
                frame = frame.sort_values(['_order', 'cluster'], kind='stable').reset_index(drop=True)
                count = len(frame)
                fig, axes = plt.subplots(1, 2, figsize=(15, max(4.5, count*.29+1.5)))
                fig.subplots_adjust(left=.29, right=.97, bottom=.09, top=.88, wspace=.30)
                y = np.arange(count)
                colors = [POPULATION_COLORS.get(p, '#525252') for p in frame.majority_label]
                if color_style == 'blue_orange':
                    colors = METHOD_COLORS['Scanpy' if name == 'baseline' else 'SpliceCluster']
                labels = [SHORT_LABELS.get(r.majority_label, r.majority_label) for r in frame.itertuples()]
                for ax, metric, title in zip(axes, ['cluster_purity', 'cluster_ari_1vr'],
                                             ['Purity', 'ARI (one-vs-rest)']):
                    values = frame[metric].to_numpy(dtype=float)
                    ax.barh(y, np.nan_to_num(values, nan=0.0), color=colors,
                            edgecolor='#333333', linewidth=.4, height=.75)
                    finite = values[np.isfinite(values)]
                    ax.set_xlim(min(-.025, float(finite.min())-.03) if finite.size else -.025, 1.10)
                    for i, value in enumerate(values):
                        ax.text(value+.012 if np.isfinite(value) else .01, i,
                                f'{value:.3f}' if np.isfinite(value) else '—', fontsize=8, va='center')
                    ax.set_yticks(y)
                    ax.set_yticklabels(labels if ax is axes[0] else ['']*count, fontsize=8)
                    ax.invert_yaxis()
                    ax.set_title(title)
                    ax.xaxis.grid(alpha=.2, linestyle=':')
                    ax.set_axisbelow(True)
                    ax.tick_params(axis='y', length=0)
                title = 'Scanpy baseline' if name == 'baseline' else 'SpliceCluster'
                fig.suptitle(title + ' · every community', fontsize=13)
                pages.savefig(fig, bbox_inches='tight')
                fig.savefig(directory / f'all_communities__{name}{suffix}.png', dpi=FIGURE_DPI,
                            bbox_inches='tight', facecolor='white')
                plt.close(fig)
        return pdf
    return plot_all_communities


# Source export lines: figure2_search:1233, assembled_figure2:2036
def _define_151_load_solution_payload():
    def load_solution_payload(pair):
        family = next(f for f in FAMILIES if f['id'] == pair['family'])
        base_id, sc_id = pair['baseline_run_id'], pair['splicecluster_run_id']
        for rid, tid in [(base_id, 'baseline'), (sc_id, pair['treatment_id'])]:
            label_path = CACHE_DIR / f'labels__{rid}.npy'
            import_previous_cache(label_path.name)
            if not (USE_CACHE and label_path.exists()):
                graph, _, _ = get_graph(family['hvg'], tid, int(pair['n_neighbors']))
                get_labels(effective_graph(graph, family), family, pair['resolution'],
                           pair['leiden_seed'], rid)
        b = np.load(CACHE_DIR / f'labels__{base_id}.npy', allow_pickle=False).astype(str)
        s = np.load(CACHE_DIR / f'labels__{sc_id}.npy', allow_pickle=False).astype(str)
        xb = get_embedding(family['hvg'], 'baseline', int(pair['n_neighbors']))
        xs_native = get_embedding(family['hvg'], pair['treatment_id'], int(pair['n_neighbors']))
        xs = align_embedding(xs_native, xb) if ALIGN_PROJECTED_UMAP else xs_native.copy()
        result = dict(pair=dict(pair), baseline_labels=b, splicecluster_labels=s,
                      baseline=evaluate_labels(b), splicecluster=evaluate_labels(s),
                      xy_baseline=xb, xy_splicecluster=xs, xy_sc_native=xs_native)
        result['border_baseline'] = border_fields(xb, b)
        result['border_splicecluster'] = border_fields(xs, s)
        result['border_sc_fixed'] = border_fields(xb, s) if EXPORT_FIXED_LAYOUT else None
        return result
    return load_solution_payload


# Source export lines: figure2_search:1257, assembled_figure2:2060
def _define_152_export_solution():
    def export_solution(pair, solution_number, book=None, blue_book=None, show=True):
        payload = load_solution_payload(pair)
        pair = dict(pair)
        for metric, value in payload['baseline'][0].items():
            pair['baseline_'+metric] = value
        for metric, value in payload['splicecluster'][0].items():
            pair['splicecluster_'+metric] = value
            pair['delta_'+metric] = value-payload['baseline'][0][metric]
        directory = PLOT_DIR / f'solution_{solution_number:02d}__{pair["pair_id"]}'
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / 'parameters_and_metrics.json', dict(pair))
        write_json(directory / 'population_colors.json', POPULATION_COLORS)
        write_json(directory / 'method_colors.json', METHOD_COLORS)
        for name in ['baseline', 'splicecluster']:
            evaluated = payload[name]
            for suffix, frame in [('per_cluster', evaluated[1]), ('population_unions', evaluated[2]),
                                  ('representative_clusters', evaluated[3])]:
                frame.to_csv(directory / f'{name}__{suffix}.csv', index=False)
        b, s, _ = representative_values(payload)
        compared = b.add_prefix('scanpy_').join(s.add_prefix('splicecluster_'))
        for metric in ['cluster_purity', 'cluster_ari_1vr', 'majority_label_recall']:
            compared['delta_'+metric] = compared['splicecluster_'+metric]-compared['scanpy_'+metric]
        compared.rename_axis('cell_type').to_csv(directory / 'Figure2b_plotted_values.csv')

        assignments = pd.DataFrame(index=adata.obs_names.copy())
        assignments.index.name = 'cell_id'
        assignments[REFERENCE_KEY] = REFERENCE
        assignments['known_reference'] = KNOWN
        assignments['scanpy_cluster'] = payload['baseline_labels']
        assignments['splicecluster_cluster'] = payload['splicecluster_labels']
        assignments['scanpy_majority_population'] = [payload['baseline'][4][c] for c in payload['baseline_labels']]
        assignments['splicecluster_majority_population'] = [payload['splicecluster'][4][c] for c in payload['splicecluster_labels']]
        for name, xy in [('scanpy', payload['xy_baseline']), ('splicecluster', payload['xy_splicecluster']),
                         ('splicecluster_native', payload['xy_sc_native'])]:
            assignments[name+'_umap1'] = xy[:, 0]
            assignments[name+'_umap2'] = xy[:, 1]
        assignments.to_csv(directory / 'cell_assignments_and_coordinates.csv.gz', compression='gzip')
        pd.crosstab(assignments.scanpy_cluster, assignments.splicecluster_cluster).to_csv(
            directory / 'community_transition_counts.csv')
        annotated = ad.AnnData(obs=assignments.copy())
        annotated.obsm['X_umap_baseline'] = payload['xy_baseline']
        annotated.obsm['X_umap_time_0p35' if pair['t'] == .35 else f'X_umap_time_{number_slug(pair["t"])}'] = payload['xy_splicecluster']
        annotated.uns['figure2_parameters_json'] = json.dumps(dict(pair), default=str)
        annotated.uns['population_colors_json'] = json.dumps(POPULATION_COLORS)
        annotated.write_h5ad(directory / 'figure2_annotations_only.h5ad', compression='gzip')

        a = plt.figure(figsize=(16, 5.8))
        add_umap_panels(a, payload)
        a.text(.01, .94, 'a', fontsize=19, weight='bold')
        save_figure(a, directory / 'Figure2a')
        plt.close(a)
        metric_height = max(6.5, .48*len(FIGURE_TYPES)+1.8)
        total_height = 5.8+metric_height
        metric_fraction = metric_height/total_height
        for color_style in METRIC_COLOR_STYLES:
            suffix = '' if color_style == 'population' else '_blue_orange'
            bfig = plt.figure(figsize=(16, metric_height))
            add_metric_panels(bfig, payload, color_style=color_style)
            bfig.text(.01, .94, 'b', fontsize=19, weight='bold')
            save_figure(bfig, directory / ('Figure2b'+suffix))
            plt.close(bfig)
            combined = plt.figure(figsize=(16, total_height))
            add_umap_panels(combined, payload, bounds=(0, metric_fraction, 1, 1-metric_fraction))
            add_metric_panels(combined, payload, bounds=(0, 0, 1, metric_fraction), color_style=color_style)
            combined.text(.01, .965, 'a', fontsize=20, weight='bold')
            combined.text(.01, metric_fraction-.035, 'b', fontsize=20, weight='bold')
            save_figure(combined, directory / ('Figure2ab'+suffix))
            destination_book = book if color_style == 'population' else blue_book
            if destination_book is not None:
                destination_book.savefig(combined, bbox_inches='tight', facecolor='white')
            if show:
                display(combined)
            plt.close(combined)
        if EXPORT_FIXED_LAYOUT:
            fixed = plt.figure(figsize=(16, 5.8))
            add_umap_panels(fixed, payload, fixed_layout=True)
            fixed.text(.01, .94, 'a', fontsize=19, weight='bold')
            save_figure(fixed, directory / 'Figure2a_fixed_baseline_layout')
            plt.close(fixed)
        for color_style in METRIC_COLOR_STYLES:
            plot_all_communities(payload, directory, color_style=color_style)

        bmet, smet = payload['baseline'][0], payload['splicecluster'][0]
        relative = ((smet['global_ari']/bmet['global_ari']-1)*100
                    if bmet['global_ari'] > 0 else np.nan)
        caption = (
            f'Figure 2. SpliceCluster separates PBMC communities using projected expression. '
        f'(a) Scanpy baseline and SpliceCluster at t={pair["t"]:g}; community colors '
        f'indicate majority Zheng reference populations, shared across panels. Black '
        f'borders and numeric labels identify individual communities. The baseline has '
        f'{bmet["n_clusters"]} communities and SpliceCluster has {smet["n_clusters"]}. '
        f'Known-label global ARI is {bmet["global_ari"]:.4f} and {smet["global_ari"]:.4f}; '
        f'weighted community purity is {bmet["weighted_purity"]:.4f} and '
        f'{smet["weighted_purity"]:.4f}, respectively. '
        f'(b) Purity and one-versus-rest ARI for representative communities of the {len(FIGURE_TYPES)} '
        f'displayed populations. For each method and population, the majority-mapped '
        f'community with the highest one-versus-rest ARI supplies both values. Reference '
        f'types with at least {MIN_FIGURE_CELLS} cells are displayed; a dash indicates no '
        f'majority-mapped community. Community IDs are recorded in the accompanying CSVs. '
        f'The blue/orange version shows SpliceCluster in blue and Scanpy in orange.\n\n'
        f'Parameters: family={pair["family"]}; neighbors={pair["n_neighbors"]}; '
        f'Leiden resolution={pair["resolution"]}; seed={pair["leiden_seed"]}; '
        f'target median fractional change={pair["target"]}; Scanpy={VERSIONS["scanpy"]}.\n'
        f'Selection: {pair["selection_basis"]}.\n'
        f'ARI change={smet["global_ari"]-bmet["global_ari"]:+.4f}; '
        f'relative ARI change={relative:+.2f}%; purity change='
        f'{100*(smet["weighted_purity"]-bmet["weighted_purity"]):+.2f} percentage points.\n')
        (directory / 'figure_caption_and_parameters.txt').write_text(caption, encoding='utf-8')
        print('Exported solution', solution_number, ':', directory.resolve(), flush=True)
        del payload, annotated, assignments
        gc.collect()
        return str(directory.resolve())
    return export_solution


# Source export lines: figure2_replot:422, assembled_replot:456, assembled_figure2:2631
def _define_153_distribution_double_bar():
    def distribution_double_bar(population):
        selected = REFERENCE==population
        total = int(selected.sum())
        fig,axes = plt.subplots(1,2,figsize=(13,4.8),sharey=True)
        frames = []
        for ax,method,labels in zip(axes,['Scanpy','SpliceCluster'],[baseline_labels,projected_labels]):
            values = pd.Series(labels[selected]).value_counts().sort_values(ascending=False,kind='stable')
            fractions = values/total
            ax.bar(np.arange(len(values)),fractions,color=METHOD_COLORS[method],edgecolor='#333333',linewidth=.4)
            ax.set_xticks(np.arange(len(values)))
            ax.set_xticklabels(values.index,rotation=60,fontsize=8)
            ax.set_title(method)
            ax.set_xlabel('Cluster (ranked by reference-population fraction)')
            ax.yaxis.grid(alpha=.2,linestyle=':');ax.set_axisbelow(True)
            for c,count in values.items():
                frames.append(dict(cell_type=population,method=method,cluster=str(c),
                                   n_reference_cells=int(count),fraction=float(count/total)))
        axes[0].set_ylabel('Fraction of all reference cells of this type')
        fig.suptitle(population+f'  |  n={total:,}',fontsize=12)
        fig.subplots_adjust(left=.08,right=.98,bottom=.23,top=.82,wspace=.14)
        return fig,pd.DataFrame(frames)
    return distribution_double_bar


# Source export lines: figure2_replot:445, assembled_replot:479, assembled_figure2:2654
def _define_154_flow_matrix():
    def flow_matrix(mask):
        frame = pd.crosstab(cells.loc[mask,'scanpy_cluster'],cells.loc[mask,'splicecluster_cluster'])
        frame.index = frame.index.astype(str);frame.columns = frame.columns.astype(str)
        return frame
    return flow_matrix


# Source export lines: figure2_replot:451, assembled_replot:485, assembled_figure2:2660
def _define_155_cluster_order():
    def cluster_order(labels,mapping):
        palette_order={p:i for i,p in enumerate(POPULATION_COLORS)}
        counts=pd.Series(labels).value_counts()
        return sorted(counts.index,key=lambda c:(palette_order.get(mapping[str(c)],99),-counts[c],natural_key(c)))
    return cluster_order


# Source export lines: figure2_replot:457, assembled_replot:491, assembled_figure2:2666
def _define_156_flow_double_bar():
    def flow_double_bar(mask,title):
        matrix=flow_matrix(mask)
        total=int(matrix.to_numpy().sum())
        left_order=[c for c in cluster_order(baseline_labels,baseline[4]) if c in matrix.index]
        right_order=[c for c in cluster_order(projected_labels,projected[4]) if c in matrix.columns]
        matrix=matrix.reindex(index=left_order,columns=right_order,fill_value=0)
        gap=.009
        scale=(1-gap*(max(len(left_order),len(right_order))-1))/total
        def segments(counts):
            result={};cursor=0.
            for c,n in counts.items():
                result[c]=(cursor,cursor+n*scale);cursor+=n*scale+gap
            return result
        left=segments(matrix.sum(axis=1));right=segments(matrix.sum(axis=0))
        lcursor={c:lo for c,(lo,hi) in left.items()}
        rcursor={c:lo for c,(lo,hi) in right.items()}
        fig,ax=plt.subplots(figsize=(12,8.5))
        x0,x1=.31,.69
        for c in left_order:
            for d in right_order:
                n=int(matrix.loc[c,d])
                if not n:continue
                a,b=lcursor[c],rcursor[d];height=n*scale
                vertices=[(x0,a),(x0+.16,a),(x1-.16,b),(x1,b),(x1,b+height),
                          (x1-.16,b+height),(x0+.16,a+height),(x0,a+height),(x0,a)]
                codes=[MplPath.MOVETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,
                       MplPath.LINETO,MplPath.CURVE4,MplPath.CURVE4,MplPath.CURVE4,MplPath.CLOSEPOLY]
                color=POPULATION_COLORS.get(baseline[4][c],'#BDBDBD')
                ax.add_patch(PathPatch(MplPath(vertices,codes),facecolor=color,edgecolor='none',alpha=.42,zorder=1))
                lcursor[c]+=height;rcursor[d]+=height
        def draw_nodes(nodes,mapping,x,width,label_x,ha):
            mids=[(lo+hi)/2 for lo,hi in nodes.values()]
            placed=np.array(mids,dtype=float)
            for i in range(1,len(placed)):placed[i]=max(placed[i],placed[i-1]+.027)
            if len(placed) and placed[-1]>.995:
                placed-=placed[-1]-.995
                for i in range(len(placed)-2,-1,-1):placed[i]=min(placed[i],placed[i+1]-.027)
            for (c,(lo,hi)),ymid,ylabel in zip(nodes.items(),mids,placed):
                color=POPULATION_COLORS.get(mapping[c],'#BDBDBD')
                ax.add_patch(Rectangle((x,lo),width,hi-lo,facecolor=color,edgecolor='#222222',linewidth=.5,zorder=3))
                n=round((hi-lo)/scale)
                ax.text(label_x,ylabel,f'c{c}  ({n:,})',ha=ha,va='center',fontsize=8)
                edge=x if ha=='right' else x+width
                ax.plot([edge,label_x+(.006 if ha=='right' else -.006)],[ymid,ylabel],color='#777777',lw=.4)
        draw_nodes(left,baseline[4],.23,.08,.215,'right')
        draw_nodes(right,projected[4],.69,.08,.785,'left')
        ax.text(.27,1.045,'Scanpy',ha='center',fontsize=12)
        ax.text(.73,1.045,'SpliceCluster',ha='center',fontsize=12)
        ax.set_xlim(0,1);ax.set_ylim(-.02,1.08);ax.axis('off')
        used=set(baseline[4][c] for c in left_order)|set(projected[4][c] for c in right_order)
        handles=[Patch(facecolor=color,label=p) for p,color in POPULATION_COLORS.items() if p in used]
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,.015))
        fig.suptitle(title+f'  |  {total:,} cells',fontsize=13,y=.97)
        fig.subplots_adjust(bottom=.20,top=.88,left=.04,right=.96)
        return fig,matrix
    return flow_double_bar


# Source export lines: figure2_replot:537, assembled_replot:571, assembled_figure2:2746
def _define_157_naive_representative_audit():
    def naive_representative_audit():
        target=(REFERENCE==NAIVE_LABEL)&KNOWN
        n_target=int(target.sum());rows=[];members={}
        for method,labels,evaluated in [('Scanpy',baseline_labels,baseline),('SpliceCluster',projected_labels,projected)]:
            rep=evaluated[3].set_index('cell_type').loc[NAIVE_LABEL]
            if pd.isna(rep['cluster']):raise ValueError(f'{method} has no naive-cytotoxic majority community.')
            c=str(rep['cluster']);member=labels==c;members[method]=member
            tp=int((member&target).sum());fp=int((member&KNOWN&~target).sum())
            fn=n_target-tp;tn=int((~member&KNOWN&~target).sum())
            precision=tp/(tp+fp);recall=tp/n_target
            rows.append(dict(method=method,representative_cluster=c,TP=tp,FP=fp,FN=fn,TN=tn,
                n_all=int(member.sum()),n_unknown=int((member&~KNOWN).sum()),n_target_reference=n_target,
                purity=precision,recall=recall,F1=2*precision*recall/(precision+recall),
                ari_1vr=adjusted_rand_score(target[KNOWN],member[KNOWN])))
        audit=pd.DataFrame(rows).set_index('method')
        recruited=target&~members['Scanpy']&members['SpliceCluster']
        departed=target&members['Scanpy']&~members['SpliceCluster']
        movement=pd.DataFrame([dict(reference_population=NAIVE_LABEL,
            retained=int((target&members['Scanpy']&members['SpliceCluster']).sum()),
            recruited=int(recruited.sum()),departed=int(departed.sum()),
            outside_both=int((target&~members['Scanpy']&~members['SpliceCluster']).sum()))])
        origins=cells.loc[members['SpliceCluster'],['scanpy_cluster',REFERENCE_KEY]].copy()
        origins.groupby(['scanpy_cluster',REFERENCE_KEY],dropna=False).size().rename('n_cells').reset_index().to_csv(
            TABLE_DIR/'naive_projected_representative_origins.csv',index=False)
        all_clusters=[]
        for method,labels in [('Scanpy',baseline_labels),('SpliceCluster',projected_labels)]:
            for c in sorted(np.unique(labels),key=natural_key):
                member=labels==c;n_known=int((member&KNOWN).sum());count=int((member&target).sum())
                all_clusters.append(dict(method=method,cluster=c,n_naive=count,n_known=n_known,
                    naive_fraction=count/n_known if n_known else np.nan,
                    naive_recovery=count/n_target,ari_1vr=adjusted_rand_score(target[KNOWN],member[KNOWN])))
        pd.DataFrame(all_clusters).to_csv(TABLE_DIR/'naive_metrics_for_every_cluster.csv',index=False)
        audit.to_csv(TABLE_DIR/'naive_purity_recovery_audit.csv')
        movement.to_csv(TABLE_DIR/'naive_representative_recruitment_counts.csv',index=False)
        union=pd.concat([ev[2].loc[ev[2].cell_type.eq(NAIVE_LABEL)].assign(method=m)
            for m,ev in [('Scanpy',baseline),('SpliceCluster',projected)]],ignore_index=True)
        union.to_csv(TABLE_DIR/'naive_population_union_metrics.csv',index=False)
        return audit,movement,members
    return naive_representative_audit


# Source export lines: figure2_replot:603, assembled_replot:637, assembled_figure2:2812
def _define_158_manuscript_paragraph():
    def manuscript_paragraph(audit):
        b=audit.loc['Scanpy'];s=audit.loc['SpliceCluster']
        if not (s['recall']>b['recall'] and s['ari_1vr']>b['ari_1vr']):
            raise ValueError('The expected recovery/ARI pattern is not present; inspect the audit before using this explanation.')
        return (f'Naive cytotoxic cells illustrated a tradeoff between within-community purity and population coverage. '
        f'The Scanpy representative community was highly enriched for the CD8+/CD45RA+ reference label '
        f'(purity {b["purity"]:.3f}) but contained {int(b["TP"]):,} of the {int(b["n_target_reference"]):,} '
        f'reference cells ({100*b["recall"]:.1f}% recovery). After projection, the SpliceCluster '
        f'representative community contained {int(s["TP"]):,} reference cells ({100*s["recall"]:.1f}% recovery), '
        f'with purity {s["purity"]:.3f}. The broader recovery was accompanied by increased admixture, '
        f'while one-versus-rest ARI increased from {b["ari_1vr"]:.3f} to {s["ari_1vr"]:.3f}. '
        f'Purity therefore described enrichment within the selected community, whereas ARI reflected '
        f'agreement of its membership with the complete reference-versus-rest partition. Together, these '
        f'measures show more extensive co-assignment of naive cytotoxic reference cells within a larger, '
        f'more mixed community. Representative communities were selected independently by the same '
        f'maximum-one-versus-rest-ARI rule in both methods.')
    return manuscript_paragraph


# Source export lines: figure2_replot:730, assembled_replot:764, assembled_figure2:2939
def _define_159_remove_sankey_white_boxes():
    def remove_sankey_white_boxes(fig):
        fig.patch.set_facecolor("white")

        for ax in fig.axes:
            ax.patch.set_visible(False)

        for legend in fig.findobj(match=Legend):
            legend.set_frame_on(False)

        # Preserve colored nodes and ribbons; hide white rectangular overlays.
        for patch in fig.findobj(
            match=lambda artist: isinstance(
                artist, (Rectangle, FancyBboxPatch)
            )
        ):
            if patch is fig.patch:
                continue
            rgba = patch.get_facecolor()
            if rgba[3] > 0 and np.allclose(
                rgba[:3], [1, 1, 1], atol=0.02
            ):
                patch.set_visible(False)

        return fig
    return remove_sankey_white_boxes


# Source export lines: gc_goi_v3:154, assembled_goi:3147
def _define_160__format_exception():
    def _format_exception(error):
        return (
            f"{type(error).__name__}: {error}"
        )
    return _format_exception


# Source export lines: gc_goi_v3:160, assembled_goi:3153
def _define_161__check_10x_directory():
    def _check_10x_directory(path):
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"10x directory does not exist: {path}"
            )

        if not path.is_dir():
            raise NotADirectoryError(
                f"10x path is not a directory: {path}"
            )

        expected_groups = [
            ("matrix.mtx", "matrix.mtx.gz"),
            ("barcodes.tsv", "barcodes.tsv.gz"),
            ("features.tsv", "features.tsv.gz", "genes.tsv", "genes.tsv.gz"),
        ]

        missing = []

        for alternatives in expected_groups:
            if not any(
                (path / filename).exists()
                for filename in alternatives
            ):
                missing.append(
                    " or ".join(alternatives)
                )

        if missing:
            raise FileNotFoundError(
                "The 10x directory is missing: "
                + ", ".join(missing)
                + f"\nDirectory: {path}"
            )
    return _check_10x_directory


# Source export lines: gc_goi_v3:198
def _define_162_read_10x_robust():
    def read_10x_robust(path):
        """
    Read the exact source 10x directory.

    Scanpy cache failures can occur on shared filesystems, so the loader first
    tries cache=True and then retries without cache.
    """
        _check_10x_directory(path)

        failures = []

        for cache in (True, False):
            try:
                print(
                    f"Reading 10x matrix with cache={cache}: {path}"
                )

                object_10x = sc.read_10x_mtx(
                    str(path),
                    var_names="gene_symbols",
                    cache=cache,
                )

                object_10x.var_names_make_unique()
                object_10x.obs_names_make_unique()

                print(
                    "10x matrix loaded:",
                    object_10x.shape,
                )

                return object_10x

            except Exception as error:
                failures.append(
                    (
                        f"sc.read_10x_mtx(cache={cache})",
                        _format_exception(error),
                    )
                )

                print(
                    f"10x attempt failed: "
                f"{_format_exception(error)}"
                )

        detail = "\n".join(
            f"- {method}: {message}"
            for method, message in failures
        )

        raise RuntimeError(
            "Every 10x-reading attempt failed.\n"
        f"Path: {path}\n"
        f"{detail}"
        )
    return read_10x_robust


# Source export lines: gc_goi_v3:256
def _define_163__validate_loom_hdf5():
    def _validate_loom_hdf5(path):
        """
    Perform a lightweight HDF5 structural check before invoking a loom reader.

    This distinguishes an inaccessible/corrupt file from a reader-version
    problem. The function does not load the expression matrices.
    """
        try:
            import h5py
        except ImportError:
            print(
                "h5py is unavailable; skipping the lightweight loom "
            "structure check."
            )
            return

        try:
            with h5py.File(path, "r") as handle:
                top_level = set(handle.keys())

                required = {
                    "row_attrs",
                    "col_attrs",
                }

                if not required.issubset(top_level):
                    raise ValueError(
                        "The file opened as HDF5 but does not contain the "
                    "expected loom row_attrs and col_attrs groups. "
                    f"Top-level keys: {sorted(top_level)}"
                    )

                if (
                    "matrix" not in top_level
                    and "layers" not in top_level
                ):
                    raise ValueError(
                        "The file lacks both a main matrix and a layers group."
                    )

        except OSError as error:
            raise OSError(
                "The loom file could not be opened as HDF5. It may be "
            "incomplete, corrupted, inaccessible on the server, or not "
            "a loom file.\n"
            f"Path: {path}\n"
            f"Original error: {error}"
            ) from error
    return _validate_loom_hdf5


# Source export lines: gc_goi_v3:306
def _define_164__repair_velocyto_layers():
    def _repair_velocyto_layers(loom_object):
        """
    Normalize reader differences while preserving velocyto semantics.

    Some readers place the spliced matrix in X rather than in
    layers['spliced']. In that case, copy X into the expected layer.
    """
        if "spliced" not in loom_object.layers:
            if loom_object.X is None:
                raise KeyError(
                    "The loom reader returned neither layers['spliced'] "
                "nor a usable X matrix."
                )

            loom_object.layers[
                "spliced"
            ] = loom_object.X.copy()

            print(
                "Added layers['spliced'] from loom X."
            )

        if "unspliced" not in loom_object.layers:
            raise KeyError(
                "The loom object does not contain layers['unspliced']. "
            "This does not appear to be a usable velocyto loom file."
            )

        for layer in (
            "spliced",
            "unspliced",
            "ambiguous",
        ):
            if layer not in loom_object.layers:
                continue

            matrix = loom_object.layers[layer]

            if sp.issparse(matrix):
                loom_object.layers[layer] = (
                    matrix.tocsr().astype(
                        np.float32,
                        copy=False,
                    )
                )
            else:
                loom_object.layers[layer] = (
                    np.asarray(
                        matrix,
                        dtype=np.float32,
                    )
                )

        return loom_object
    return _repair_velocyto_layers


# Source export lines: gc_goi_v3:362
def _define_165_read_loom_robust():
    def read_loom_robust(path):
        """
    Read a velocyto loom file with several version-compatible fallbacks.

    Attempt order:
      1. scvelo.read with and without cache, when available;
      2. scanpy.read with and without cache;
      3. scanpy.read_loom;
      4. anndata.read_loom.

    Every failure is retained and included in the final diagnostic.
    """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Loom file does not exist: {path}"
            )

        if not path.is_file():
            raise FileNotFoundError(
                f"Loom path is not a regular file: {path}"
            )

        if path.stat().st_size == 0:
            raise OSError(
                f"Loom file is empty: {path}"
            )

        _validate_loom_hdf5(
            str(path)
        )

        attempts = []

        scvelo_reader = getattr(
            scv,
            "read",
            None,
        )

        if callable(scvelo_reader):
            attempts.extend(
                [
                    (
                        "scv.read(cache=True)",
                        lambda: scvelo_reader(
                            str(path),
                            cache=True,
                        ),
                    ),
                    (
                        "scv.read(cache=False)",
                        lambda: scvelo_reader(
                            str(path),
                            cache=False,
                        ),
                    ),
                ]
            )

        attempts.extend(
            [
                (
                    "sc.read(cache=True)",
                    lambda: sc.read(
                        str(path),
                        cache=True,
                    ),
                ),
                (
                    "sc.read(cache=False)",
                    lambda: sc.read(
                        str(path),
                        cache=False,
                    ),
                ),
            ]
        )

        scanpy_read_loom = getattr(
            sc,
            "read_loom",
            None,
        )

        if callable(scanpy_read_loom):
            attempts.append(
                (
                    "sc.read_loom(sparse=True)",
                    lambda: scanpy_read_loom(
                        str(path),
                        sparse=True,
                    ),
                )
            )

        anndata_read_loom = getattr(
            ad,
            "read_loom",
            None,
        )

        if callable(anndata_read_loom):
            attempts.append(
                (
                    "anndata.read_loom(sparse=True)",
                    lambda: anndata_read_loom(
                        str(path),
                        sparse=True,
                    ),
                )
            )

        failures = []

        for method_name, reader in attempts:
            try:
                print(
                    f"Trying loom reader: {method_name}"
                )

                loom_object = reader()

                if loom_object is None:
                    raise RuntimeError(
                        "Reader returned None."
                    )

                loom_object.var_names_make_unique()
                loom_object.obs_names_make_unique()
                loom_object = _repair_velocyto_layers(
                    loom_object
                )

                print(
                    f"Loom loaded with {method_name}: "
                f"{loom_object.shape}"
                )
                print(
                    "Loom layers:",
                    list(
                        loom_object.layers.keys()
                    ),
                )

                return loom_object

            except Exception as error:
                message = _format_exception(
                    error
                )

                failures.append(
                    (
                        method_name,
                        message,
                    )
                )

                print(
                    f"Loom reader failed: "
                f"{method_name}: {message}"
                )

        detail = "\n".join(
            f"- {method}: {message}"
            for method, message in failures
        )

        missing_loompy = any(
            (
                "loompy" in message.lower()
                or "no module named 'loompy'" in message.lower()
            )
            for _, message in failures
        )

        guidance = ""

        if missing_loompy:
            guidance = (
                "\nAt least one reader reported that loompy is missing. "
            "Install it in the active environment, for example:\n"
            "  python -m pip install loompy\n"
            "or:\n"
            "  conda install -c conda-forge loompy\n"
            )

        raise RuntimeError(
            "Every available loom-reading method failed.\n"
        f"Path: {path}\n"
        f"{detail}"
        f"{guidance}\n"
        "The loader has already ruled out a missing path, an empty file, "
        "and obvious top-level HDF5/loom structural damage."
        )
    return read_loom_robust


# Source export lines: gc_goi_v3:565, assembled_goi:3558
def _define_166__basic_barcode_normalization():
    def _basic_barcode_normalization(index):
        values = index.astype(str)

        values = pd.Index(
            [
                value.split(":")[-1]
                for value in values
            ]
        )

        values = pd.Index(
            [
                value.replace(".", "-")
                for value in values
            ]
        )

        return values
    return _basic_barcode_normalization


# Source export lines: gc_goi_v3:585, assembled_goi:3578
def _define_167__strip_trailing_x():
    def _strip_trailing_x(index):
        return pd.Index(
            [
                value[:-1]
                if value.lower().endswith("x")
                else value
                for value in index.astype(str)
            ]
        )
    return _strip_trailing_x


# Source export lines: gc_goi_v3:596, assembled_goi:3589
def _define_168__ensure_dash_one():
    def _ensure_dash_one(index):
        return pd.Index(
            [
                value
                if value.endswith("-1")
                else f"{value}-1"
                for value in index.astype(str)
            ]
        )
    return _ensure_dash_one


# Source export lines: gc_goi_v3:607, assembled_goi:3600
def _define_169__remove_dash_one():
    def _remove_dash_one(index):
        return pd.Index(
            [
                value[:-2]
                if value.endswith("-1")
                else value
                for value in index.astype(str)
            ]
        )
    return _remove_dash_one


# Source export lines: gc_goi_v3:618, assembled_goi:3611
def _define_170__barcode_candidates():
    def _barcode_candidates(index):
        basic = _basic_barcode_normalization(
            index
        )

        candidates = {
            "basic": basic,
            "strip_x": _strip_trailing_x(
                basic
            ),
            "ensure_-1": _ensure_dash_one(
                basic
            ),
            "strip_x_then_ensure_-1": _ensure_dash_one(
                _strip_trailing_x(
                    basic
                )
            ),
            "remove_-1": _remove_dash_one(
                basic
            ),
            "strip_x_then_remove_-1": _remove_dash_one(
                _strip_trailing_x(
                    basic
                )
            ),
        }

        return candidates
    return _barcode_candidates


# Source export lines: gc_goi_v3:649, assembled_goi:3642
def _define_171__choose_barcode_pair():
    def _choose_barcode_pair(
        tenx_index,
        loom_index,
    ):
        tenx_candidates = _barcode_candidates(
            tenx_index
        )

        loom_candidates = _barcode_candidates(
            loom_index
        )

        best = None
        diagnostics = []

        for tenx_name, tenx_values in tenx_candidates.items():
            for loom_name, loom_values in loom_candidates.items():
                overlap = len(
                    set(tenx_values)
                    & set(loom_values)
                )

                diagnostics.append(
                    {
                        "tenx_transform": tenx_name,
                        "loom_transform": loom_name,
                        "overlap": int(overlap),
                    }
                )

                candidate = (
                    int(overlap),
                    tenx_name,
                    loom_name,
                    tenx_values,
                    loom_values,
                )

                if (
                    best is None
                    or candidate[0] > best[0]
                ):
                    best = candidate

        diagnostics_table = pd.DataFrame(
            diagnostics
        ).sort_values(
            "overlap",
            ascending=False,
        )

        print(
            "Top barcode-normalization candidates:"
        )
        display(
            diagnostics_table.head(10)
        )

        (
            overlap,
            tenx_name,
            loom_name,
            tenx_values,
            loom_values,
        ) = best

        if overlap == 0:
            raise ValueError(
                "No shared barcodes were found after testing the standard "
            "prefix, dot/dash, -1, and trailing-x normalizations."
            )

        if tenx_values.has_duplicates:
            raise ValueError(
                f"The selected 10x barcode transform {tenx_name!r} "
            "created duplicate cell names."
            )

        if loom_values.has_duplicates:
            raise ValueError(
                f"The selected loom barcode transform {loom_name!r} "
            "created duplicate cell names."
            )

        print(
            "Selected barcode transformations:",
            f"10x={tenx_name}, loom={loom_name}, shared={overlap}",
        )

        return (
            tenx_values,
            loom_values,
            diagnostics_table,
        )
    return _choose_barcode_pair


# Source export lines: gc_goi_v3:745, assembled_goi:3738
def _define_172_load_and_merge_source_data():
    def load_and_merge_source_data(
        mtx_dir,
        loom_path,
    ):
        object_10x = read_10x_robust(
            mtx_dir
        )

        loom_object = read_loom_robust(
            loom_path
        )

        (
            object_10x.obs_names,
            loom_object.obs_names,
            barcode_diagnostics,
        ) = _choose_barcode_pair(
            object_10x.obs_names,
            loom_object.obs_names,
        )

        shared = np.intersect1d(
            object_10x.obs_names.to_numpy(),
            loom_object.obs_names.to_numpy(),
        )

        if shared.size == 0:
            raise RuntimeError(
                "Barcode harmonization reported overlap, but the final "
            "intersection was empty."
            )

        print(
            f"Subsetting both inputs to {shared.size:,} shared cells."
        )

        object_10x = object_10x[
            shared
        ].copy()

        loom_object = loom_object[
            shared
        ].copy()

        print("Merging 10x and velocyto loom...")

        merged = scv.utils.merge(
            object_10x,
            loom_object,
        )

        # Preserve the shared-cell order explicitly.
        final_shared = np.intersect1d(
            shared,
            merged.obs_names.to_numpy(),
        )

        merged = merged[
            final_shared
        ].copy()

        merged.var_names_make_unique()
        merged.obs_names_make_unique()

        if "spliced" not in merged.layers:
            raise KeyError(
                "Merged object is missing layers['spliced']."
            )

        if "unspliced" not in merged.layers:
            raise KeyError(
                "Merged object is missing layers['unspliced']."
            )

        barcode_diagnostics.to_csv(
            OUTPUT_DIR
            / "barcode_normalization_diagnostics.csv",
            index=False,
        )

        print("Merged adata:", merged.shape)
        print(
            "Merged layers:",
            list(
                merged.layers.keys()
            ),
        )

        return merged
    return load_and_merge_source_data


# Source export lines: gc_goi_v3:1065
def _define_173_present_genes():
    def present_genes(adata, genes):
        """
    Resolve every requested gene independently, preserving request order.
    """
        exact = set(map(str, adata.var_names))
        lower_map = {}

        for gene in map(str, adata.var_names):
            lower_map.setdefault(gene.lower(), gene)

        resolved = []

        for gene in genes:
            if gene in exact:
                resolved.append(gene)
            elif gene.lower() in lower_map:
                resolved.append(lower_map[gene.lower()])

        return list(dict.fromkeys(resolved))
    return present_genes


# Source export lines: gc_goi_v3:1086
def _define_174_compute_projected_expression():
    def compute_projected_expression(
        adata,
        t,
        base_layer="Ms",
        velocity_layer="velocity",
        clip_negative=True,
    ):
        """
    Source-notebook projection: Xhat(t) = X0 + t * velocity.
    """
        X0 = adata.layers[base_layer]
        velocity = adata.layers[velocity_layer]

        if X0.shape != velocity.shape:
            raise ValueError(
                f"Shape mismatch: {X0.shape} versus {velocity.shape}."
            )

        if sp.issparse(X0) or sp.issparse(velocity):
            X0_csr = (
                X0.tocsr()
                if sp.issparse(X0)
                else sp.csr_matrix(X0)
            )
            velocity_csr = (
                velocity.tocsr()
                if sp.issparse(velocity)
                else sp.csr_matrix(velocity)
            )

            projected = (
                X0_csr + float(t) * velocity_csr
            ).tocsr()

            if clip_negative:
                projected.data = np.clip(
                    projected.data,
                    0,
                    None,
                )
                projected.eliminate_zeros()

            return projected.astype(
                np.float32,
                copy=False,
            )

        projected = (
            np.asarray(X0, dtype=np.float32)
            + float(t)
            * np.asarray(velocity, dtype=np.float32)
        )

        if clip_negative:
            projected = np.clip(
                projected,
                0,
                None,
            )

        output = np.array(
            projected,
            dtype=np.float32,
            order="C",
            copy=True,
        )
        output.setflags(write=True)
        return output
    return compute_projected_expression


# Source export lines: gc_goi_v3:1156
def _define_175_run_scanpy_state():
    def run_scanpy_state(
        adata,
        matrix,
        *,
        pca_key,
        neighbors_key,
        umap_key,
        cluster_key,
        n_pcs,
        n_neighbors,
        resolution,
        min_dist,
        use_highly_variable,
    ):
        """
    Run PCA, neighbors, UMAP, and Leiden on a temporary object and copy
    the results back under stable source-pipeline keys.
    """
        working = adata.copy()
        working.X = matrix

        maximum_pcs = min(
            max(50, int(n_pcs)),
            working.n_obs - 1,
            working.n_vars - 1,
        )

        if maximum_pcs < 2:
            raise ValueError(
                "Too few observations or variables for PCA."
            )

        sc.pp.pca(
            working,
            n_comps=maximum_pcs,
            use_highly_variable=(
                bool(use_highly_variable)
                and "highly_variable" in working.var
            ),
            svd_solver="arpack",
            random_state=RANDOM_STATE,
        )

        pca = np.array(
            working.obsm["X_pca"],
            dtype=np.float32,
            order="C",
            copy=True,
        )
        pca.setflags(write=True)
        working.obsm["X_pca"] = pca

        sc.pp.neighbors(
            working,
            n_neighbors=int(n_neighbors),
            n_pcs=int(n_pcs),
            use_rep="X_pca",
            metric="cosine",
            random_state=RANDOM_STATE,
        )

        sc.tl.leiden(
            working,
            resolution=float(resolution),
            key_added="_leiden_tmp",
            random_state=RANDOM_STATE,
        )

        sc.tl.umap(
            working,
            min_dist=float(min_dist),
            random_state=RANDOM_STATE,
        )

        adata.obsm[pca_key] = working.obsm["X_pca"].copy()
        adata.obs[cluster_key] = working.obs["_leiden_tmp"].copy()
        adata.obsm[umap_key] = working.obsm["X_umap"].copy()
        adata.uns[neighbors_key] = working.uns["neighbors"].copy()

        adata.obsp[
            f"{neighbors_key}_distances"
        ] = working.obsp["distances"].copy()

        adata.obsp[
            f"{neighbors_key}_connectivities"
        ] = working.obsp["connectivities"].copy()
    return run_scanpy_state


# Source export lines: gc_goi_v3:1244, assembled_goi:4237
def _define_176_build_baseline_and_projected():
    def build_baseline_and_projected(adata):
        if "highly_variable" not in adata.var:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=min(
                    BASELINE_HVGS,
                    adata.n_vars,
                ),
                flavor="seurat",
                subset=False,
            )

        run_scanpy_state(
            adata,
            adata.X,
            pca_key="X_pca_baseline",
            neighbors_key="neighbors_baseline",
            umap_key="X_umap_baseline",
            cluster_key="leiden_baseline",
            n_pcs=BASELINE_PCS,
            n_neighbors=BASELINE_NEIGHBORS,
            resolution=BASELINE_RESOLUTION,
            min_dist=BASELINE_UMAP_MIN_DIST,
            use_highly_variable=True,
        )

        projected_key = f"X_proj_t{T_ALIAS}"

        adata.layers[projected_key] = (
            compute_projected_expression(
                adata,
                T,
            )
        )

        run_scanpy_state(
            adata,
            adata.layers[projected_key],
            pca_key=f"X_pca_t{T_ALIAS}",
            neighbors_key=f"neighbors_t{T_ALIAS}",
            umap_key=f"X_umap_time_{T_ALIAS}",
            cluster_key=f"leiden_t{T_ALIAS}",
            n_pcs=PROJECTED_PCS,
            n_neighbors=PROJECTED_NEIGHBORS,
            resolution=PROJECTED_RESOLUTION,
            min_dist=PROJECTED_UMAP_MIN_DIST,
            use_highly_variable=True,
        )
    return build_baseline_and_projected


# Source export lines: gc_goi_v3:1447, assembled_goi:4440
def _define_177_matrix_columns():
    def matrix_columns(
        matrix,
        columns,
    ):
        if sp.issparse(matrix):
            return matrix[:, columns].toarray()

        return np.asarray(matrix)[:, columns]
    return matrix_columns


# Source export lines: gc_goi_v3:1457, assembled_goi:4450
def _define_178_delta_df_from_velocity():
    def delta_df_from_velocity(
        adata,
        genes,
        t,
    ):
        genes = present_genes(
            adata,
            genes,
        )

        if not genes:
            return pd.DataFrame(
                index=adata.obs_names
            )

        columns = [
            int(
                np.flatnonzero(
                    adata.var_names == gene
                )[0]
            )
            for gene in genes
        ]

        velocity = adata.layers["velocity"]

        values = matrix_columns(
            velocity,
            columns,
        )

        return pd.DataFrame(
            float(t) * values,
            index=adata.obs_names,
            columns=genes,
        )
    return delta_df_from_velocity


# Source export lines: gc_goi_v3:1495, assembled_goi:4488
def _define_179_zscore_columns_df():
    def zscore_columns_df(frame):
        scale = frame.std(
            axis=0,
            ddof=1,
        ).replace(
            0,
            np.nan,
        )

        output = (
            frame - frame.mean(axis=0)
        ) / (
            scale + 1e-9
        )

        return output.fillna(0.0)
    return zscore_columns_df


# Source export lines: gc_goi_v3:1513, assembled_goi:4506
def _define_180_delta_module_score():
    def delta_module_score(
        adata,
        genes,
        t,
    ):
        frame = delta_df_from_velocity(
            adata,
            genes,
            t,
        )

        if frame.empty:
            return pd.Series(
                np.nan,
                index=adata.obs_names,
            )

        return zscore_columns_df(
            frame
        ).mean(
            axis=1
        )
    return delta_module_score


# Source export lines: gc_goi_v3:1537, assembled_goi:4530
def _define_181_build_delta_goi_analysis():
    def build_delta_goi_analysis(
        adata,
        *,
        config,
    ):
        goi = config["goi_genes"]

        delta_frame = delta_df_from_velocity(
            adata,
            goi,
            T,
        )

        if delta_frame.empty:
            raise ValueError(
                f"No genes found for {config['display_name']}."
            )

        representation = np.array(
            zscore_columns_df(
                delta_frame
            ).to_numpy(),
            dtype=np.float32,
            order="C",
            copy=True,
        )
        representation.setflags(
            write=True
        )

        adata.obsm[
            config["rep_key"]
        ] = representation

        sc.pp.neighbors(
            adata,
            use_rep=config["rep_key"],
            n_neighbors=DELTA_NEIGHBORS,
            metric="cosine",
            key_added=config["neighbors_key"],
            random_state=RANDOM_STATE,
        )

        sc.tl.leiden(
            adata,
            neighbors_key=config["neighbors_key"],
            key_added=config["cluster_key"],
            resolution=DELTA_RESOLUTION,
            random_state=RANDOM_STATE,
        )

        sc.tl.umap(
            adata,
            neighbors_key=config["neighbors_key"],
            min_dist=DELTA_UMAP_MIN_DIST,
            random_state=RANDOM_STATE,
        )

        adata.obsm[
            config["umap_key"]
        ] = adata.obsm[
            "X_umap"
        ].copy()

        for program_name, genes in config[
            "resolved_programs"
        ].items():
            adata.obs[
                f"compDelta_{program_name}_t3"
            ] = delta_module_score(
                adata,
                genes,
                T,
            )

        positive_column = (
            f"compDelta_{config['axis_positive']}_t3"
        )
        negative_column = (
            f"compDelta_{config['axis_negative']}_t3"
        )

        adata.obs[
            config["axis_key"]
        ] = (
            adata.obs[
                positive_column
            ].astype(float)
            - adata.obs[
                negative_column
            ].astype(float)
        )

        return delta_frame
    return build_delta_goi_analysis


# Source export lines: gc_goi_v3:1701, assembled_goi:4694
def _define_182_make_dotplot_objects():
    def make_dotplot_objects(
        adata,
        *,
        delta_frame,
        cluster_key,
    ):
        delta_object = sc.AnnData(
            X=delta_frame.to_numpy(),
            obs=pd.DataFrame(
                {
                    "cluster": adata.obs[
                        cluster_key
                    ].astype(str).to_numpy(),
                },
                index=adata.obs_names,
            ),
            var=pd.DataFrame(
                index=delta_frame.columns,
            ),
        )

        delta_object.obs[
            "cluster"
        ] = delta_object.obs[
            "cluster"
        ].astype(
            "category"
        )

        columns = [
            int(
                np.flatnonzero(
                    adata.var_names == gene
                )[0]
            )
            for gene in delta_frame.columns
        ]

        baseline_values = matrix_columns(
            adata.layers["Ms"],
            columns,
        )

        baseline_object = sc.AnnData(
            X=baseline_values,
            obs=pd.DataFrame(
                {
                    "cluster": adata.obs[
                        cluster_key
                    ].astype(str).to_numpy(),
                },
                index=adata.obs_names,
            ),
            var=pd.DataFrame(
                index=delta_frame.columns,
            ),
        )

        baseline_object.obs[
            "cluster"
        ] = baseline_object.obs[
            "cluster"
        ].astype(
            "category"
        )

        return (
            delta_object,
            baseline_object,
        )
    return make_dotplot_objects


# Source export lines: gc_goi_v3:2000
def _define_183_minmax_columns():
    def minmax_columns(matrix):
        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        minimum = np.nanmin(
            matrix,
            axis=0,
        )
        maximum = np.nanmax(
            matrix,
            axis=0,
        )

        scale = maximum - minimum

        output = np.zeros_like(
            matrix,
            dtype=np.float64,
        )

        nonconstant = scale > 0

        output[:, nonconstant] = (
            matrix[:, nonconstant]
            - minimum[nonconstant]
        ) / scale[nonconstant]

        return output
    return minmax_columns


# Source export lines: gc_goi_v3:2032
def _define_184_zscore_array():
    def zscore_array(matrix):
        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        mean = np.nanmean(
            matrix,
            axis=0,
        )
        standard_deviation = np.nanstd(
            matrix,
            axis=0,
            ddof=1,
        )

        standard_deviation[
            ~np.isfinite(
                standard_deviation
            )
            | (
                standard_deviation
                < 1e-9
            )
        ] = 1.0

        output = (
            matrix - mean
        ) / standard_deviation

        output[
            ~np.isfinite(output)
        ] = 0.0

        return output
    return zscore_array


# Source export lines: gc_goi_v3:2069
def _define_185_reduce_geometry():
    def reduce_geometry(
        matrix,
        maximum_dimensions=20,
    ):
        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        maximum_valid = min(
            matrix.shape[0] - 1,
            matrix.shape[1],
            int(maximum_dimensions),
        )

        if maximum_valid < 2:
            raise ValueError(
                "At least two geometry dimensions are required."
            )

        if matrix.shape[1] > maximum_valid:
            return PCA(
                n_components=maximum_valid,
                svd_solver="full",
                random_state=RANDOM_STATE,
            ).fit_transform(
                matrix
            )

        return matrix.copy()
    return reduce_geometry


# Source export lines: gc_goi_v3:2101
def _define_186_geodesic_distance_matrix():
    def geodesic_distance_matrix(
        matrix,
        *,
        n_neighbors,
    ):
        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        n_cells = matrix.shape[0]

        if n_cells < 3:
            raise ValueError(
                "At least three cells are required."
            )

        k = max(
            2,
            min(
                int(n_neighbors),
                n_cells - 1,
            ),
        )

        model = NearestNeighbors(
            n_neighbors=k + 1,
            metric="euclidean",
            n_jobs=N_JOBS,
        )

        model.fit(matrix)

        distances, neighbors = model.kneighbors(
            matrix,
            return_distance=True,
        )

        distances = distances[:, 1:]
        neighbors = neighbors[:, 1:]

        rows = np.repeat(
            np.arange(n_cells),
            k,
        )

        graph = sp.csr_matrix(
            (
                distances.ravel(),
                (
                    rows,
                    neighbors.ravel(),
                ),
            ),
            shape=(
                n_cells,
                n_cells,
            ),
        )

        graph = graph.maximum(
            graph.T
        )

        geodesic = shortest_path(
            graph,
            directed=False,
            unweighted=False,
        )

        finite = np.isfinite(
            geodesic
        )

        if not finite.any():
            raise RuntimeError(
                "No finite geodesic distances were produced."
            )

        maximum_finite = float(
            np.max(
                geodesic[finite]
            )
        )

        if maximum_finite <= 0:
            maximum_finite = 1.0

        geodesic[
            ~finite
        ] = (
            1.5
            * maximum_finite
        )

        geodesic[
            geodesic < 0
        ] = 0.0

        np.fill_diagonal(
            geodesic,
            0.0,
        )

        return geodesic
    return geodesic_distance_matrix


# Source export lines: gc_goi_v3:2208
def _define_187_pairwise_distance_entropy():
    def pairwise_distance_entropy(
        geodesic,
        *,
        bins=10,
    ):
        values = geodesic[
            np.triu_indices(
                geodesic.shape[0],
                k=1,
            )
        ]

        values = values[
            np.isfinite(values)
            & (values > 0)
        ]

        counts, _ = np.histogram(
            values,
            bins=bins,
        )

        probabilities = counts[
            counts > 0
        ].astype(float)

        probabilities /= (
            probabilities.sum()
        )

        return float(
            entropy(
                probabilities,
                base=bins,
            )
        )
    return pairwise_distance_entropy


# Source export lines: gc_goi_v3:2246
def _define_188_homology_entropy():
    def homology_entropy(
        geodesic,
        *,
        bins,
    ):
        distances = np.asarray(
            geodesic,
            dtype=np.float64,
        ).copy()

        n_cells = distances.shape[0]

        zero_off_diagonal = (
            (distances == 0)
            & ~np.eye(
                n_cells,
                dtype=bool,
            )
        )

        distances[
            zero_off_diagonal
        ] = np.finfo(
            float
        ).eps

        mst = minimum_spanning_tree(
            sp.csr_matrix(
                distances
            )
        )

        death_times = np.asarray(
            mst.data,
            dtype=float,
        )

        if death_times.size == 0:
            return np.nan

        counts, _ = np.histogram(
            death_times,
            bins=int(bins),
        )

        probabilities = counts[
            counts > 0
        ].astype(float)

        probabilities /= (
            probabilities.sum()
        )

        value = float(
            entropy(
                probabilities,
                base=int(bins),
            )
        )

        return float(
            np.log(
                max(
                    value,
                    np.finfo(float).eps,
                )
            )
        )
    return homology_entropy


# Source export lines: gc_goi_v3:2316
def _define_189_vector_magnitude_score():
    def vector_magnitude_score(
        matrix,
        *,
        repetitions,
        seed,
    ):
        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        n_cells, n_dimensions = (
            matrix.shape
        )

        reduced_dimensions = min(
            5,
            n_dimensions,
            n_cells - 1,
        )

        if reduced_dimensions < 1:
            return np.nan

        if n_dimensions > reduced_dimensions:
            reduced = PCA(
                n_components=reduced_dimensions,
                random_state=seed,
            ).fit_transform(
                matrix
            )
        else:
            reduced = matrix.copy()

        reduced = minmax_columns(
            reduced
        )

        n_clusters = min(
            max(
                2,
                n_cells
                // VECTOR_CELLS_PER_KMEANS_CLUSTER,
            ),
            VECTOR_MAX_KMEANS_CLUSTERS,
            n_cells,
        )

        total_score = 0.0
        total_paths = 0

        for repetition in range(
            int(repetitions)
        ):
            model = KMeans(
                n_clusters=n_clusters,
                random_state=(
                    seed
                    + repetition
                ),
                n_init=10,
            )

            centers = model.fit(
                reduced
            ).cluster_centers_

            center_distances = pairwise_distances(
                centers,
                metric="euclidean",
            )

            upper = center_distances[
                np.triu_indices(
                    n_clusters,
                    k=1,
                )
            ]

            positive = upper[
                upper > 0
            ]

            if positive.size == 0:
                continue

            threshold = float(
                np.percentile(
                    positive,
                    20,
                )
            )

            for start in range(
                n_clusters
            ):
                remaining = list(
                    range(
                        n_clusters
                    )
                )
                remaining.remove(
                    start
                )

                current = start
                first_center = centers[
                    start
                ]
                last_center = first_center

                while remaining:
                    distances = np.linalg.norm(
                        centers[
                            remaining
                        ]
                        - centers[
                            current
                        ],
                        axis=1,
                    )

                    nearest_position = int(
                        np.argmin(
                            distances
                        )
                    )

                    if (
                        distances[
                            nearest_position
                        ]
                        > threshold
                    ):
                        break

                    current = remaining.pop(
                        nearest_position
                    )
                    last_center = centers[
                        current
                    ]

                displacement = (
                    last_center
                    - first_center
                )

                total_score += float(
                    np.linalg.norm(
                        displacement,
                        ord=reduced_dimensions,
                    )
                )

                total_paths += 1

        return (
            total_score
            / total_paths
            if total_paths
            else np.nan
        )
    return vector_magnitude_score


# Source export lines: gc_goi_v3:2481
def _define_190_normalized_curve():
    def normalized_curve(values):
        values = np.asarray(
            values,
            dtype=np.float64,
        )

        minimum = float(
            np.min(values)
        )
        maximum = float(
            np.max(values)
        )

        if maximum <= minimum:
            return np.zeros_like(
                values
            )

        return (
            values - minimum
        ) / (
            maximum - minimum
        )
    return normalized_curve


# Source export lines: gc_goi_v3:2506
def _define_191_ripley_contrast_score():
    def ripley_contrast_score(
        matrix,
        geodesic,
        *,
        shared_random_reference,
        n_neighbors,
    ):
        random_geodesic = (
            geodesic_distance_matrix(
                shared_random_reference,
                n_neighbors=n_neighbors,
            )
        )

        def reach_curve(
            distance_matrix,
        ):
            maximum_distance = float(
                np.max(
                    distance_matrix
                )
            )

            thresholds = np.linspace(
                0,
                maximum_distance + 1.0,
                RIPLEY_THRESHOLDS,
            )

            values = [
                np.sum(
                    distance_matrix
                    < threshold
                )
                / distance_matrix.shape[0]
                for threshold
                in thresholds
            ]

            return normalized_curve(
                values
            )

        observed_curve = reach_curve(
            geodesic
        )

        random_curve = reach_curve(
            random_geodesic
        )

        keep = (
            observed_curve
            + random_curve
        ) != 2.0

        if not np.any(keep):
            return 0.0

        difference = np.abs(
            observed_curve[keep]
            - random_curve[keep]
        )

        return float(
            _TRAPEZOID(
                difference,
                dx=(
                    1.0
                    / difference.size
                ),
            )
        )
    return ripley_contrast_score


# Source export lines: gc_goi_v3:2581
def _define_192_mutual_knn_reachability():
    def mutual_knn_reachability(
        geodesic,
        neighbor_proportion,
    ):
        n_cells = geodesic.shape[0]

        n_neighbors = max(
            1,
            min(
                n_cells - 1,
                int(
                    n_cells
                    * neighbor_proportion
                ),
            ),
        )

        order = np.argsort(
            geodesic,
            axis=1,
        )[
            :,
            1:n_neighbors + 1,
        ]

        rows = np.repeat(
            np.arange(
                n_cells
            ),
            n_neighbors,
        )

        directed = sp.csr_matrix(
            (
                np.ones(
                    rows.size,
                    dtype=np.int8,
                ),
                (
                    rows,
                    order.ravel(),
                ),
            ),
            shape=(
                n_cells,
                n_cells,
            ),
        )

        mutual = directed.multiply(
            directed.T
        )

        (
            n_components,
            component_labels,
        ) = connected_components(
            mutual,
            directed=False,
            return_labels=True,
        )

        component_sizes = np.bincount(
            component_labels,
            minlength=n_components,
        )

        reachability = (
            component_sizes[
                component_labels
            ]
            / n_cells
        )

        return float(
            np.median(
                reachability
            )
        )
    return mutual_knn_reachability


# Source export lines: gc_goi_v3:2662
def _define_193_connectivity_auc_score():
    def connectivity_auc_score(
        matrix,
        *,
        shared_internal_indices,
    ):
        curves = []

        for indices in (
            shared_internal_indices
        ):
            subset = matrix[
                indices
            ]

            geodesic = (
                geodesic_distance_matrix(
                    subset,
                    n_neighbors=min(
                        DEFAULT_GEODESIC_NEIGHBORS,
                        subset.shape[0] - 1,
                    ),
                )
            )

            curve = [
                mutual_knn_reachability(
                    geodesic,
                    proportion,
                )
                for proportion
                in CONNECTIVITY_PROPORTIONS
            ]

            curves.append(
                curve
            )

        median_curve = np.median(
            np.asarray(
                curves
            ),
            axis=0,
        )

        normalized_x = (
            CONNECTIVITY_PROPORTIONS
            / np.max(
                CONNECTIVITY_PROPORTIONS
            )
        )

        return float(
            _TRAPEZOID(
                median_curve,
                x=normalized_x,
            )
        )
    return connectivity_auc_score


# Source export lines: gc_goi_v3:2721
def _define_194_compute_five_scores_paired():
    def compute_five_scores_paired(
        matrix,
        *,
        shared_random_reference,
        shared_internal_indices,
        seed,
    ):
        matrix = minmax_columns(
            matrix
        )

        n_cells = matrix.shape[0]

        pairwise_neighbors = min(
            max(
                PAIRWISE_MIN_NEIGHBORS,
                int(
                    PAIRWISE_NEIGHBOR_FRACTION
                    * n_cells
                ),
            ),
            n_cells - 1,
        )

        default_neighbors = min(
            DEFAULT_GEODESIC_NEIGHBORS,
            n_cells - 1,
        )

        pairwise_geodesic = (
            geodesic_distance_matrix(
                matrix,
                n_neighbors=(
                    pairwise_neighbors
                ),
            )
        )

        if (
            default_neighbors
            == pairwise_neighbors
        ):
            default_geodesic = (
                pairwise_geodesic
            )
        else:
            default_geodesic = (
                geodesic_distance_matrix(
                    matrix,
                    n_neighbors=(
                        default_neighbors
                    ),
                )
            )

        scores = {
            "pairwise_distance_entropy": (
                pairwise_distance_entropy(
                    pairwise_geodesic,
                    bins=PAIRWISE_BINS,
                )
            ),
            "homology_entropy": (
                homology_entropy(
                    default_geodesic,
                    bins=3,
                )
            ),
            "vector_magnitude": (
                vector_magnitude_score(
                    matrix,
                    repetitions=(
                        SETTINGS[
                            "vector_repetitions"
                        ]
                    ),
                    seed=seed,
                )
            ),
            "ripley_contrast": (
                ripley_contrast_score(
                    matrix,
                    default_geodesic,
                    shared_random_reference=(
                        shared_random_reference
                    ),
                    n_neighbors=(
                        default_neighbors
                    ),
                )
            ),
            "connectivity_auc": (
                connectivity_auc_score(
                    matrix,
                    shared_internal_indices=(
                        shared_internal_indices
                    ),
                )
            ),
        }

        h0_sensitivity = {
            int(bins): homology_entropy(
                default_geodesic,
                bins=int(bins),
            )
            for bins
            in H0_BIN_SENSITIVITY
        }

        if (
            default_geodesic
            is not pairwise_geodesic
        ):
            del default_geodesic

        del pairwise_geodesic
        gc.collect()

        return (
            scores,
            h0_sensitivity,
        )
    return compute_five_scores_paired


# Source export lines: gc_goi_v3:4281
def _define_195_paired_space_figure():
    def paired_space_figure(
        *,
        analysis_name,
        comparison_kind,
        plot_scores,
        plot_sample_size,
    ):
        """
    Create a standalone five-metric figure for one comparison.

    comparison_kind:
        "projected" -> baseline versus projected expression
        "goi"       -> baseline versus Δ-GOI future change
    """
        if comparison_kind == "projected":
            comparison_space = "projected_expression"
            comparison_label = "Projected"
            difference_label = "Projected − baseline"
            filename_token = "projected_only"
            title_token = "projected expression"
        elif comparison_kind == "goi":
            comparison_space = "delta_future_change"
            comparison_label = "Δ-GOI"
            difference_label = "Δ-GOI − baseline"
            filename_token = "goi_only"
            title_token = "Δ-GOI future change"
        else:
            raise ValueError(
                "comparison_kind must be 'projected' or 'goi'."
            )

        display_name = PROGRAMS[
            analysis_name
        ]["display_name"]

        figure, axes = plt.subplots(
            2,
            len(METRIC_ORDER),
            figsize=(18, 7.8),
        )

        for column, metric in enumerate(METRIC_ORDER):
            metric_scores = plot_scores[
                plot_scores["metric"] == metric
            ]

            baseline_values = metric_scores[
                metric_scores["space"]
                == "baseline_expression"
            ]["raw_score"].to_numpy(dtype=float)

            comparison_values = metric_scores[
                metric_scores["space"]
                == comparison_space
            ]["raw_score"].to_numpy(dtype=float)

            raw_values = [
                baseline_values,
                comparison_values,
            ]

            medians = np.asarray(
                [
                    np.median(values)
                    for values in raw_values
                ],
                dtype=float,
            )

            lower = np.asarray(
                [
                    np.quantile(values, 0.025)
                    for values in raw_values
                ],
                dtype=float,
            )

            upper = np.asarray(
                [
                    np.quantile(values, 0.975)
                    for values in raw_values
                ],
                dtype=float,
            )

            error = np.vstack(
                [
                    medians - lower,
                    upper - medians,
                ]
            )

            positions = np.arange(2)

            axes[0, column].bar(
                positions,
                medians,
                yerr=error,
                capsize=3,
            )

            axes[0, column].set_xticks(positions)
            axes[0, column].set_xticklabels(
                [
                    "Baseline",
                    comparison_label,
                ],
                rotation=25,
            )

            axes[0, column].set_title(
                METRIC_DISPLAY[metric],
                fontsize=10,
            )

            if column == 0:
                axes[0, column].set_ylabel(
                    "Median raw score\n"
                "(paired-subsample 95% interval)"
                )

            direction_text = (
                "higher = cluster-like"
                if TRAJECTORY_DIRECTION[metric] < 0
                else "higher = trajectory-like"
            )

            axes[0, column].text(
                0.5,
                0.98,
                direction_text,
                transform=axes[0, column].transAxes,
                ha="center",
                va="top",
                fontsize=8,
            )

            oriented = metric_scores.pivot_table(
                index="replicate",
                columns="space",
                values="trajectory_oriented_score",
                aggfunc="first",
            )

            change = (
                oriented[comparison_space]
                - oriented["baseline_expression"]
            ).dropna().to_numpy(dtype=float)

            axes[1, column].boxplot(
                [change],
                positions=[1],
                widths=0.35,
                showfliers=False,
            )

            jitter_rng = np.random.default_rng(
                RANDOM_STATE
                + 10_000
                + column
                + (
                    0
                    if comparison_kind == "projected"
                    else 100
                )
            )

            jitter = jitter_rng.normal(
                loc=1.0,
                scale=0.035,
                size=change.size,
            )

            axes[1, column].scatter(
                jitter,
                change,
                s=18,
                alpha=0.55,
                linewidths=0,
            )

            axes[1, column].axhline(
                0,
                linestyle="--",
                linewidth=1,
            )

            axes[1, column].set_xticks([1])
            axes[1, column].set_xticklabels(
                [difference_label]
            )

            if column == 0:
                axes[1, column].set_ylabel(
                    "Trajectory-oriented change\n"
                "(positive = more trajectory-like)"
                )

        figure.suptitle(
            f"{display_name}: {title_token} "
        f"(paired n={plot_sample_size})",
            fontsize=14,
        )

        figure.tight_layout(
            rect=[0, 0, 1, 0.95]
        )

        figure.savefig(
            OUTPUT_DIR
            / (
                f"Figure_actual_{analysis_name}_"
            f"{filename_token}_geometry.pdf"
            ),
            bbox_inches="tight",
        )

        figure.savefig(
            OUTPUT_DIR
            / (
                f"Figure_actual_{analysis_name}_"
            f"{filename_token}_geometry.png"
            ),
            dpi=500,
            bbox_inches="tight",
        )

        plt.show()
    return paired_space_figure


# Source export lines: gc_goi_v3:4552
def _define_196_save_isolated_embedding():
    def save_isolated_embedding(
        *,
        coordinates,
        labels,
        title,
        output_stem,
        point_size=14,
    ):
        labels = pd.Categorical(
            pd.Series(labels).astype(str)
        )

        codes = labels.codes

        figure, axis = plt.subplots(
            figsize=(6.2, 5.4)
        )

        scatter = axis.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=codes,
            s=point_size,
            linewidths=0,
            rasterized=True,
        )

        # Place cluster numbers at two-dimensional centroids.
        coordinate_frame = pd.DataFrame(
            {
                "UMAP1": coordinates[:, 0],
                "UMAP2": coordinates[:, 1],
                "cluster": labels.astype(str),
            }
        )

        centroids = coordinate_frame.groupby(
            "cluster",
            observed=False,
        )[
            [
                "UMAP1",
                "UMAP2",
            ]
        ].median()

        for cluster, row in centroids.iterrows():
            axis.text(
                row["UMAP1"],
                row["UMAP2"],
                str(cluster),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
            )

        axis.set_title(title)
        axis.set_xlabel("UMAP 1")
        axis.set_ylabel("UMAP 2")
        axis.set_xticks([])
        axis.set_yticks([])

        for spine in axis.spines.values():
            spine.set_visible(False)

        figure.tight_layout()

        figure.savefig(
            OUTPUT_DIR
            / f"{output_stem}.pdf",
            bbox_inches="tight",
        )

        figure.savefig(
            OUTPUT_DIR
            / f"{output_stem}.png",
            dpi=500,
            bbox_inches="tight",
        )

        plt.show()
    return save_isolated_embedding


# Source export lines: gc_goi_v3:5050
def _define_197_standardized_heatmap():
    def standardized_heatmap(
        table,
        *,
        row_labels,
        title,
        output_stem,
    ):
        standardized = (
            table
            - table.mean(
                axis=0
            )
        ) / table.std(
            axis=0,
            ddof=0,
        ).replace(
            0,
            1,
        )

        figure_height = max(
            4.2,
            0.36
            * len(
                row_labels
            )
            + 1.5,
        )

        figure, axis = plt.subplots(
            figsize=(
                9.5,
                figure_height,
            )
        )

        image = axis.imshow(
            standardized.to_numpy(),
            aspect="auto",
        )

        axis.set_xticks(
            np.arange(
                len(
                    METRIC_ORDER
                )
            )
        )

        axis.set_xticklabels(
            [
                METRIC_DISPLAY[
                    metric
                ]
                for metric
                in METRIC_ORDER
            ],
            rotation=35,
            ha="right",
        )

        axis.set_yticks(
            np.arange(
                len(
                    row_labels
                )
            )
        )

        axis.set_yticklabels(
            row_labels
        )

        axis.set_title(
            title
        )

        figure.colorbar(
            image,
            ax=axis,
            label=(
                "Within-metric standardized "
            "trajectory-oriented score"
            ),
        )

        figure.tight_layout()

        figure.savefig(
            OUTPUT_DIR
            / f"{output_stem}.pdf",
            bbox_inches="tight",
        )

        figure.savefig(
            OUTPUT_DIR
            / f"{output_stem}.png",
            dpi=500,
            bbox_inches="tight",
        )

        plt.show()
    return standardized_heatmap


# Source export lines: assembled_goi:3191
def _define_198_read_10x_robust():
    def read_10x_robust(path):
        """
        Read the exact source 10x directory.

        Scanpy cache failures can occur on shared filesystems, so the loader first
        tries cache=True and then retries without cache.
        """
        _check_10x_directory(path)

        failures = []

        for cache in (True, False):
            try:
                print(
                    f"Reading 10x matrix with cache={cache}: {path}"
                )

                object_10x = sc.read_10x_mtx(
                    str(path),
                    var_names="gene_symbols",
                    cache=cache,
                )

                object_10x.var_names_make_unique()
                object_10x.obs_names_make_unique()

                print(
                    "10x matrix loaded:",
                    object_10x.shape,
                )

                return object_10x

            except Exception as error:
                failures.append(
                    (
                        f"sc.read_10x_mtx(cache={cache})",
                        _format_exception(error),
                    )
                )

                print(
                    f"10x attempt failed: "
                    f"{_format_exception(error)}"
                )

        detail = "\n".join(
            f"- {method}: {message}"
            for method, message in failures
        )

        raise RuntimeError(
            "Every 10x-reading attempt failed.\n"
            f"Path: {path}\n"
            f"{detail}"
        )
    return read_10x_robust


# Source export lines: assembled_goi:3249
def _define_199__validate_loom_hdf5():
    def _validate_loom_hdf5(path):
        """
        Perform a lightweight HDF5 structural check before invoking a loom reader.

        This distinguishes an inaccessible/corrupt file from a reader-version
        problem. The function does not load the expression matrices.
        """
        try:
            import h5py
        except ImportError:
            print(
                "h5py is unavailable; skipping the lightweight loom "
                "structure check."
            )
            return

        try:
            with h5py.File(path, "r") as handle:
                top_level = set(handle.keys())

                required = {
                    "row_attrs",
                    "col_attrs",
                }

                if not required.issubset(top_level):
                    raise ValueError(
                        "The file opened as HDF5 but does not contain the "
                        "expected loom row_attrs and col_attrs groups. "
                        f"Top-level keys: {sorted(top_level)}"
                    )

                if (
                    "matrix" not in top_level
                    and "layers" not in top_level
                ):
                    raise ValueError(
                        "The file lacks both a main matrix and a layers group."
                    )

        except OSError as error:
            raise OSError(
                "The loom file could not be opened as HDF5. It may be "
                "incomplete, corrupted, inaccessible on the server, or not "
                "a loom file.\n"
                f"Path: {path}\n"
                f"Original error: {error}"
            ) from error
    return _validate_loom_hdf5


# Source export lines: assembled_goi:3299
def _define_200__repair_velocyto_layers():
    def _repair_velocyto_layers(loom_object):
        """
        Normalize reader differences while preserving velocyto semantics.

        Some readers place the spliced matrix in X rather than in
        layers['spliced']. In that case, copy X into the expected layer.
        """
        if "spliced" not in loom_object.layers:
            if loom_object.X is None:
                raise KeyError(
                    "The loom reader returned neither layers['spliced'] "
                    "nor a usable X matrix."
                )

            loom_object.layers[
                "spliced"
            ] = loom_object.X.copy()

            print(
                "Added layers['spliced'] from loom X."
            )

        if "unspliced" not in loom_object.layers:
            raise KeyError(
                "The loom object does not contain layers['unspliced']. "
                "This does not appear to be a usable velocyto loom file."
            )

        for layer in (
            "spliced",
            "unspliced",
            "ambiguous",
        ):
            if layer not in loom_object.layers:
                continue

            matrix = loom_object.layers[layer]

            if sp.issparse(matrix):
                loom_object.layers[layer] = (
                    matrix.tocsr().astype(
                        np.float32,
                        copy=False,
                    )
                )
            else:
                loom_object.layers[layer] = (
                    np.asarray(
                        matrix,
                        dtype=np.float32,
                    )
                )

        return loom_object
    return _repair_velocyto_layers


# Source export lines: assembled_goi:3355
def _define_201_read_loom_robust():
    def read_loom_robust(path):
        """
        Read a velocyto loom file with several version-compatible fallbacks.

        Attempt order:
          1. scvelo.read with and without cache, when available;
          2. scanpy.read with and without cache;
          3. scanpy.read_loom;
          4. anndata.read_loom.

        Every failure is retained and included in the final diagnostic.
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(
                f"Loom file does not exist: {path}"
            )

        if not path.is_file():
            raise FileNotFoundError(
                f"Loom path is not a regular file: {path}"
            )

        if path.stat().st_size == 0:
            raise OSError(
                f"Loom file is empty: {path}"
            )

        _validate_loom_hdf5(
            str(path)
        )

        attempts = []

        scvelo_reader = getattr(
            scv,
            "read",
            None,
        )

        if callable(scvelo_reader):
            attempts.extend(
                [
                    (
                        "scv.read(cache=True)",
                        lambda: scvelo_reader(
                            str(path),
                            cache=True,
                        ),
                    ),
                    (
                        "scv.read(cache=False)",
                        lambda: scvelo_reader(
                            str(path),
                            cache=False,
                        ),
                    ),
                ]
            )

        attempts.extend(
            [
                (
                    "sc.read(cache=True)",
                    lambda: sc.read(
                        str(path),
                        cache=True,
                    ),
                ),
                (
                    "sc.read(cache=False)",
                    lambda: sc.read(
                        str(path),
                        cache=False,
                    ),
                ),
            ]
        )

        scanpy_read_loom = getattr(
            sc,
            "read_loom",
            None,
        )

        if callable(scanpy_read_loom):
            attempts.append(
                (
                    "sc.read_loom(sparse=True)",
                    lambda: scanpy_read_loom(
                        str(path),
                        sparse=True,
                    ),
                )
            )

        anndata_read_loom = getattr(
            ad,
            "read_loom",
            None,
        )

        if callable(anndata_read_loom):
            attempts.append(
                (
                    "anndata.read_loom(sparse=True)",
                    lambda: anndata_read_loom(
                        str(path),
                        sparse=True,
                    ),
                )
            )

        failures = []

        for method_name, reader in attempts:
            try:
                print(
                    f"Trying loom reader: {method_name}"
                )

                loom_object = reader()

                if loom_object is None:
                    raise RuntimeError(
                        "Reader returned None."
                    )

                loom_object.var_names_make_unique()
                loom_object.obs_names_make_unique()
                loom_object = _repair_velocyto_layers(
                    loom_object
                )

                print(
                    f"Loom loaded with {method_name}: "
                    f"{loom_object.shape}"
                )
                print(
                    "Loom layers:",
                    list(
                        loom_object.layers.keys()
                    ),
                )

                return loom_object

            except Exception as error:
                message = _format_exception(
                    error
                )

                failures.append(
                    (
                        method_name,
                        message,
                    )
                )

                print(
                    f"Loom reader failed: "
                    f"{method_name}: {message}"
                )

        detail = "\n".join(
            f"- {method}: {message}"
            for method, message in failures
        )

        missing_loompy = any(
            (
                "loompy" in message.lower()
                or "no module named 'loompy'" in message.lower()
            )
            for _, message in failures
        )

        guidance = ""

        if missing_loompy:
            guidance = (
                "\nAt least one reader reported that loompy is missing. "
                "Install it in the active environment, for example:\n"
                "  python -m pip install loompy\n"
                "or:\n"
                "  conda install -c conda-forge loompy\n"
            )

        raise RuntimeError(
            "Every available loom-reading method failed.\n"
            f"Path: {path}\n"
            f"{detail}"
            f"{guidance}\n"
            "The loader has already ruled out a missing path, an empty file, "
            "and obvious top-level HDF5/loom structural damage."
        )
    return read_loom_robust


# Source export lines: assembled_goi:4058
def _define_202_present_genes():
    def present_genes(adata, genes):
        """
        Resolve every requested gene independently, preserving request order.
        """
        exact = set(map(str, adata.var_names))
        lower_map = {}

        for gene in map(str, adata.var_names):
            lower_map.setdefault(gene.lower(), gene)

        resolved = []

        for gene in genes:
            if gene in exact:
                resolved.append(gene)
            elif gene.lower() in lower_map:
                resolved.append(lower_map[gene.lower()])

        return list(dict.fromkeys(resolved))
    return present_genes


# Source export lines: assembled_goi:4079
def _define_203_compute_projected_expression():
    def compute_projected_expression(
        adata,
        t,
        base_layer="Ms",
        velocity_layer="velocity",
        clip_negative=True,
    ):
        """
        Source-notebook projection: Xhat(t) = X0 + t * velocity.
        """
        X0 = adata.layers[base_layer]
        velocity = adata.layers[velocity_layer]

        if X0.shape != velocity.shape:
            raise ValueError(
                f"Shape mismatch: {X0.shape} versus {velocity.shape}."
            )

        if sp.issparse(X0) or sp.issparse(velocity):
            X0_csr = (
                X0.tocsr()
                if sp.issparse(X0)
                else sp.csr_matrix(X0)
            )
            velocity_csr = (
                velocity.tocsr()
                if sp.issparse(velocity)
                else sp.csr_matrix(velocity)
            )

            projected = (
                X0_csr + float(t) * velocity_csr
            ).tocsr()

            if clip_negative:
                projected.data = np.clip(
                    projected.data,
                    0,
                    None,
                )
                projected.eliminate_zeros()

            return projected.astype(
                np.float32,
                copy=False,
            )

        projected = (
            np.asarray(X0, dtype=np.float32)
            + float(t)
            * np.asarray(velocity, dtype=np.float32)
        )

        if clip_negative:
            projected = np.clip(
                projected,
                0,
                None,
            )

        output = np.array(
            projected,
            dtype=np.float32,
            order="C",
            copy=True,
        )
        output.setflags(write=True)
        return output
    return compute_projected_expression


# Source export lines: assembled_goi:4149
def _define_204_run_scanpy_state():
    def run_scanpy_state(
        adata,
        matrix,
        *,
        pca_key,
        neighbors_key,
        umap_key,
        cluster_key,
        n_pcs,
        n_neighbors,
        resolution,
        min_dist,
        use_highly_variable,
    ):
        """
        Run PCA, neighbors, UMAP, and Leiden on a temporary object and copy
        the results back under stable source-pipeline keys.
        """
        working = adata.copy()
        working.X = matrix

        maximum_pcs = min(
            max(50, int(n_pcs)),
            working.n_obs - 1,
            working.n_vars - 1,
        )

        if maximum_pcs < 2:
            raise ValueError(
                "Too few observations or variables for PCA."
            )

        sc.pp.pca(
            working,
            n_comps=maximum_pcs,
            use_highly_variable=(
                bool(use_highly_variable)
                and "highly_variable" in working.var
            ),
            svd_solver="arpack",
            random_state=RANDOM_STATE,
        )

        pca = np.array(
            working.obsm["X_pca"],
            dtype=np.float32,
            order="C",
            copy=True,
        )
        pca.setflags(write=True)
        working.obsm["X_pca"] = pca

        sc.pp.neighbors(
            working,
            n_neighbors=int(n_neighbors),
            n_pcs=int(n_pcs),
            use_rep="X_pca",
            metric="cosine",
            random_state=RANDOM_STATE,
        )

        sc.tl.leiden(
            working,
            resolution=float(resolution),
            key_added="_leiden_tmp",
            random_state=RANDOM_STATE,
        )

        sc.tl.umap(
            working,
            min_dist=float(min_dist),
            random_state=RANDOM_STATE,
        )

        adata.obsm[pca_key] = working.obsm["X_pca"].copy()
        adata.obs[cluster_key] = working.obs["_leiden_tmp"].copy()
        adata.obsm[umap_key] = working.obsm["X_umap"].copy()
        adata.uns[neighbors_key] = working.uns["neighbors"].copy()

        adata.obsp[
            f"{neighbors_key}_distances"
        ] = working.obsp["distances"].copy()

        adata.obsp[
            f"{neighbors_key}_connectivities"
        ] = working.obsp["connectivities"].copy()
    return run_scanpy_state


# Source export lines: assembled_goi:4973
def _define_205_purity_enrichment():
    def purity_enrichment(adata, score_col, cluster_key, top_q=0.90):
        """
        For each cluster: purity and enrichment of cells in the top-q tail of score_col.
        Robust to obs_names being barcodes (string index).
        """
        s = adata.obs[score_col].astype(float)
        thr = np.nanquantile(s, top_q)

        is_top = (s >= thr)
        base_rate = float(is_top.mean())

        rows = []
        # groups gives index labels (obs_names), not integer positions
        for cl, idx_labels in adata.obs.groupby(cluster_key).groups.items():
            idx_labels = list(idx_labels)
            # label-based indexing
            p = float(is_top.loc[idx_labels].mean())
            enr = (p / base_rate) if base_rate > 0 else np.nan
            rows.append((str(cl), len(idx_labels), p, enr))

        df = pd.DataFrame(rows, columns=["cluster", "n", f"purity_top{int((1-top_q)*100)}%", "enrichment"])
        return df.sort_values("enrichment", ascending=False), thr, base_rate
    return purity_enrichment


# Source export lines: assembled_goi:4996
def _define_206_graph_smoothness():
    def graph_smoothness(connectivities, values):
        """
        Graph Laplacian energy: v^T (D-W) v = sum_ij w_ij (v_i - v_j)^2.
        Lower means smoother along graph neighborhoods.
        """
        v = np.asarray(values, dtype=float)
        v = np.nan_to_num(v, nan=0.0)
        C = connectivities.tocsr() if sp.issparse(connectivities) else sp.csr_matrix(connectivities)
        d = np.asarray(C.sum(axis=1)).ravel()
        L = sp.diags(d) - C
        return float(v.T @ (L @ v))
    return graph_smoothness


# Source export lines: assembled_goi:5046
def _define_207_plot_marker_trends_by_cluster_means():
    def plot_marker_trends_by_cluster_means(adata, cluster_key, cluster_order, score_cols, title):
        """
        Plots mean of score_cols across clusters ordered by axis.
        Good for composites like compDelta_DZ_program_t3, etc.
        """
        g = adata.obs[cluster_key].astype(str)
        means = adata.obs[score_cols].groupby(g).mean().loc[cluster_order]
        plt.figure(figsize=(9, 3.5))
        x = np.arange(len(cluster_order))
        for col in score_cols:
            plt.plot(x, means[col].values, marker="o", label=col)
        plt.xticks(x, cluster_order, rotation=90)
        plt.ylabel("Mean score")
        plt.title(title)
        plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.show()
    return plot_marker_trends_by_cluster_means


# Source export lines: assembled_goi:5064
def _define_208_make_quant_figure_set():
    def make_quant_figure_set(
        adata,
        name,
        axis_col,
        delta_cluster_key,
        delta_neighbors_connectivities_key,
        baseline_cluster_key="leiden_baseline",
        projected_cluster_key="leiden_t3",
        baseline_umap_key="X_umap_baseline",
        delta_umap_key=None,
        projected_umap_key="X_umap_time_3",
        composite_cols=None,
        top_q=0.90,
    ):
        """
        Generates quant + supporting plots for a SpliceCluster Δ-axis.

        composite_cols: list of columns in adata.obs to plot as trends (e.g. DZ, LZ, axis)
        delta_umap_key: e.g. 'X_umap_delta_DZLZ_t3' or 'X_umap_delta_PM_t3'
        """

        # --- 0) sanity
        for k in [axis_col, delta_cluster_key, baseline_cluster_key, projected_cluster_key]:
            if k not in adata.obs:
                raise KeyError(f"Missing obs['{k}']")
        if baseline_umap_key not in adata.obsm:
            raise KeyError(f"Missing obsm['{baseline_umap_key}']")
        if delta_umap_key is not None and delta_umap_key not in adata.obsm:
            raise KeyError(f"Missing obsm['{delta_umap_key}']")
        if projected_umap_key not in adata.obsm:
            print(f"Note: obsm['{projected_umap_key}'] not found; projected UMAP plots will be skipped.")

        # --- 1) R² / η² comparisons
        r2 = {
            "baseline clusters": anova_r2(adata.obs[axis_col], adata.obs[baseline_cluster_key]),
            "Δ-clusters":        anova_r2(adata.obs[axis_col], adata.obs[delta_cluster_key]),
            "projected clusters":anova_r2(adata.obs[axis_col], adata.obs[projected_cluster_key]),
        }
        print(f"\n=== {name}: ANOVA R² for axis '{axis_col}' ===")
        for k, v in r2.items():
            print(f"{k:>18}: {v:.4f}" if v==v else f"{k:>18}: NA")
        plot_r2_bars(name, r2)

        # --- 2) Purity/enrichment for top commitment cells (on Δ-clusters)
        df_pur, thr, base_rate = purity_enrichment(
            adata, score_col=axis_col, cluster_key=delta_cluster_key, top_q=top_q
        )
        print(f"\n=== {name}: Top-{int((1-top_q)*100)}% purity/enrichment by Δ-cluster ===")
        print(f"Global top rate: {base_rate:.3f} | threshold: {thr:.4g}")
        display(df_pur.head(12)) if "display" in globals() else print(df_pur.head(12).to_string(index=False))
        plot_enrichment_bar(df_pur, f"{name}: enrichment of top-{int((1-top_q)*100)}% axis cells (Δ-clusters)", top_n=12)

        # --- 3) Smoothness: baseline graph vs Δ graph
        # baseline graph is adata.obsp['connectivities'] by convention
        if "connectivities" in adata.obsp:
            sm_base = graph_smoothness(adata.obsp["connectivities"], adata.obs[axis_col])
        else:
            sm_base = np.nan

        if delta_neighbors_connectivities_key in adata.obsp:
            sm_delta = graph_smoothness(adata.obsp[delta_neighbors_connectivities_key], adata.obs[axis_col])
        else:
            raise KeyError(f"Missing obsp['{delta_neighbors_connectivities_key}']")

        sm = {"baseline graph": sm_base, "Δ graph": sm_delta}
        print(f"\n=== {name}: Smoothness (lower = smoother) ===")
        for k, v in sm.items():
            print(f"{k:>12}: {v:.4g}" if v==v else f"{k:>12}: NA")
        plot_smoothness_bars(name, sm)

        # --- 4) Trend plots along ordered Δ-clusters
        order = cluster_order_by_axis(adata, delta_cluster_key, axis_col)
        if composite_cols is None:
            composite_cols = [axis_col]
        plot_marker_trends_by_cluster_means(
            adata, delta_cluster_key, order, composite_cols,
            title=f"{name}: mean scores along Δ-clusters ordered by axis"
        )

        # --- 5) Supporting UMAPs (axis and clusters)
        sc.pl.embedding(
            adata, basis=baseline_umap_key, color=[delta_cluster_key, axis_col],
            cmap="coolwarm", vcenter=0,
            title=[f"{name}: baseline UMAP (Δ-clusters)", f"{name}: baseline UMAP (axis)"],
            s=15
        )

        if delta_umap_key is not None:
            sc.pl.embedding(
                adata, basis=delta_umap_key, color=[delta_cluster_key, axis_col],
                cmap="coolwarm", vcenter=0,
                title=[f"{name}: Δ-space UMAP (Δ-clusters)", f"{name}: Δ-space UMAP (axis)"],
                s=20
            )

        if projected_umap_key in adata.obsm:
            sc.pl.embedding(
                adata, basis=projected_umap_key, color=[projected_cluster_key, axis_col],
                cmap="coolwarm", vcenter=0,
                title=[f"{name}: projected UMAP (projected clusters)", f"{name}: projected UMAP (axis)"],
                s=15
            )

        return {"r2": r2, "purity": df_pur, "smoothness": sm, "cluster_order": order}
    return make_quant_figure_set


# Source export lines: assembled_goi:5174
def _define_209_run_goi_quantification():
    def run_goi_quantification(adata, programs, output_dir, top_q=0.90):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        r2_rows, smoothness_rows = [], []
        for analysis_name, config in programs.items():
            axis_key = config['axis_key']
            cluster_keys = {
                'baseline': 'leiden_baseline',
                'projected': 'leiden_t3',
                'GOI_delta': config['cluster_key'],
            }
            score_keys = [f'compDelta_{p}_t3' for p in config['resolved_programs']]
            score_keys.append(axis_key)
            for score_key in score_keys:
                for state, cluster_key in cluster_keys.items():
                    r2_rows.append(dict(analysis=analysis_name, score=score_key,
                        partition=state, cluster_key=cluster_key,
                        anova_r2=anova_r2(adata.obs[score_key], adata.obs[cluster_key])))

            table, threshold, base_rate = purity_enrichment(
                adata, axis_key, config['cluster_key'], top_q=top_q)
            table.to_csv(output_dir / f'{analysis_name}_positive_axis_tail_enrichment.csv', index=False)
            plot_enrichment_bar(table, f'{analysis_name}: upper-axis tail enrichment')
            temporary_key = '__splicecluster_lower_tail_score'
            had_previous = temporary_key in adata.obs
            previous = adata.obs[temporary_key].copy() if had_previous else None
            try:
                adata.obs[temporary_key] = -adata.obs[axis_key].astype(float)
                lower, lower_threshold, lower_base_rate = purity_enrichment(
                    adata, temporary_key, config['cluster_key'], top_q=top_q)
                lower.to_csv(output_dir / f'{analysis_name}_negative_axis_tail_enrichment.csv', index=False)
                plot_enrichment_bar(lower, f'{analysis_name}: lower-axis tail enrichment')
            finally:
                if had_previous:
                    adata.obs[temporary_key] = previous
                else:
                    del adata.obs[temporary_key]

            graph_keys = {
                'baseline': 'neighbors_baseline_connectivities',
                'projected': 'neighbors_t3_connectivities',
                'GOI_delta': config['neighbors_key'] + '_connectivities',
            }
            for state, key in graph_keys.items():
                if key in adata.obsp:
                    smoothness_rows.append(dict(analysis=analysis_name, graph=state,
                        obsp_key=key, laplacian_energy=graph_smoothness(
                            adata.obsp[key], adata.obs[axis_key])))
            means = adata.obs.groupby(config['cluster_key'], observed=True)[score_keys].mean()
            means = means.sort_values(axis_key, ascending=False)
            means.to_csv(output_dir / f'{analysis_name}_program_means_by_delta_cluster.csv')
            adata.obs[[config['cluster_key']] + score_keys].to_csv(
                output_dir / f'{analysis_name}_per_cell_program_scores.csv.gz', compression='gzip')
            delta_df_from_velocity(adata, config['goi_genes'], T).to_csv(
                output_dir / f'{analysis_name}_gene_delta.csv.gz', compression='gzip')
            pd.DataFrame([dict(tail='positive', threshold=threshold, base_rate=base_rate),
                          dict(tail='negative', threshold=-lower_threshold, base_rate=lower_base_rate)]).to_csv(
                output_dir / f'{analysis_name}_tail_thresholds.csv', index=False)
            axis_r2 = {state: anova_r2(adata.obs[axis_key], adata.obs[key])
                       for state, key in cluster_keys.items()}
            plot_r2_bars(analysis_name, axis_r2)

        r2 = pd.DataFrame(r2_rows)
        smoothness = pd.DataFrame(smoothness_rows)
        r2.to_csv(output_dir / 'GOI_ANOVA_R2_comparisons.csv', index=False)
        smoothness.to_csv(output_dir / 'GOI_graph_smoothness.csv', index=False)
        display(r2)
        return r2, smoothness
    return run_goi_quantification


# Original source line numbers and function order.
_SOURCE_GROUPS = {
    'legacy_dz_lz': (
        (39, _define_001__normalize_bc),
        (45, _define_002__ensure_dash1),
        (145, _define_003__present),
        (155, _define_004_freeze_baseline_for_splicecluster),
        (181, _define_005_compute_projected_expression),
        (217, _define_006_project_and_cluster_adaptive),
        (301, _define_007_delta_df_from_velocity),
        (312, _define_008_delta_module_score),
        (318, _define_009_run_delta_goi_clustering),
        (361, _define_010_rank_module_score),
        (466, _define_011_present),
        (487, _define_012_delta_df_from_velocity),
        (496, _define_013_zscore_cols),
        (499, _define_014_delta_module_score),
        (504, _define_015_anova_r2),
        (749, _define_016__present),
        (763, _define_017__get_expr_df),
        (775, _define_018__try_projected_matrix),
        (795, _define_019__delta_by_gene),
        (833, _define_020__anova_r2_by_cluster),
        (850, _define_021__composite_delta),
        (1123, _define_022__present),
        (1134, _define_023__get_expr_df),
        (1146, _define_024__try_projected_matrix),
        (1165, _define_025__delta_by_gene),
        (1195, _define_026__zscore_cols),
        (1199, _define_027__composite_delta),
        (1209, _define_028_ensure_baseline),
        (1255, _define_029_ensure_projected_t),
        (1805, _define_030_choose_projection_baseline),
        (1820, _define_031_to_dense_if_needed),
        (2036, _define_032__present),
        (2046, _define_033__get_expr_df),
        (2057, _define_034__delta_by_gene_velocity),
        (2097, _define_035__zscore_cols),
        (2100, _define_036__composite_delta),
        (2325, _define_037__normalize_bc),
        (2336, _define_038__ensure_dash1),
        (2379, _define_011_present),
        (2539, _define_015_anova_r2),
        (2571, _define_039_purity_enrichment),
        (2598, _define_040_purity_enrichment),
        (2625, _define_041_cluster_mean_variance),
        (2645, _define_042_graph_smoothness),
        (2664, _define_043_plot_cluster_axis_gene_trends),
        (2682, _define_044_show_splicecluster_keys),
        (2718, _define_045_anova_r2),
        (2739, _define_039_purity_enrichment),
        (2763, _define_046_graph_smoothness),
        (2775, _define_047_cluster_order_by_axis),
        (2779, _define_048_plot_enrichment_bar),
        (2790, _define_049_plot_r2_bars),
        (2802, _define_050_plot_smoothness_bars),
        (2813, _define_051_plot_marker_trends_by_cluster_means),
        (2834, _define_052_make_quant_figure_set),
        (2997, _define_011_present),
        (3015, _define_053_rank_module_score),
        (3094, _define_011_present),
        (3112, _define_053_rank_module_score),
    ),
    'figure2_marker_pilot': (
        (373, _define_054_as_csr_float32),
        (408, _define_055_count_source),
        (433, _define_056_row_l1_sparse),
        (465, _define_057_known_reference_arrays),
        (500, _define_058_natural_sort),
        (526, _define_059_majority_map_clusters),
        (630, _define_060_evaluate_clustering),
        (787, _define_061_safe_slug),
        (800, _define_062_baseline_run_id),
        (809, _define_063_projected_run_id),
        (853, _define_064_normalize_fixed_hvgs),
        (910, _define_065_select_modern_hvgs),
        (1046, _define_066_pca_from_normalized_hvgs),
        (1136, _define_067_compute_splicecluster_projected_counts),
        (1408, _define_068_adaptive_scale_for_target),
        (1449, _define_069_treatment_pca_path),
        (1458, _define_070_treatment_metadata_path),
        (1467, _define_071_prepare_treatment_pca),
        (1688, _define_072_run_cache_path),
        (1697, _define_073_load_cached_run),
        (1726, _define_074_save_cached_run),
        (1750, _define_075_build_modern_scanpy_graph),
        (1809, _define_076_leiden_labels),
        (1849, _define_077_record_run),
        (1969, _define_078_run_group),
        (3047, _define_079_marker_role_label),
        (3064, _define_080_plot_transition_marker_dotplot),
        (3823, _define_081_population_metric_plot),
        (4092, _define_082_cluster_purity_panel),
        (4305, _define_083_draw_population_umap),
        (4404, _define_084_paired_population_umap),
    ),
    'figure2_alternatives': (
        (118, _define_085_supports_argument),
        (153, _define_086_natural_key),
        (157, _define_087_digest_json),
        (161, _define_088_write_json),
        (168, _define_089_csr32),
        (174, _define_090_row_l1),
        (182, _define_091_graph_digest),
        (190, _define_092_normalize_fixed_hvgs),
        (262, _define_093_evaluate_labels),
        (329, _define_094_save_run_metrics),
        (337, _define_095_select_hvgs),
        (361, _define_096_pca_from_counts),
        (378, _define_097_clipped_kinetic_delta),
        (412, _define_098_project_counts),
        (451, _define_099_representation_path),
        (455, _define_100_prepare_representations),
        (484, _define_101_graph_key),
        (488, _define_102_make_graph_object),
        (499, _define_103_neighbors_compatible),
        (510, _define_104_get_graph),
        (541, _define_105_effective_graph),
        (554, _define_106_get_labels),
        (580, _define_107_native_igraph_labels),
        (612, _define_108_number_slug),
        (616, _define_109_run_name),
        (620, _define_110_run_candidate_grid),
        (650, _define_111_rank_pairs),
        (685, _define_112_choose_solutions),
        (750, _define_113_protected_umap),
        (768, _define_114_get_embedding),
        (792, _define_115_align_embedding),
        (800, _define_116_border_fields),
        (824, _define_117_draw_borders),
        (842, _define_118_cluster_position),
        (847, _define_119_draw_umap),
        (872, _define_120_rect),
        (878, _define_121_add_umap_panels),
        (911, _define_122_representative_values),
        (921, _define_123_metric_bars),
        (958, _define_124_add_metric_panels),
        (972, _define_125_save_figure),
        (978, _define_126_plot_all_communities),
        (1019, _define_127_load_solution_payload),
        (1036, _define_128_export_solution),
    ),
    'figure2_search': (
        (58, _define_129_config_slug),
        (149, _define_085_supports_argument),
        (184, _define_086_natural_key),
        (188, _define_087_digest_json),
        (192, _define_088_write_json),
        (199, _define_089_csr32),
        (205, _define_090_row_l1),
        (213, _define_091_graph_digest),
        (221, _define_092_normalize_fixed_hvgs),
        (327, _define_130_copy_previous_file),
        (340, _define_131_import_previous_cache),
        (344, _define_132_evaluate_labels),
        (416, _define_094_save_run_metrics),
        (424, _define_133_select_hvgs),
        (449, _define_096_pca_from_counts),
        (466, _define_097_clipped_kinetic_delta),
        (500, _define_098_project_counts),
        (539, _define_099_representation_path),
        (543, _define_134_prepare_representations),
        (579, _define_101_graph_key),
        (583, _define_102_make_graph_object),
        (594, _define_103_neighbors_compatible),
        (605, _define_135_get_graph),
        (638, _define_105_effective_graph),
        (651, _define_136_get_labels),
        (678, _define_107_native_igraph_labels),
        (710, _define_108_number_slug),
        (714, _define_109_run_name),
        (718, _define_137_partition_digest),
        (723, _define_138_previous_pair_ids),
        (734, _define_139_previous_selected_rows),
        (753, _define_140_previous_projected_digests),
        (767, _define_141_build_search_plan),
        (794, _define_142_run_candidate_grid),
        (828, _define_143_rank_pairs),
        (863, _define_144_count_improving_partitions),
        (868, _define_145_choose_solutions),
        (947, _define_113_protected_umap),
        (965, _define_146_get_embedding),
        (991, _define_115_align_embedding),
        (999, _define_116_border_fields),
        (1023, _define_117_draw_borders),
        (1041, _define_118_cluster_position),
        (1046, _define_119_draw_umap),
        (1071, _define_120_rect),
        (1077, _define_121_add_umap_panels),
        (1112, _define_147_representative_values),
        (1120, _define_148_metric_bars),
        (1162, _define_149_add_metric_panels),
        (1184, _define_125_save_figure),
        (1190, _define_150_plot_all_communities),
        (1233, _define_151_load_solution_payload),
        (1257, _define_152_export_solution),
    ),
    'figure2_replot': (
        (111, _define_086_natural_key),
        (114, _define_088_write_json),
        (120, _define_132_evaluate_labels),
        (213, _define_116_border_fields),
        (236, _define_117_draw_borders),
        (253, _define_118_cluster_position),
        (257, _define_119_draw_umap),
        (281, _define_120_rect),
        (286, _define_121_add_umap_panels),
        (310, _define_147_representative_values),
        (317, _define_148_metric_bars),
        (358, _define_149_add_metric_panels),
        (379, _define_125_save_figure),
        (422, _define_153_distribution_double_bar),
        (445, _define_154_flow_matrix),
        (451, _define_155_cluster_order),
        (457, _define_156_flow_double_bar),
        (537, _define_157_naive_representative_audit),
        (603, _define_158_manuscript_paragraph),
        (730, _define_159_remove_sankey_white_boxes),
    ),
    'gc_goi_v3': (
        (154, _define_160__format_exception),
        (160, _define_161__check_10x_directory),
        (198, _define_162_read_10x_robust),
        (256, _define_163__validate_loom_hdf5),
        (306, _define_164__repair_velocyto_layers),
        (362, _define_165_read_loom_robust),
        (565, _define_166__basic_barcode_normalization),
        (585, _define_167__strip_trailing_x),
        (596, _define_168__ensure_dash_one),
        (607, _define_169__remove_dash_one),
        (618, _define_170__barcode_candidates),
        (649, _define_171__choose_barcode_pair),
        (745, _define_172_load_and_merge_source_data),
        (1065, _define_173_present_genes),
        (1086, _define_174_compute_projected_expression),
        (1156, _define_175_run_scanpy_state),
        (1244, _define_176_build_baseline_and_projected),
        (1447, _define_177_matrix_columns),
        (1457, _define_178_delta_df_from_velocity),
        (1495, _define_179_zscore_columns_df),
        (1513, _define_180_delta_module_score),
        (1537, _define_181_build_delta_goi_analysis),
        (1701, _define_182_make_dotplot_objects),
        (2000, _define_183_minmax_columns),
        (2032, _define_184_zscore_array),
        (2069, _define_185_reduce_geometry),
        (2101, _define_186_geodesic_distance_matrix),
        (2208, _define_187_pairwise_distance_entropy),
        (2246, _define_188_homology_entropy),
        (2316, _define_189_vector_magnitude_score),
        (2481, _define_190_normalized_curve),
        (2506, _define_191_ripley_contrast_score),
        (2581, _define_192_mutual_knn_reachability),
        (2662, _define_193_connectivity_auc_score),
        (2721, _define_194_compute_five_scores_paired),
        (4281, _define_195_paired_space_figure),
        (4552, _define_196_save_isolated_embedding),
        (5050, _define_197_standardized_heatmap),
    ),
    'assembled_replot': (
        (145, _define_086_natural_key),
        (148, _define_088_write_json),
        (154, _define_132_evaluate_labels),
        (247, _define_116_border_fields),
        (270, _define_117_draw_borders),
        (287, _define_118_cluster_position),
        (291, _define_119_draw_umap),
        (315, _define_120_rect),
        (320, _define_121_add_umap_panels),
        (344, _define_147_representative_values),
        (351, _define_148_metric_bars),
        (392, _define_149_add_metric_panels),
        (413, _define_125_save_figure),
        (456, _define_153_distribution_double_bar),
        (479, _define_154_flow_matrix),
        (485, _define_155_cluster_order),
        (491, _define_156_flow_double_bar),
        (571, _define_157_naive_representative_audit),
        (637, _define_158_manuscript_paragraph),
        (764, _define_159_remove_sankey_white_boxes),
    ),
    'assembled_figure2': (
        (861, _define_129_config_slug),
        (952, _define_085_supports_argument),
        (987, _define_086_natural_key),
        (991, _define_087_digest_json),
        (995, _define_088_write_json),
        (1002, _define_089_csr32),
        (1008, _define_090_row_l1),
        (1016, _define_091_graph_digest),
        (1024, _define_092_normalize_fixed_hvgs),
        (1130, _define_130_copy_previous_file),
        (1143, _define_131_import_previous_cache),
        (1147, _define_132_evaluate_labels),
        (1219, _define_094_save_run_metrics),
        (1227, _define_133_select_hvgs),
        (1252, _define_096_pca_from_counts),
        (1269, _define_097_clipped_kinetic_delta),
        (1303, _define_098_project_counts),
        (1342, _define_099_representation_path),
        (1346, _define_134_prepare_representations),
        (1382, _define_101_graph_key),
        (1386, _define_102_make_graph_object),
        (1397, _define_103_neighbors_compatible),
        (1408, _define_135_get_graph),
        (1441, _define_105_effective_graph),
        (1454, _define_136_get_labels),
        (1481, _define_107_native_igraph_labels),
        (1513, _define_108_number_slug),
        (1517, _define_109_run_name),
        (1521, _define_137_partition_digest),
        (1526, _define_138_previous_pair_ids),
        (1537, _define_139_previous_selected_rows),
        (1556, _define_140_previous_projected_digests),
        (1570, _define_141_build_search_plan),
        (1597, _define_142_run_candidate_grid),
        (1631, _define_143_rank_pairs),
        (1666, _define_144_count_improving_partitions),
        (1671, _define_145_choose_solutions),
        (1750, _define_113_protected_umap),
        (1768, _define_146_get_embedding),
        (1794, _define_115_align_embedding),
        (1802, _define_116_border_fields),
        (1826, _define_117_draw_borders),
        (1844, _define_118_cluster_position),
        (1849, _define_119_draw_umap),
        (1874, _define_120_rect),
        (1880, _define_121_add_umap_panels),
        (1915, _define_147_representative_values),
        (1923, _define_148_metric_bars),
        (1965, _define_149_add_metric_panels),
        (1987, _define_125_save_figure),
        (1993, _define_150_plot_all_communities),
        (2036, _define_151_load_solution_payload),
        (2060, _define_152_export_solution),
        (2320, _define_086_natural_key),
        (2323, _define_088_write_json),
        (2329, _define_132_evaluate_labels),
        (2422, _define_116_border_fields),
        (2445, _define_117_draw_borders),
        (2462, _define_118_cluster_position),
        (2466, _define_119_draw_umap),
        (2490, _define_120_rect),
        (2495, _define_121_add_umap_panels),
        (2519, _define_147_representative_values),
        (2526, _define_148_metric_bars),
        (2567, _define_149_add_metric_panels),
        (2588, _define_125_save_figure),
        (2631, _define_153_distribution_double_bar),
        (2654, _define_154_flow_matrix),
        (2660, _define_155_cluster_order),
        (2666, _define_156_flow_double_bar),
        (2746, _define_157_naive_representative_audit),
        (2812, _define_158_manuscript_paragraph),
        (2939, _define_159_remove_sankey_white_boxes),
    ),
    'assembled_goi': (
        (3147, _define_160__format_exception),
        (3153, _define_161__check_10x_directory),
        (3191, _define_198_read_10x_robust),
        (3249, _define_199__validate_loom_hdf5),
        (3299, _define_200__repair_velocyto_layers),
        (3355, _define_201_read_loom_robust),
        (3558, _define_166__basic_barcode_normalization),
        (3578, _define_167__strip_trailing_x),
        (3589, _define_168__ensure_dash_one),
        (3600, _define_169__remove_dash_one),
        (3611, _define_170__barcode_candidates),
        (3642, _define_171__choose_barcode_pair),
        (3738, _define_172_load_and_merge_source_data),
        (4058, _define_202_present_genes),
        (4079, _define_203_compute_projected_expression),
        (4149, _define_204_run_scanpy_state),
        (4237, _define_176_build_baseline_and_projected),
        (4440, _define_177_matrix_columns),
        (4450, _define_178_delta_df_from_velocity),
        (4488, _define_179_zscore_columns_df),
        (4506, _define_180_delta_module_score),
        (4530, _define_181_build_delta_goi_analysis),
        (4694, _define_182_make_dotplot_objects),
        (4951, _define_045_anova_r2),
        (4973, _define_205_purity_enrichment),
        (4996, _define_206_graph_smoothness),
        (5008, _define_047_cluster_order_by_axis),
        (5012, _define_048_plot_enrichment_bar),
        (5023, _define_049_plot_r2_bars),
        (5035, _define_050_plot_smoothness_bars),
        (5046, _define_207_plot_marker_trends_by_cluster_means),
        (5064, _define_208_make_quant_figure_set),
        (5174, _define_209_run_goi_quantification),
    ),
}

SOURCE_GROUPS = tuple(_SOURCE_GROUPS)

_SOURCE_IMPORTS = {'legacy_dz_lz': {'pd': ('pandas', None),
                  'np': ('numpy', None),
                  'find': ('scipy.sparse', 'find'),
                  'scv': ('scvelo', None),
                  'sc': ('scanpy', None),
                  'os': ('os', None),
                  'sp': ('scipy.sparse', None),
                  'plt': ('matplotlib.pyplot', None),
                  'warnings': ('warnings', None),
                  'PCA': ('sklearn.decomposition', 'PCA')},
 'figure2_marker_pilot': {'Path': ('pathlib', 'Path'),
                          'PackageNotFoundError': ('importlib.metadata', 'PackageNotFoundError'),
                          'version': ('importlib.metadata', 'version'),
                          'gc': ('gc', None),
                          'json': ('json', None),
                          'math': ('math', None),
                          'platform': ('platform', None),
                          'warnings': ('warnings', None),
                          'np': ('numpy', None),
                          'pd': ('pandas', None),
                          'sp': ('scipy.sparse', None),
                          'plt': ('matplotlib.pyplot', None),
                          'path_effects': ('matplotlib.patheffects', None),
                          'sc': ('scanpy', None),
                          'PdfPages': ('matplotlib.backends.backend_pdf', 'PdfPages'),
                          'Line2D': ('matplotlib.lines', 'Line2D'),
                          'adjusted_rand_score': ('sklearn.metrics', 'adjusted_rand_score'),
                          'normalized_mutual_info_score': ('sklearn.metrics',
                                                           'normalized_mutual_info_score'),
                          'precision_recall_fscore_support': ('sklearn.metrics',
                                                              'precision_recall_fscore_support'),
                          'NearestNeighbors': ('sklearn.neighbors', 'NearestNeighbors')},
 'figure2_alternatives': {'os': ('os', None),
                          'Path': ('pathlib', 'Path'),
                          'copy': ('copy', None),
                          'gc': ('gc', None),
                          'hashlib': ('hashlib', None),
                          'metadata': ('importlib.metadata', None),
                          'inspect': ('inspect', None),
                          'json': ('json', None),
                          'math': ('math', None),
                          'platform': ('platform', None),
                          'random': ('random', None),
                          're': ('re', None),
                          'time': ('time', None),
                          'warnings': ('warnings', None),
                          'np': ('numpy', None),
                          'pd': ('pandas', None),
                          'sp': ('scipy.sparse', None),
                          'gaussian_filter': ('scipy.ndimage', 'gaussian_filter'),
                          'orthogonal_procrustes': ('scipy.linalg', 'orthogonal_procrustes'),
                          'adjusted_rand_score': ('sklearn.metrics', 'adjusted_rand_score'),
                          'normalized_mutual_info_score': ('sklearn.metrics',
                                                           'normalized_mutual_info_score'),
                          'sc': ('scanpy', None),
                          'ad': ('anndata', None),
                          'matplotlib': ('matplotlib', None),
                          'plt': ('matplotlib.pyplot', None),
                          'pe': ('matplotlib.patheffects', None),
                          'PdfPages': ('matplotlib.backends.backend_pdf', 'PdfPages'),
                          'Patch': ('matplotlib.patches', 'Patch'),
                          'display': ('IPython.display', 'display')},
 'figure2_search': {'os': ('os', None),
                    'Path': ('pathlib', 'Path'),
                    'copy': ('copy', None),
                    'gc': ('gc', None),
                    'hashlib': ('hashlib', None),
                    'metadata': ('importlib.metadata', None),
                    'inspect': ('inspect', None),
                    'json': ('json', None),
                    'math': ('math', None),
                    'platform': ('platform', None),
                    'random': ('random', None),
                    're': ('re', None),
                    'shutil': ('shutil', None),
                    'time': ('time', None),
                    'warnings': ('warnings', None),
                    'np': ('numpy', None),
                    'pd': ('pandas', None),
                    'sp': ('scipy.sparse', None),
                    'gaussian_filter': ('scipy.ndimage', 'gaussian_filter'),
                    'orthogonal_procrustes': ('scipy.linalg', 'orthogonal_procrustes'),
                    'adjusted_rand_score': ('sklearn.metrics', 'adjusted_rand_score'),
                    'normalized_mutual_info_score': ('sklearn.metrics',
                                                     'normalized_mutual_info_score'),
                    'sc': ('scanpy', None),
                    'ad': ('anndata', None),
                    'matplotlib': ('matplotlib', None),
                    'plt': ('matplotlib.pyplot', None),
                    'pe': ('matplotlib.patheffects', None),
                    'PdfPages': ('matplotlib.backends.backend_pdf', 'PdfPages'),
                    'Patch': ('matplotlib.patches', 'Patch'),
                    'display': ('IPython.display', 'display')},
 'figure2_replot': {'Path': ('pathlib', 'Path'),
                    'json': ('json', None),
                    're': ('re', None),
                    'np': ('numpy', None),
                    'pd': ('pandas', None),
                    'plt': ('matplotlib.pyplot', None),
                    'pe': ('matplotlib.patheffects', None),
                    'Patch': ('matplotlib.patches', 'Patch'),
                    'Rectangle': ('matplotlib.patches', 'Rectangle'),
                    'PathPatch': ('matplotlib.patches', 'PathPatch'),
                    'MplPath': ('matplotlib.path', 'Path'),
                    'PdfPages': ('matplotlib.backends.backend_pdf', 'PdfPages'),
                    'gaussian_filter': ('scipy.ndimage', 'gaussian_filter'),
                    'adjusted_rand_score': ('sklearn.metrics', 'adjusted_rand_score'),
                    'normalized_mutual_info_score': ('sklearn.metrics',
                                                     'normalized_mutual_info_score'),
                    'display': ('IPython.display', 'display'),
                    'Legend': ('matplotlib.legend', 'Legend'),
                    'FancyBboxPatch': ('matplotlib.patches', 'FancyBboxPatch')},
 'gc_goi_v3': {'Path': ('pathlib', 'Path'),
               'gc': ('gc', None),
               'json': ('json', None),
               'math': ('math', None),
               'warnings': ('warnings', None),
               'traceback': ('traceback', None),
               'np': ('numpy', None),
               'pd': ('pandas', None),
               'sp': ('scipy.sparse', None),
               'plt': ('matplotlib.pyplot', None),
               'sc': ('scanpy', None),
               'scv': ('scvelo', None),
               'ad': ('anndata', None),
               'shortest_path': ('scipy.sparse.csgraph', 'shortest_path'),
               'minimum_spanning_tree': ('scipy.sparse.csgraph', 'minimum_spanning_tree'),
               'connected_components': ('scipy.sparse.csgraph', 'connected_components'),
               'entropy': ('scipy.stats', 'entropy'),
               'KMeans': ('sklearn.cluster', 'KMeans'),
               'PCA': ('sklearn.decomposition', 'PCA'),
               'pairwise_distances': ('sklearn.metrics', 'pairwise_distances'),
               'NearestNeighbors': ('sklearn.neighbors', 'NearestNeighbors')},
 'assembled_replot': {'Path': ('pathlib', 'Path'),
                      'json': ('json', None),
                      're': ('re', None),
                      'np': ('numpy', None),
                      'pd': ('pandas', None),
                      'plt': ('matplotlib.pyplot', None),
                      'pe': ('matplotlib.patheffects', None),
                      'Patch': ('matplotlib.patches', 'Patch'),
                      'Rectangle': ('matplotlib.patches', 'Rectangle'),
                      'PathPatch': ('matplotlib.patches', 'PathPatch'),
                      'MplPath': ('matplotlib.path', 'Path'),
                      'PdfPages': ('matplotlib.backends.backend_pdf', 'PdfPages'),
                      'gaussian_filter': ('scipy.ndimage', 'gaussian_filter'),
                      'adjusted_rand_score': ('sklearn.metrics', 'adjusted_rand_score'),
                      'normalized_mutual_info_score': ('sklearn.metrics',
                                                       'normalized_mutual_info_score'),
                      'display': ('IPython.display', 'display'),
                      'Legend': ('matplotlib.legend', 'Legend'),
                      'FancyBboxPatch': ('matplotlib.patches', 'FancyBboxPatch')},
 'assembled_figure2': {'os': ('os', None),
                       'Path': ('pathlib', 'Path'),
                       'copy': ('copy', None),
                       'gc': ('gc', None),
                       'hashlib': ('hashlib', None),
                       'metadata': ('importlib.metadata', None),
                       'inspect': ('inspect', None),
                       'json': ('json', None),
                       'math': ('math', None),
                       'platform': ('platform', None),
                       'random': ('random', None),
                       're': ('re', None),
                       'shutil': ('shutil', None),
                       'time': ('time', None),
                       'warnings': ('warnings', None),
                       'np': ('numpy', None),
                       'pd': ('pandas', None),
                       'sp': ('scipy.sparse', None),
                       'gaussian_filter': ('scipy.ndimage', 'gaussian_filter'),
                       'orthogonal_procrustes': ('scipy.linalg', 'orthogonal_procrustes'),
                       'adjusted_rand_score': ('sklearn.metrics', 'adjusted_rand_score'),
                       'normalized_mutual_info_score': ('sklearn.metrics',
                                                        'normalized_mutual_info_score'),
                       'sc': ('scanpy', None),
                       'ad': ('anndata', None),
                       'matplotlib': ('matplotlib', None),
                       'plt': ('matplotlib.pyplot', None),
                       'pe': ('matplotlib.patheffects', None),
                       'PdfPages': ('matplotlib.backends.backend_pdf', 'PdfPages'),
                       'Patch': ('matplotlib.patches', 'Patch'),
                       'display': ('IPython.display', 'display'),
                       'Rectangle': ('matplotlib.patches', 'Rectangle'),
                       'PathPatch': ('matplotlib.patches', 'PathPatch'),
                       'MplPath': ('matplotlib.path', 'Path'),
                       'Legend': ('matplotlib.legend', 'Legend'),
                       'FancyBboxPatch': ('matplotlib.patches', 'FancyBboxPatch')},
 'assembled_goi': {'display': ('IPython.display', 'display'),
                   'Path': ('pathlib', 'Path'),
                   'gc': ('gc', None),
                   'json': ('json', None),
                   'math': ('math', None),
                   'warnings': ('warnings', None),
                   'traceback': ('traceback', None),
                   'np': ('numpy', None),
                   'pd': ('pandas', None),
                   'sp': ('scipy.sparse', None),
                   'plt': ('matplotlib.pyplot', None),
                   'sc': ('scanpy', None),
                   'scv': ('scvelo', None),
                   'ad': ('anndata', None),
                   'shortest_path': ('scipy.sparse.csgraph', 'shortest_path'),
                   'minimum_spanning_tree': ('scipy.sparse.csgraph', 'minimum_spanning_tree'),
                   'connected_components': ('scipy.sparse.csgraph', 'connected_components'),
                   'entropy': ('scipy.stats', 'entropy'),
                   'KMeans': ('sklearn.cluster', 'KMeans'),
                   'PCA': ('sklearn.decomposition', 'PCA'),
                   'pairwise_distances': ('sklearn.metrics', 'pairwise_distances'),
                   'NearestNeighbors': ('sklearn.neighbors', 'NearestNeighbors')}}

# Original helpers whose data and settings are explicit arguments.
_helpers = source_functions('gc_goi_v3')
read_10x_robust = _helpers.read_10x_robust
read_loom_robust = _helpers.read_loom_robust
present_genes = _helpers.present_genes
compute_projected_expression = _helpers.compute_projected_expression
matrix_columns = _helpers.matrix_columns
delta_df_from_velocity = _helpers.delta_df_from_velocity
zscore_columns_df = _helpers.zscore_columns_df
delta_module_score = _helpers.delta_module_score
minmax_columns = _helpers.minmax_columns
zscore_array = _helpers.zscore_array
normalized_curve = _helpers.normalized_curve
_helpers = source_functions('assembled_goi')
anova_r2 = _helpers.anova_r2
purity_enrichment = _helpers.purity_enrichment
graph_smoothness = _helpers.graph_smoothness
cluster_order_by_axis = _helpers.cluster_order_by_axis
plot_enrichment_bar = _helpers.plot_enrichment_bar
plot_r2_bars = _helpers.plot_r2_bars
plot_smoothness_bars = _helpers.plot_smoothness_bars
plot_marker_trends_by_cluster_means = _helpers.plot_marker_trends_by_cluster_means
_helpers = source_functions('figure2_search')
align_embedding = _helpers.align_embedding
row_l1 = _helpers.row_l1
native_igraph_labels = _helpers.native_igraph_labels
_helpers = source_functions('figure2_replot')
remove_sankey_white_boxes = _helpers.remove_sankey_white_boxes
del _helpers
