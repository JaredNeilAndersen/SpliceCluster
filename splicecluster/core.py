# ============================== SpliceCluster: Baseline (strict) vs Projected t=0.25 ==============================
import builtins

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score

# ------------------------------ Helpers ------------------------------

def _time_alias(t: float) -> str:
    return f"{int(t)}" if float(t).is_integer() else str(t).replace(".", "p")

def _pick_matrix(adata, prefer_layer=None):
    """Choose raw counts to build the strict default baseline."""
    if prefer_layer and prefer_layer in adata.layers:
        return adata.layers[prefer_layer].copy()
    for cand in ["counts", "raw_counts", "X_raw", "spliced"]:
        if cand in adata.layers:
            return adata.layers[cand].copy()
    return adata.X.copy()

def _display_table(table):
    """Use rich display in notebooks and keep every column visible in scripts."""
    if hasattr(builtins, "display"):
        builtins.display(table)
    else:
        print(table.to_string(index=False))


def _get_scalar(M, i, j):
    v = M[i, j]
    if hasattr(v, "A"):  # 1x1 sparse
        return float(v.A[0,0])
    try:
        return float(v)
    except Exception:
        return float(np.asarray(v).ravel()[0])

# ------------------------------ 1) Strict default Scanpy baseline (freeze + keep RAW snapshot) ------------------------------

def make_true_scanpy_default_baseline_with_raw(
    adata,
    *,
    counts_layer=None,          # 'counts' or 'spliced', etc.; None uses current .X
    n_top_genes=2000,
    n_pcs=50,
    n_neighbors=15,
    leiden_resolution=1.0,
    random_state=0
):
    """Default Scanpy recipe on chosen raw counts, then freeze artifacts + raw snapshot."""
    # RAW snapshot (before normalization)
    raw = _pick_matrix(adata, prefer_layer=counts_layer)
    if not sp.issparse(raw): raw = sp.csr_matrix(raw)
    adata.layers["counts_baseline_raw"] = raw.tocsr().astype(np.float32, copy=True)

    # Build strict default baseline
    adata.X = raw.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
    adata.raw = adata  # keep for DE
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=n_pcs, svd_solver="arpack")  # use_highly_variable=True by default
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs, method="umap", metric="euclidean")
    sc.tl.umap(adata, random_state=random_state)
    sc.tl.leiden(adata, resolution=leiden_resolution, key_added="leiden_baseline")

    # Freeze normalized/log1p matrix that baseline used
    adata.layers["X_baseline_backup"] = adata.X.copy()

    # Save masks/PCs/params
    hv = adata.var["highly_variable"].astype(bool).to_numpy() if "highly_variable" in adata.var else np.ones(adata.n_vars, bool)
    adata.var["highly_variable_baseline"] = hv
    adata.obsm["X_pca_baseline"]  = adata.obsm["X_pca"].copy()
    adata.obsm["X_umap_baseline"] = adata.obsm["X_umap"].copy()
    adata.obs["leiden_baseline"]  = adata.obs["leiden_baseline"].astype("category")

    PCs_used = adata.varm["PCs"]
    if PCs_used.shape[0] == adata.n_vars:
        adata.varm["PCs_baseline"] = PCs_used.astype(np.float32, copy=True)
    else:
        PCs_full = np.zeros((adata.n_vars, PCs_used.shape[1]), dtype=np.float32)
        PCs_full[hv, :] = PCs_used
        adata.varm["PCs_baseline"] = PCs_full

    adata.uns["baseline_params"] = dict(
        pipeline="strict_scanpy_default",
        counts_layer=counts_layer,
        n_top_genes=n_top_genes, n_pcs=n_pcs, n_neighbors=n_neighbors,
        metric="euclidean", svd_solver="arpack",
        umap_random_state=random_state, leiden_resolution=leiden_resolution
    )
    adata.uns["baseline_frozen"] = True

# ------------------------------ 2) Project raw counts via velocity ------------------------------

def compute_projected_counts(
    adata, t: float,
    *,
    total_mode: str = "S_only",     # "S_only" or "S_plus_U"
    weight_by_r2: bool = True,
    cap_delta_quantile: float = 0.995
):
    """
    Build raw projected counts X_proj (CSR) at time t using:
        S_t = S + t * (beta * U - gamma * S)
    Optionally totals: S_plus_U. Clips negatives to 0. Returns CSR counts.
    """
    S = adata.layers["spliced"]; U = adata.layers["unspliced"]
    if not sp.issparse(S): S = sp.csr_matrix(S)
    if not sp.issparse(U): U = sp.csr_matrix(U)
    S = S.tocsr().astype(np.float32)
    U = U.tocsr().astype(np.float32)

    beta  = np.asarray(adata.var["fit_beta"],  dtype=np.float32)
    gamma = np.asarray(adata.var["fit_gamma"], dtype=np.float32)
    finite = np.isfinite(beta) & np.isfinite(gamma)

    if weight_by_r2 and "fit_r2" in adata.var.columns:
        r2 = np.clip(np.asarray(adata.var["fit_r2"], dtype=np.float32), 0, 1)
    else:
        r2 = np.ones(adata.n_vars, dtype=np.float32)

    # Compute D only on finite genes
    B = sp.diags(beta[finite],  0, dtype=np.float32)
    G = sp.diags(gamma[finite], 0, dtype=np.float32)
    S_v = S[:, finite]; U_v = U[:, finite]
    D_v = (U_v @ B - S_v @ G).tocsr()
    if weight_by_r2:
        D_v = D_v @ sp.diags(r2[finite], 0, dtype=np.float32)

    # Clip extreme deltas per gene (robustness)
    if 0.5 < cap_delta_quantile < 1.0:
        Dc = D_v.tocsc(copy=True)
        for j in range(Dc.shape[1]):
            s, e = Dc.indptr[j], Dc.indptr[j+1]
            if s == e: continue
            col = Dc.data[s:e]
            cap = np.quantile(np.abs(col), cap_delta_quantile)
            if cap > 0:
                np.clip(col, -cap, cap, out=col)
        D_v = Dc.tocsr()

    # Project spliced on finite set; stitch back to full var
    S_proj_v = (S_v + float(t) * D_v).tocsr()
    if S_proj_v.data.size:
        bad = ~np.isfinite(S_proj_v.data)
        if bad.any(): S_proj_v.data[bad] = 0.0
        S_proj_v.data[S_proj_v.data < 0.0] = 0.0

    X_proj = sp.csr_matrix((adata.n_obs, adata.n_vars), dtype=np.float32)
    cols_finite = np.where(finite)[0]
    X_proj[:, cols_finite] = S_proj_v
    if (~finite).any():
        X_proj[:, ~finite] = S[:, ~finite]

    if total_mode == "S_plus_U":
        X_proj = (X_proj + U).tocsr()
    elif total_mode != "S_only":
        raise ValueError("total_mode must be 'S_only' or 'S_plus_U'")

    return X_proj

# ------------------------------ 3) Overwrite .X with projected counts & run SAME Scanpy pipeline ------------------------------

def run_scanpy_on_matrix_like_baseline(
    adata,
    X_counts: sp.csr_matrix,
    *,
    reuse_baseline_hvg=True
):
    """Normalize/log1p(X_counts) into .X and rerun the SAME baseline params."""
    assert sp.isspmatrix_csr(X_counts)

    # Save raw projected counts for verification
    adata.layers["projected_counts_raw"] = X_counts

    # Normalize_total(1e4) + log1p into .X
    lib = np.asarray(X_counts.sum(axis=1)).ravel().astype(np.float64)
    scale = np.ones_like(lib); nz = lib > 0
    scale[nz] = 1e4 / lib[nz]
    Xn = X_counts.multiply(scale[:, None]).tocsr()
    Xn.data = np.log1p(Xn.data, dtype=np.float32)
    adata.X = Xn

    # Use frozen baseline params for stability
    bp = adata.uns["baseline_params"]
    n_top_genes = bp["n_top_genes"]
    n_pcs = bp["n_pcs"]
    n_neighbors = bp["n_neighbors"]
    leiden_resolution = bp["leiden_resolution"]
    umap_random_state = bp["umap_random_state"]

    # HVGs: reuse frozen mask or recompute to match your baseline choice
    if reuse_baseline_hvg and "highly_variable_baseline" in adata.var:
        adata.var["highly_variable"] = np.asarray(adata.var["highly_variable_baseline"]).astype(bool)
    else:
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)

    # EXACT same steps as baseline
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=n_pcs, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs, method="umap", metric="euclidean")
    sc.tl.umap(adata, random_state=umap_random_state)
    # caller will run Leiden with the baseline resolution

# ------------------------------ 4) Driver that guarantees t=0 equals baseline ------------------------------

def project_and_cluster(
    adata, t: float,
    *,
    total_mode="S_only",
    weight_by_r2=True,
    cap_delta_quantile=0.995,
    reuse_baseline_hvg=True
):
    """
    If t == 0: copy baseline keys (no recompute; ARI=1).
    If t > 0: compute projected counts, overwrite .X, rerun SAME Scanpy pipeline,
              run Leiden, save UMAP/PCA under time-stamped keys.
    """
    tkey = _time_alias(t)
    if float(t) == 0.0:
        adata.obsm[f"X_umap_time_{tkey}"] = adata.obsm["X_umap_baseline"].copy()
        adata.obsm[f"X_pca_time_{tkey}"]  = adata.obsm["X_pca_baseline"].copy()
        adata.obs[f"leiden_t{tkey}"]      = adata.obs["leiden_baseline"].copy()
        return f"leiden_t{tkey}"

    X_proj = compute_projected_counts(
        adata, t,
        total_mode=total_mode,
        weight_by_r2=weight_by_r2,
        cap_delta_quantile=cap_delta_quantile
    )
    run_scanpy_on_matrix_like_baseline(adata, X_proj, reuse_baseline_hvg=reuse_baseline_hvg)
    lbl_key = f"leiden_t{tkey}"
    sc.tl.leiden(adata, resolution=adata.uns["baseline_params"]["leiden_resolution"], key_added=lbl_key)
    adata.obsm[f"X_umap_time_{tkey}"] = adata.obsm["X_umap"].copy()
    adata.obsm[f"X_pca_time_{tkey}"]  = adata.obsm["X_pca"].copy()
    return lbl_key

# ------------------------------ 5) Plot & ARI comparison ------------------------------

def compare_baseline_vs_t(adata, t, label_key=None, point_size=6):
    tkey = _time_alias(t)
    Xb = adata.obsm["X_umap_baseline"]
    Lb = adata.obs["leiden_baseline"].astype(str).to_numpy()
    Xt = adata.obsm[f"X_umap_time_{tkey}"]
    if label_key is None:
        label_key = f"leiden_t{tkey}"
    Lt = adata.obs[label_key].astype(str).to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, X, lab, title in [(axes[0], Xb, Lb, "Baseline"),
                              (axes[1], Xt, Lt, f"Projected t={t}")]:
        cats = pd.Categorical(lab)
        for i, cat in enumerate(cats.categories):
            idx = np.where(cats.codes == i)[0]
            ax.scatter(X[idx,0], X[idx,1], s=point_size, alpha=0.85)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([]); ax.set_frame_on(False)
    plt.tight_layout(); plt.show()

    ari = adjusted_rand_score(Lb, Lt)
    print(f"ARI(baseline, t={t}) = {ari:.3f}")

# ------------------------------ 6) Value printers for verification ------------------------------

def print_examples_for_cells_genes(adata, cells, genes):
    """Print baseline RAW, projected RAW, baseline norm/log1p, projected norm/log1p for selected (cells, genes)."""
    if "counts_baseline_raw" not in adata.layers:
        raise KeyError("counts_baseline_raw missing. Rebuild baseline first.")
    if "projected_counts_raw" not in adata.layers:
        raise KeyError("projected_counts_raw missing. Run the t>0 projection first.")
    if "X_baseline_backup" not in adata.layers:
        raise KeyError("X_baseline_backup missing. Rebuild baseline first.")

    raw_base = adata.layers["counts_baseline_raw"]
    raw_proj = adata.layers["projected_counts_raw"]
    X_base   = adata.layers["X_baseline_backup"]   # normalized/log1p baseline
    X_proj   = adata.X                             # normalized/log1p projected (current .X)

    rows = []
    for i in cells:
        for g in genes:
            if g not in adata.var_names:
                rows.append(dict(cell=i, gene=g, note="(gene not found)"))
                continue
            j = int(np.where(adata.var_names == g)[0][0])
            base_raw = _get_scalar(raw_base, i, j)
            proj_raw = _get_scalar(raw_proj, i, j)
            base_nrm = _get_scalar(X_base,   i, j)
            proj_nrm = _get_scalar(X_proj,   i, j)
            rows.append(dict(
                cell=i, gene=g,
                baseline_raw=base_raw,
                projected_raw=proj_raw,
                delta_raw=proj_raw - base_raw,
                baseline_norm_log1p=base_nrm,
                projected_norm_log1p=proj_nrm,
                delta_norm_log1p=proj_nrm - base_nrm
            ))
    df = pd.DataFrame(rows)
    _display_table(df)
    return df

def print_top_changes(adata, n_cells=3, n_genes=5):
    """Show cells with biggest total RAW change and list their top-changed genes."""
    if "counts_baseline_raw" not in adata.layers or "projected_counts_raw" not in adata.layers:
        raise KeyError("Need counts_baseline_raw and projected_counts_raw; run baseline + projection first.")
    base = adata.layers["counts_baseline_raw"].tocsr()
    proj = adata.layers["projected_counts_raw"].tocsr()
    D = proj - base  # CSR

    cell_change = np.asarray(np.abs(D).sum(axis=1)).ravel()
    top_cells = np.argsort(-cell_change)[:n_cells]

    for i in top_cells:
        row = D.getrow(i)
        if row.nnz == 0:
            print(f"Cell {i}: no changes.")
            continue
        idx = row.indices
        val = row.data
        order = np.argsort(-np.abs(val))[:n_genes]
        genes = adata.var_names[idx[order]].tolist()
        print(f"\nCell {i} – top {len(genes)} changed genes:")
        _ = print_examples_for_cells_genes(adata, [i], genes)

import numpy as np
import pandas as pd
import scipy.sparse as sp

# --- utilities ---
def _to_csr(M):
    if M is None: return None
    return M.tocsr() if sp.issparse(M) else sp.csr_matrix(M)

def _normalize_log1p_counts(X_csr, target_sum=1e4):
    """Row-normalize to target_sum and log1p. Returns CSR float32."""
    X = _to_csr(X_csr).astype(np.float32, copy=True)
    lib = np.asarray(X.sum(axis=1)).ravel()
    scale = np.ones_like(lib, dtype=np.float32)
    nz = lib > 0
    scale[nz] = target_sum / lib[nz]
    X = X.multiply(scale[:, None])
    X.data = np.log1p(X.data, dtype=np.float32)
    return X

def _fro_diff(A, B):
    D = (A - B)
    if sp.issparse(D):
        return float(np.sqrt((D.data**2).sum()))
    return float(np.linalg.norm(D))

def _l1_diff(A, B):
    D = (A - B)
    if sp.issparse(D):
        return float(np.abs(D.data).sum() + (D.nnz == 0)*0)  # sparse-safe
    return float(np.abs(D).sum())

def _cellwise_corr(A, B):
    """Pearson r per cell between rows of A and B (sparse-safe)."""
    A = _to_csr(A); B = _to_csr(B)
    r = np.zeros(A.shape[0], dtype=np.float32)
    for i in range(A.shape[0]):
        a = A.getrow(i).toarray().ravel()
        b = B.getrow(i).toarray().ravel()
        if np.all(a == 0) or np.all(b == 0):
            r[i] = np.nan
        else:
            aa = a - a.mean(); bb = b - b.mean()
            den = np.sqrt((aa**2).sum()) * np.sqrt((bb**2).sum())
            r[i] = (aa @ bb) / den if den > 0 else np.nan
    return r

def _top_diff_genes(A, B, var_names, k=10):
    D = (A - B).tocsc()
    abs_gene = np.array(np.abs(D).sum(axis=0)).ravel()
    idx = np.argsort(-abs_gene)[:k]
    return pd.DataFrame({"gene": var_names[idx], "abs_diff": abs_gene[idx]})

def _top_diff_cells(A, B, obs_names, k=10):
    D = (A - B).tocsr()
    abs_cell = np.array(np.abs(D).sum(axis=1)).ravel()
    idx = np.argsort(-abs_cell)[:k]
    return pd.DataFrame({"cell": obs_names[idx], "abs_diff": abs_cell[idx]})

# --- main report ---
def report_X_vs_layers_consistency(adata, use_ambiguous=True, target_sum=1e4, top_k=10):
    """
    Compare current adata.X to normalized/log1p versions of:
      S = spliced
      SU = spliced + unspliced
      SUA = spliced + unspliced + ambiguous (if present and use_ambiguous=True)
    Prints summary and returns a dict of comparisons.
    """
    # current pipeline matrix (what PCA/neighbors see)
    X = _to_csr(adata.X)

    # gather raw layers
    S = _to_csr(adata.layers.get("spliced"))
    U = _to_csr(adata.layers.get("unspliced"))
    A = _to_csr(adata.layers.get("ambiguous")) if use_ambiguous and ("ambiguous" in adata.layers) else None

    if S is None or U is None:
        raise KeyError("Need adata.layers['spliced'] and ['unspliced'] present to compare.")

    SU  = (S + U).tocsr()
    SUA = (SU + A).tocsr() if A is not None else None

    # normalize+log1p to same space as X
    S_n   = _normalize_log1p_counts(S,   target_sum=target_sum)
    SU_n  = _normalize_log1p_counts(SU,  target_sum=target_sum)
    SUA_n = _normalize_log1p_counts(SUA, target_sum=target_sum) if SUA is not None else None

    # summarize diffs
    def summarize(name, M):
        r = _cellwise_corr(X, M)
        summary = {
            "name": name,
            "fro_diff": _fro_diff(X, M),
            "l1_diff": _l1_diff(X, M),
            "cell_r_median": float(np.nanmedian(r)),
            "cell_r_p10": float(np.nanpercentile(r, 10)),
            "cell_r_p90": float(np.nanpercentile(r, 90)),
            "cell_r_nan_frac": float(np.mean(np.isnan(r))),
        }
        return summary, r

    results = []
    S_sum, rS = summarize("S_only(norm+log1p)", S_n);  results.append(S_sum)
    SU_sum, rSU = summarize("S_plus_U(norm+log1p)", SU_n); results.append(SU_sum)
    if SUA_n is not None:
        SUA_sum, rSUA = summarize("S_plus_U_plus_A(norm+log1p)", SUA_n); results.append(SUA_sum)

    df = pd.DataFrame(results).sort_values("fro_diff")
    print("\n=== Which candidate matches .X best? (smaller is better) ===")
    _display_table(df)

    # show top-diff genes/cells for the best candidate
    best_name = df.iloc[0]["name"]
    best_mat = {"S_only(norm+log1p)": S_n,
                "S_plus_U(norm+log1p)": SU_n,
                "S_plus_U_plus_A(norm+log1p)": SUA_n}.get(best_name, S_n)

    print(f"\n=== Top {top_k} genes that differ most (.X vs {best_name}) ===")
    _display_table(_top_diff_genes(X, best_mat, adata.var_names.to_numpy(), k=top_k))

    print(f"\n=== Top {top_k} cells that differ most (.X vs {best_name}) ===")
    _display_table(_top_diff_cells(X, best_mat, adata.obs_names.to_numpy(), k=top_k))

    # quick global hint if X looks like log1p-normalized counts
    X_dense_sample = X[:100, :100].toarray()  # small sample
    frac_int_like = np.mean(np.isclose(X_dense_sample, np.round(X_dense_sample)))
    print(f"\nHeuristic: sample of .X integer-like fraction = {frac_int_like:.3f} (<< 1.0 suggests log1p/float)")

    return {
        "summary": df,
        "per_cell_r": {"S": rS, "SU": rSU, "SUA": (rSUA if SUA_n is not None else None)},
        "best_match": best_name
    }
import numpy as np
import scipy.sparse as sp
import scanpy as sc

def _time_alias(t: float) -> str:
    return f"{int(t)}" if float(t).is_integer() else str(t).replace(".", "p")

def _adapt_t_scale_by_cell_change(X_base_raw, X_proj, target_median=0.03, hard_cap=0.20):
    X_base_raw = X_base_raw.tocsr()
    X_proj     = X_proj.tocsr()
    D = (X_proj - X_base_raw)
    cell_L1  = np.asarray(np.abs(D).sum(axis=1)).ravel()
    base_lib = np.asarray(X_base_raw.sum(axis=1)).ravel() + 1e-8
    frac = cell_L1 / base_lib
    med  = float(np.median(frac))
    if med <= 1e-12:
        return 1.0, med, float(np.percentile(frac, 90)), float(np.percentile(frac, 99))
    # scale so median ≈ target_median, but don’t shrink more than hard_cap factor
    scale = min(1.0, max(0.0, target_median / med))
    scale = max(scale, target_median / max(med, hard_cap))
    p90 = float(np.percentile(frac, 90)); p99 = float(np.percentile(frac, 99))
    return float(scale), med, p90, p99

def project_and_cluster_adaptive(
    adata, t: float,
    *,
    total_mode="S_plus_U",      # try S_plus_U for smoother behavior
    weight_by_r2=True,
    cap_delta_quantile=0.99,    # a bit tighter than 0.995
    reuse_baseline_hvg=True,
    target_median_change=0.03,  # aim for ~3% median per-cell L1 change
    hard_cap=0.20               # don’t let shrinkage exceed ~5×
):
    # t==0: copy frozen baseline (exact match)
    tkey = _time_alias(t)
    if float(t) == 0.0:
        adata.obsm[f"X_umap_time_{tkey}"] = adata.obsm["X_umap_baseline"].copy()
        adata.obsm[f"X_pca_time_{tkey}"]  = adata.obsm["X_pca_baseline"].copy()
        adata.obs[f"leiden_t{tkey}"]      = adata.obs["leiden_baseline"].copy()
        return f"leiden_t{tkey}"

    # 1) raw projected counts (your existing function)
    X_proj = compute_projected_counts(
        adata, t,
        total_mode=total_mode,
        weight_by_r2=weight_by_r2,
        cap_delta_quantile=cap_delta_quantile
    )

    # 2) adaptive throttle so the step is small relative to baseline
    X_base_raw = adata.layers["counts_baseline_raw"].tocsr()
    delta = (X_proj - X_base_raw)
    scale, med, p90, p99 = _adapt_t_scale_by_cell_change(
        X_base_raw, X_proj, target_median=target_median_change, hard_cap=hard_cap
    )
    if scale < 1.0:
        X_proj = X_base_raw + delta.multiply(scale)
    print(f"[adaptive] per-cell frac Δ: median={med:.4f}, p90={p90:.4f}, p99={p99:.4f}  → scale={scale:.3f}")

    # 3) same Scanpy params as baseline (your existing runner)
    run_scanpy_on_matrix_like_baseline(adata, X_proj, reuse_baseline_hvg=reuse_baseline_hvg)

    # 4) Leiden with baseline resolution; stash outputs
    lbl_key = f"leiden_t{tkey}"
    sc.tl.leiden(adata, resolution=adata.uns["baseline_params"]["leiden_resolution"], key_added=lbl_key)
    adata.obsm[f"X_umap_time_{tkey}"] = adata.obsm["X_umap"].copy()
    adata.obsm[f"X_pca_time_{tkey}"]  = adata.obsm["X_pca"].copy()
    return lbl_key
