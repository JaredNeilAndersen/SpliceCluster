# SpliceCluster

**Velocity-informed single-cell clustering**

![Python](https://img.shields.io/badge/python-3.9%2B-blue)  
![Scanpy](https://img.shields.io/badge/scanpy-compatible-green)  
![AnnData](https://img.shields.io/badge/anndata-required-orange)  
![Status](https://img.shields.io/badge/status-research--prototype-purple)

SpliceCluster is an analysis workflow for comparing standard present-state clustering to clustering performed on **velocity-inferred projected future expression**. Instead of clustering cells only by their currently observed transcriptomes, SpliceCluster projects expression forward using RNA velocity-style kinetics and reclusters cells under the **same downstream Scanpy pipeline**.

This makes it possible to ask:

> Do cells separate more clearly by near-future state than by present-state expression?

---

## Table of contents

- [What SpliceCluster does](#what-splicecluster-does)
- [How it works](#how-it-works)
- [Key idea](#key-idea)
- [Installation](#Installation)
- [Features](#features)
- [Requirements](#requirements)
- [Expected AnnData structure](#expected-anndata-structure)
- [Core workflow](#core-workflow)
- [API reference](#api-reference)
- [Stored outputs](#stored-outputs)
- [Parameter guide](#parameter-guide)
- [Interpretation guide](#interpretation-guide)
- [Diagnostics and debugging](#diagnostics-and-debugging)
- [Recommended defaults](#recommended-defaults)
- [Caveats](#caveats)
- [Example notebook session](#example-notebook-session)
- [Citation / attribution](#citation--attribution)

---

## What SpliceCluster does

SpliceCluster compares two matched views of the same cells:

### 1. Baseline clustering
Cells are clustered using a strict frozen Scanpy workflow starting from a raw or count-like matrix.

### 2. Projected clustering
Counts are projected forward in time using fitted RNA velocity parameters, and the same Scanpy clustering pipeline is rerun on the projected matrix.

Because the downstream workflow is intentionally held fixed, differences between baseline and projected clustering are easier to attribute to the projected expression state rather than changes in preprocessing or graph construction.

---

## How it works

At a high level, the workflow is:

1. **Freeze a baseline**
   - choose a count-like input matrix
   - normalize, log-transform, select HVGs, run PCA/neighbors/UMAP/Leiden
   - save the baseline matrix, embedding, clustering, and parameters

2. **Project counts forward**
   - use spliced and unspliced layers
   - apply the kinetic update  
    $$S_t = S + t(\beta U - \gamma S)$$
   - optionally weight by gene-level model confidence (`fit_r2`)
   - optionally clip extreme deltas for robustness

3. **Rerun the baseline workflow on projected counts**
   - normalize/log1p projected counts
   - reuse frozen baseline HVGs if desired
   - rerun PCA, neighbors, UMAP, and Leiden using the same parameters

4. **Compare baseline and projected clustering**
   - side-by-side UMAP
   - ARI vs baseline
   - top changing cells and genes
   - matrix-consistency diagnostics

---

## Key idea

The central projection equation used here is:

$$S_t = S + t(\beta U - \gamma S)$$

where:

- 𝑆 = spliced counts

- 𝑈 = unspliced counts

- 𝛽 = fitted gene-specific production/splicing-related parameter

- 𝛾 = fitted gene-specific decay/export-related parameter

- 𝑡 = projection time


Interpretation:

- if 𝛽 𝑈 − 𝛾 𝑆>0
βU−γS>0, projected spliced expression tends to increase

- if 𝛽 𝑈 − 𝛾 𝑆<0
βU−γS<0, projected spliced expression tends to decrease


- the final change may be moderated by:
  - `fit_r2` weighting
  - per-gene quantile clipping
  - adaptive global throttling

---
## Installation

Install directly from GitHub:

```bash
python -m pip install "SpliceCluster @ git+https://github.com/JaredNeilAndersen/SpliceCluster.git"
```
Local: 
```bash
git clone https://github.com/JaredNeilAndersen/SpliceCluster.git
cd SpliceCluster
python -m pip install -e .
```

## Features

- Frozen baseline pipeline for reproducible comparison
- Velocity-informed count projection
- Exact `t = 0` baseline copy for sanity checks
- Optional `fit_r2` weighting of projected deltas
- Optional robust clipping of extreme gene-level changes
- Optional adaptive throttling to keep projected changes modest
- Side-by-side UMAP comparison
- ARI-based comparison to baseline
- Gene/cell-level inspection utilities
- Diagnostics for checking what `.X` most closely represents

---




## Requirements

### Python packages

- `numpy`
- `pandas`
- `scipy`
- `scanpy`
- `matplotlib`
- `scikit-learn`

Typical imports:

```python
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score


### Recommended environment

- Python 3.9+
- Jupyter notebook or JupyterLab for interactive inspection
- AnnData object with velocity-related layers and fitted dynamical parameters already populated

---

## Expected AnnData structure

SpliceCluster assumes an `AnnData` object `adata` containing the following.

### Required layers

- `adata.layers["spliced"]`
- `adata.layers["unspliced"]`

### Recommended raw/count-like input sources

At least one of the following should exist for baseline construction:

- `adata.layers["counts"]`
- `adata.layers["raw_counts"]`
- `adata.layers["X_raw"]`
- `adata.layers["spliced"]`

If no layer is specified and none of the above exist, the code falls back to `adata.X`.

### Required fitted gene parameters

- `adata.var["fit_beta"]`
- `adata.var["fit_gamma"]`

### Optional but recommended

- `adata.var["fit_r2"]`
- `adata.layers["ambiguous"]`

---

## Quick start

### 1. Build and freeze the baseline

```python
make_true_scanpy_default_baseline_with_raw(
    adata,
    counts_layer=None,     # or "counts", "spliced", etc.
    n_top_genes=2000,
    n_pcs=50,
    n_neighbors=15,
    leiden_resolution=1.0,
    random_state=0
)
```

### 2. Verify exact `t=0` behavior

```python
lbl_t0 = project_and_cluster(adata, t=0.0)
compare_baseline_vs_t(adata, t=0.0, label_key=lbl_t0)
```

or

```python
lbl_t0 = project_and_cluster_adaptive(adata, t=0.0)
compare_baseline_vs_t(adata, t=0.0, label_key=lbl_t0)
```

Expected result:

- ARI = 1.0 by construction
- baseline and projected labels identical

### 3. Run a gentle projected step

```python
lbl = project_and_cluster_adaptive(
    adata, t=0.35,
    total_mode="S_plus_U",
    weight_by_r2=True,
    cap_delta_quantile=0.99,
    target_median_change=0.03,
    hard_cap=0.20,
    reuse_baseline_hvg=True
)

compare_baseline_vs_t(adata, t=0.35, label_key=lbl)
```

### 4. Inspect which genes and cells changed most

```python
print_top_changes(adata, n_cells=3, n_genes=8)
```

---

## Core workflow

### A. Freeze the strict baseline

```python
make_true_scanpy_default_baseline_with_raw(
    adata,
    counts_layer=None,
    n_top_genes=2000,
    n_pcs=50,
    n_neighbors=15,
    leiden_resolution=1.0,
    random_state=0
)
```

This step:

- saves the raw baseline counts
- constructs the baseline Scanpy pipeline
- stores baseline PCA, UMAP, cluster labels, HVG mask, and PC loadings
- writes baseline parameters into `adata.uns`

### B. Run `t=0` sanity check

```python
lbl0 = project_and_cluster_adaptive(adata, t=0.0)
compare_baseline_vs_t(adata, t=0.0, label_key=lbl0)
```

This confirms that the time-indexed projected workflow reproduces the frozen baseline exactly.

### C. Run projected clustering

```python
lbl = project_and_cluster_adaptive(
    adata, t=0.35,
    total_mode="S_plus_U",
    weight_by_r2=True,
    cap_delta_quantile=0.99,
    target_median_change=0.03,
    hard_cap=0.20,
    reuse_baseline_hvg=True
)
```

### D. Compare baseline and projected states

```python
compare_baseline_vs_t(adata, t=0.35, label_key=lbl)
```

### E. Inspect the projection directly

```python
print_top_changes(adata, n_cells=3, n_genes=8)
print_examples_for_cells_genes(adata, cells=[0, 5], genes=["IRF4", "BCL6", "AICDA"])
```

### F. Diagnose what `.X` most resembles

```python
report_X_vs_layers_consistency(adata, use_ambiguous=True, top_k=10)
```

---

## API reference

## Helper functions

### `_time_alias(t: float) -> str`

Converts a numeric time into a key-safe string.

Examples:

- `0.0 -> "0"`
- `0.35 -> "0p35"`
- `3.0 -> "3"`

Used in keys such as:

- `X_umap_time_0p35`
- `X_pca_time_0p35`
- `leiden_t0p35`

#### Parameters

- `t` (`float`): time value to convert into a string-safe alias.

#### Returns

- `str`: key-safe representation of the time value.

---

### `_pick_matrix(adata, prefer_layer=None)`

Chooses the matrix used to construct the baseline.

Selection priority:

1. `prefer_layer`
2. `"counts"`
3. `"raw_counts"`
4. `"X_raw"`
5. `"spliced"`
6. `adata.X`

#### Parameters

- `adata`: AnnData object.
- `prefer_layer` (`str | None`): preferred layer name to use if present.

#### Returns

- Count-like matrix copied from the chosen source.

---

### `_get_scalar(M, i, j)`

Safely extracts a scalar from dense or sparse matrices. Used by inspection utilities.

#### Parameters

- `M`: dense or sparse matrix.
- `i` (`int`): row index.
- `j` (`int`): column index.

#### Returns

- `float`: extracted scalar value.

---

## Baseline construction

### `make_true_scanpy_default_baseline_with_raw(...)`

Builds and freezes the baseline.

#### Baseline pipeline used

1. copy raw/count-like matrix into `adata.X`
2. `sc.pp.normalize_total(..., target_sum=1e4)`
3. `sc.pp.log1p(...)`
4. `sc.pp.highly_variable_genes(..., flavor="seurat_v3", n_top_genes=...)`
5. `sc.pp.scale(..., max_value=10)`
6. `sc.pp.pca(..., svd_solver="arpack")`
7. `sc.pp.neighbors(..., method="umap", metric="euclidean")`
8. `sc.tl.umap(...)`
9. `sc.tl.leiden(..., key_added="leiden_baseline")`

#### Parameters

- `adata`: AnnData object to modify in place.
- `counts_layer` (`str | None`, default `None`): name of the raw/count-like layer to use. If `None`, the function falls back through `counts`, `raw_counts`, `X_raw`, `spliced`, then `adata.X`.
- `n_top_genes` (`int`, default `2000`): number of highly variable genes to select.
- `n_pcs` (`int`, default `50`): number of principal components to compute and use in neighbors.
- `n_neighbors` (`int`, default `15`): number of neighbors for graph construction.
- `leiden_resolution` (`float`, default `1.0`): Leiden clustering resolution for the baseline clustering.
- `random_state` (`int`, default `0`): random seed passed to UMAP.

#### Stored outputs

##### Layers

- `adata.layers["counts_baseline_raw"]`
- `adata.layers["X_baseline_backup"]`

##### `var`

- `adata.var["highly_variable_baseline"]`

##### `obsm`

- `adata.obsm["X_pca_baseline"]`
- `adata.obsm["X_umap_baseline"]`

##### `varm`

- `adata.varm["PCs_baseline"]`

##### `obs`

- `adata.obs["leiden_baseline"]`

##### `uns`

- `adata.uns["baseline_params"]`
- `adata.uns["baseline_frozen"] = True`

---

## Count projection

### `compute_projected_counts(...)`

Projects counts to a future timepoint.

#### Equation

\[
S_t = S + t(\beta U - \gamma S)
\]

#### Parameters

- `adata`: AnnData object containing spliced/unspliced layers and fitted velocity parameters.
- `t` (`float`): projection time.
- `total_mode` (`str`, default `"S_only"`):
  - `"S_only"`: use projected spliced counts only
  - `"S_plus_U"`: add observed unspliced counts after projection
- `weight_by_r2` (`bool`, default `True`): if `True`, multiply projected deltas by clipped `fit_r2` values.
- `cap_delta_quantile` (`float`, default `0.995`): per-gene absolute quantile used to clip extreme projected deltas. Must be between `0.5` and `1.0` to activate clipping.

#### Behavior

- only finite `fit_beta` / `fit_gamma` genes are projected
- genes with non-finite kinetic parameters fall back to observed spliced counts
- negative projected values are clipped to zero

#### Returns

- projected count-like matrix `X_proj` as CSR sparse matrix

---

## Rerunning the baseline pipeline on projected counts

### `run_scanpy_on_matrix_like_baseline(...)`

Takes a projected raw count matrix and reruns the same downstream Scanpy workflow.

#### Parameters

- `adata`: AnnData object to modify in place.
- `X_counts` (`sp.csr_matrix`): projected count-like matrix to normalize and cluster.
- `reuse_baseline_hvg` (`bool`, default `True`): if `True`, reuse the frozen HVG mask saved during baseline construction; otherwise recompute HVGs using the same `seurat_v3` call pattern.

#### What it does

- stores `X_counts` as `adata.layers["projected_counts_raw"]`
- normalizes to target sum `1e4`
- applies `log1p`
- reuses the frozen baseline HVG mask by default
- reruns scale/PCA/neighbors/UMAP

Leiden is performed later by the caller.

---

## Main drivers

### `project_and_cluster(...)`

Non-adaptive projected workflow.

#### Parameters

- `adata`: AnnData object containing a frozen baseline.
- `t` (`float`): projection time.
- `total_mode` (`str`, default `"S_only"`): projection output mode passed to `compute_projected_counts()`.
- `weight_by_r2` (`bool`, default `True`): whether to weight projected deltas by `fit_r2`.
- `cap_delta_quantile` (`float`, default `0.995`): per-gene clipping quantile for projected deltas.
- `reuse_baseline_hvg` (`bool`, default `True`): whether to reuse the baseline HVG mask when rerunning the pipeline.

#### If `t == 0`

- baseline UMAP/PCA/Leiden are copied directly
- no recomputation is performed

#### If `t > 0`

- compute projected counts
- rerun baseline downstream pipeline
- run Leiden using the frozen baseline resolution
- store time-stamped PCA and UMAP

#### Outputs for `t = 0.35`

- `adata.obs["leiden_t0p35"]`
- `adata.obsm["X_umap_time_0p35"]`
- `adata.obsm["X_pca_time_0p35"]`

---

### `_to_csr(M)`

Converts a dense or sparse matrix-like object into CSR format. Used in diagnostics.

#### Parameters

- `M`: matrix-like object or `None`.

#### Returns

- CSR sparse matrix, or `None` if `M` is `None`.

---

### `_normalize_log1p_counts(X_csr, target_sum=1e4)`

Normalizes each row to a target sum and applies `log1p`.

#### Parameters

- `X_csr`: count-like matrix.
- `target_sum` (`float`, default `1e4`): target library size after normalization.

#### Returns

- CSR float32 matrix containing normalized/log1p-transformed values.

---

### `_fro_diff(A, B)`

Computes Frobenius difference between two matrices.

#### Parameters

- `A`: first matrix.
- `B`: second matrix.

#### Returns

- `float`: Frobenius norm of `A - B`.

---

### `_l1_diff(A, B)`

Computes L1 difference between two matrices.

#### Parameters

- `A`: first matrix.
- `B`: second matrix.

#### Returns

- `float`: sum of absolute differences.

---

### `_cellwise_corr(A, B)`

Computes a Pearson correlation per cell between rows of two matrices.

#### Parameters

- `A`: first matrix.
- `B`: second matrix.

#### Returns

- `np.ndarray`: per-cell correlation values, with `NaN` where undefined.

---

### `_top_diff_genes(A, B, var_names, k=10)`

Ranks genes by total absolute difference between two matrices.

#### Parameters

- `A`: first matrix.
- `B`: second matrix.
- `var_names`: gene names.
- `k` (`int`, default `10`): number of top genes to return.

#### Returns

- `pd.DataFrame` with top differing genes.

---

### `_top_diff_cells(A, B, obs_names, k=10)`

Ranks cells by total absolute difference between two matrices.

#### Parameters

- `A`: first matrix.
- `B`: second matrix.
- `obs_names`: cell names.
- `k` (`int`, default `10`): number of top cells to return.

#### Returns

- `pd.DataFrame` with top differing cells.

---

## Matrix consistency diagnostics

### `report_X_vs_layers_consistency(...)`

Compares current `adata.X` to normalized/log1p versions of:

- `spliced`
- `spliced + unspliced`
- `spliced + unspliced + ambiguous`

Useful for answering:

> What does my current `.X` most closely represent?

#### Parameters

- `adata`: AnnData object.
- `use_ambiguous` (`bool`, default `True`): whether to include ambiguous in the comparison when that layer exists.
- `target_sum` (`float`, default `1e4`): target library size used when normalizing comparison matrices.
- `top_k` (`int`, default `10`): number of top differing genes and cells to display.

#### Reported metrics

- Frobenius difference
- L1 difference
- median per-cell Pearson correlation
- 10th / 90th percentile correlation
- fraction of undefined per-cell correlations
- top differing genes
- top differing cells

#### Returns

A dictionary with:

- `summary`
- `per_cell_r`
- `best_match`

---

### `_adapt_t_scale_by_cell_change(X_base_raw, X_proj, target_median=0.03, hard_cap=0.20)`

Computes a global scale factor to keep projected changes modest relative to baseline counts.

#### Metric used

For each cell:


$$ 
\text{fractional change} =
\frac{\|X_{proj} - X_{base}\|}{\text{baseline library size}}
 $$

The function computes the median of that quantity across cells and chooses a global scale so the median change is approximately `target_median`.

#### Parameters

- `X_base_raw`: baseline raw count matrix.
- `X_proj`: projected raw count matrix.
- `target_median` (`float`, default `0.03`): desired median per-cell fractional change.
- `hard_cap` (`float`, default `0.20`): lower bound on how much shrinkage is allowed; intended to prevent the adaptive scaling from becoming too aggressive.

#### Returns

- `scale` (`float`): global multiplier to apply to projected deltas.
- `med` (`float`): median per-cell fractional change before scaling.
- `p90` (`float`): 90th percentile per-cell fractional change.
- `p99` (`float`): 99th percentile per-cell fractional change.

---

### `project_and_cluster_adaptive(...)`

Adaptive version of the projected workflow.

This is often the most stable main entry point for projected runs.

#### Parameters

- `adata`: AnnData object containing a frozen baseline.
- `t` (`float`): projection time.
- `total_mode` (`str`, default `"S_plus_U"`): projected output mode. `"S_plus_U"` is often smoother than `"S_only"`.
- `weight_by_r2` (`bool`, default `True`): whether to weight projected deltas by `fit_r2`.
- `cap_delta_quantile` (`float`, default `0.99`): stricter per-gene clipping quantile than the non-adaptive default.
- `reuse_baseline_hvg` (`bool`, default `True`): whether to reuse the baseline HVG mask during projected reruns.
- `target_median_change` (`float`, default `0.03`): target median per-cell fractional raw-count change.
- `hard_cap` (`float`, default `0.20`): prevents the adaptive scaling from shrinking too aggressively.

#### Additional behavior

After projected counts are computed, the function:

1. compares projected raw counts to baseline raw counts
2. computes per-cell fractional change
3. chooses a global scale factor so the median change is close to `target_median_change`
4. shrinks the projected step if needed

#### Console output

Example:

```text
[adaptive] per-cell frac Δ: median=0.0281, p90=0.0612, p99=0.1145  → scale=0.742
```

This helps monitor whether the projection is gentle or aggressive.

---

## Comparison and plotting

### `compare_baseline_vs_t(...)`

Produces a side-by-side baseline vs projected UMAP plot and prints ARI.

Useful for:

- quick visual QC
- quantifying how much clustering changed
- comparing multiple `t` values

#### Parameters

- `adata`: AnnData object.
- `t`: timepoint to compare.
- `label_key` (`str | None`, default `None`): projected label key to use. If `None`, defaults to `f"leiden_t{_time_alias(t)}"`.
- `point_size` (`float`, default `6`): point size for the UMAP scatter plots.

#### Returns

- None. The function displays a plot and prints ARI.

---

## Inspection helpers

### `print_examples_for_cells_genes(...)`

Prints exact values for selected cells and genes across:

- baseline raw counts
- projected raw counts
- baseline normalized/log1p values
- projected normalized/log1p values

Useful for verifying that projected values behave as expected for marker genes or specific cells.

#### Parameters

- `adata`: AnnData object.
- `cells`: iterable of cell indices.
- `genes`: iterable of gene names.

#### Returns

- `pd.DataFrame` with baseline/projected raw and normalized values and their differences.

---

### `print_top_changes(...)`

Finds cells with the largest absolute projected raw changes and prints their top-changing genes.

Useful for spotting:

- major movers
- biologically plausible transitions
- projection artifacts

#### Parameters

- `adata`: AnnData object.
- `n_cells` (`int`, default `3`): number of top-changing cells to inspect.
- `n_genes` (`int`, default `5`): number of top-changing genes to print for each selected cell.

#### Returns

- None. The function prints results and calls `print_examples_for_cells_genes()` internally.

---

## Stored outputs

After a typical session, `adata` may contain:

### Layers

- `counts_baseline_raw`
- `X_baseline_backup`
- `projected_counts_raw`

### `var`

- `highly_variable`
- `highly_variable_baseline`
- `fit_beta`
- `fit_gamma`
- optionally `fit_r2`

### `obs`

- `leiden_baseline`
- `leiden_t0`
- `leiden_t0p35`
- etc.

### `obsm`

- `X_pca`
- `X_umap`
- `X_pca_baseline`
- `X_umap_baseline`
- `X_pca_time_0`
- `X_umap_time_0`
- `X_pca_time_0p35`
- `X_umap_time_0p35`

### `varm`

- `PCs`
- `PCs_baseline`

### `uns`

- `baseline_params`
- `baseline_frozen`

---

## Parameter guide

## Baseline parameters

### `counts_layer`

Which layer to use as the baseline count-like input.

Typical choices:

- `None`
- `"counts"`
- `"spliced"`

### `n_top_genes`

Number of highly variable genes used downstream.

### `n_pcs`

Number of PCs used for graph construction.

### `n_neighbors`

Neighborhood size for the graph.

- lower values can increase fragmentation
- higher values can increase smoothing

### `leiden_resolution`

Controls clustering granularity.

- higher values usually produce more clusters
- lower values usually produce fewer clusters

### `random_state`

Controls UMAP reproducibility.

---

## Projection parameters

### `t`

Projection time. Larger `t` produces larger projected shifts.

### `total_mode`

- `"S_only"`: projected spliced counts only
- `"S_plus_U"`: projected spliced plus observed unspliced

`"S_plus_U"` is often smoother.

### `weight_by_r2`

Downweights poorly fit genes.

### `cap_delta_quantile`

Clips extreme gene-level projected deltas.

- `0.995` = looser
- `0.99` = somewhat stricter
- `0.98` = more conservative

### `reuse_baseline_hvg`

If `True`, uses the same HVG mask as baseline.

Usually recommended when the goal is fair baseline-vs-projected comparison.

### `target_median_change`

For adaptive mode, aims for a target median per-cell fractional raw-count change.

Smaller values produce more conservative projected runs.

### `hard_cap`

Prevents the adaptive scaling from shrinking too aggressively.

---

## Interpretation guide

## What a projected change means

A projected change is not a literal observed future measurement. It is a count-like inferred future state based on the fitted kinetic model and the current spliced/unspliced balance.

## What positive velocity means here

If the net modeled term


$$β U - \gamma S $$


is positive, then projected spliced expression tends to increase with time.

Example intuition:

- baseline spliced count = 50
- net modeled change term = +10
- `t = 1`

Then the raw projected spliced value would tend toward approximately 60 before confidence weighting, clipping, and adaptive throttling.

## Why projected values may not equal naive `S + velocity`

Because the code may additionally apply:

- `fit_r2` weighting
- robust per-gene clipping
- adaptive global shrinkage
- optional addition of unspliced counts in `"S_plus_U"` mode

---

## Diagnostics and debugging

### Check exact `t=0` behavior

```python
lbl0 = project_and_cluster_adaptive(adata, t=0.0)
compare_baseline_vs_t(adata, t=0.0, label_key=lbl0)
```

Expected:

- ARI = 1.0
- identical clustering structure

### Check what changed most

```python
print_top_changes(adata, n_cells=3, n_genes=8)
```

### Check specific genes/cells

```python
print_examples_for_cells_genes(
    adata,
    cells=[0, 5],
    genes=["IRF4", "BCL6", "AICDA"]
)
```

### Check what `.X` most resembles

```python
report_X_vs_layers_consistency(adata, use_ambiguous=True, top_k=10)
```

---

## Recommended defaults

A conservative, practical starting point:

```python
make_true_scanpy_default_baseline_with_raw(
    adata,
    counts_layer=None,
    n_top_genes=2000,
    n_pcs=50,
    n_neighbors=15,
    leiden_resolution=1.0,
    random_state=0
)

lbl = project_and_cluster_adaptive(
    adata, t=0.35,
    total_mode="S_plus_U",
    weight_by_r2=True,
    cap_delta_quantile=0.99,
    target_median_change=0.03,
    hard_cap=0.20,
    reuse_baseline_hvg=True
)
```

If projected clustering becomes too fragmented:

- reduce `t`
- reduce `target_median_change`
- reduce `cap_delta_quantile`
- keep `reuse_baseline_hvg=True`

---

## Caveats

- SpliceCluster assumes dynamical parameters already exist; it does not fit the kinetic model itself.
- The projected matrix is an inferred future state, not a true future observation.
- `adata.X` is overwritten during projected runs.
- The baseline matrix is preserved in `adata.layers["X_baseline_backup"]`.

- Sparse column assignment in `compute_projected_counts()` may be less efficient on very large datasets.

---

## Example notebook session

```python
# 1) Freeze baseline
make_true_scanpy_default_baseline_with_raw(
    adata,
    counts_layer=None,
    n_top_genes=2000,
    n_pcs=50,
    n_neighbors=15,
    leiden_resolution=1.0,
    random_state=0
)

# 2) Confirm t=0 reproduces baseline
lbl_t0 = project_and_cluster_adaptive(adata, t=0.0)
compare_baseline_vs_t(adata, t=0.0, label_key=lbl_t0)

# 3) Run projected clustering
lbl = project_and_cluster_adaptive(
    adata, t=0.35,
    total_mode="S_plus_U",
    weight_by_r2=True,
    cap_delta_quantile=0.99,
    target_median_change=0.03,
    hard_cap=0.20,
    reuse_baseline_hvg=True
)

# 4) Compare baseline vs projected
compare_baseline_vs_t(adata, t=0.35, label_key=lbl)

# 5) Inspect top movers
print_top_changes(adata, n_cells=3, n_genes=8)

# 6) Diagnose current .X
report_X_vs_layers_consistency(adata, use_ambiguous=True, top_k=10)
```

---


## Citation attribution

If you use SpliceCluster in a manuscript, cite:

- SpliceCluster: velocity inferred clustering 
- the Scanpy ecosystem used for preprocessing and clustering
- the RNA velocity or dynamical-model framework used to derive `fit_beta`, `fit_gamma`, and `fit_r2`


