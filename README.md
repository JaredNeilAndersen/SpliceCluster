# SpliceCluster

**Velocity-informed single-cell clustering**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Scanpy](https://img.shields.io/badge/scanpy-1.12.1%20to%201.12.x-green)
![AnnData](https://img.shields.io/badge/anndata-required-orange)
![Status](https://img.shields.io/badge/status-research--prototype-purple)

SpliceCluster is an analysis workflow for comparing standard present-state clustering to clustering performed on **velocity-inferred projected future expression**. SpliceCluster projects expression forward using RNA velocity kinetics and reclusters cells under the **same downstream Scanpy pipeline**.

> Do cells separate more clearly by near-future state than by present-state expression?

[Installation](#installation) · [Try the PBMC example](#pbmc-example) · [Use your own AnnData](#quick-start) · [Figure guide](docs/figures.md)

Version **0.3.0** also lets you cluster cells by the signed changes in a set of genes you choose. Two cells with similar expression today can differ in which genes are increasing or decreasing.

---

## Table of contents

- [What SpliceCluster does](#what-splicecluster-does)
- [How it works](#how-it-works)
- [Key idea](#key-idea)
- [Installation](#installation)
- [PBMC example](#pbmc-example)
- [Features](#features)
- [Requirements](#requirements)
- [Expected AnnData structure](#expected-anndata-structure)
- [Quick start](#quick-start)
- [Core workflow](#core-workflow)
- [Gene programs and study analyses](#gene-programs-and-study-analyses)
- [API reference](#api-reference)
  - [Baseline construction](#baseline-construction)
  - [Count projection](#count-projection)
  - [Main drivers](#main-drivers)
  - [Matrix consistency diagnostics](#matrix-consistency-diagnostics)
  - [Comparison and plotting](#comparison-and-plotting)
  - [Inspection helpers](#inspection-helpers)
- [Stored outputs](#stored-outputs)
- [Parameter guide](#parameter-guide)
- [Interpretation guide](#interpretation-guide)
- [Diagnostics and debugging](#diagnostics-and-debugging)
- [Recommended defaults](#recommended-defaults)
- [Caveats](#caveats)
- [Example notebook session](#example-notebook-session)
- [Citation / attribution](#citation-and-attribution)

---

## What SpliceCluster does

SpliceCluster compares two matched views of the same cells.

### 1. Baseline clustering

Cells are clustered using a frozen Scanpy workflow starting from a raw or count-like matrix.

### 2. Projected clustering

Counts are projected forward in time using fitted RNA velocity parameters, and the same Scanpy clustering pipeline is rerun on the projected matrix.

Holding the downstream settings fixed makes it easier to see how the projected expression values change which cells become neighbors and how those neighbors cluster.

---

## How it works

1. **Freeze a baseline**
   - choose a count-like input matrix
   - normalize, log-transform, select HVGs, run PCA/neighbors/UMAP/Leiden
   - save the baseline matrix, embedding, clustering, and parameters

2. **Project counts forward**
   - use spliced and unspliced layers
   - apply the kinetic update $S_t = S + t(\beta U - \gamma S)$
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

The central projection equation estimates spliced expression at step $t$.

$$
S_t = S + t(\beta U - \gamma S)
$$

- $S$ and $U$ are spliced and unspliced counts.
- $\beta$ and $\gamma$ are the fitted splicing and degradation rates for each gene.
- $t$ controls the projection step.

If $\beta U > \gamma S$, projected spliced expression increases. If $\beta U < \gamma S$, it decreases. The final change may be moderated by `fit_r2` weighting, per-gene quantile clipping and adaptive global throttling.

The adaptive workflow compares the candidate counts $C$ with baseline counts $B$. In `S_plus_U` mode, $C = \max(S + tV, 0) + U$, where $V$ is the velocity after weighting and clipping. It uses a single scale factor $\alpha$ for all cells.

$$
X_t = B + \alpha(C-B)
$$

The full step is used when the median fractional change is within the requested limit. Otherwise, the step is reduced until the median reaches that limit. At $t=0$, the workflow uses the baseline.

---

## Installation

Use Python 3.11 or later in an environment of your choice. The Python functions work in scripts and interactive sessions. Jupyter is optional.

### Install directly from GitHub

```bash
python -m pip install "SpliceCluster @ git+https://github.com/JaredNeilAndersen/SpliceCluster.git"
```

### Install from a local copy

For the sample data, notebooks and scripts, download and extract the [repository ZIP](https://github.com/JaredNeilAndersen/SpliceCluster/archive/refs/heads/master.zip) or clone it with Git.

```bash
git clone https://github.com/JaredNeilAndersen/SpliceCluster.git
cd SpliceCluster
python -m pip install -e .
```

If you downloaded the ZIP, run just the last command in the folder containing this README. An editable install picks up local changes. Use `python -m pip install .` for a regular installation.

### Optional dependencies

| To use | Run in the repository folder |
| --- | --- |
| A notebook with your preferred Jupyter interface | `python -m pip install ".[notebooks]"` |
| The automated tests | `python -m pip install ".[test]"` followed by `python -m pytest -q` |
| The experimental autoencoder | `python -m pip install ".[ae]"` |

To match the versions used for the example, run `python -m pip install -r requirements.txt ".[notebooks,test]"` in a Python 3.12 environment. See the [environment snapshot](docs/environment.txt) for the full list of versions. The [package metadata](pyproject.toml) specifies the supported dependency ranges. To verify an unmodified checkout on systems with `sha256sum`, run `sha256sum -c SHA256SUMS`.

---

## PBMC example

The repository includes [2,400 Zheng PBMCs](data/zheng_pbmc.h5ad) with fitted kinetic parameters. Run the example from the repository folder or open the [PBMC notebook](notebooks/01_Reviewer_demo.ipynb) in a kernel with SpliceCluster installed. Both use the bundled data and run offline after installation.

```bash
python tools/run_demo.py
```

Open `results/demo/pbmc/pbmc_movement.pdf`. The circles identify the same cells before and after projection. A cell counts as reassigned when the most common known reference label in its community changes. Renumbering the clusters leaves that count unchanged.

The command accepts `--out` to choose a different output directory. The notebook writes to `results/reviewer/` by default. The first run can take longer while numerical routines compile.

### What to expect

| Comparison | Cells | Changed majority label | Source |
| --- | ---: | ---: | --- |
| New graphs built on the sample | 2,400 | 74 | [Example metrics](expected/pbmc/metrics.json) |
| Same sample in the original full graphs | 2,400 | 285 | [Sample transitions](expected/figure2/sample_flow_in_original_graph.csv) |
| Full Figure 2 cohort | 65,878 | 4,410 | [Recount of saved assignments](expected/figure2/recount.json) |

The example rebuilds the graphs at `t = 0` and `t = 3` using the same 2,000 highly variable genes (HVGs), 50 PCs, 15 neighbors, Leiden resolution 0.75 and a 5% median change limit. The zero-step partition matched baseline exactly (adjusted Rand index, ARI = 1.0). At `t = 3`, ARI against reference labels rose from 0.4485 to 0.4514. In the [transition table](expected/pbmc/majority_flow.csv), 11 cells moved from a monocyte majority to a dendritic majority and five moved in the opposite direction.

The same 2,400 cells have different neighbors when clustered with the full cohort. The [sample lookup](reference/figure2_sample.csv) and [joint counts](reference/figure2_joint_counts.csv) let you check the original results independently. On the 54,744 cells with known labels, the original reference ARI increased from 0.3369 to 0.3903. The [figure guide](docs/figures.md) also reports results from fresh full-cohort fits.

The baseline counts in this dataset differ from $S+U$. The [matched control](expected/mixture_control/control_summary.json) keeps the same $\alpha$ and sets the velocity term to zero. Twenty majority assignments differed between this control and the projection. This comparison separates the effect of adding velocity from the effect of mixing the count layers.

---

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
- Clustering on standardized changes in genes of interest
- Program scores, contrasts and enrichment by cluster

---

## Requirements

### Python packages

The installer includes NumPy, pandas, SciPy, Scanpy, AnnData, scVelo, Matplotlib, scikit-learn and the dependencies for HVG selection and Leiden clustering. Version 0.3.0 uses Scanpy `>=1.12.1,<1.13`. The PBMC example was tested with Python 3.12 and Scanpy 1.12.4.

### Typical imports

```python
import scanpy as sc
from splicecluster import (
    make_true_scanpy_default_baseline_with_raw,
    project_and_cluster,
    project_and_cluster_adaptive,
    compare_baseline_vs_t,
    print_top_changes,
    print_examples_for_cells_genes,
    report_X_vs_layers_consistency,
)
```

---

## Expected AnnData structure

For the count projection workflow, use an `AnnData` object with unique cell and gene identifiers. The count matrices and fitted rates must describe the same genes in the same order.

### Required layers

- `adata.layers["spliced"]`
- `adata.layers["unspliced"]`

### Recommended raw/count-like input sources

By default, the baseline builder uses the first available layer in this order.

- `adata.layers["counts"]`
- `adata.layers["raw_counts"]`
- `adata.layers["X_raw"]`
- `adata.layers["spliced"]`

Set `counts_layer` to select another layer explicitly. The builder falls back to `adata.X` only when none of the listed layers is present. If your raw counts are in `.X`, copy them to `adata.layers["counts"]` before building the baseline. This matters when `spliced` is also present.

### Required fitted gene parameters

- `adata.var["fit_beta"]`
- `adata.var["fit_gamma"]`

### Optional but recommended

- `adata.var["fit_r2"]`
- `adata.layers["ambiguous"]`

---

## Quick start

Use the [imports above](#typical-imports) and a fitted `adata`. To try the general workflow on the bundled PBMCs, run the following from the repository folder. For your own data, substitute the path to your H5AD or start from an existing AnnData object.

```python
adata = sc.read_h5ad("data/zheng_pbmc.h5ad")
# The bundled sample stores raw counts in X.
adata.layers["counts"] = adata.X.copy()
```

For your own object, copy `.X` only if it contains raw counts and you need to create the `counts` layer. These steps modify `adata` in place. This example uses a gentle step of `t = 0.35` and a 3% median change limit. Use the [PBMC example](#pbmc-example) for the Figure 2 settings.

### 1. Build and freeze the baseline

```python
make_true_scanpy_default_baseline_with_raw(
    adata,
    counts_layer="counts",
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

The adaptive driver provides the same zero-step check.

```python
lbl_t0 = project_and_cluster_adaptive(adata, t=0.0)
compare_baseline_vs_t(adata, t=0.0, label_key=lbl_t0)
```

Both drivers copy the frozen labels and embeddings at `t = 0`. Baseline and projected labels are identical, giving ARI = 1.0 by construction.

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

The steps below explain the same workflow in more detail. Start with the [imports](#typical-imports) and a fresh input object. To inspect the original `.X` before scaling, run the [matrix consistency diagnostics](#matrix-consistency-diagnostics) first.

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

The baseline builder performs four tasks.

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

The comparison matrices are normalized and log-transformed. This check is easiest to interpret on an input `.X` in the same units. After clustering, `.X` contains scaled values, so a mismatch is expected.

```python
report_X_vs_layers_consistency(adata, use_ambiguous=True, top_k=10)
```

---

## Gene programs and study analyses

### Compare matched graphs on your own data

The functions in [workflows.py](splicecluster/workflows.py) also accept matrices directly. This example uses raw counts in the `counts` layer, as in the quick start. It returns separate results for the two states and leaves the input object intact.

```python
from splicecluster import kinetic_velocity, project_expression, cluster_pair

B = adata.layers["counts"]
V = kinetic_velocity(adata, clip_quantile=0.99)
projected, step = project_expression(
    B, V, t=3.0,
    projection_base=adata.layers["spliced"],
    add_unspliced=adata.layers["unspliced"],
    target_median_change=0.05,
)
states = cluster_pair(adata, B, projected, resolution=0.75)
print(step)
for name, state in states.items():
    print(name, state.obs["leiden"].value_counts())
```

`cluster_pair` selects HVGs on baseline counts by default. For the exact Figure 2 preprocessing, use [the PBMC example](#pbmc-example), which selects HVGs on the normalized, log-transformed baseline before fitting both graphs.

### Cluster cells by changes in genes of interest

Use `cluster_goi` when the question is which cells are changing in similar ways across a particular set of genes. Supply a signed change matrix and a dictionary of gene programs. The function standardizes each gene across cells, builds a graph using the union of the selected genes and reports the mean standardized change for each program. Check `state.uns["missing_program_genes"]` for genes absent from the input.

The germinal center (GC) B cell analysis compares dark zone and light zone programs and separately examines plasma and memory programs. For a processed mouse object, supply log-normalized expression in `.X`, spliced moments in `layers["Ms"]`, signed velocity in `layers["velocity"]` and gene symbols in `.var_names`. The [program definitions](splicecluster/programs.py) use mouse gene names.

```python
from splicecluster import germinal, plots

gc = germinal.prepare(sc.read_h5ad("my_gc.h5ad"))
summary = germinal.analyze(gc, "results/my_gc", profile="figure")
plots.gc_figures("results/my_gc")
print(summary)
```

Check the exported gene coverage before interpreting either contrast. The GC example requires a separate input. The [study notebook](notebooks/02_Study_workflows.ipynb) also accepts paired 10x and loom files. The mouse sequencing accession is [GSE325465](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE325465).

### Study inputs and figure settings

Use the [figure guide](docs/figures.md) to check the original Figure 2 assignments, fit a new full PBMC graph, or rebuild the GC analyses. Choose the input and output paths in the study notebook. Each section checks its own inputs, and the full 65,878-cell fit is optional.

---

## API reference

The original clustering drivers in [core.py](splicecluster/core.py) operate on `adata` in place. Functions beginning with an underscore are internal helpers. The following additional functions are available directly from `splicecluster`.

| Function | What it returns |
| --- | --- |
| `kinetic_velocity(adata)` | A sparse matrix of signed velocities after filtering, optional weighting and clipping. |
| `project_expression(baseline, velocity, ...)` | Projected counts and a dictionary containing `alpha`, `proposed_median`, `realized_median` and `t`. |
| `cluster_pair(adata, baseline, projected, ...)` | Matched `baseline` and `projected` objects with Leiden labels, PCA, UMAP, graphs and the shared HVG names. |
| `cluster_goi(adata, delta, programs, ...)` | An object with `obsm["X_delta_goi"]`, Leiden labels, UMAP, gene coverage, program scores and optional contrasts. |
| `reference_metrics(clusters, reference)` | Overall ARI, NMI and purity, per-cluster statistics and a contingency table. |
| `program_summary(score, clusters)` | ANOVA R² and a table of cluster means and upper-tail enrichment. |

### Helper functions

#### `_time_alias(t: float) -> str`

Converts a numeric time into a key-safe string.

Here are three common projection steps and their aliases.

- `0.0 -> "0"`
- `0.35 -> "0p35"`
- `3.0 -> "3"`

For `t = 0.35`, the alias appears in these keys.

- `X_umap_time_0p35`
- `X_pca_time_0p35`
- `leiden_t0p35`

##### Parameters

- `t` (`float`) — time value to convert into a string-safe alias.

##### Returns

- `str` — key-safe representation of the time value.

---

#### `_pick_matrix(adata, prefer_layer=None)`

Chooses the matrix used to construct the baseline.

The first available source wins.

1. `prefer_layer`
2. `"counts"`
3. `"raw_counts"`
4. `"X_raw"`
5. `"spliced"`
6. `adata.X`

##### Parameters

- `adata` — AnnData object.
- `prefer_layer` (`str | None`) — preferred layer name to use if present.

##### Returns

- Count-like matrix copied from the chosen source.

---

#### `_get_scalar(M, i, j)`

Safely extracts a scalar from dense or sparse matrices. Used by inspection utilities.

##### Parameters

- `M` — dense or sparse matrix.
- `i` (`int`) — row index.
- `j` (`int`) — column index.

##### Returns

- `float` — extracted scalar value.

---

### Baseline construction

#### `make_true_scanpy_default_baseline_with_raw(...)`

Builds and freezes the baseline.

##### Baseline pipeline used

1. copy raw/count-like matrix into `adata.X`
2. `sc.pp.normalize_total(..., target_sum=1e4)`
3. `sc.pp.log1p(...)`
4. `sc.pp.highly_variable_genes(..., flavor="seurat_v3", n_top_genes=...)`
5. `sc.pp.scale(..., max_value=10)`
6. `sc.pp.pca(..., svd_solver="arpack")`
7. `sc.pp.neighbors(..., method="umap", metric="euclidean")`
8. `sc.tl.umap(...)`
9. `sc.tl.leiden(..., key_added="leiden_baseline")`

##### Parameters

- `adata` — AnnData object to modify in place.
- `counts_layer` (`str | None`, default `None`) — name of the raw/count-like layer to use. If `None`, the function falls back through `counts`, `raw_counts`, `X_raw`, `spliced`, then `adata.X`.
- `n_top_genes` (`int`, default `2000`) — number of highly variable genes to select.
- `n_pcs` (`int`, default `50`) — number of principal components to compute and use in neighbors.
- `n_neighbors` (`int`, default `15`) — number of neighbors for graph construction.
- `leiden_resolution` (`float`, default `1.0`) — Leiden clustering resolution for the baseline clustering.
- `random_state` (`int`, default `0`) — random seed passed to UMAP.

##### Stored outputs

###### Layers

- `adata.layers["counts_baseline_raw"]`
- `adata.layers["X_baseline_backup"]`

###### `var`

- `adata.var["highly_variable_baseline"]`

###### `obsm`

- `adata.obsm["X_pca_baseline"]`
- `adata.obsm["X_umap_baseline"]`

###### `varm`

- `adata.varm["PCs_baseline"]`

###### `obs`

- `adata.obs["leiden_baseline"]`

###### `uns`

- `adata.uns["baseline_params"]`
- `adata.uns["baseline_frozen"] = True`

---

### Count projection

#### `compute_projected_counts(...)`

Projects counts to a future timepoint.

##### Equation

$$
S_t = S + t(\beta U - \gamma S)
$$

##### Parameters

- `adata` — AnnData object containing spliced/unspliced layers and fitted velocity parameters.
- `t` (`float`) — projection time.
- `total_mode` (`str`, default `"S_only"`) — choose which counts to include.
  - `"S_only"` — use projected spliced counts only
  - `"S_plus_U"` — add observed unspliced counts after projection
- `weight_by_r2` (`bool`, default `True`) — if `True`, multiply projected deltas by clipped `fit_r2` values.
- `cap_delta_quantile` (`float`, default `0.995`) — per-gene absolute quantile used to clip extreme projected deltas. Must be between `0.5` and `1.0` to activate clipping.

##### Behavior

- only finite `fit_beta` / `fit_gamma` genes are projected
- genes with non-finite kinetic parameters fall back to observed spliced counts
- negative projected values are clipped to zero

##### Returns

- projected count-like matrix `X_proj` as CSR sparse matrix

---

### Rerunning the baseline pipeline on projected counts

#### `run_scanpy_on_matrix_like_baseline(...)`

Takes a projected raw count matrix and reruns the same downstream Scanpy workflow.

##### Parameters

- `adata` — AnnData object to modify in place.
- `X_counts` (`sp.csr_matrix`) — projected count-like matrix to normalize and cluster.
- `reuse_baseline_hvg` (`bool`, default `True`) — if `True`, reuse the frozen HVG mask saved during baseline construction. Otherwise recompute HVGs using the same `seurat_v3` call pattern.

##### What it does

- stores `X_counts` as `adata.layers["projected_counts_raw"]`
- normalizes to target sum `1e4`
- applies `log1p`
- reuses the frozen baseline HVG mask by default
- reruns scale/PCA/neighbors/UMAP

Leiden is performed later by the caller.

---

### Main drivers

Both drivers return the key of the projected labels in `adata.obs`. For example, `t = 0.35` returns `"leiden_t0p35"`. The time-specific keys preserve earlier labels and embeddings. The `projected_counts_raw` layer holds the most recent positive step.

#### `project_and_cluster(...)`

Non-adaptive projected workflow.

##### Parameters

- `adata` — AnnData object containing a frozen baseline.
- `t` (`float`) — projection time.
- `total_mode` (`str`, default `"S_only"`) — projection output mode passed to `compute_projected_counts()`.
- `weight_by_r2` (`bool`, default `True`) — whether to weight projected deltas by `fit_r2`.
- `cap_delta_quantile` (`float`, default `0.995`) — per-gene clipping quantile for projected deltas.
- `reuse_baseline_hvg` (`bool`, default `True`) — whether to reuse the baseline HVG mask when rerunning the pipeline.

##### If `t == 0`

- baseline UMAP/PCA/Leiden are copied directly
- no recomputation is performed

##### If `t > 0`

- compute projected counts
- rerun baseline downstream pipeline
- run Leiden using the frozen baseline resolution
- store time-stamped PCA and UMAP

##### Outputs for `t = 0.35`

- `adata.obs["leiden_t0p35"]`
- `adata.obsm["X_umap_time_0p35"]`
- `adata.obsm["X_pca_time_0p35"]`

---

#### `_to_csr(M)`

Converts a dense or sparse matrix-like object into CSR format. Used in diagnostics.

##### Parameters

- `M` — matrix-like object or `None`.

##### Returns

- CSR sparse matrix, or `None` if `M` is `None`.

---

#### `_normalize_log1p_counts(X_csr, target_sum=1e4)`

Normalizes each row to a target sum and applies `log1p`.

##### Parameters

- `X_csr` — count-like matrix.
- `target_sum` (`float`, default `1e4`) — target library size after normalization.

##### Returns

- CSR float32 matrix containing normalized/log1p-transformed values.

---

#### `_fro_diff(A, B)`

Computes Frobenius difference between two matrices.

##### Parameters

- `A` — first matrix.
- `B` — second matrix.

##### Returns

- `float` — Frobenius norm of `A - B`.

---

#### `_l1_diff(A, B)`

Computes L1 difference between two matrices.

##### Parameters

- `A` — first matrix.
- `B` — second matrix.

##### Returns

- `float` — sum of absolute differences.

---

#### `_cellwise_corr(A, B)`

Computes a Pearson correlation per cell between rows of two matrices.

##### Parameters

- `A` — first matrix.
- `B` — second matrix.

##### Returns

- `np.ndarray` — per-cell correlation values, with `NaN` where undefined.

---

#### `_top_diff_genes(A, B, var_names, k=10)`

Ranks genes by total absolute difference between two matrices.

##### Parameters

- `A` — first matrix.
- `B` — second matrix.
- `var_names` — gene names.
- `k` (`int`, default `10`) — number of top genes to return.

##### Returns

- `pd.DataFrame` with top differing genes.

---

#### `_top_diff_cells(A, B, obs_names, k=10)`

Ranks cells by total absolute difference between two matrices.

##### Parameters

- `A` — first matrix.
- `B` — second matrix.
- `obs_names` — cell names.
- `k` (`int`, default `10`) — number of top cells to return.

##### Returns

- `pd.DataFrame` with top differing cells.

---

### Matrix consistency diagnostics

#### `report_X_vs_layers_consistency(...)`

Compares the current `adata.X` with these normalized, log-transformed matrices.

- `spliced`
- `spliced + unspliced`
- `spliced + unspliced + ambiguous`

> What does my current `.X` most closely represent?

##### Parameters

- `adata` — AnnData object.
- `use_ambiguous` (`bool`, default `True`) — whether to include ambiguous in the comparison when that layer exists.
- `target_sum` (`float`, default `1e4`) — target library size used when normalizing comparison matrices.
- `top_k` (`int`, default `10`) — number of top differing genes and cells to display.

##### Reported metrics

- Frobenius difference
- L1 difference
- median per-cell Pearson correlation
- 10th / 90th percentile correlation
- fraction of undefined per-cell correlations
- top differing genes
- top differing cells

##### Returns

The returned dictionary has three keys.

- `summary`
- `per_cell_r`
- `best_match`

---

#### `_adapt_t_scale_by_cell_change(X_base_raw, X_proj, target_median=0.03, hard_cap=0.20)`

Computes a global scale factor to keep projected changes modest relative to baseline counts.

##### Metric used

For each cell $i$, sum the absolute gene-level changes and divide by the total baseline count for that cell.

$$
f_i = \frac{\sum_g |C_{ig} - B_{ig}|}{\sum_g B_{ig} + 10^{-8}}
$$

With the default settings, the function applies the full step when the median of $f_i$ is at or below the target. Otherwise it multiplies the change by the target divided by the observed median. This limits the median across cells. Individual cells can change by more than the target.

##### Parameters

- `X_base_raw` — baseline raw count matrix.
- `X_proj` — projected raw count matrix.
- `target_median` (`float`, default `0.03`) — desired median per-cell fractional change.
- `hard_cap` (`float`, default `0.20`) — secondary scale parameter retained for compatibility. It has no effect when `hard_cap` is at least `target_median`.

##### Returns

- `scale` (`float`) — global multiplier to apply to projected deltas.
- `med` (`float`) — median per-cell fractional change before scaling.
- `p90` (`float`) — 90th percentile per-cell fractional change.
- `p99` (`float`) — 99th percentile per-cell fractional change.

---

#### `project_and_cluster_adaptive(...)`

Adaptive version of the projected workflow.

This is often the most stable main entry point for projected runs.

##### Parameters

- `adata` — AnnData object containing a frozen baseline.
- `t` (`float`) — projection time.
- `total_mode` (`str`, default `"S_plus_U"`) — projected output mode. It includes observed unspliced counts in the candidate matrix.
- `weight_by_r2` (`bool`, default `True`) — whether to weight projected deltas by `fit_r2`.
- `cap_delta_quantile` (`float`, default `0.99`) — stricter per-gene clipping quantile than the non-adaptive default.
- `reuse_baseline_hvg` (`bool`, default `True`) — whether to reuse the baseline HVG mask during projected reruns.
- `target_median_change` (`float`, default `0.03`) — target median per-cell fractional raw-count change.
- `hard_cap` (`float`, default `0.20`) — secondary scale parameter. See the [parameter guide](#parameter-guide).

##### Additional behavior

After computing projected counts, the adaptive driver applies the following rule.

1. Compare projected counts with baseline counts.
2. Compute the fractional change for each cell.
3. Choose a global scale factor that keeps the median change at or below `target_median_change`.
4. Shrink the projected step if needed.

##### Example console output

```text
[adaptive] per-cell frac Δ: median=0.0400, p90=0.0612, p99=0.1145  → scale=0.750
```

In this example the proposed median change is 4%. Multiplying the step by 0.75 brings the median to 3%.

---

### Comparison and plotting

#### `compare_baseline_vs_t(...)`

Produces a side-by-side baseline vs projected UMAP plot and prints ARI.

The comparison supports several checks.

- quick visual QC
- quantifying how much clustering changed
- comparing multiple `t` values

##### Parameters

- `adata` — AnnData object.
- `t` — timepoint to compare.
- `label_key` (`str | None`, default `None`) — projected label key to use. If `None`, defaults to `f"leiden_t{_time_alias(t)}"`.
- `point_size` (`float`, default `6`) — point size for the UMAP scatter plots.

##### Returns

- None. The function displays a plot and prints ARI.

---

### Inspection helpers

#### `print_examples_for_cells_genes(...)`

Prints four values for each selected cell and gene.

- baseline raw counts
- projected raw counts
- baseline values from `X_baseline_backup`
- projected values from the current `.X`

The columns ending in `_norm_log1p` retain their original names. After the full Scanpy workflow these matrices have also been scaled. Use the raw columns for comparisons in count units.

Use this table to verify projected values for specific marker genes or cells.

##### Parameters

- `adata` — AnnData object.
- `cells` — iterable of cell indices.
- `genes` — iterable of gene names.

##### Returns

- `pd.DataFrame` with raw and processed values and their differences.

---

#### `print_top_changes(...)`

Finds cells with the largest absolute projected raw changes and prints their top-changing genes.

Inspect the largest changes for these patterns.

- major movers
- biologically plausible transitions
- projection artifacts

##### Parameters

- `adata` — AnnData object.
- `n_cells` (`int`, default `3`) — number of top-changing cells to inspect.
- `n_genes` (`int`, default `5`) — number of top-changing genes to print for each selected cell.

##### Returns

- None. The function prints results and calls `print_examples_for_cells_genes()` internally.

---

## Stored outputs

A typical session stores the following entries in `adata`.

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

### Baseline parameters

#### `counts_layer`

Which layer to use as the baseline count-like input.

Common choices include the following.

- `None`
- `"counts"`
- `"spliced"`

#### `n_top_genes`

Number of highly variable genes used downstream.

#### `n_pcs`

Number of PCs used for graph construction.

#### `n_neighbors`

Neighborhood size for the graph.

- lower values can increase fragmentation
- higher values can increase smoothing

#### `leiden_resolution`

Controls clustering granularity.

- higher values usually produce more clusters
- lower values usually produce fewer clusters

#### `random_state`

Controls UMAP reproducibility.

---

### Projection parameters

#### `t`

Projection step. Larger `t` increases the proposed velocity shift. The adaptive limit can reduce the realized step.

#### `total_mode`

- `"S_only"` — projected spliced counts only
- `"S_plus_U"` — projected spliced plus observed unspliced

When the baseline differs from the sum of spliced and unspliced counts, adding unspliced counts can change the result even if velocity is zero. The [matched control](expected/mixture_control/control_summary.json) measures this effect in the PBMC example.

#### `weight_by_r2`

Downweights poorly fit genes.

#### `cap_delta_quantile`

Clips extreme gene-level projected deltas.

- `0.995` = looser
- `0.99` = somewhat stricter
- `0.98` = more conservative

#### `reuse_baseline_hvg`

If `True`, uses the same HVG mask as baseline.

Usually recommended when the goal is fair baseline-vs-projected comparison.

#### `target_median_change`

Sets the maximum median per-cell fractional change for the adaptive step. The default is 0.03 in `project_and_cluster_adaptive` and 0.05 in `project_expression`.

Smaller values produce more conservative projected runs.

#### `hard_cap`

This parameter belongs to `project_and_cluster_adaptive`. With the defaults of 0.20 for `hard_cap` and 0.03 for `target_median_change`, the target alone determines the scale. Use `target_median_change` to set the median limit.

---

## Interpretation guide

### What a projected change means

A projected change is an estimate based on the fitted kinetic model and the current spliced/unspliced balance. The units of the fitted rates determine how to interpret the step size.

### What positive velocity means here

When $\beta U - \gamma S$ is positive, projected spliced expression tends to increase with time. Consider a cell with the following values.

- baseline spliced count = 50
- net modeled change term = +10
- `t = 1`

Then the raw projected spliced value would tend toward approximately 60 before confidence weighting, clipping, and adaptive throttling.

### Why projected values may not equal naive `S + velocity`

Several optional steps affect the final values.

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

Expect identical clustering and ARI = 1.0.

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

These settings provide a conservative starting point for a new dataset.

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

If projected clustering becomes too fragmented, try one adjustment at a time.

- reduce `t`
- reduce `target_median_change`
- reduce `cap_delta_quantile`
- keep `reuse_baseline_hvg=True`

---

## Caveats

- The count projection workflow uses fitted dynamical parameters. The optional raw GC workflow can estimate velocity with scVelo.
- The original baseline workflow calls `seurat_v3` after normalization and `log1p`. Scanpy may warn about non-integer input. For HVG selection on raw counts, use `cluster_pair` with a count baseline.
- The projected matrix represents an inferred future state.
- `adata.X` is overwritten during projected runs.
- `adata.layers["counts_baseline_raw"]` holds baseline counts. `adata.layers["X_baseline_backup"]` holds the scaled baseline matrix.
- Sparse column assignment in `compute_projected_counts()` may be less efficient on very large datasets.

---

## Example notebook session

This complete example can also run as a Python script from the repository folder. For an interactive walkthrough of the study settings, see the [PBMC notebook](notebooks/01_Reviewer_demo.ipynb).

```python
import scanpy as sc
from splicecluster import (
    make_true_scanpy_default_baseline_with_raw,
    project_and_cluster_adaptive,
    compare_baseline_vs_t,
    print_top_changes,
    report_X_vs_layers_consistency,
)

adata = sc.read_h5ad("data/zheng_pbmc.h5ad")
adata.layers["counts"] = adata.X.copy()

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

# 6) Compare the log-normalized baseline with the expression layers
check = adata.copy()
check.X = adata.raw.X.copy()
report_X_vs_layers_consistency(check, use_ambiguous=True, top_k=10)
```

---

## Citation and attribution

If you use SpliceCluster in a manuscript, please cite the following works.

- [SpliceCluster, version 0.3.0](CITATION.cff), including the archive DOI when available
- the Scanpy ecosystem used for preprocessing and clustering
- the RNA velocity or dynamical-model framework used to derive `fit_beta`, `fit_gamma` and `fit_r2`
- the [original data sources](DATA_LICENSE.md) for any study datasets you use

The software is distributed under the [MIT license](LICENSE).
