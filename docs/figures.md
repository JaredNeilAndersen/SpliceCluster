# Study inputs and figure guide

[Return to the release overview](../README.md) · [study notebook](../notebooks/02_Study_workflows.ipynb) · [Offline example](../notebooks/01_Reviewer_demo.ipynb)

The reviewer notebook uses only `data/zheng_pbmc.h5ad` and the accompanying PBMC reference tables. The study notebook separates three tasks. It samples the original fitted human data, checks a saved human clustering solution and builds new mouse partitions. The files in `reference/` are historical comparison targets. No historical labels are used to fit a new graph.

## Configure the study notebook

Choose any Python kernel with the [notebook dependencies](../README.md#installation). In the first cell, set `ROOT` to your repository if you launched the notebook elsewhere. In section 1, edit just the paths for the analyses you want. The availability table shows which inputs the notebook found. The [PBMC example](../notebooks/01_Reviewer_demo.ipynb) works independently of these paths.

The default input folder is `inputs/` in the repository. You can point `INPUTS` at another folder, or use absolute paths for individual files. For example, `GC_H5AD = input_path("SC_GC_H5AD", "my_gc.h5ad")` reads `my_gc.h5ad` from the input folder unless the environment variable is set.

| Notebook setting | Optional environment variable | Input or effect |
| --- | --- | --- |
| `ROOT` | `SC_ROOT` | Repository folder. Automatically detected when starting in the repository root or `notebooks/`. |
| `INPUTS` | `SC_HOME` | Base folder for relative study input paths. |
| `RESULTS` | `SC_OUTPUT_DIR` | Writable base folder for results. Defaults to `results/` in the repository. |
| `PBMC_FILE` | `SC_PBMC_FILE` | Full fitted PBMC H5AD. Defaults to `fadata_with_bulklabels.h5ad`. Supply unique cell and gene IDs, `obs["bulk_labels"]`, counts, paired spliced and unspliced layers, `var["fit_beta"]` and `var["fit_gamma"]`. |
| `SOLUTION` | `SC_SOLUTION` | Folder containing the saved Figure 2 `cell_assignments_and_coordinates.csv.gz` or `figure2_annotations_only.h5ad`. Defaults to `figure2/`. |
| `REDRAW_SAVED` | — | Verify full-cohort counts, votes, ARIs and partitions before running `tools/replot_figure2.py`. Set `False` for the audit alone. |
| `FULL_PBMC` | — | Set `True` to refit the full study graph. The scaled 65,878 by 2,000 float64 block alone needs about 1 GiB. Allow additional memory for layers, graphs, PCA and working copies. |
| `GC_H5AD` | `SC_GC_H5AD` | Supply merged raw counts with spliced and unspliced layers or processed X with Ms and velocity. Leave unset to use the paired inputs below. |
| `MTX` and `LOOM` | `SC_MTX` and `SC_LOOM` | The 10x matrix directory and matching loom file. Defaults are `filtered_feature_bc_matrix/` and `velocity.loom`. |
| `MARKER_CSV` | `SC_FIGURE3F` | Optional paired P-value table for Figure 3f. |
| `GEOMETRY` | `SC_GEOMETRY` | `fast` matches the saved run. `manuscript` increases sampling. `test` is for small fixtures. Set Python `None` in the notebook to skip this branch. |

Each run creates a dated folder under `RESULTS/study/` with package versions and a SHA-256 file list. Keep that directory private if it contains barcodes, local paths or a processed study object.

## Figure 2 · PBMC reassignment

The selected settings are t = 3, shared 2,000 HVGs, 50 PCs, 15 Euclidean neighbors, weighted directed Leiden at resolution 0.75 and seed 0. Leiden is evaluated before UMAP. The historical graph used Scanpy 1.11.4. The release example uses 1.12.4. Exact historical assignments come from the saved solution. New graphs can change with the input, library versions or numerical platform.

1. Read the count baseline B. The original study uses the counts layer. The bundled sample stores those counts in `.X`. The paired S and U matrices differ in scale from B. The original study reader uses the first available layer among counts, raw_counts, X_raw and spliced. The chosen layer is recorded in the study subset. Check B against S + U when interpreting a new study run.
2. Calculate V = βU − γS. Suppress genes with invalid rate pairs. If available, use fit_r2 or velocity_r2 in [0,1] to weight V. Otherwise use unit weights. Clip each gene at the 99th percentile of its nonzero absolute velocities, preserving signs.
3. For positive t, form C = max(S + tV, 0) + U. Reduce the step if the median per-cell sum of absolute changes divided by baseline depth exceeds 0.05. Return B + α(C − B). The independent t = 0 branch copies B, rebuilds the graph and checks ARI against baseline.
4. Freeze the selected Figure 2 mask. This run used the historical `seurat_v3` procedure on normalized, log-transformed baseline data. The general `cluster_pair` helper selects on counts by default. To reproduce Figure 2 use `benchmark.run`. Each condition uses depth across all genes, target 10,000, log1p, the same HVGs, scaling capped at 10 and ARPACK PCA.
5. Exclude unknown reference labels from majority votes and reference metrics. Break ties alphabetically. Map all barcodes to the winning label of their own community at each step. A change in this assignment counts once. ARI between partitions is reported separately from each partition’s ARI against reference labels.

| Panel | Output and check |
| --- | --- |
| 2a | The study redraw uses the saved coordinates, communities and population colors. The small example marks changed barcodes in two aligned UMAPs. |
| 2b | Per-community purity and one-versus-rest ARI. The original redraw picks the best matching majority community per displayed population using ARI and majority count. [Saved representatives](../reference/figure2b_representatives.csv). |
| 2c–d | `gains_losses.csv`, `majority_flow.csv` and `cluster_flow.csv` include complete counts. Gains equal losses. The original redraw also builds the Sankey plots. |
| Barcode check | `study_pbmc_subset/study_pbmc.h5ad` holds the newly sampled data. `figure2_saved/subset_in_full_graph.csv.gz` retains the original majority votes for the same barcodes. Re-clustering a subset changes its neighborhood graph. |

The original cohort had 14 communities on each side, 61,468 retained majority assignments and 4,410 changes. Its reference ARI was 0.3369 at baseline and 0.3903 after projection. The checks use the saved cohort and will flag a different solution. The [exact values for 2b](../reference/figure2b_values_exact.csv) distinguish a single representative community from all communities with the same majority.

**Reproducibility check.** Saved assignments from the selected analysis recover the reported reference ARIs and counts. A separate full rerun using the recorded main package versions and eight threads matched the original baseline partition exactly. It yielded 16 projected communities and a projected reference ARI of 0.3239. A separate one-thread rerun gave baseline ARI 0.3329 and projected ARI 0.3924 with 15 projected communities. Both fresh runs used the same seed, gene list and projection coefficient. The source of the difference from the saved 14-community projection is unresolved. The joint counts allow exact recalculation of the reported statistics without asserting that a new full projection reproduces the selected historical graph. The original notebook compared multiple candidate settings using the reference labels. The selected result is a descriptive comparison on that cohort.

**Matched control.** At t = 0 the baseline is copied. A separate control sets V to zero while holding α at its t = 3 value, giving B + α(S + U − B). In the 2,400-cell test, 76 majority assignments differ from baseline in this control, 74 in the projection, and 20 between the control and the projection. The first two totals cannot be subtracted to recover the third. See [the control summary](../expected/mixture_control/control_summary.json).

## Figures 1b, 3 and 4 · Germinal center B cells

For raw input, the reader checks barcode matching, intersects the two inputs and exports import diagnostics. The recorded run had 2,047 cells and 1,157 retained genes. The raw route applies scVelo shared-count filtering at 20, normalization, log1p, 30 PCs, 30 neighbors, moments and stochastic velocity. Starting from the processed study object is preferable for comparing historical scores.

**Compare three partitions.** Build separate baseline and projected-expression graphs from X and max(Ms + 3V, 0) using the same expression mask, up to 30 PCs, cosine neighbors at k = 30 and Leiden resolution 1.0. Build a third graph on signed, standardized changes of the matched genes with cosine neighbors at k = 15 and resolution 0.8. This implementation follows the saved analysis paths. It does not add a separate angular penalty to the edges.

**Preserve the distinction between runs.** The earlier `figure` profile follows the recovered DZ/LZ fallback max(X + 3V, 0) − X and direct 3V for plasma/memory. The later `geometry` profile uses 3V for both. The historical figure summaries used 14 DZ/LZ and 18 plasma/memory Δ communities. The later run reported 18 and 19. Numeric cluster IDs belong to one run and one representation.

**Score each axis.** For each gene subtract its across-cell mean change and divide by its sample standard deviation plus 10⁻⁹. Average the resulting scores within each program. The contrast is the first program minus the second. Check `gene_coverage.csv` against the original retained symbols below and consult [programs.py](../splicecluster/programs.py) for all requested markers. Pre-plasma and pre-memory sets contribute to the feature union when available. They are excluded from the two primary program means.

| Program | Genes retained in the recorded study |
| --- | --- |
| Dark zone | Mki67, Top2a, Hmgb2, Mcm2, Mcm4, Mcm5, Mcm6, Rrm2, Aicda, Bcl6, Foxo1 |
| Light zone | Rel, Irf4, Il21r |
| Plasma | Irf4, Ighg1, Ighg2b, Ighg2c, Ighg3 |
| Memory | Bach2, Cr2, Ms4a1 |

Both `GC_figures/DZLZ` and `GC_figures/PM` contain a row per cell in `cells.csv.gz`, plus signed and standardized change matrices. Figures are written in PNG and PDF. These optional panels require the original GC input or a compatible processed object.

| Panel | How to read or rebuild it |
| --- | --- |
| 1b | `Fig1b_matched_axis` overlays each contrast on the three embeddings. Figure 1a is a schematic. |
| 3a–b | `Fig3ab_scores` shows the contrast on baseline UMAP and an illustrative arrow overlay using the first two PCs of the standardized change matrix. The historical display normalizes arrows to 0.6 plot units and samples up to 1,500 cells. Arrow directions are illustrative, without calibration to a physical trajectory. |
| 4a–b | `Fig4ab_scores` shows the plasma minus memory contrast on baseline UMAP and the separate program scores on the Δ embedding. |
| 3c, 4c | `cluster_mean_delta.csv` retains signed means. `heatmap_z.csv` standardizes those means by gene across clusters. Rows descend by the mean axis score. |
| 3d, 4d | The Sankeys use identical cell IDs and identical Δ assignments to the heatmaps. Upper and lower tails use ≥90th and ≤10th percentiles, including ties. `to_delta_*` and `to_projected_*` tables keep the two possible destinations separate. |
| 3e, 4e | Divide the within-cluster upper-tail fraction by the overall upper-tail fraction. R² is the between-cluster sum of squares divided by the total for the same continuous axis. This describes score concentration within each partition. |
| 3f | To replot the historical values, set `SC_FIGURE3F` to a local CSV with columns `gene`, `program`, `Scanpy` and `SpliceCluster`. The last two columns hold paired P-values. The plotting table is a separate input. The source plotting table alone cannot recover the expression matrix, grouping, test, adjustment and choice of a value per marker. |
| S2a–b | Marker violins show signed Δ by community. The DZ/LZ panel uses Rel, Il21r, Bcl6 and Mcm2. The plasma/memory panel uses Irf4, Ighg1, Bach2 and Cr2. The graph comparison includes both raw Laplacian energy and energy divided by total adjacency weight. |

The original analysis files retain the `S3_` prefix for panels now in Supplementary Figure S2. The table below gives historical scores for comparison. The study notebook writes `vs_recorded.csv` with new R² values and agreement at four decimals. Use the new cell table to confirm any cluster-specific statement.

| Recorded axis | Baseline R² | Projected-expression R² | Δ R² |
| --- | ---: | ---: | ---: |
| DZ − LZ | 0.1852 | 0.2484 | 0.4035 |
| Plasma − memory | 0.1510 | 0.2531 | 0.5030 |

## S2c · Matched geometry

In the later analysis the three spaces are matched on cell IDs and genes. These are spliced moments (Ms), clipped projected expression and standardized Δ. The geometry baseline uses Ms, whereas the expression clustering baseline uses X. Shared subsamples and reference draws reduce differences from random sampling. The saved run used ten draws of 500 cells per contrast. The extended mode uses 50 draws each at 300, 500 and 800 cells. An optional small-input check uses two draws of 120.

- `paired_samples.csv.gz` records barcodes. `paired_geometry.csv` contains raw scores and paired differences for distance entropy, H0 persistence entropy, vector magnitude, Ripley contrast and connectivity AUC.
- `oriented_summary.csv` contains medians and empirical 2.5th and 97.5th percentiles across draws. Only Ripley contrast changes sign in this orientation. The spread describes resampling of cells from one cohort.
- `H0_bin_sensitivity.csv` repeats H0 scoring at 3, 5 and 10 bins. `axis_summary.csv` summarizes the separate matched low, central and high score windows at 0–20%, 40–60% and 80–100%.

## Scope

The offline test covers PBMC projection, reassignment and reference metrics. The GC workflows use separately supplied data. The package preserves functions from earlier notebooks in `workflows.SOURCE_GROUPS` for traceability. The panel workflows above are the supported entry points. The historical per-cell matrices, unsaved notebook state and original artwork are outside this distribution. The fixed study checks and the test results answer different questions and are reported separately.
