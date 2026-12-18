# SpliceCluster 0.3.0

SpliceCluster compares single-cell communities before and after an RNA velocity projection. It can also cluster cells by their **signed changes in a chosen set of genes**. This release accompanies *SpliceCluster: velocity-informed future-change clustering*.

[Reviewer notebook](notebooks/01_Reviewer_demo.ipynb) · [Study notebook for CHPC](notebooks/02_CHPC_SpliceCluster.ipynb) · [Figure guide](docs/figures.md) · [Data and attribution](DATA_LICENSE.md)

## Run the PBMC example

Extract the source ZIP or clone the versioned repository. Start in the folder containing this README. The tested Linux environment used Python 3.12 and Scanpy 1.12.4. The single test dataset contains 2,400 Zheng PBMCs with fitted kinetic parameters. After installation the example runs on CPU without network or CHPC access.

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt ".[chpc,test]"
python -m pytest -q
python tools/run_demo.py
~~~

The initial run compiles numerical kernels. Use `--out results/another_run` to keep multiple runs. Outputs in `results/demo/` can be compared with [expected/](expected/). A full environment snapshot is in [docs/environment.txt](docs/environment.txt). To check the original distribution on Linux, run `sha256sum -c SHA256SUMS` from the extracted root.

For Jupyter, register the environment with the command below. Open the first notebook in JupyterLab and select **SpliceCluster 0.3.0**. If you need a local JupyterLab server, install it with `python -m pip install jupyterlab` and start `jupyter lab`.

~~~bash
python -m ipykernel install --user --name splicecluster-030 --display-name "SpliceCluster 0.3.0"
~~~

## What the PBMC example shows

The example uses **2,400 cells sampled from the fitted Figure 2 object**. Cells were drawn by reference type with a fixed seed before measuring reassignment. The software builds new graphs from the expression data and fitted rates. A change means that the most common known reference label in a cell’s community changed. Renumbering clusters has no effect on this measure.

Open `results/demo/pbmc/pbmc_movement.png` after running the demo. The plot circles the same 74 cells on both embeddings. It also shows transitions and gains or losses by population. The [expected tables](expected/pbmc/) give the numbers for comparison.

| Comparison | Cells | Majority changes | What is recomputed |
| --- | ---: | ---: | --- |
| New graphs on the subset | 2,400 | 74 | Expression, communities and votes |
| Same sample on the original graphs | 2,400 | 285 | Original community votes using the full cohort |
| Original Figure 2 cohort | 65,878 | 4,410 | ARI, purity and transitions from the recorded joint counts |

**New graphs.** The zero-step control reproduced the baseline partition exactly (ARI 1.0). At t = 3, seven communities were found at each step. Of the 74 changes, 11 went from a monocyte to a dendritic majority and five went the other way. Reference ARI went from 0.4485 to 0.4514. The rings identify the same cells in each UMAP. Position in the display is independent of the definition of reassignment.

**Matched control.** The study baseline counts differ from S + U. To assess that difference, `figure2.no_velocity` keeps the positive-step mixing coefficient and sets the velocity contribution to zero. This graph gave a reference ARI of 0.4477. Twenty assignments differed between it and the projection. The complete comparison measures the combined effect of mixing expression layers and adding velocity.

**Original graphs.** [Joint counts](reference/figure2_joint_counts.csv) retain reference labels and both cluster IDs with their multiplicities. They yield a reference ARI of 0.3369 at baseline and 0.3903 at t = 3 on 54,744 known labels. Both original partitions have 14 communities. The [sample lookup](reference/figure2_sample.csv) links these communities to the same test cells through sequential IDs. Of the 285 changes in this sample on the original graphs, 203 went from monocyte to dendritic majorities. Rebuilding a graph on fewer cells changes neighbors, communities and votes. No saved assignment is used in the new clustering.

The [original sample flow table](expected/figure2/sample_flow_in_original_graph.csv) records the source and destination of each group. The release includes the sample’s saved cluster membership and aggregate results. The notebooks generate plots and individual outputs locally.

See [the figure guide](docs/figures.md) for full-cohort reproducibility checks. The original graph recount and an independent full graph fit are distinct analyses.

## Optional germinal center B cell analyses

The CHPC notebook and [figure guide](docs/figures.md) cover dark zone versus light zone and plasma versus memory scoring, clustering, heatmaps, cell flows, enrichment and graph statistics. These workflows require separate study inputs. The mouse sequencing accession is [GSE325465](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE325465). The reviewer notebook uses only the PBMC sample.

For a new dataset, the processed GC input needs log-normalized expression in `X`, spliced moments in `layers["Ms"]`, signed velocity in `layers["velocity"]`, unique barcodes and gene symbols. The program lists are in [programs.py](splicecluster/programs.py). Check the exported gene coverage before interpreting either axis.

~~~python
import anndata as ad
from splicecluster import germinal, plots

gc = germinal.prepare(ad.read_h5ad("path/to/your/processed_gc.h5ad"))
summary = germinal.analyze(gc, "results/my_gc", profile="figure")
plots.gc_figures("results/my_gc")
print(summary)
~~~

## Rebuild the study analyses

On the CHPC system, select the registered kernel on a compute node. Open [02_CHPC_SpliceCluster.ipynb](notebooks/02_CHPC_SpliceCluster.ipynb), check the first configuration table and run the available branches. Each branch reports missing inputs. The study notebook can export a small example from the fitted PBMC file, verify the saved Figure 2 assignments, build a fresh full graph, import paired 10x and loom files, or use a preprocessed GC file. Results go to a new time-stamped directory under `~/SpliceCluster_submission/`.

The [figure guide](docs/figures.md) describes each output, historical comparisons and the limits of the Figure 3f replot. Code for the general projection and gene program API is in [workflows.py](splicecluster/workflows.py). The [earlier API](docs/legacy.md) remains available. PyTorch is optional through `python -m pip install ".[ae]"` and is unused by the PBMC example.

## Cite and reuse

See [CITATION.cff](CITATION.cff) for the software citation, [LICENSE](LICENSE) for the MIT software license, and [DATA_LICENSE.md](DATA_LICENSE.md) for the PBMC source, transformations and study attribution. Please include the version and its archive DOI when citing a published release.
