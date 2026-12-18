# Test inputs, provenance and reuse

## Public human PBMC example

The primary source is 10x Genomics, [Fresh 68k PBMCs (Donor A)](https://www.10xgenomics.com/datasets/fresh-68-k-pbm-cs-donor-a-1-standard-1-1-0), distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Please keep the attribution, acknowledge the processing described below and identify any further changes.

The immediate source is the fitted Figure 2 study object, `fadata_with_bulklabels.h5ad`. The subset retains the study’s labels and fitted kinetic rates. The software MIT license does not replace third-party data terms.

- Zheng GXY et al. 2017. Massively parallel digital transcriptional profiling of single cells. *Nature Communications* 8, 14049. [DOI](https://doi.org/10.1038/ncomms14049).
- Bergen V et al. 2020. Generalizing RNA velocity to transient cell states through dynamical modeling. *Nature Biotechnology* 38, 1408–1414. [DOI](https://doi.org/10.1038/s41587-020-0591-3).
- Wolf FA, Angerer P, Theis FJ. 2018. SCANPY: large-scale single-cell gene expression data analysis. *Genome Biology* 19, 15. [DOI](https://doi.org/10.1186/s13059-017-1382-0).

The study input has 65,878 cells and 13,902 genes. Draw without replacement using seed 0, before examining movement. Include 600 CD14+ monocytes, 600 dendritic cells, 400 CD19+ B cells, 400 CD8+/CD45RA+ naïve cytotoxic cells and 400 CD4+/CD25 regulatory T cells. Preserve relative row order and assign sequential IDs P0001 through P2400. Retain every gene. This design overrepresents some populations and supports a compact demonstration. It does not estimate the cohort-wide frequency of reassignment.

In `data/zheng_pbmc.h5ad`, X comes from the study counts layer. The stored spliced and unspliced layers are preserved separately as float32. The input includes the study reference labels, fit_beta and fit_gamma. Of 1,195 valid rate pairs, 1,187 give nonzero velocity on this sample. With neither fit_r2 nor velocity_r2 present, the analysis uses unit weights. There are no cluster labels, projections or embeddings in the input. The sample’s original cluster IDs are kept separately in `reference/figure2_sample.csv`. The full-cohort table contains 281 observed combinations and their cell counts.

To regenerate these files with the original inputs, run `python tools/make_pbmc.py --source /path/to/fadata_with_bulklabels.h5ad --solution /path/to/solution_folder`. Results go to `results/rebuilt/`. The bundled data are sufficient to run the reviewer example.

| Original study input | SHA-256 |
| --- | --- |
| fadata_with_bulklabels.h5ad | `bffd5745eb75007df4323a591961498dca51a83d81201cd3d98a176014014f09` |
| cell_assignments_and_coordinates.csv.gz | `90cdd0b864c7d00eb6d34c72fbcf315446c3be32b2e22b18344ad9b9c88f1d30` |

## Study attribution

The files in `reference/` give a PBMC sample lookup, aggregate analysis results and plotting values from Andersen, Roedel, Cornwall, Olatunde, Clement and Lamb, *SpliceCluster: velocity-informed future-change clustering*. Cite the study when using those summaries. Full mouse data are associated with [GEO GSE325465](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE325465) and are outside this archive. Private study matrices, review links and allocation credentials are unnecessary for running the PBMC example.
