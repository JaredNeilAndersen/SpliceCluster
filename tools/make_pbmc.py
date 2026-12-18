"""Derive test data and aggregate reference counts from the two Figure 2 study files."""

import argparse
import tempfile
from hashlib import sha256
from pathlib import Path

import anndata as ad
import pandas as pd
from splicecluster import chpc


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def build(src, solution, out):
    """Read exactly the seed-0 strata with all genes. Isolate the per-cell reference from the input."""
    saved = chpc.load_solution(solution)
    if len(saved) != 65878 or not saved.index.is_unique:
        raise ValueError("Expected the original Figure 2 assignments for 65,878 cells.")
    with tempfile.TemporaryDirectory() as scratch:
        a = chpc.extract(src, Path(scratch))
        chpc.check_saved(solution, Path(scratch) / "check", a)
    if a.shape != (2400, 13902) or a.uns["provenance"]["baseline"] != "counts":
        raise ValueError("Wrong study count matrix or dimensions.")
    sample = saved.loc[
        a.obs_names,
        [
            "scanpy_cluster",
            "splicecluster_cluster",
        ],
    ].copy()
    # Only sequential IDs leave the input folder. Do not export a crosswalk or full barcodes.
    sample.index = a.obs_names = pd.Index(
        [f"P{i:04d}" for i in range(1, len(sample) + 1)], name="cell_id"
    )
    a.uns["provenance"].update(
        source_sha256=digest(src),
        study="Zheng PBMC Figure 2",
        cell_ids="sequential in sorted source row order",
        rates="fitted in parent cohort",
        matrices="X from counts and the existing spliced and unspliced layers, float32",
    )
    a.obs["bulk_labels"] = a.obs.bulk_labels.astype("category").cat.remove_unused_categories()
    counts = (
        saved.groupby(
            ["bulk_labels", "scanpy_cluster", "splicecluster_cluster"],
            observed=True,
            dropna=False,
        )
        .size()
        .reset_index(name="n")
    )
    assert counts.n.sum() == 65878
    data = out / "data"
    ref = out / "reference"
    for path in [data, ref]:
        path.mkdir(exist_ok=True, parents=True)
    a.write_h5ad(data / "zheng_pbmc.h5ad", compression="gzip")
    counts.to_csv(ref / "figure2_joint_counts.csv", index=False)
    sample.to_csv(
        ref / "figure2_sample.csv",
        index_label="cell_id",
    )
    b = ad.read_h5ad(data / "zheng_pbmc.h5ad")
    assert b.obs_names.equals(sample.index) and set(b.obs) == {"bulk_labels"}
    assert set(b.var) == {"fit_beta", "fit_gamma"} and set(b.layers) == {"spliced", "unspliced"}
    assert all(
        (A != B).nnz == 0
        for A, B in [(a.X, b.X)] + [(a.layers[k], b.layers[k]) for k in a.layers]
    )
    print("Saved study subset", b.shape, "with", len(counts), "aggregated count rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, required=True, help="Original fitted fadata_with_bulklabels.h5ad"
    )
    p.add_argument(
        "--solution",
        type=Path,
        required=True,
        help="Directory with the selected Figure 2 assignment CSV",
    )
    p.add_argument("--out", type=Path, default=Path("results/rebuilt"))
    args = p.parse_args()
    build(args.source, args.solution, args.out)
