"""Create a portable PBMC test input and compare saved Figure 2 labels by barcode."""

from pathlib import Path
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from .benchmark import REF, audit, write_json

STRATA = {
    "CD14+ Monocyte": 600,
    "Dendritic": 600,
    "CD19+ B": 400,
    "CD8+/CD45RA+ Naive Cytotoxic": 400,
    "CD4+/CD25 T Reg": 400,
}


def read_rows(obj, rows):
    if isinstance(obj, h5py.Dataset):
        data = obj[rows, :]
    else:
        mat = ad.io.sparse_dataset(obj)
        data = mat[rows, :]
    return sparse.csr_matrix(data, dtype=np.float32)


def extract(path, output, *, full=False):
    """Read selected rows of counts, S and U only. Preserve the original gene order."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as f:
        obs = ad.io.read_elem(f["obs"])
        var = ad.io.read_elem(f["var"])
        if not (obs.index.is_unique and var.index.is_unique):
            raise ValueError("Check duplicated barcodes or gene names in the fitted input.")
        ref = obs[REF].astype("string").fillna("").str.strip()
        if full:
            ix = np.arange(len(obs))
        else:
            draw = np.random.default_rng(0)
            parts = []
            for label, n in STRATA.items():
                pool = np.flatnonzero(ref.to_numpy(str) == label)
                if len(pool) < n:
                    raise ValueError(
                        f"Need {n} {label} cells, found {len(pool)}. Check bulk_labels."
                    )
                parts.append(draw.choice(pool, n, replace=False))
            ix = np.sort(np.concatenate(parts))
        layers = f["layers"]
        key = next((k for k in ["counts", "raw_counts", "X_raw", "spliced"] if k in layers), None)
        if key is None or "unspliced" not in layers or "spliced" not in layers:
            raise KeyError("Use the fitted input, with spliced and unspliced layers.")
        base = read_rows(layers[key], ix)
        cols = ["fit_beta", "fit_gamma"] + [k for k in ["fit_r2", "velocity_r2"] if k in var]
        a = ad.AnnData(
            X=base,
            obs=ref.iloc[ix].to_frame(REF).astype(object),
            var=var[cols].copy(),
            layers={k: read_rows(layers[k], ix) for k in ["spliced", "unspliced"]},
        )
    a.uns["provenance"] = dict(
        source="Zheng 68k study fitted object",
        baseline=key,
        seed=0,
        selection="all" if full else "fixed reference strata, without outcomes",
        parent_n=len(obs),
    )
    if not full:
        a.write_h5ad(output / "study_pbmc.h5ad", compression="gzip")
    return a


def load_solution(folder):
    folder = Path(folder)
    csv = folder / "cell_assignments_and_coordinates.csv.gz"
    if csv.is_file():
        df = pd.read_csv(
            csv,
            index_col=0,
            dtype={"scanpy_cluster": str, "splicecluster_cluster": str, REF: str},
            keep_default_na=False,
        )
    else:
        df = ad.read_h5ad(folder / "figure2_annotations_only.h5ad").obs.copy()
    df.index = df.index.astype(str)
    if not df.index.is_unique:
        raise ValueError("Duplicate cell IDs in the original solution.")
    return df


def check_saved(folder, out, selection=None):
    """Use original full-cohort majority votes before subsetting on barcode."""
    out = Path(out)
    cells, m = audit(load_solution(folder), out)
    checks = {
        "cells": m["n_cells"] == 65878,
        "known": m["n_known"] == 54744,
        "scanpy": abs(m["scanpy"]["ari"] - 0.337) < 0.001,
        "projected": abs(m["splicecluster"]["ari"] - 0.390) < 0.001,
        "communities": m["scanpy"]["clusters"] == m["splicecluster"]["clusters"] == 14,
        "changed": m["changed_majority"] == 4410,
    }
    write_json(out / "figure2_checks.json", checks)
    if not all(checks.values()):
        raise ValueError(
            f"Selected Figure 2 solution differs from the recorded run. Inspect {checks}"
        )
    if selection is not None:
        want = cells.loc[selection.obs_names]
        if not np.array_equal(
            want[REF].astype(str).to_numpy(), selection.obs[REF].astype(str).to_numpy()
        ):
            raise AssertionError("Reference labels disagree after barcode alignment.")
        want.to_csv(out / "subset_in_full_graph.csv.gz")
    return m


def gc_compare(summary, root):
    """Compare aggregate statistics only. Never align communities by their integer IDs."""
    from .germinal import HISTORICAL

    tab = summary.copy()
    baseline = {"DZLZ": 14, "PM": 18}
    tab["recorded_r2"] = [
        HISTORICAL[r.axis][["baseline", "projected", "delta"].index(r.partition)]
        for r in tab.itertuples()
    ]
    tab["within_rounding"] = abs(tab.r2 - tab.recorded_r2) < 0.000051
    tab["recorded_delta_k"] = [
        baseline[r.axis] if r.partition == "delta" else None for r in tab.itertuples()
    ]
    tab.to_csv(Path(root) / "vs_recorded.csv", index=False)
    return tab
