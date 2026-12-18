"""Recount Figure 2 from joint frequencies and link the test rows to the archived graph."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import benchmark as pb
from .workflows import reference_metrics

SIDES = ("scanpy", "splicecluster")


def recount(reference, out):
    """Count every observed combination with its exact integer multiplicity."""
    ref = Path(reference)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(
        ref / "figure2_joint_counts.csv",
        dtype={"scanpy_cluster": str, "splicecluster_cluster": str},
    )
    if not (d.n.gt(0).all() and d.n.sum() == 65878 and (d.n == d.n.astype(int)).all()):
        raise ValueError("Check Figure 2 frequencies.")
    # This reconstructs sufficient statistics. The row order here is arbitrary.
    expanded = d.loc[d.index.repeat(d.n)].reset_index(drop=True)
    result = {"n_cells": len(expanded)}
    maps = {}
    for side in SIDES:
        c = expanded[side + "_cluster"]
        stats, table, _ = reference_metrics(c, expanded.bulk_labels, unknown=pb.UNKNOWN)
        maps[side] = table.majority
        d[side] = d[side + "_cluster"].map(maps[side]).fillna("Unknown")
        result[side] = dict(**stats, clusters=c.nunique())
        table.to_csv(out / (side + "_communities.csv"), index_label="cluster")
    result["partition_ari"] = adjusted_rand_score(
        expanded.scanpy_cluster, expanded.splicecluster_cluster
    )
    result["changed_majority"] = int(d.loc[d.scanpy != d.splicecluster, "n"].sum())
    result["retained_majority"] = len(expanded) - result["changed_majority"]
    flow = d.pivot_table(
        values="n", index="scanpy", columns="splicecluster", aggfunc="sum", fill_value=0
    )
    flow.to_csv(out / "population_flow.csv")
    actual = pd.DataFrame(
        {"before": flow.sum(axis=1), "after": flow.sum(axis=0), "retained": np.diag(flow)}
    )
    actual["gained"] = actual.after - actual.retained
    actual["lost"] = actual.before - actual.retained
    actual["net"] = actual.after - actual.before
    reported = pd.read_csv(ref / "figure2_full_cohort.csv", index_col="population").sort_index()
    pd.testing.assert_frame_equal(
        actual, reported, check_names=False, check_dtype=False, check_index_type=False
    )
    pb.write_json(out / "recount.json", result)
    return result, maps


def trace(a, reference, out, *, fresh=None):
    """Use whole-cohort majority labels for the very same sampled test cells."""
    out = Path(out)
    report, maps = recount(reference, out)
    c = pd.read_csv(
        Path(reference) / "figure2_sample.csv",
        index_col=0,
        dtype={"scanpy_cluster": str, "splicecluster_cluster": str},
    )
    if not (c.index.is_unique and a.obs_names.equals(c.index)):
        raise ValueError("The archived reference is specific to the original sample order.")
    c["bulk_labels"] = a.obs.bulk_labels.astype(str)
    for side in SIDES:
        c[side + "_majority_population"] = c[side + "_cluster"].map(maps[side])
        if c[side + "_majority_population"].isna().any():
            raise ValueError("Sample includes an unrecognized community.")
    c["changed_majority"] = c.scanpy_majority_population != c.splicecluster_majority_population
    flow = pd.crosstab(c.scanpy_majority_population, c.splicecluster_majority_population)
    flow.to_csv(out / "sample_flow_in_original_graph.csv")
    if fresh is not None:
        if not fresh.index.equals(c.index):
            raise ValueError("Fresh results differ in cell order.")
        c["changed_in_reclustered_sample"] = fresh.changed_majority
        pd.crosstab(c.changed_majority, c.changed_in_reclustered_sample).to_csv(
            out / "movement_overlap.csv"
        )
    c.to_csv(out / "sample_in_original_graph.csv.gz", compression={"method": "gzip", "mtime": 0})
    return c, report


def no_velocity(a, fresh, metrics, out):
    """Hold the projection mixing coefficient fixed and set the velocity term to zero."""
    out = Path(out)
    alpha = metrics["projection"]["alpha"]
    base = a.X.tocsr().astype("f4", copy=False)
    combined = a.layers["spliced"] + a.layers["unspliced"]
    mix = (base + (combined - base).multiply(alpha)).tocsr()
    mix.eliminate_zeros()
    mask = pb.hvg_counts(a, base)
    state = pb.embed(a, mix, mask)
    ct = fresh[["bulk_labels", "scanpy_cluster"]].copy()
    ct["splicecluster_cluster"] = state.obs.leiden.to_numpy(str)
    if not fresh.index.equals(state.obs_names):
        raise ValueError("Sample ordering changed.")
    control, info = pb.audit(ct, out)
    report = {
        "mixing_coefficient": alpha,
        "reference_ari_baseline": metrics["scanpy"]["ari"],
        "reference_ari_mixture_only": info["splicecluster"]["ari"],
        "reference_ari_t3": metrics["splicecluster"]["ari"],
        "changed_baseline_to_mixture": info["changed_majority"],
        "changed_baseline_to_t3": metrics["changed_majority"],
        "changed_mixture_to_t3": int(
            (
                control.splicecluster_majority_population
                != fresh.splicecluster_majority_population
            ).sum()
        ),
        "partition_ari_mixture_vs_t3": adjusted_rand_score(
            control.splicecluster_cluster, fresh.splicecluster_cluster
        ),
    }
    pb.write_json(out / "control_summary.json", report)
    return report
