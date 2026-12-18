"""Recompute the Zheng PBMC example, trace the study assignments and run the matched control."""

from pathlib import Path
import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[k] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import anndata as ad
from splicecluster import benchmark, figure2, plots

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["pbmc"], default="pbmc", help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "demo")
    args = parser.parse_args()
    out = args.out.resolve()
    if out == ROOT / "expected" or ROOT / "expected" in out.parents:
        raise ValueError("Use a separate output directory for recomputed results.")
    a = ad.read_h5ad(ROOT / "data/zheng_pbmc.h5ad")
    df, stats = benchmark.run(a, out / "pbmc")
    print(stats, flush=True)
    if not stats["changed_majority"] or stats["partition_ari"] >= 1:
        raise RuntimeError("No majority reassignment or partition change. Check the environment.")
    plots.pbmc(out / "pbmc", "Zheng PBMCs • 2,400 cells from the study")
    c, recorded = figure2.trace(a, ROOT / "reference", out / "figure2", fresh=df)
    print("Same sample on original graph", int(c.changed_majority.sum()), "of", len(c))
    print("Recount of saved Figure 2", recorded)
    print("Matched control", figure2.no_velocity(a, df, stats, out / "mixture_control"))
    print("Outputs", out)


if __name__ == "__main__":
    main()
