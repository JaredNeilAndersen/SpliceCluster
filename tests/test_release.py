"""Small deterministic tests for the submission release. No network or study files required."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from splicecluster import (
    benchmark,
    geometry,
    germinal,
    kinetic_velocity,
    program_summary,
    project_expression,
)

ROOT = Path(__file__).resolve().parents[1]


def test_rate_guards_and_weights():
    a = ad.AnnData(X=np.ones((2, 4)))
    a.layers["spliced"] = csr_matrix([[2, 1, 0, 7], [3, 1, 1, 9]])
    a.layers["unspliced"] = csr_matrix([[1, 3, 1, 5], [3, 3, 1, 5]])
    a.var["fit_beta"] = [2, 1, np.nan, 4]
    a.var["fit_gamma"] = [1, 0, 2, -1]
    a.var["fit_r2"] = [0.5, np.inf, 1, 1]
    np.testing.assert_array_equal(
        kinetic_velocity(a, clip_quantile=None).toarray(), [[0, 0, 0, 0], [1.5, 0, 0, 0]]
    )
    np.testing.assert_array_equal(
        kinetic_velocity(a, weight_by_r2=False, clip_quantile=None).toarray(),
        [[0, 3, 0, 0], [3, 3, 0, 0]],
    )
    a.var["fit_gamma"] = np.nan
    with pytest.raises(ValueError, match="valid"):
        kinetic_velocity(a)


def test_clipping_uses_nonzero_absolute_values_per_gene():
    a = ad.AnnData(X=np.ones((4, 2)))
    a.layers["spliced"] = csr_matrix([[0, 2], [1, 1], [0, 0], [100, 2]])
    a.layers["unspliced"] = csr_matrix([[0, 3], [0, 2], [0, 1], [0, 3]])
    a.var["fit_beta"] = 1.0
    a.var["fit_gamma"] = 1.0
    v = kinetic_velocity(a, clip_quantile=0.5)
    np.testing.assert_array_equal(v.toarray(), [[0, 1], [-1, 1], [0, 1], [-50.5, 1]])


def test_projection_and_throttle():
    b = np.array([[8, 2], [8, 2]])
    v = csr_matrix([[-10, 5], [-10, 5]])
    args = dict(projection_base=[[7, 1]] * 2, add_unspliced=[[1, 1]] * 2)
    x, d = project_expression(b, v, t=0, **args)
    np.testing.assert_array_equal(x.toarray(), b)
    assert d["alpha"] == 0
    y, d = project_expression(b, v, t=1, target_median_change=None, **args)
    np.testing.assert_array_equal(y.toarray(), [[1, 7]] * 2)
    z, d = project_expression(b, v, t=1, target_median_change=0.05, **args)
    assert d["realized_median"] == pytest.approx(0.05, abs=1e-6)
    assert d["alpha"] == pytest.approx(0.05 / 1.2)
    assert z.min() >= 0


@pytest.mark.parametrize("bad", [[[np.inf, 3]], [[-1, 1]], [[0, 0]]])
def test_invalid_baseline(bad):
    with pytest.raises(ValueError):
        project_expression(bad, [[1, 0]])


def test_label_permutations_are_not_movement(tmp_path):
    f = pd.DataFrame(
        {
            "bulk_labels": ["B", "A", "Unknown", "B", "B", "Unknown"],
            "scanpy_cluster": [0, 0, 0, 1, 1, 2],
            "splicecluster_cluster": [9, 9, 9, 7, 7, 6],
        }
    )
    audited, metrics = benchmark.audit(f, tmp_path)
    assert metrics["n_known"] == 4 and metrics["changed_majority"] == 0
    assert audited.scanpy_majority_population.tolist() == ["A", "A", "A", "B", "B", "Unknown"]
    f.loc[2, "splicecluster_cluster"] = 7
    _, metrics = benchmark.audit(f, tmp_path)
    assert metrics["changed_majority"] == 1
    f.index = ["x"] * len(f)
    with pytest.raises(ValueError, match="duplicated"):
        benchmark.audit(f, tmp_path)


def test_deciles_r2_and_energy():
    x = np.arange(100)
    tails = germinal.tails(x)
    assert (tails == "high").sum() == (tails == "low").sum() == 10
    r, tab = program_summary(x, x >= 50)
    assert r == pytest.approx(7500 / 9999)
    assert tab.loc[True, "enrichment"] == pytest.approx(2)
    assert germinal.energy(csr_matrix([[0.0, 1.0], [1.0, 0.0]]), [1.0, 3.0]) == (4.0, 2.0)


def test_real_test_data():
    a = ad.read_h5ad(ROOT / "data/zheng_pbmc.h5ad")
    assert a.shape == (2400, 13902) and a.obs_names.is_unique
    assert (a.X != (a.layers["spliced"] + a.layers["unspliced"])).nnz > 0
    assert (kinetic_velocity(a).getnnz(axis=0) > 0).sum() == 1187
    assert list(a.obs) == ["bulk_labels"]
    p = ROOT / "expected/pbmc"
    flow = pd.read_csv(p / "majority_flow.csv", index_col=0)
    assert flow.to_numpy().sum() == len(a)
    assert flow.to_numpy().sum() - np.trace(flow) == 74
    assert flow.loc["CD14+ Monocyte", "Dendritic"] == 11
    stats = json.loads((p / "metrics.json").read_text())
    assert stats["t0_ari"] == 1 and stats["n_changed_expression"] == 2400


def test_pbmc_input_and_reference_are_separate():
    data = ROOT / "data"
    assert [p.name for p in data.glob("*.h5ad")] == ["zheng_pbmc.h5ad"]
    a = ad.read_h5ad(data / "zheng_pbmc.h5ad")
    assert set(a.var.columns) == {"fit_beta", "fit_gamma"}
    assert not a.obsm and not a.obsp and a.raw is None
    sample = pd.read_csv(ROOT / "reference/figure2_sample.csv", index_col=0)
    assert a.obs_names.equals(sample.index)
    assert not set(a.obs.columns).intersection(sample.columns)


def test_matched_control():
    paths = ROOT / "expected"
    info = json.loads((paths / "mixture_control/control_summary.json").read_text())
    main = json.loads((paths / "pbmc/metrics.json").read_text())
    mix = json.loads((paths / "mixture_control/metrics.json").read_text())
    assert info["mixing_coefficient"] == main["projection"]["alpha"]
    assert mix["scanpy"] == main["scanpy"]
    assert info["changed_baseline_to_mixture"] == mix["changed_majority"] == 76
    assert info["changed_baseline_to_t3"] == main["changed_majority"] == 74
    assert info["changed_mixture_to_t3"] == 20
    assert info["reference_ari_mixture_only"] == mix["splicecluster"]["ari"]
    assert info["reference_ari_t3"] == main["splicecluster"]["ari"]


def test_oriented_geometry():
    tab = pd.DataFrame(
        dict(
            n=2,
            metric=geometry.METRIC_ORDER,
            delta_minus_baseline=1.0,
            projected_minus_baseline=2.0,
            delta_minus_projected=-1.0,
        )
    )
    s = geometry.oriented_summary(tab, "DZLZ")
    assert len(s) == 15
    assert (
        s.query(
            "comparison=='delta_minus_baseline' and metric=='ripley_contrast'"
        ).median_oriented_change.item()
        == -1
    )


def test_recount_and_trace(tmp_path):
    from splicecluster import figure2

    a = ad.read_h5ad(ROOT / "data/zheng_pbmc.h5ad")
    assert a.obs_names.tolist() == [f"P{i:04d}" for i in range(1, 2401)]
    assert not a.obsm and set(a.layers) == {"spliced", "unspliced"}
    linked, stats = figure2.trace(a, ROOT / "reference", tmp_path)
    assert linked.changed_majority.sum() == 285
    route = (linked.scanpy_majority_population == "CD14+ Monocyte") & (
        linked.splicecluster_majority_population == "Dendritic"
    )
    assert route.sum() == 203
    assert (linked.loc[route, "bulk_labels"] == "Dendritic").sum() == 193
    assert stats["n_cells"] == 65878 and stats["scanpy"]["n_known"] == 54744
    assert stats["changed_majority"] == 4410 and stats["retained_majority"] == 61468
    assert stats["scanpy"]["ari"] == pytest.approx(0.3368644006733769)
    assert stats["splicecluster"]["ari"] == pytest.approx(0.3903462337893062)
    full = pd.read_csv(tmp_path / "population_flow.csv", index_col=0)
    assert full.loc["CD14+ Monocyte", "Dendritic"] == 613
    with pytest.raises(ValueError, match="sample order"):
        figure2.trace(a[::-1].copy(), ROOT / "reference", tmp_path)

def test_inspection_helpers_in_python(monkeypatch, capsys):
    import builtins
    from splicecluster import print_top_changes, report_X_vs_layers_consistency

    monkeypatch.delattr(builtins, "display", raising=False)
    a = ad.AnnData(X=np.log1p([[7500., 2500.], [2500., 7500.]]))
    counts = csr_matrix([[3., 1.], [1., 3.]])
    a.layers["spliced"] = counts
    a.layers["unspliced"] = csr_matrix([[0., 1.], [1., 0.]])
    a.layers["counts_baseline_raw"] = counts.copy()
    a.layers["X_baseline_backup"] = a.X.copy()
    a.layers["projected_counts_raw"] = counts + a.layers["unspliced"]
    report = report_X_vs_layers_consistency(a, top_k=1)
    assert report["best_match"] == "S_only(norm+log1p)"
    print_top_changes(a, n_cells=1, n_genes=1)
    text = capsys.readouterr().out
    assert "fro_diff" in text and "delta_raw" in text
