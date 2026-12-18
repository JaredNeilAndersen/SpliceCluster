from .core import (
    make_true_scanpy_default_baseline_with_raw,
    compute_projected_counts,
    run_scanpy_on_matrix_like_baseline,
    project_and_cluster,
    project_and_cluster_adaptive,
    compare_baseline_vs_t,
    print_examples_for_cells_genes,
    print_top_changes,
    report_X_vs_layers_consistency,
)

from .workflows import (
    kinetic_velocity, project_expression, cluster_pair, cluster_goi,
    reference_metrics, program_summary, source_functions, SOURCE_GROUPS,
)

__version__ = "0.3.0"
_AE = ("TrainConfig", "train_velocity_autoencoder", "build_velocity_hvg_union_mask")


def __getattr__(name):
    if name in _AE:
        try:
            from . import ae
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                raise ImportError("Install the optional autoencoder with pip install '.[ae]'") from exc
            raise
        return getattr(ae, name)
    raise AttributeError(name)


__all__ = [
    "make_true_scanpy_default_baseline_with_raw",
    "compute_projected_counts",
    "run_scanpy_on_matrix_like_baseline",
    "project_and_cluster",
    "project_and_cluster_adaptive",
    "compare_baseline_vs_t",
    "print_examples_for_cells_genes",
    "print_top_changes",
    "report_X_vs_layers_consistency",
    "kinetic_velocity", "project_expression", "cluster_pair", "cluster_goi",
    "reference_metrics", "program_summary", "source_functions", "SOURCE_GROUPS",
]

from importlib.util import find_spec
if find_spec("torch") is not None:
    __all__.extend(_AE)
