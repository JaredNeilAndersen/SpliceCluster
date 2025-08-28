# splicecluster/__init__.py
from .core import (
    filter_high_velocity_genes,
    compute_dynamics_over_time_range,
    calculate_velocity_angles,
    modify_edge_weights_by_velocity_angles_fast,
    use_velocity_time,
)
from .ae import (
    TrainConfig,
    train_velocity_autoencoder,
    build_velocity_hvg_union_mask,
)

__all__ = [
    "filter_high_velocity_genes",
    "compute_dynamics_over_time_range",
    "calculate_velocity_angles",
    "modify_edge_weights_by_velocity_angles_fast",
    "use_velocity_time",
    "TrainConfig",
    "train_velocity_autoencoder",
    "build_velocity_hvg_union_mask",
]