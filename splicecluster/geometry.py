"""Paired GOI geometry scores from the completed GC analysis, with bounded workers."""

import gc
import numpy as np
from scipy.sparse.csgraph import shortest_path, minimum_spanning_tree, connected_components
from scipy.stats import entropy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from scipy import sparse as sp

RANDOM_STATE = 0
N_JOBS = 1
H0_BIN_SENSITIVITY = [3, 5, 10]
METRIC_ORDER = [
    "pairwise_distance_entropy",
    "homology_entropy",
    "vector_magnitude",
    "ripley_contrast",
    "connectivity_auc",
]

METRIC_DISPLAY = {
    "pairwise_distance_entropy": "Pairwise-distance entropy",
    "homology_entropy": "H0 persistence entropy",
    "vector_magnitude": "Vector magnitude",
    "ripley_contrast": "Ripley contrast",
    "connectivity_auc": "Connectivity AUC",
}

# Positive projected-minus-baseline values become consistently
# "more trajectory-like" after multiplication by this sign.
TRAJECTORY_DIRECTION = {
    "pairwise_distance_entropy": 1.0,
    "homology_entropy": 1.0,
    "vector_magnitude": 1.0,
    "ripley_contrast": -1.0,
    "connectivity_auc": 1.0,
}

PAIRWISE_NEIGHBOR_FRACTION = 0.005
PAIRWISE_MIN_NEIGHBORS = 10
DEFAULT_GEODESIC_NEIGHBORS = 15

PAIRWISE_BINS = 10
VECTOR_CELLS_PER_KMEANS_CLUSTER = 20
VECTOR_MAX_KMEANS_CLUSTERS = 100
RIPLEY_THRESHOLDS = 100
CONNECTIVITY_PROPORTIONS = np.linspace(
    0.03,
    1.0,
    20,
)
CONNECTIVITY_INTERNAL_CELLS = 200

_TRAPEZOID = getattr(
    np,
    "trapezoid",
    np.trapz,
)


def minmax_columns(matrix):
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    minimum = np.nanmin(
        matrix,
        axis=0,
    )
    maximum = np.nanmax(
        matrix,
        axis=0,
    )

    scale = maximum - minimum

    output = np.zeros_like(
        matrix,
        dtype=np.float64,
    )

    nonconstant = scale > 0

    output[:, nonconstant] = (matrix[:, nonconstant] - minimum[nonconstant]) / scale[nonconstant]

    return output


def zscore_array(matrix):
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    mean = np.nanmean(
        matrix,
        axis=0,
    )
    standard_deviation = np.nanstd(
        matrix,
        axis=0,
        ddof=1,
    )

    standard_deviation[~np.isfinite(standard_deviation) | (standard_deviation < 1e-9)] = 1.0

    output = (matrix - mean) / standard_deviation

    output[~np.isfinite(output)] = 0.0

    return output


def reduce_geometry(
    matrix,
    maximum_dimensions=20,
):
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    maximum_valid = min(
        matrix.shape[0] - 1,
        matrix.shape[1],
        int(maximum_dimensions),
    )

    if maximum_valid < 2:
        raise ValueError("At least two geometry dimensions are required.")

    if matrix.shape[1] > maximum_valid:
        return PCA(
            n_components=maximum_valid,
            svd_solver="full",
            random_state=RANDOM_STATE,
        ).fit_transform(matrix)

    return matrix.copy()


def geodesic_distance_matrix(
    matrix,
    *,
    n_neighbors,
):
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    n_cells = matrix.shape[0]

    if n_cells < 3:
        raise ValueError("At least three cells are required.")

    k = max(
        2,
        min(
            int(n_neighbors),
            n_cells - 1,
        ),
    )

    model = NearestNeighbors(
        n_neighbors=k + 1,
        metric="euclidean",
        n_jobs=N_JOBS,
    )

    model.fit(matrix)

    distances, neighbors = model.kneighbors(
        matrix,
        return_distance=True,
    )

    distances = distances[:, 1:]
    neighbors = neighbors[:, 1:]

    rows = np.repeat(
        np.arange(n_cells),
        k,
    )

    graph = sp.csr_matrix(
        (
            distances.ravel(),
            (
                rows,
                neighbors.ravel(),
            ),
        ),
        shape=(
            n_cells,
            n_cells,
        ),
    )

    graph = graph.maximum(graph.T)

    geodesic = shortest_path(
        graph,
        directed=False,
        unweighted=False,
    )

    finite = np.isfinite(geodesic)

    if not finite.any():
        raise RuntimeError("No finite geodesic distances were produced.")

    maximum_finite = float(np.max(geodesic[finite]))

    if maximum_finite <= 0:
        maximum_finite = 1.0

    geodesic[~finite] = 1.5 * maximum_finite

    geodesic[geodesic < 0] = 0.0

    np.fill_diagonal(
        geodesic,
        0.0,
    )

    return geodesic


def pairwise_distance_entropy(
    geodesic,
    *,
    bins=10,
):
    values = geodesic[
        np.triu_indices(
            geodesic.shape[0],
            k=1,
        )
    ]

    values = values[np.isfinite(values) & (values > 0)]

    counts, _ = np.histogram(
        values,
        bins=bins,
    )

    probabilities = counts[counts > 0].astype(float)

    probabilities /= probabilities.sum()

    return float(
        entropy(
            probabilities,
            base=bins,
        )
    )


def homology_entropy(
    geodesic,
    *,
    bins,
):
    distances = np.asarray(
        geodesic,
        dtype=np.float64,
    ).copy()

    n_cells = distances.shape[0]

    zero_off_diagonal = (distances == 0) & ~np.eye(
        n_cells,
        dtype=bool,
    )

    distances[zero_off_diagonal] = np.finfo(float).eps

    mst = minimum_spanning_tree(sp.csr_matrix(distances))

    death_times = np.asarray(
        mst.data,
        dtype=float,
    )

    if death_times.size == 0:
        return np.nan

    counts, _ = np.histogram(
        death_times,
        bins=int(bins),
    )

    probabilities = counts[counts > 0].astype(float)

    probabilities /= probabilities.sum()

    value = float(
        entropy(
            probabilities,
            base=int(bins),
        )
    )

    return float(
        np.log(
            max(
                value,
                np.finfo(float).eps,
            )
        )
    )


def vector_magnitude_score(
    matrix,
    *,
    repetitions,
    seed,
):
    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    n_cells, n_dimensions = matrix.shape

    reduced_dimensions = min(
        5,
        n_dimensions,
        n_cells - 1,
    )

    if reduced_dimensions < 1:
        return np.nan

    if n_dimensions > reduced_dimensions:
        reduced = PCA(
            n_components=reduced_dimensions,
            random_state=seed,
        ).fit_transform(matrix)
    else:
        reduced = matrix.copy()

    reduced = minmax_columns(reduced)

    n_clusters = min(
        max(
            2,
            n_cells // VECTOR_CELLS_PER_KMEANS_CLUSTER,
        ),
        VECTOR_MAX_KMEANS_CLUSTERS,
        n_cells,
    )

    total_score = 0.0
    total_paths = 0

    for repetition in range(int(repetitions)):
        model = KMeans(
            n_clusters=n_clusters,
            random_state=(seed + repetition),
            n_init=10,
        )

        centers = model.fit(reduced).cluster_centers_

        center_distances = pairwise_distances(
            centers,
            metric="euclidean",
        )

        upper = center_distances[
            np.triu_indices(
                n_clusters,
                k=1,
            )
        ]

        positive = upper[upper > 0]

        if positive.size == 0:
            continue

        threshold = float(
            np.percentile(
                positive,
                20,
            )
        )

        for start in range(n_clusters):
            remaining = list(range(n_clusters))
            remaining.remove(start)

            current = start
            first_center = centers[start]
            last_center = first_center

            while remaining:
                distances = np.linalg.norm(
                    centers[remaining] - centers[current],
                    axis=1,
                )

                nearest_position = int(np.argmin(distances))

                if distances[nearest_position] > threshold:
                    break

                current = remaining.pop(nearest_position)
                last_center = centers[current]

            displacement = last_center - first_center

            total_score += float(
                np.linalg.norm(
                    displacement,
                    ord=reduced_dimensions,
                )
            )

            total_paths += 1

    return total_score / total_paths if total_paths else np.nan


def normalized_curve(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    if maximum <= minimum:
        return np.zeros_like(values)

    return (values - minimum) / (maximum - minimum)


def ripley_contrast_score(
    matrix,
    geodesic,
    *,
    shared_random_reference,
    n_neighbors,
):
    random_geodesic = geodesic_distance_matrix(
        shared_random_reference,
        n_neighbors=n_neighbors,
    )

    def reach_curve(
        distance_matrix,
    ):
        maximum_distance = float(np.max(distance_matrix))

        thresholds = np.linspace(
            0,
            maximum_distance + 1.0,
            RIPLEY_THRESHOLDS,
        )

        values = [
            np.sum(distance_matrix < threshold) / distance_matrix.shape[0]
            for threshold in thresholds
        ]

        return normalized_curve(values)

    observed_curve = reach_curve(geodesic)

    random_curve = reach_curve(random_geodesic)

    keep = (observed_curve + random_curve) != 2.0

    if not np.any(keep):
        return 0.0

    difference = np.abs(observed_curve[keep] - random_curve[keep])

    return float(
        _TRAPEZOID(
            difference,
            dx=(1.0 / difference.size),
        )
    )


def mutual_knn_reachability(
    geodesic,
    neighbor_proportion,
):
    n_cells = geodesic.shape[0]

    n_neighbors = max(
        1,
        min(
            n_cells - 1,
            int(n_cells * neighbor_proportion),
        ),
    )

    order = np.argsort(
        geodesic,
        axis=1,
    )[
        :,
        1 : n_neighbors + 1,
    ]

    rows = np.repeat(
        np.arange(n_cells),
        n_neighbors,
    )

    directed = sp.csr_matrix(
        (
            np.ones(
                rows.size,
                dtype=np.int8,
            ),
            (
                rows,
                order.ravel(),
            ),
        ),
        shape=(
            n_cells,
            n_cells,
        ),
    )

    mutual = directed.multiply(directed.T)

    (
        n_components,
        component_labels,
    ) = connected_components(
        mutual,
        directed=False,
        return_labels=True,
    )

    component_sizes = np.bincount(
        component_labels,
        minlength=n_components,
    )

    reachability = component_sizes[component_labels] / n_cells

    return float(np.median(reachability))


def connectivity_auc_score(
    matrix,
    *,
    shared_internal_indices,
):
    curves = []

    for indices in shared_internal_indices:
        subset = matrix[indices]

        geodesic = geodesic_distance_matrix(
            subset,
            n_neighbors=min(
                DEFAULT_GEODESIC_NEIGHBORS,
                subset.shape[0] - 1,
            ),
        )

        curve = [
            mutual_knn_reachability(
                geodesic,
                proportion,
            )
            for proportion in CONNECTIVITY_PROPORTIONS
        ]

        curves.append(curve)

    median_curve = np.median(
        np.asarray(curves),
        axis=0,
    )

    normalized_x = CONNECTIVITY_PROPORTIONS / np.max(CONNECTIVITY_PROPORTIONS)

    return float(
        _TRAPEZOID(
            median_curve,
            x=normalized_x,
        )
    )


def compute_five_scores_paired(
    matrix,
    *,
    shared_random_reference,
    shared_internal_indices,
    seed,
    vector_repetitions=3,
):
    matrix = minmax_columns(matrix)

    n_cells = matrix.shape[0]

    pairwise_neighbors = min(
        max(
            PAIRWISE_MIN_NEIGHBORS,
            int(PAIRWISE_NEIGHBOR_FRACTION * n_cells),
        ),
        n_cells - 1,
    )

    default_neighbors = min(
        DEFAULT_GEODESIC_NEIGHBORS,
        n_cells - 1,
    )

    pairwise_geodesic = geodesic_distance_matrix(
        matrix,
        n_neighbors=(pairwise_neighbors),
    )

    if default_neighbors == pairwise_neighbors:
        default_geodesic = pairwise_geodesic
    else:
        default_geodesic = geodesic_distance_matrix(
            matrix,
            n_neighbors=(default_neighbors),
        )

    scores = {
        "pairwise_distance_entropy": (
            pairwise_distance_entropy(
                pairwise_geodesic,
                bins=PAIRWISE_BINS,
            )
        ),
        "homology_entropy": (
            homology_entropy(
                default_geodesic,
                bins=3,
            )
        ),
        "vector_magnitude": (
            vector_magnitude_score(
                matrix,
                repetitions=(vector_repetitions),
                seed=seed,
            )
        ),
        "ripley_contrast": (
            ripley_contrast_score(
                matrix,
                default_geodesic,
                shared_random_reference=(shared_random_reference),
                n_neighbors=(default_neighbors),
            )
        ),
        "connectivity_auc": (
            connectivity_auc_score(
                matrix,
                shared_internal_indices=(shared_internal_indices),
            )
        ),
    }

    h0_sensitivity = {
        int(bins): homology_entropy(
            default_geodesic,
            bins=int(bins),
        )
        for bins in H0_BIN_SENSITIVITY
    }

    if default_geodesic is not pairwise_geodesic:
        del default_geodesic

    del pairwise_geodesic
    gc.collect()

    return (
        scores,
        h0_sensitivity,
    )


def paired_geometry(analysis, ms, projected, z, ids, output, mode="fast"):
    """Reproduce paired draws from GC GOI v3. Write all metrics and their contrasts."""
    import pandas as pd

    layouts = {
        "test": ([120], 2, 1, 1),
        "fast": ([500], 10, 3, 2),
        "manuscript": ([300, 500, 800], 50, 8, 5),
    }
    sizes, reps, vectors, repeats = layouts[mode]
    spaces = {
        "baseline": reduce_geometry(zscore_array(ms)),
        "projected": reduce_geometry(zscore_array(projected)),
        "delta": reduce_geometry(z),
    }
    rows, samples, sensitivity = [], [], []
    n, d = spaces["baseline"].shape
    if max(sizes) > n:
        raise ValueError(f"Mode {mode} requires at least {max(sizes)} cells.")
    for size in sizes:
        for rep in range(reps):
            seed = 1000000 * ["DZLZ", "PM"].index(analysis) + 10000 * size + rep
            rng = np.random.default_rng(seed)
            sel = np.sort(rng.choice(n, size, replace=False))
            ref = rng.uniform(size=(size, d))
            internal = [
                np.arange(size) if size <= 200 else np.sort(rng.choice(size, 200, replace=False))
                for _ in range(repeats)
            ]
            samples.extend((size, rep, ids[i]) for i in sel)
            for j, (key, space) in enumerate(spaces.items()):
                scores, h0 = compute_five_scores_paired(
                    space[sel],
                    shared_random_reference=ref,
                    shared_internal_indices=internal,
                    seed=seed + j,
                    vector_repetitions=vectors,
                )
                for metric, val in scores.items():
                    rows.append([size, rep, metric, key, val])
                sensitivity.extend([size, rep, key, bins, val] for bins, val in h0.items())
    data = pd.DataFrame(rows, columns=["n", "rep", "metric", "space", "score"])
    wide = data.pivot(index=["n", "rep", "metric"], columns="space", values="score").reset_index()
    if not np.isfinite(wide[["baseline", "projected", "delta"]]).all().all():
        raise ValueError("Nonfinite geometry score. Check constant columns and input sparsity.")
    for x, y in [("projected", "baseline"), ("delta", "baseline"), ("delta", "projected")]:
        wide[f"{x}_minus_{y}"] = wide[x] - wide[y]
    wide.to_csv(output / "paired_geometry.csv", index=False)
    oriented_summary(wide, analysis).to_csv(output / "oriented_summary.csv", index=False)
    wide.groupby(["n", "metric"]).mean(numeric_only=True).drop(columns="rep").to_csv(
        output / "geometry_means.csv"
    )
    pd.DataFrame(samples, columns=["n", "rep", "cell_id"]).to_csv(
        output / "paired_samples.csv.gz", index=False
    )
    pd.DataFrame(sensitivity, columns=["n", "rep", "space", "bins", "entropy"]).to_csv(
        output / "H0_bin_sensitivity.csv", index=False
    )
    return wide


def oriented_summary(wide, analysis):
    """Compare paired scores with the orientation used in the study tables."""
    import pandas as pd
    from .programs import PROGRAMS

    rows = []
    for size, frame in wide.groupby("n"):
        for comparison in (
            "projected_minus_baseline",
            "delta_minus_baseline",
            "delta_minus_projected",
        ):
            for metric in METRIC_ORDER:
                diff = TRAJECTORY_DIRECTION[metric] * frame.loc[
                    frame.metric == metric, comparison
                ].to_numpy(float)
                low, high = np.quantile(diff, [0.025, 0.975])
                classification = (
                    "more trajectory-like"
                    if low > 0
                    else "more cluster-like"
                    if high < 0
                    else "uncertain / mixed"
                )
                rows.append(
                    dict(
                        analysis=analysis,
                        analysis_display=PROGRAMS[analysis]["display_name"],
                        sample_size=size,
                        comparison=comparison,
                        metric=metric,
                        metric_display=METRIC_DISPLAY[metric],
                        n_replicates=len(diff),
                        median_oriented_change=np.median(diff),
                        ci_low=low,
                        ci_high=high,
                        fraction_positive=np.mean(diff > 0),
                        geometry_classification=classification,
                    )
                )
    return pd.DataFrame(rows)


def axis_geometry(analysis, features, axis, ids, output, mode):
    """Match low, central and high score windows in the later GC analysis."""
    import pandas as pd
    from .programs import PROGRAMS

    limit, reps, vectors, repeats = {
        "test": (40, 2, 1, 1),
        "fast": (180, 2, 3, 2),
        "manuscript": (300, 5, 8, 5),
    }[mode]
    ranks = pd.Series(np.asarray(axis)).rank(method="average", pct=True).to_numpy()
    groups = {
        "low": np.flatnonzero(ranks < 0.2),
        "middle": np.flatnonzero((ranks >= 0.4) & (ranks < 0.6)),
        "high": np.flatnonzero(ranks >= 0.8),
    }
    n = min(limit, *(len(i) for i in groups.values()))
    if n < 30:
        raise ValueError("Too few cells per score window for the matched comparison.")
    space = reduce_geometry(features)
    rows, members = [], []
    for rep in range(reps):
        seed = 100000000 * ["DZLZ", "PM"].index(analysis) + rep
        rng = np.random.default_rng(seed)
        ref = rng.uniform(size=(n, space.shape[1]))
        internal = [
            np.arange(n) if n <= 200 else np.sort(rng.choice(n, 200, replace=False))
            for i in range(repeats)
        ]
        for group, pool in groups.items():
            selected = np.sort(rng.choice(pool, n, replace=False))
            members.extend((group, rep, ids[i]) for i in selected)
            values, _ = compute_five_scores_paired(
                space[selected],
                shared_random_reference=ref,
                shared_internal_indices=internal,
                seed=seed,
                vector_repetitions=vectors,
            )
            for metric in METRIC_ORDER:
                rows.append(
                    dict(
                        analysis=analysis,
                        analysis_display=PROGRAMS[analysis]["display_name"],
                        axis_group=group,
                        common_sample_size=n,
                        replicate=rep,
                        metric=metric,
                        metric_display=METRIC_DISPLAY[metric],
                        raw_score=values[metric],
                        trajectory_oriented_score=values[metric] * TRAJECTORY_DIRECTION[metric],
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "axis_geometry.csv", index=False)
    pd.DataFrame(members, columns=["axis_group", "rep", "cell_id"]).to_csv(
        output / "axis_samples.csv.gz", index=False
    )
    summary = frame.groupby(
        [
            "analysis",
            "analysis_display",
            "axis_group",
            "common_sample_size",
            "metric",
            "metric_display",
        ]
    ).trajectory_oriented_score.agg(
        median_oriented_score="median", mean_oriented_score="mean", sd_oriented_score="std"
    )
    summary.to_csv(output / "axis_summary.csv")
    return summary
