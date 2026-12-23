"""GC 10x/loom readers and barcode checks adapted from the completed GC GOI v3 analysis."""

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
import anndata as ad
import scipy.sparse as sp

from .core import _display_table


def check_barcodes(obj):
    if not obj.obs_names.is_unique:
        raise ValueError("Duplicate cell IDs in source data.")


def _format_exception(error):
    return f"{type(error).__name__}: {error}"


def _check_10x_directory(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"10x directory does not exist: {path}")

    if not path.is_dir():
        raise NotADirectoryError(f"10x path is not a directory: {path}")

    expected_groups = [
        ("matrix.mtx", "matrix.mtx.gz"),
        ("barcodes.tsv", "barcodes.tsv.gz"),
        ("features.tsv", "features.tsv.gz", "genes.tsv", "genes.tsv.gz"),
    ]

    missing = []

    for alternatives in expected_groups:
        if not any((path / filename).exists() for filename in alternatives):
            missing.append(" or ".join(alternatives))

    if missing:
        raise FileNotFoundError(
            "The 10x directory is missing: " + ", ".join(missing) + f"\nDirectory: {path}"
        )


def read_10x_robust(path):
    """
    Read the exact source 10x directory.

    Scanpy cache failures can occur on shared filesystems, so the loader reads without an on-disk cache.
    """
    _check_10x_directory(path)

    failures = []

    for cache in (False,):
        try:
            print(f"Reading 10x matrix with cache={cache}: {path}")

            object_10x = sc.read_10x_mtx(
                str(path),
                var_names="gene_symbols",
                cache=cache,
            )

            object_10x.var_names_make_unique()
            check_barcodes(object_10x)

            print(
                "10x matrix loaded:",
                object_10x.shape,
            )

            return object_10x

        except Exception as error:
            failures.append(
                (
                    f"sc.read_10x_mtx(cache={cache})",
                    _format_exception(error),
                )
            )

            print(f"10x attempt failed: {_format_exception(error)}")

    detail = "\n".join(f"- {method}: {message}" for method, message in failures)

    raise RuntimeError(f"Every 10x-reading attempt failed.\nPath: {path}\n{detail}")


def _validate_loom_hdf5(path):
    """
    Perform a lightweight HDF5 structural check before invoking a loom reader.

    This distinguishes an inaccessible/corrupt file from a reader-version
    problem. The function does not load the expression matrices.
    """
    try:
        import h5py
    except ImportError:
        print("h5py is unavailable; skipping the lightweight loom structure check.")
        return

    try:
        with h5py.File(path, "r") as handle:
            top_level = set(handle.keys())

            required = {
                "row_attrs",
                "col_attrs",
            }

            if not required.issubset(top_level):
                raise ValueError(
                    "The file opened as HDF5 but does not contain the "
                    "expected loom row_attrs and col_attrs groups. "
                    f"Top-level keys: {sorted(top_level)}"
                )

            if "matrix" not in top_level and "layers" not in top_level:
                raise ValueError("The file lacks both a main matrix and a layers group.")

    except OSError as error:
        raise OSError(
            "The loom file could not be opened as HDF5. It may be "
            "incomplete, corrupted, inaccessible on the server, or not "
            "a loom file.\n"
            f"Path: {path}\n"
            f"Original error: {error}"
        ) from error


def _repair_velocyto_layers(loom_object):
    """
    Normalize reader differences while preserving velocyto semantics.

    Some readers place the spliced matrix in X rather than in
    layers['spliced']. In that case, copy X into the expected layer.
    """
    if "spliced" not in loom_object.layers:
        if loom_object.X is None:
            raise KeyError(
                "The loom reader returned neither layers['spliced'] nor a usable X matrix."
            )

        loom_object.layers["spliced"] = loom_object.X.copy()

        print("Added layers['spliced'] from loom X.")

    if "unspliced" not in loom_object.layers:
        raise KeyError(
            "The loom object does not contain layers['unspliced']. "
            "This does not appear to be a usable velocyto loom file."
        )

    for layer in (
        "spliced",
        "unspliced",
        "ambiguous",
    ):
        if layer not in loom_object.layers:
            continue

        matrix = loom_object.layers[layer]

        if sp.issparse(matrix):
            loom_object.layers[layer] = matrix.tocsr().astype(
                np.float32,
                copy=False,
            )
        else:
            loom_object.layers[layer] = np.asarray(
                matrix,
                dtype=np.float32,
            )

    return loom_object


def read_loom_robust(path):
    """
    Read a velocyto loom file with several version-compatible fallbacks.

    Attempt order:
      1. scvelo.read with and without cache, when available;
      2. scanpy.read with and without cache;
      3. scanpy.read_loom;
      4. anndata.read_loom.

    Every failure is retained and included in the final diagnostic.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Loom file does not exist: {path}")

    if not path.is_file():
        raise FileNotFoundError(f"Loom path is not a regular file: {path}")

    if path.stat().st_size == 0:
        raise OSError(f"Loom file is empty: {path}")

    _validate_loom_hdf5(str(path))

    attempts = []

    scvelo_reader = getattr(
        scv,
        "read",
        None,
    )

    if callable(scvelo_reader):
        attempts.append(("scv.read", lambda: scvelo_reader(str(path), cache=False)))
    attempts.append(("sc.read", lambda: sc.read(str(path), cache=False)))

    scanpy_read_loom = getattr(
        sc,
        "read_loom",
        None,
    )

    if callable(scanpy_read_loom):
        attempts.append(
            (
                "sc.read_loom(sparse=True)",
                lambda: scanpy_read_loom(
                    str(path),
                    sparse=True,
                ),
            )
        )

    anndata_read_loom = getattr(
        ad,
        "read_loom",
        None,
    )

    if callable(anndata_read_loom):
        attempts.append(
            (
                "anndata.read_loom(sparse=True)",
                lambda: anndata_read_loom(
                    str(path),
                    sparse=True,
                ),
            )
        )

    failures = []

    for method_name, reader in attempts:
        try:
            print(f"Trying loom reader: {method_name}")

            loom_object = reader()

            if loom_object is None:
                raise RuntimeError("Reader returned None.")

            loom_object.var_names_make_unique()
            check_barcodes(loom_object)
            loom_object = _repair_velocyto_layers(loom_object)

            print(f"Loom loaded with {method_name}: {loom_object.shape}")
            print(
                "Loom layers:",
                list(loom_object.layers.keys()),
            )

            return loom_object

        except Exception as error:
            message = _format_exception(error)

            failures.append(
                (
                    method_name,
                    message,
                )
            )

            print(f"Loom reader failed: {method_name}: {message}")

    detail = "\n".join(f"- {method}: {message}" for method, message in failures)

    missing_loompy = any(
        ("loompy" in message.lower() or "no module named 'loompy'" in message.lower())
        for _, message in failures
    )

    guidance = ""

    if missing_loompy:
        guidance = (
            "\nAt least one reader reported that loompy is missing. "
            "Install it in the active environment, for example:\n"
            "  python -m pip install loompy\n"
            "or:\n"
            "  conda install -c conda-forge loompy\n"
        )

    raise RuntimeError(
        "Every available loom-reading method failed.\n"
        f"Path: {path}\n"
        f"{detail}"
        f"{guidance}\n"
        "The loader has already ruled out a missing path, an empty file, "
        "and obvious top-level HDF5/loom structural damage."
    )


# ------------------------------------------------------------
# Barcode harmonization and merge
# ------------------------------------------------------------


def _basic_barcode_normalization(index):
    values = index.astype(str)

    values = pd.Index([value.split(":")[-1] for value in values])

    values = pd.Index([value.replace(".", "-") for value in values])

    return values


def _strip_trailing_x(index):
    return pd.Index(
        [value[:-1] if value.lower().endswith("x") else value for value in index.astype(str)]
    )


def _ensure_dash_one(index):
    return pd.Index(
        [value if value.endswith("-1") else f"{value}-1" for value in index.astype(str)]
    )


def _remove_dash_one(index):
    return pd.Index([value[:-2] if value.endswith("-1") else value for value in index.astype(str)])


def _barcode_candidates(index):
    basic = _basic_barcode_normalization(index)

    candidates = {
        "basic": basic,
        "strip_x": _strip_trailing_x(basic),
        "ensure_-1": _ensure_dash_one(basic),
        "strip_x_then_ensure_-1": _ensure_dash_one(_strip_trailing_x(basic)),
        "remove_-1": _remove_dash_one(basic),
        "strip_x_then_remove_-1": _remove_dash_one(_strip_trailing_x(basic)),
    }

    return candidates


def _choose_barcode_pair(
    tenx_index,
    loom_index,
):
    tenx_candidates = _barcode_candidates(tenx_index)

    loom_candidates = _barcode_candidates(loom_index)

    best = None
    diagnostics = []

    for tenx_name, tenx_values in tenx_candidates.items():
        for loom_name, loom_values in loom_candidates.items():
            overlap = len(set(tenx_values) & set(loom_values))

            diagnostics.append(
                {
                    "tenx_transform": tenx_name,
                    "loom_transform": loom_name,
                    "overlap": int(overlap),
                }
            )

            candidate = (
                int(overlap),
                tenx_name,
                loom_name,
                tenx_values,
                loom_values,
            )

            if best is None or candidate[0] > best[0]:
                best = candidate

    diagnostics_table = pd.DataFrame(diagnostics).sort_values(
        "overlap",
        ascending=False,
    )

    print("Top barcode-normalization candidates:")
    _display_table(diagnostics_table.head(10))

    (
        overlap,
        tenx_name,
        loom_name,
        tenx_values,
        loom_values,
    ) = best

    if overlap == 0:
        raise ValueError(
            "No shared barcodes were found after testing the standard "
            "prefix, dot/dash, -1, and trailing-x normalizations."
        )

    if tenx_values.has_duplicates:
        raise ValueError(
            f"The selected 10x barcode transform {tenx_name!r} created duplicate cell names."
        )

    if loom_values.has_duplicates:
        raise ValueError(
            f"The selected loom barcode transform {loom_name!r} created duplicate cell names."
        )

    print(
        "Selected barcode transformations:",
        f"10x={tenx_name}, loom={loom_name}, shared={overlap}",
    )

    return (
        tenx_values,
        loom_values,
        diagnostics_table,
    )


def load_and_merge_source_data(
    mtx_dir,
    loom_path,
    output_dir,
):
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    object_10x = read_10x_robust(mtx_dir)

    loom_object = read_loom_robust(loom_path)

    (
        object_10x.obs_names,
        loom_object.obs_names,
        barcode_diagnostics,
    ) = _choose_barcode_pair(
        object_10x.obs_names,
        loom_object.obs_names,
    )

    shared = np.intersect1d(
        object_10x.obs_names.to_numpy(),
        loom_object.obs_names.to_numpy(),
    )

    if shared.size == 0:
        raise RuntimeError(
            "Barcode harmonization reported overlap, but the final intersection was empty."
        )

    print(f"Subsetting both inputs to {shared.size:,} shared cells.")

    object_10x = object_10x[shared].copy()

    loom_object = loom_object[shared].copy()

    print("Merging 10x and velocyto loom...")

    original_ids = shared.copy()
    merged = scv.utils.merge(
        object_10x,
        loom_object,
    )

    # Preserve the shared-cell order explicitly.
    final_shared = np.intersect1d(
        shared,
        merged.obs_names.to_numpy(),
    )

    merged = merged[final_shared].copy()

    if not np.array_equal(final_shared, original_ids):
        raise ValueError("Barcodes were dropped during merging. Inspect normalization diagnostics.")
    merged.var_names_make_unique()
    merged.obs_names_make_unique()

    if "spliced" not in merged.layers:
        raise KeyError("Merged object is missing layers['spliced'].")

    if "unspliced" not in merged.layers:
        raise KeyError("Merged object is missing layers['unspliced'].")

    barcode_diagnostics.to_csv(
        Path(output_dir) / "barcode_normalization_diagnostics.csv",
        index=False,
    )

    print("Merged adata:", merged.shape)
    print(
        "Merged layers:",
        list(merged.layers.keys()),
    )

    return merged
