"""Matched point features on the public 5 cm SemanticUrban release."""

from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree


THOMAS_RADII_M = (0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8)
_BASE_RADIUS_M = 0.4
_DESCRIPTORS = (
    "eigenvalue_sum", "omnivariance", "eigenentropy", "linearity", "planarity",
    "sphericity", "change_of_curvature", "verticality_minor", "verticality_major",
    "absolute_moment_1_minor", "absolute_moment_1_middle", "absolute_moment_1_major",
    "absolute_moment_2_minor", "absolute_moment_2_middle", "absolute_moment_2_major",
    "vertical_moment_1", "vertical_moment_2", "neighbor_count",
    "red_mean", "green_mean", "blue_mean", "red_variance", "green_variance", "blue_variance",
)
_BASE_INDICES = (3, 4, 7, 8, 15, 16, 17)
_THOMAS_AT_BASE = tuple(index for index in range(len(_DESCRIPTORS)) if index not in _BASE_INDICES)


def _column_name(index: int, radius: float) -> str:
    scale = f"{radius:g}".replace(".", "p")
    return f"{_DESCRIPTORS[index]}_{scale}m"


BASE_COLUMNS = ("red", "green", "blue", "intensity") + tuple(
    _column_name(index, _BASE_RADIUS_M) for index in _BASE_INDICES
)
THOMAS_COLUMNS = tuple(
    _column_name(index, radius)
    for radius in THOMAS_RADII_M
    for index in (_THOMAS_AT_BASE if radius == _BASE_RADIUS_M else range(len(_DESCRIPTORS)))
)


def _voxel_barycentres(points: np.ndarray, colors: np.ndarray, cell_size: float):
    coordinates = np.subtract(points, points.min(axis=0), dtype=np.float64)
    coordinates /= cell_size
    np.floor(coordinates, out=coordinates)
    voxels = coordinates.astype(np.int32)
    del coordinates
    membership = np.unique(voxels, axis=0, return_inverse=True)[1].reshape(-1)
    del voxels
    counts = np.bincount(membership)
    return tuple(
        np.column_stack([np.bincount(membership, weights=channel) / counts for channel in values.T])
        for values in (points, colors)
    )


def _scale_contexts(points: np.ndarray, colors: np.ndarray, include_thomas: bool):
    if include_thomas:
        # The 5 cm release is already coarser than the original 2 cm and 4 cm grids.
        tree = cKDTree(points)
        for radius in THOMAS_RADII_M[:2]:
            yield radius, tree, colors
        del tree
    coarser_radii = THOMAS_RADII_M[2:] if include_thomas else (_BASE_RADIUS_M,)
    for radius in coarser_radii:
        centers, color_means = _voxel_barycentres(points, colors, radius / 5)
        yield radius, cKDTree(centers), color_means
        del centers, color_means


def _descriptors(neighbors: np.ndarray, colors: np.ndarray, query: np.ndarray):
    """Table 1 of Thomas et al. using the established geometry probe conventions."""
    count = len(neighbors)
    if count == 0:
        return np.zeros(len(_DESCRIPTORS), dtype=np.float32)

    offset = neighbors - query
    centered = neighbors - neighbors.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / count)
    eigenvalues = np.maximum(eigenvalues, 0)
    smallest, middle, largest = eigenvalues
    total = eigenvalues.sum()
    maximum = max(largest, 1e-15)
    positive = eigenvalues[eigenvalues > 0]
    verticality = np.arcsin(np.clip(np.abs(eigenvectors[2, [0, 2]]), 0, 1))
    projected = offset @ eigenvectors
    return np.concatenate((
        [total, np.cbrt(eigenvalues.prod()), -(positive * np.log(positive)).sum(),
         (largest - middle) / maximum, (middle - smallest) / maximum,
         smallest / maximum, smallest / max(total, 1e-15)],
        verticality,
        np.abs(projected.mean(axis=0)),
        np.square(projected).mean(axis=0),
        [offset[:, 2].mean(), np.square(offset[:, 2]).mean(), count],
        colors.mean(axis=0),
        colors.var(axis=0, ddof=1) if count > 1 else np.zeros(3),
    )).astype(np.float32)


def extract_features(
    points: np.ndarray,
    colors: np.ndarray,
    intensity: np.ndarray,
    query_indices: np.ndarray,
    *,
    include_thomas: bool = True,
    chunk_size: int = 512,
    out: np.ndarray | None = None,
    timings: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return base and optional Thomas additions in the caller's query order.

    Supply the full label-free scan in metres. The query subset selects output
    rows while every observed point remains available as neighborhood context.
    When provided, out holds the base and Thomas columns in a float32 matrix.
    """
    started = perf_counter()
    points, colors, intensity, query_indices = map(np.asarray, (points, colors, intensity, query_indices))
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("Points must be a nonempty (N, 3) array.")
    if colors.shape != points.shape or intensity.shape not in {(len(points),), (len(points), 1)}:
        raise ValueError("Expected aligned RGB (N, 3) and intensity (N,) or (N, 1).")
    for values in (points, colors, intensity):
        if values.dtype.kind not in "uif" or not np.isfinite(values).all():
            raise ValueError("Point coordinates and sensor channels must be finite real numbers.")
    if query_indices.ndim != 1 or (query_indices.size and query_indices.dtype.kind not in "ui"):
        raise ValueError("Query indices must be a one-dimensional integer sequence.")
    if query_indices.size and (query_indices.min() < 0 or query_indices.max() >= len(points)):
        raise IndexError("Query indices must refer to rows in the supplied scene.")
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError("Chunk size must be a positive integer.")

    query_indices = query_indices.astype(np.intp, copy=False)
    base_width = len(BASE_COLUMNS)
    thomas_width = len(THOMAS_COLUMNS) if include_thomas else 0
    if out is None:
        base = np.empty((len(query_indices), base_width), dtype=np.float32)
        thomas = np.empty((len(query_indices), thomas_width), dtype=np.float32) if include_thomas else None
    else:
        expected_shape = (len(query_indices), base_width + thomas_width)
        if out.shape != expected_shape or out.dtype != np.float32 or not out.flags.writeable:
            raise ValueError(f"Expected writable float32 output of shape {expected_shape}.")
        base = out[:, :base_width]
        thomas = out[:, base_width:] if include_thomas else None

    prepared = perf_counter()
    context_seconds = 0.0
    if query_indices.size:
        base[:, :3] = colors[query_indices]
        base[:, 3] = intensity.reshape(-1)[query_indices]
        context_seconds = _fill_neighborhood_features(points, colors, query_indices, chunk_size, base, thomas)
    if timings is not None:
        timings.update(
            input_setup_seconds=prepared - started,
            context_setup_seconds=context_seconds,
            feature_extraction_seconds=perf_counter() - prepared - context_seconds,
        )
    return base, thomas


def _fill_neighborhood_features(points, colors, query_indices, chunk_size, base, thomas) -> float:
    include_thomas = thomas is not None
    column_start = 0
    context_seconds = 0.0
    context_started = perf_counter()
    for radius, tree, context_colors in _scale_contexts(points, colors, include_thomas):
        context_seconds += perf_counter() - context_started
        at_base = radius == _BASE_RADIUS_M
        kept = list(_THOMAS_AT_BASE) if at_base else slice(None)
        width = len(_THOMAS_AT_BASE) if at_base else len(_DESCRIPTORS)
        for start in range(0, len(query_indices), chunk_size):
            chunk = points[query_indices[start:start + chunk_size]]
            neighborhoods = tree.query_ball_point(chunk, radius, return_sorted=True)
            for row, (query, neighbors) in enumerate(zip(chunk, neighborhoods, strict=True), start):
                values = _descriptors(tree.data[neighbors], context_colors[neighbors], query)
                if at_base:
                    base[row, 4:] = values.take(_BASE_INDICES)
                if thomas is not None:
                    thomas[row, column_start:column_start + width] = values[kept]
        column_start += width
        del tree, context_colors
        context_started = perf_counter()
    return context_seconds
