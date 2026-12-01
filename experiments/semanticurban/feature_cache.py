"""Store completed scene feature blocks with exact inputs and row order."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import os
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import scipy


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _array_sha256(value):
    return sha256(memoryview(np.ascontiguousarray(value))).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as content:
        return file_digest(content, "sha256").hexdigest()


def _record_path(root, metadata, expected):
    key = sha256(expected.encode("utf-8")).hexdigest()
    return root / metadata["scene"] / f'{metadata["block"]}-{key}.npz'


def _copy_verified_matrix(path, expected, ids, output):
    with np.load(path, allow_pickle=False) as cached:
        matrix = cached["matrix"]
        if (
            cached["metadata"].item() != expected
            or not np.array_equal(cached["point_indices"], ids)
            or matrix.shape != output.shape
            or matrix.dtype != np.float32
            or not np.isfinite(matrix).all()
            or cached["matrix_sha256"].item() != _array_sha256(matrix)
        ):
            raise ValueError("Cached feature provenance or payload is inconsistent.")
        output[:] = matrix


class SceneFeatureCache:
    def __init__(self, root: Path, manifest_sha256: str):
        self.root = root.resolve()
        self.manifest_sha256 = manifest_sha256
        self.environment = {
            "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        }

    def bind(self, scene, ids):
        observations = {}
        for name, array in (("xyz", scene.xyz), ("rgb", scene.rgb), ("intensity", scene.intensity)):
            observations[name] = {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": _array_sha256(array)}
        return {
            "schema": "semanticurban.scene-features.v1",
            "scene": scene.scene_id,
            "sample_manifest_sha256": self.manifest_sha256,
            "observation_arrays": observations,
            "row_ids_sha256": _array_sha256(np.asarray(ids, dtype="<i8")),
            "environment": self.environment,
        }

    def fill(self, bound, ids, output, *, block, columns, implementation, compute, reuse_from=None):
        metadata = {
            **bound, "block": block, "columns": list(columns),
            "columns_sha256": sha256(_canonical(list(columns)).encode("utf-8")).hexdigest(),
            "implementation": implementation,
        }
        expected = _canonical(metadata)
        path = _record_path(self.root, metadata, expected)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = np.asarray(ids, dtype="<i8")
        if path.exists():
            try:
                _copy_verified_matrix(path, expected, ids, output)
                return {"path": str(path), "hit": True}
            except (BadZipFile, EOFError, ValueError, OSError, KeyError) as error:
                moved = path.with_name(f"{path.name}.invalid-{uuid4().hex}")
                path.rename(moved)
                print(f"Preserved invalid feature cache at {moved}: {error}", flush=True)

        # The caller establishes that the old sample used these exact rows.
        # Read the old entry under its own manifest and leave that archive intact.
        if reuse_from is not None:
            original = {**metadata, "sample_manifest_sha256": reuse_from.manifest_sha256}
            old_expected = _canonical(original)
            old_path = _record_path(reuse_from.root, original, old_expected)
            if old_path.is_file():
                try:
                    _copy_verified_matrix(old_path, old_expected, ids, output)
                except (BadZipFile, EOFError, ValueError, OSError, KeyError) as error:
                    print(f"Skipped invalid archived feature cache at {old_path}: {error}", flush=True)
                else:
                    return {"path": str(old_path), "hit": True, "archived_manifest_sha256": reuse_from.manifest_sha256}

        compute(output)
        if output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError(f"Expected finite float32 {block} features for {bound['scene']}.")
        with NamedTemporaryFile(dir=path.parent, prefix=f"{block}-", suffix=".partial", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with temporary.open("wb") as handle:
                np.savez(
                    handle, metadata=expected, point_indices=ids,
                    matrix=output, matrix_sha256=_array_sha256(output),
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
        return {"path": str(path), "hit": False}
