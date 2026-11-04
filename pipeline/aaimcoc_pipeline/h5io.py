"""Read and write per-slide feature files in the TRIDENT HDF5 layout.

A feature file holds two datasets, ``features`` of shape ``(n_patches, dim)`` and ``coords`` of
shape ``(n_patches, 2)``, plus attributes describing the encoder and the patching grid. This is
the one on-disk contract shared by the synthetic generator, the assembler, the validator and the
algorithm's loader.
"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

FEATURES_KEY = "features"
COORDS_KEY = "coords"
ENCODER_ATTR = "encoder"


@dataclass(frozen=True)
class FeatureFileInfo:
    """Shape and provenance of one feature file, read without loading the matrix."""

    path: Path
    n_patches: int
    dim: int
    dtype: str
    encoder: str | None


def read_info(path: Path) -> FeatureFileInfo:
    """Return the shape, dtype and encoder of a feature file without reading its data.

    Raises:
        ValueError: if the file is not a two-dimensional feature matrix.
    """
    with h5py.File(path, "r") as handle:
        if FEATURES_KEY not in handle:
            raise ValueError(f"{path}: no '{FEATURES_KEY}' dataset")
        dataset = handle[FEATURES_KEY]
        if dataset.ndim != 2:
            raise ValueError(f"{path}: '{FEATURES_KEY}' has shape {dataset.shape}, expected 2-D")
        encoder = dataset.attrs.get(ENCODER_ATTR)
        if isinstance(encoder, bytes):
            encoder = encoder.decode()
        return FeatureFileInfo(
            path=path,
            n_patches=int(dataset.shape[0]),
            dim=int(dataset.shape[1]),
            dtype=str(dataset.dtype),
            encoder=None if encoder is None else str(encoder),
        )


def read_features(path: Path) -> np.ndarray:
    """Load the feature matrix of one slide as float32."""
    with h5py.File(path, "r") as handle:
        return np.asarray(handle[FEATURES_KEY][...], dtype=np.float32)


def write_features(
    path: Path,
    features: np.ndarray,
    coords: np.ndarray,
    encoder: str,
    patch_size: int = 256,
    magnification: float = 20.0,
) -> None:
    """Write one slide's features and patch coordinates in the TRIDENT layout."""
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D, got shape {features.shape}")
    if coords.shape != (features.shape[0], 2):
        raise ValueError(f"coords must have shape ({features.shape[0]}, 2), got {coords.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        feature_set = handle.create_dataset(FEATURES_KEY, data=features.astype(np.float32))
        feature_set.attrs[ENCODER_ATTR] = encoder
        feature_set.attrs["name"] = path.stem
        coord_set = handle.create_dataset(COORDS_KEY, data=coords.astype(np.int64))
        coord_set.attrs["patch_size"] = patch_size
        coord_set.attrs["target_magnification"] = magnification
        coord_set.attrs["overlap"] = 0
        coord_set.attrs["name"] = path.stem


def copy_as_float32(source: Path, target: Path) -> FeatureFileInfo:
    """Copy a feature file, casting the matrix to float32 and keeping the attributes.

    TRIDENT may store half-precision features for some encoders; the algorithm expects float32
    at every site, so the cast happens once here rather than on every epoch.
    """
    with h5py.File(source, "r") as src:
        features = np.asarray(src[FEATURES_KEY][...], dtype=np.float32)
        feature_attrs = dict(src[FEATURES_KEY].attrs)
        coords = (
            np.asarray(src[COORDS_KEY][...])
            if COORDS_KEY in src
            else np.zeros((features.shape[0], 2), dtype=np.int64)
        )
        coord_attrs = dict(src[COORDS_KEY].attrs) if COORDS_KEY in src else {}
    target.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(target, "w") as dst:
        feature_set = dst.create_dataset(FEATURES_KEY, data=features)
        for key, value in feature_attrs.items():
            feature_set.attrs[key] = value
        coord_set = dst.create_dataset(COORDS_KEY, data=coords)
        for key, value in coord_attrs.items():
            coord_set.attrs[key] = value
    return read_info(target)
