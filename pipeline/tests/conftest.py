from pathlib import Path

import numpy as np
import pytest

from aaimcoc_pipeline.h5io import write_features


@pytest.fixture
def mskcc_style_labels(tmp_path: Path) -> Path:
    """A labels export shaped like the real one: semicolons, CRLF, .svs suffixes, padding rows."""
    lines = [
        "Patient ID;Slide ID;HRD status",
        "1;689141.svs;HRP",
        "2;613631.svs;HRP",
        "3;548343.svs;HRD",
        "",
        ";;",
        ";;",
    ]
    path = tmp_path / "hrd_labels.csv"
    path.write_bytes("\r\n".join(lines).encode("utf-8"))
    return path


@pytest.fixture
def feature_dir(tmp_path: Path) -> Path:
    """Three feature files: two float32, one float16 that must be cast on copy."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "features_x"
    for slide_id, dtype in (("689141", np.float32), ("613631", np.float32), ("548343", np.float16)):
        features = rng.standard_normal((10, 8)).astype(dtype)
        coords = np.zeros((10, 2), dtype=np.int64)
        write_features(folder / f"{slide_id}.h5", features.astype(np.float32), coords, "x")
        if dtype is np.float16:
            import h5py

            with h5py.File(folder / f"{slide_id}.h5", "r+") as handle:
                attrs = dict(handle["features"].attrs)
                del handle["features"]
                dataset = handle.create_dataset("features", data=features.astype(np.float16))
                for key, value in attrs.items():
                    dataset.attrs[key] = value
    return folder
