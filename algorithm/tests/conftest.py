from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

DIM = 24
torch.set_num_threads(2)


def write_site(
    folder: Path,
    n_cases: int,
    seed: int,
    signal: float = 3.0,
    slides_per_case: int = 2,
    dim: int = DIM,
) -> pd.DataFrame:
    """Write a tiny synthetic site: labels.csv plus features/<slide>.h5 with a class signal."""
    rng = np.random.default_rng(seed)
    direction = np.zeros(dim, dtype=np.float32)
    direction[:4] = 1.0
    direction /= np.linalg.norm(direction)
    rows = []
    (folder / "features").mkdir(parents=True, exist_ok=True)
    for case in range(n_cases):
        positive = case % 2 == 1
        for k in range(slides_per_case):
            slide_id = f"{folder.name}_{case:02d}_{k}"
            n_patches = int(rng.integers(12, 30))
            features = rng.standard_normal((n_patches, dim)).astype(np.float32)
            if positive:
                chosen = rng.choice(n_patches, size=max(1, n_patches // 3), replace=False)
                features[chosen] += signal * direction
            with h5py.File(folder / "features" / f"{slide_id}.h5", "w") as handle:
                dataset = handle.create_dataset("features", data=features)
                dataset.attrs["encoder"] = "synthetic"
                handle.create_dataset("coords", data=np.zeros((n_patches, 2), dtype=np.int64))
            rows.append(
                {
                    "case_id": f"case{case}",
                    "slide_id": slide_id,
                    "label": "HRD" if positive else "HRP",
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "labels.csv", index=False)
    return frame


@pytest.fixture
def site(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    folder = tmp_path / "alpha"
    return folder, write_site(folder, n_cases=12, seed=1)


@pytest.fixture
def big_site(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    folder = tmp_path / "alpha"
    return folder, write_site(folder, n_cases=24, seed=1, signal=4.0)


@pytest.fixture
def two_sites(tmp_path: Path) -> dict[str, tuple[Path, pd.DataFrame]]:
    return {
        name: ((tmp_path / name), write_site(tmp_path / name, n_cases=12, seed=index + 10))
        for index, name in enumerate(("alpha", "beta"))
    }
