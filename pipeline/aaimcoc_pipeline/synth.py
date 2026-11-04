"""Generate synthetic per-site feature folders with a learnable class signal.

Every slide gets random Gaussian patch features. Positive slides additionally get a mean shift
along a fixed direction in a fraction of their patches, which is exactly the weak, instance-level
signal attention-based multiple-instance learning is designed to find. No real data is involved.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from aaimcoc_pipeline.h5io import write_features
from aaimcoc_pipeline.labels import write_labels

SYNTHETIC_ENCODER = "synthetic"


@dataclass(frozen=True)
class SynthConfig:
    """Parameters of one synthetic dataset."""

    out_dir: Path
    orgs: tuple[str, ...] = ("alpha", "beta")
    slides_per_org: int = 48
    dim: int = 1536
    min_patches: int = 64
    max_patches: int = 256
    signal: float = 4.0
    signal_dims: int = 32
    signal_fraction: float = 0.3
    prevalence: float = 0.4
    slides_per_case: int = 2
    labels: tuple[str, str] = ("HRP", "HRD")
    seed: int = 1
    extra: dict[str, str] = field(default_factory=dict)


def signal_direction(dim: int, signal_dims: int, seed: int) -> np.ndarray:
    """Return the unit vector positive slides are shifted along, fixed by the seed."""
    rng = np.random.default_rng(seed)
    direction = np.zeros(dim, dtype=np.float32)
    chosen = rng.choice(dim, size=min(signal_dims, dim), replace=False)
    direction[chosen] = rng.standard_normal(len(chosen)).astype(np.float32)
    return direction / np.linalg.norm(direction)


def make_slide(
    rng: np.random.Generator,
    config: SynthConfig,
    positive: bool,
    direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one slide's feature matrix and a plausible patch coordinate grid."""
    n_patches = int(rng.integers(config.min_patches, config.max_patches + 1))
    features = rng.standard_normal((n_patches, config.dim)).astype(np.float32)
    if positive:
        n_signal = max(1, int(round(config.signal_fraction * n_patches)))
        rows = rng.choice(n_patches, size=n_signal, replace=False)
        features[rows] += config.signal * direction
    side = int(np.ceil(np.sqrt(n_patches)))
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1)
    coords = grid.reshape(-1, 2)[:n_patches] * 256
    return features, coords.astype(np.int64)


def generate_org(config: SynthConfig, org: str, org_index: int) -> pl.DataFrame:
    """Write one organisation's folder and return its labels frame."""
    rng = np.random.default_rng(config.seed * 1000 + org_index)
    direction = signal_direction(config.dim, config.signal_dims, config.seed)
    org_dir = config.out_dir / org
    rows: list[dict[str, str]] = []
    n_cases = int(np.ceil(config.slides_per_org / config.slides_per_case))
    slide_counter = 0
    for case_index in range(n_cases):
        case_id = f"{org}_case_{case_index:03d}"
        positive = bool(rng.random() < config.prevalence)
        label = config.labels[1] if positive else config.labels[0]
        for _ in range(config.slides_per_case):
            if slide_counter >= config.slides_per_org:
                break
            slide_id = f"{org}_slide_{slide_counter:04d}"
            features, coords = make_slide(rng, config, positive, direction)
            write_features(
                org_dir / "features" / f"{slide_id}.h5",
                features,
                coords,
                encoder=SYNTHETIC_ENCODER,
            )
            rows.append({"case_id": case_id, "slide_id": slide_id, "label": label})
            slide_counter += 1
    frame = pl.DataFrame(rows)
    write_labels(frame, org_dir / "labels.csv")
    return frame


def generate(config: SynthConfig) -> dict[str, pl.DataFrame]:
    """Generate every organisation's folder under ``config.out_dir``."""
    return {org: generate_org(config, org, index) for index, org in enumerate(config.orgs)}
