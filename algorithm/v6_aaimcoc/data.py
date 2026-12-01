"""Load a node's slides from the manifest and the feature folder.

The manifest is ``labels.csv`` (``case_id, slide_id, label``) in the node's ``aaimcoc`` folder
database, read into a DataFrame by the entry points. Feature matrices live next to it as
``features/<slide_id>.h5`` files in the TRIDENT layout. Training and evaluation need a label on
every row; prediction accepts rows without one, or a manifest without the column. Everything
here validates loudly: a missing file, an unknown label or a feature width that does not match
the model stops the task with a message that names the problem.
"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

REQUIRED_COLUMNS = ("case_id", "slide_id", "label")
IDENTITY_COLUMNS = ("case_id", "slide_id")
FEATURES_KEY = "features"
ENCODER_ATTR = "encoder"


@dataclass(frozen=True)
class Slide:
    """One slide on this node; ``label`` is ``None`` only for prediction without ground truth."""

    slide_id: str
    case_id: str
    label: int | None
    path: Path


@dataclass(frozen=True)
class FeatureCheck:
    """What the feature files on this node look like."""

    dim: int
    encoders: tuple[str, ...]
    n_patches_total: int


def manifest_from_frame(
    frame: pd.DataFrame,
    label_map: dict[str, int],
    features_dir: Path,
    require_labels: bool = True,
) -> list[Slide]:
    """Turn the manifest DataFrame into slides with resolved feature paths.

    Args:
        frame: the manifest, every column as text.
        label_map: label string to class index.
        features_dir: folder of ``<slide_id>.h5`` files.
        require_labels: when ``False`` the ``label`` column may be absent or empty; such slides
            get ``label=None`` and can only be predicted, not trained or scored.

    Raises:
        ValueError: on missing columns, unknown labels, missing labels when required, duplicate
            slide ids or missing feature files.
    """
    needed = REQUIRED_COLUMNS if require_labels else IDENTITY_COLUMNS
    missing_columns = [column for column in needed if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"manifest is missing columns {missing_columns}; available: {list(frame.columns)}"
        )
    if "label" in frame.columns:
        labels = frame["label"].fillna("").astype(str).str.strip().tolist()
    else:
        labels = [""] * len(frame)
    if require_labels and "" in labels:
        raise ValueError(f"{labels.count('')} manifest rows have no label")
    unknown = sorted(set(labels) - set(label_map) - {""})
    if unknown:
        raise ValueError(f"unknown labels {unknown}; label_map accepts {sorted(label_map)}")
    slides = [
        Slide(
            slide_id=str(row.slide_id).strip(),
            case_id=str(row.case_id).strip(),
            label=label_map[label] if label else None,
            path=features_dir / f"{str(row.slide_id).strip()}.h5",
        )
        for row, label in zip(frame.itertuples(index=False), labels, strict=True)
    ]
    if len({slide.slide_id for slide in slides}) != len(slides):
        raise ValueError("manifest has duplicate slide ids")
    absent = [slide.slide_id for slide in slides if not slide.path.is_file()]
    if absent:
        raise ValueError(
            f"{len(absent)} of {len(slides)} slides have no feature file under {features_dir}: "
            f"{absent[:10]}"
        )
    return slides


def labelled(slides: list[Slide]) -> list[Slide]:
    """The slides that carry a label."""
    return [slide for slide in slides if slide.label is not None]


def label_of(slide: Slide) -> int:
    """The label of a slide that must have one.

    Raises:
        ValueError: when the slide has no label.
    """
    if slide.label is None:
        raise ValueError(f"{slide.slide_id} has no label")
    return slide.label


def split_cases(slides: list[Slide], val_frac: float, seed: int) -> tuple[list[Slide], list[Slide]]:
    """Split slides into train and validation at the case level, deterministically.

    All slides of one case land on the same side. With ``val_frac`` of zero or fewer than two
    cases the validation set is empty.
    """
    cases = sorted({slide.case_id for slide in slides})
    n_val = int(round(len(cases) * val_frac)) if len(cases) >= 2 else 0
    if val_frac > 0 and len(cases) >= 2:
        n_val = max(1, min(n_val, len(cases) - 1))
    order = np.random.default_rng(seed).permutation(len(cases))
    val_cases = {cases[index] for index in order[:n_val]}
    train = [slide for slide in slides if slide.case_id not in val_cases]
    val = [slide for slide in slides if slide.case_id in val_cases]
    return train, val


def check_feature_files(slides: list[Slide], expected_dim: int | None) -> FeatureCheck:
    """Read every file's shape and encoder once, before any training starts.

    Raises:
        ValueError: on an unreadable file, inconsistent widths or a width that does not match
            ``expected_dim``.
    """
    dims: set[int] = set()
    encoders: set[str] = set()
    n_patches_total = 0
    for slide in slides:
        try:
            with h5py.File(slide.path, "r") as handle:
                dataset = handle[FEATURES_KEY]
                if dataset.ndim != 2 or dataset.shape[0] == 0:
                    raise ValueError(f"{slide.slide_id}: features have shape {dataset.shape}")
                dims.add(int(dataset.shape[1]))
                n_patches_total += int(dataset.shape[0])
                encoder = dataset.attrs.get(ENCODER_ATTR, "unknown")
                encoders.add(encoder.decode() if isinstance(encoder, bytes) else str(encoder))
        except (OSError, KeyError) as exc:
            raise ValueError(f"{slide.slide_id}: cannot read {slide.path}: {exc}") from exc
    if len(dims) != 1:
        raise ValueError(f"feature files have inconsistent widths: {sorted(dims)}")
    dim = dims.pop()
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(
            f"feature width {dim} does not match the model's embed_dim {expected_dim}; "
            "every site must run the same encoder as the initial checkpoint"
        )
    return FeatureCheck(dim=dim, encoders=tuple(sorted(encoders)), n_patches_total=n_patches_total)


def load_features(path: Path) -> torch.Tensor:
    """Load one slide's feature matrix as a float32 tensor."""
    with h5py.File(path, "r") as handle:
        return torch.from_numpy(np.asarray(handle[FEATURES_KEY][...], dtype=np.float32))


def class_counts(slides: list[Slide], n_classes: int) -> list[int]:
    """Number of slides per class index."""
    counts = [0] * n_classes
    for slide in slides:
        counts[label_of(slide)] += 1
    return counts


def sampling_weights(slides: list[Slide], n_classes: int) -> torch.Tensor:
    """Per-slide weights that balance classes: ``N / count(class)``."""
    counts = class_counts(slides, n_classes)
    total = len(slides)
    return torch.tensor([total / counts[label_of(slide)] for slide in slides], dtype=torch.float64)
