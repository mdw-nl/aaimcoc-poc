"""Assemble node data folders from a TRIDENT job directory and a labels file.

The assembler matches labelled slides to feature files, casts every matrix to float32, copies
the matched files into one or more site folders and writes the contract ``labels.csv`` next to
them. Splitting one cohort into several pseudo-sites happens at the case level so slides of one
patient never end up at two sites.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from aaimcoc_pipeline.h5io import copy_as_float32
from aaimcoc_pipeline.labels import write_labels
from aaimcoc_pipeline.validate import ValidationReport, validate_folder


@dataclass(frozen=True)
class AssembleResult:
    """What the assembler matched and where it wrote."""

    site_dirs: list[Path]
    matched: int
    missing_features: list[str]
    unlabelled_features: list[str]
    reports: list[ValidationReport]


def format_magnification(mag: float) -> str:
    """Format a magnification the way TRIDENT names its output folders (``5x``, ``2.5x``)."""
    return str(int(round(mag))) if abs(mag - round(mag)) < 1e-9 else f"{mag:g}"


def features_dir_for(job_dir: Path, encoder: str, mag: float, patch_size: int) -> Path:
    """Return TRIDENT's feature folder for an encoder and patching grid inside a job dir.

    Older TRIDENT versions wrote ``20.0x_...``; the current one writes ``20x_...``. Both are
    looked up so partner exports keep working.
    """
    current = job_dir / f"{format_magnification(mag)}x_{patch_size}px_0px_overlap"
    legacy = job_dir / f"{mag:.1f}x_{patch_size}px_0px_overlap"
    base = current if current.exists() or not legacy.exists() else legacy
    return base / f"features_{encoder}"


def assign_sites(labels: pl.DataFrame, n_sites: int, site_names: list[str]) -> pl.DataFrame:
    """Add a ``site`` column that groups whole cases onto sites via a stable hash."""
    if len(site_names) != n_sites:
        raise ValueError(f"expected {n_sites} site names, got {site_names}")

    def site_of(case_id: str) -> str:
        digest = hashlib.sha256(case_id.encode()).digest()
        return site_names[int.from_bytes(digest[:4], "big") % n_sites]

    return labels.with_columns(
        pl.col("case_id").map_elements(site_of, return_dtype=pl.String).alias("site")
    )


def assemble(
    labels: pl.DataFrame,
    features_dir: Path,
    out_dir: Path,
    site_names: list[str] | None = None,
) -> AssembleResult:
    """Copy matched feature files into site folders and write their labels.

    Args:
        labels: normalised labels with ``case_id, slide_id, label``.
        features_dir: folder of ``<slide_id>.h5`` files, typically a TRIDENT output folder.
        out_dir: destination; with one site the folder itself, otherwise one subfolder per site.
        site_names: pseudo-site names; ``None`` or one name keeps the cohort together.
    """
    present = {path.stem: path for path in features_dir.glob("*.h5")}
    labelled = set(labels["slide_id"].to_list())
    missing = sorted(labelled - present.keys())
    unlabelled = sorted(present.keys() - labelled)
    matched = labels.filter(pl.col("slide_id").is_in(sorted(labelled & present.keys())))

    if site_names and len(site_names) > 1:
        matched = assign_sites(matched, len(site_names), site_names)
        site_dirs = [out_dir / name for name in site_names]
    else:
        matched = matched.with_columns(pl.lit("site").alias("site"))
        site_dirs = [out_dir]
        site_names = ["site"]

    for name, site_dir in zip(site_names, site_dirs, strict=True):
        site_labels = matched.filter(pl.col("site") == name).drop("site")
        for slide_id in site_labels["slide_id"].to_list():
            copy_as_float32(present[slide_id], site_dir / "features" / f"{slide_id}.h5")
        write_labels(site_labels, site_dir / "labels.csv")

    reports = [validate_folder(site_dir) for site_dir in site_dirs]
    return AssembleResult(
        site_dirs=site_dirs,
        matched=matched.height,
        missing_features=missing,
        unlabelled_features=unlabelled,
        reports=reports,
    )
