"""Check a node data folder against the contract the algorithm expects.

A node folder holds ``labels.csv`` (``case_id, slide_id, label``) and ``features/<slide_id>.h5``.
The same checks run after assembly, from the command line, and inside the integration test.
"""

from dataclasses import dataclass, field
from pathlib import Path

from aaimcoc_pipeline.h5io import FeatureFileInfo, read_info
from aaimcoc_pipeline.labels import read_contract_labels


@dataclass
class ValidationReport:
    """Outcome of validating one node folder."""

    folder: Path
    n_slides: int = 0
    n_cases: int = 0
    dim: int | None = None
    encoders: set[str] = field(default_factory=set)
    labels: dict[str, int] = field(default_factory=dict)
    missing_files: list[str] = field(default_factory=list)
    unlabelled_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when the folder can be used as-is by the algorithm."""
        return not self.errors and not self.missing_files

    def summary(self) -> str:
        """Human-readable multi-line summary."""
        lines = [
            f"{self.folder}: {self.n_slides} slides, {self.n_cases} cases, dim={self.dim}, "
            f"encoders={sorted(self.encoders)}, labels={self.labels}",
        ]
        if self.missing_files:
            lines.append(
                f"  missing feature files ({len(self.missing_files)}): {self.missing_files[:10]}"
            )
        if self.unlabelled_files:
            lines.append(
                f"  feature files without a label ({len(self.unlabelled_files)}): "
                f"{self.unlabelled_files[:10]}"
            )
        lines.extend(f"  error: {error}" for error in self.errors)
        lines.append("  OK" if self.ok else "  NOT OK")
        return "\n".join(lines)


def validate_folder(folder: Path) -> ValidationReport:
    """Validate ``folder/labels.csv`` against ``folder/features/*.h5``."""
    report = ValidationReport(folder=folder)
    labels_path = folder / "labels.csv"
    features_dir = folder / "features"
    if not labels_path.is_file():
        report.errors.append(f"{labels_path} not found")
        return report
    if not features_dir.is_dir():
        report.errors.append(f"{features_dir} not found")
        return report
    try:
        labels = read_contract_labels(labels_path)
    except (KeyError, ValueError) as exc:
        report.errors.append(str(exc))
        return report

    report.n_slides = labels.height
    report.n_cases = labels["case_id"].n_unique()
    report.labels = {
        str(row["label"]): int(row["count"])
        for row in labels["label"].value_counts().sort("label").to_dicts()
    }
    if labels["slide_id"].is_duplicated().any():
        report.errors.append("duplicate slide ids in labels.csv")

    present = {path.stem: path for path in features_dir.glob("*.h5")}
    labelled = set(labels["slide_id"].to_list())
    report.missing_files = sorted(labelled - present.keys())
    report.unlabelled_files = sorted(present.keys() - labelled)

    infos: list[FeatureFileInfo] = []
    for slide_id in sorted(labelled & present.keys()):
        try:
            info = read_info(present[slide_id])
        except (OSError, ValueError) as exc:
            report.errors.append(f"{slide_id}: {exc}")
            continue
        if info.n_patches == 0:
            report.errors.append(f"{slide_id}: zero patches")
        if info.dtype != "float32":
            report.errors.append(f"{slide_id}: dtype {info.dtype}, expected float32")
        infos.append(info)

    dims = {info.dim for info in infos}
    if len(dims) > 1:
        report.errors.append(f"inconsistent feature dims: {sorted(dims)}")
    report.dim = dims.pop() if len(dims) == 1 else None
    report.encoders = {info.encoder or "unknown" for info in infos}
    if len(report.encoders) > 1:
        report.errors.append(f"inconsistent encoders: {sorted(report.encoders)}")
    return report
