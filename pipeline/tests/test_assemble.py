from pathlib import Path

import polars as pl

from aaimcoc_pipeline.assemble import assemble, assign_sites, features_dir_for, format_magnification
from aaimcoc_pipeline.h5io import read_info
from aaimcoc_pipeline.labels import load_labels


def test_assemble_single_site_matches_and_casts(
    mskcc_style_labels: Path, feature_dir: Path, tmp_path: Path
) -> None:
    labels = load_labels(mskcc_style_labels, "Patient ID", "Slide ID", "HRD status")
    out = tmp_path / "node"
    result = assemble(labels, feature_dir, out)
    assert result.matched == 3
    assert result.missing_features == []
    assert result.site_dirs == [out]
    assert all(report.ok for report in result.reports), result.reports[0].summary()
    assert read_info(out / "features" / "548343.h5").dtype == "float32"


def test_assemble_reports_unmatched(
    mskcc_style_labels: Path, feature_dir: Path, tmp_path: Path
) -> None:
    labels = load_labels(mskcc_style_labels, "Patient ID", "Slide ID", "HRD status")
    (feature_dir / "613631.h5").unlink()
    result = assemble(labels, feature_dir, tmp_path / "node")
    assert result.missing_features == ["613631"]
    assert result.matched == 2


def test_split_keeps_cases_together() -> None:
    labels = pl.DataFrame(
        {
            "case_id": ["p1", "p1", "p2", "p3", "p3", "p4"],
            "slide_id": [f"s{i}" for i in range(6)],
            "label": ["HRD"] * 6,
        }
    )
    assigned = assign_sites(labels, 2, ["alpha", "beta"])
    per_case = assigned.group_by("case_id").agg(pl.col("site").n_unique().alias("n"))
    assert per_case["n"].max() == 1
    again = assign_sites(labels, 2, ["alpha", "beta"])
    assert assigned.equals(again)


def test_features_dir_naming(tmp_path: Path) -> None:
    assert format_magnification(5) == "5"
    assert format_magnification(2.5) == "2.5"
    assert features_dir_for(tmp_path, "resnet50", 5.0, 256) == (
        tmp_path / "5x_256px_0px_overlap" / "features_resnet50"
    )
    legacy = tmp_path / "20.0x_256px_0px_overlap"
    legacy.mkdir()
    assert features_dir_for(tmp_path, "uni_v2", 20.0, 256) == legacy / "features_uni_v2"
