from pathlib import Path

import numpy as np

from aaimcoc_pipeline.h5io import read_features, read_info
from aaimcoc_pipeline.labels import read_contract_labels
from aaimcoc_pipeline.synth import SynthConfig, generate, signal_direction
from aaimcoc_pipeline.validate import validate_folder


def test_generate_writes_contract_folders(tmp_path: Path) -> None:
    config = SynthConfig(
        out_dir=tmp_path,
        orgs=("a", "b"),
        slides_per_org=6,
        dim=16,
        min_patches=4,
        max_patches=8,
        seed=3,
    )
    frames = generate(config)
    for org in ("a", "b"):
        labels = read_contract_labels(tmp_path / org / "labels.csv")
        assert labels.height == 6
        assert labels.equals(frames[org])
        assert labels["case_id"].n_unique() == 3
        report = validate_folder(tmp_path / org)
        assert report.ok, report.summary()
        assert report.dim == 16
        assert report.encoders == {"synthetic"}


def test_positive_slides_carry_the_signal(tmp_path: Path) -> None:
    config = SynthConfig(
        out_dir=tmp_path,
        orgs=("a",),
        slides_per_org=40,
        dim=32,
        min_patches=50,
        max_patches=50,
        signal=5.0,
        prevalence=0.5,
        seed=7,
    )
    labels = generate(config)["a"]
    direction = signal_direction(32, config.signal_dims, config.seed)
    projections = {}
    for row in labels.iter_rows(named=True):
        features = read_features(tmp_path / "a" / "features" / f"{row['slide_id']}.h5")
        projections.setdefault(row["label"], []).append(float((features @ direction).max()))
    assert np.mean(projections["HRD"]) > np.mean(projections["HRP"]) + 2.0


def test_validate_reports_missing_and_inconsistent(tmp_path: Path) -> None:
    config = SynthConfig(
        out_dir=tmp_path, orgs=("a",), slides_per_org=4, dim=8, min_patches=4, max_patches=4, seed=1
    )
    generate(config)
    folder = tmp_path / "a"
    victims = sorted((folder / "features").glob("*.h5"))
    victims[0].unlink()
    report = validate_folder(folder)
    assert not report.ok
    assert report.missing_files == [victims[0].stem]
    assert read_info(victims[1]).dim == 8
