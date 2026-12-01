from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from v6_aaimcoc.data import check_feature_files, manifest_from_frame, sampling_weights, split_cases
from v6_aaimcoc.model import ClamSB
from v6_aaimcoc.train import binary_auc, evaluate, train_epoch

LABEL_MAP = {"HRP": 0, "HRD": 1}


def test_manifest_rejects_unknown_label(site: tuple[Path, pd.DataFrame]) -> None:
    folder, frame = site
    bad = frame.copy()
    bad.loc[0, "label"] = "maybe"
    with pytest.raises(ValueError, match="unknown labels"):
        manifest_from_frame(bad, LABEL_MAP, folder / "features")


def test_manifest_without_label_column_is_allowed_for_prediction(
    site: tuple[Path, pd.DataFrame],
) -> None:
    folder, frame = site
    label_map = {"HRP": 0, "HRD": 1}
    with pytest.raises(ValueError, match="missing columns"):
        manifest_from_frame(frame.drop(columns=["label"]), label_map, folder / "features")
    slides = manifest_from_frame(
        frame.drop(columns=["label"]), label_map, folder / "features", require_labels=False
    )
    assert len(slides) == len(frame) and all(slide.label is None for slide in slides)
    with pytest.raises(ValueError, match="has no label"):
        sampling_weights(slides, 2)


def test_manifest_reports_missing_files(site: tuple[Path, pd.DataFrame]) -> None:
    folder, frame = site
    (folder / "features" / f"{frame.slide_id[0]}.h5").unlink()
    with pytest.raises(ValueError, match="no feature file"):
        manifest_from_frame(frame, LABEL_MAP, folder / "features")


def test_split_is_patient_level_and_stable(site: tuple[Path, pd.DataFrame]) -> None:
    folder, frame = site
    slides = manifest_from_frame(frame, LABEL_MAP, folder / "features")
    train, val = split_cases(slides, 0.25, seed=5)
    assert {s.case_id for s in train}.isdisjoint({s.case_id for s in val})
    assert len(val) == 6
    again_train, again_val = split_cases(slides, 0.25, seed=5)
    assert [s.slide_id for s in again_val] == [s.slide_id for s in val]
    assert [s.slide_id for s in again_train] == [s.slide_id for s in train]


def test_check_feature_files_detects_width_mismatch(site: tuple[Path, pd.DataFrame]) -> None:
    folder, frame = site
    slides = manifest_from_frame(frame, LABEL_MAP, folder / "features")
    check = check_feature_files(slides, expected_dim=24)
    assert check.dim == 24 and check.encoders == ("synthetic",)
    with pytest.raises(ValueError, match="does not match"):
        check_feature_files(slides, expected_dim=1536)


def test_binary_auc_handles_ties_and_missing_class() -> None:
    assert binary_auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == 1.0
    assert binary_auc(np.array([0.5, 0.5]), np.array([1, 0])) == 0.5
    assert binary_auc(np.array([0.5, 0.6]), np.array([1, 1])) is None


def test_training_improves_auc(big_site: tuple[Path, pd.DataFrame]) -> None:
    folder, frame = big_site
    slides = manifest_from_frame(frame, LABEL_MAP, folder / "features")
    train, val = split_cases(slides, 0.3, seed=1)
    torch.manual_seed(0)
    model = ClamSB(embed_dim=24, n_classes=2, k_sample=4, dropout=0.25)
    before = evaluate(model, val)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(0)
    for _ in range(10):
        train_epoch(model, train, optimizer, bag_weight=0.7, generator=generator)
    after = evaluate(model, val)
    assert after.auc is not None and after.auc >= 0.9, (before, after)
    assert after.loss < before.loss
