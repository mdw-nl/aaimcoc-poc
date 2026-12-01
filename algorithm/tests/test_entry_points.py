"""The vantage6 entry points read the node's folder database from the environment."""

from pathlib import Path

import h5py
import pandas as pd
import pytest

from v6_aaimcoc import DEFAULT_LABEL_MAP, evaluate, partial, predict_partial
from v6_aaimcoc.config import NodeSettings
from v6_aaimcoc.model import ClamSB
from v6_aaimcoc.serialize import state_dict_to_str


def _state(folder: Path) -> str:
    first = next((folder / "features").glob("*.h5"))
    with h5py.File(first, "r") as handle:
        dim = int(handle["features"].shape[1])
    n_classes = len(set(DEFAULT_LABEL_MAP.values()))
    return state_dict_to_str(ClamSB(dim, n_classes, 0.25, 8).state_dict())


def test_settings_read_the_database_uri(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AAIMCOC_DATABASE_URI", str(tmp_path))
    settings = NodeSettings()
    assert settings.data_dir == tmp_path
    assert settings.labels_path == tmp_path / "labels.csv"
    assert settings.features_dir == tmp_path / "features"


def test_settings_default_mount_point(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AAIMCOC_DATABASE_URI", raising=False)
    assert NodeSettings().data_dir == Path("/mnt/aaimcoc")


def test_partial_and_evaluate_read_the_folder(
    monkeypatch: pytest.MonkeyPatch, site: tuple[Path, pd.DataFrame]
) -> None:
    folder, frame = site
    monkeypatch.setenv("AAIMCOC_DATABASE_URI", str(folder))
    result = partial(_state(folder), site="alpha", min_val_slides=1)
    assert result["n_slides"] == len(frame)
    assert result["train_loss"] is not None
    metrics = evaluate(_state(folder), site="alpha", min_val_slides=1)
    assert metrics["n_slides"] == len(frame)
    assert metrics["val"] is not None
    predictions = predict_partial(_state(folder), site="alpha")
    assert len(predictions["slides"]) == len(frame)


def test_missing_labels_file_names_the_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, site: tuple[Path, pd.DataFrame]
) -> None:
    folder, _ = site
    monkeypatch.setenv("AAIMCOC_DATABASE_URI", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="labels.csv"):
        partial(_state(folder), site="alpha")
