from pathlib import Path

import polars as pl
import pytest

from aaimcoc_pipeline.labels import (
    load_labels,
    normalise_labels,
    read_contract_labels,
    read_raw_labels,
    strip_slide_extension,
    write_labels,
)


def test_read_raw_labels_drops_padding_rows_and_sniffs_semicolon(mskcc_style_labels: Path) -> None:
    raw = read_raw_labels(mskcc_style_labels)
    assert raw.columns == ["Patient ID", "Slide ID", "HRD status"]
    assert raw.height == 3


def test_load_labels_maps_columns_and_strips_extension(mskcc_style_labels: Path) -> None:
    labels = load_labels(mskcc_style_labels, "Patient ID", "Slide ID", "HRD status")
    assert labels.columns == ["case_id", "slide_id", "label"]
    assert labels["slide_id"].to_list() == ["689141", "613631", "548343"]
    assert labels["label"].to_list() == ["HRP", "HRP", "HRD"]


def test_strip_slide_extension_is_case_insensitive_and_idempotent() -> None:
    assert strip_slide_extension("abc.SVS") == "abc"
    assert strip_slide_extension("abc") == "abc"
    assert strip_slide_extension("abc.h5") == "abc"


def test_normalise_rejects_duplicate_slides() -> None:
    raw = pl.DataFrame({"c": ["1", "2"], "s": ["x.svs", "x"], "l": ["a", "b"]})
    with pytest.raises(ValueError, match="duplicate"):
        normalise_labels(raw, "c", "s", "l")


def test_normalise_rejects_missing_column() -> None:
    raw = pl.DataFrame({"c": ["1"], "s": ["x"], "l": ["a"]})
    with pytest.raises(KeyError):
        normalise_labels(raw, "case", "s", "l")


def test_contract_roundtrip(tmp_path: Path) -> None:
    frame = pl.DataFrame({"case_id": ["p1"], "slide_id": ["s1"], "label": ["HRD"]})
    write_labels(frame, tmp_path / "labels.csv")
    assert read_contract_labels(tmp_path / "labels.csv").equals(frame)
