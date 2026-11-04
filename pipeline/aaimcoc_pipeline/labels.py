"""Normalise a raw labels file into the ``case_id, slide_id, label`` contract.

Real exports arrive as semicolon-separated Excel dumps with Windows line endings, a million empty
padding rows and slide ids that still carry the file extension. This module turns any of that
into the three-column CSV the algorithm reads.
"""

import csv
import io
from pathlib import Path

import polars as pl

LABEL_COLUMNS = ["case_id", "slide_id", "label"]
SLIDE_EXTENSIONS = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".h5", ".pt")


def sniff_delimiter(text: str) -> str:
    """Guess the delimiter from the header line, preferring ';' and ',' over tabs."""
    header = text.splitlines()[0] if text else ""
    try:
        return csv.Sniffer().sniff(header, delimiters=";,\t").delimiter
    except csv.Error:
        return ","


def strip_slide_extension(slide_id: str) -> str:
    """Drop a trailing slide or feature file extension from an id."""
    lowered = slide_id.lower()
    for extension in SLIDE_EXTENSIONS:
        if lowered.endswith(extension):
            return slide_id[: -len(extension)]
    return slide_id


def read_raw_labels(path: Path) -> pl.DataFrame:
    """Read a labels file of unknown delimiter, dropping empty padding rows."""
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    delimiter = sniff_delimiter(text)
    frame = pl.read_csv(
        io.StringIO(text),
        separator=delimiter,
        infer_schema_length=0,
        truncate_ragged_lines=True,
    )
    frame = frame.with_columns(pl.all().str.strip_chars())
    non_empty = pl.any_horizontal([pl.col(column).fill_null("").ne("") for column in frame.columns])
    return frame.filter(non_empty)


def normalise_labels(
    raw: pl.DataFrame,
    case_col: str,
    slide_col: str,
    label_col: str,
) -> pl.DataFrame:
    """Map raw columns onto the contract and clean the ids.

    Raises:
        KeyError: when a requested column is missing from the raw frame.
        ValueError: when a slide id occurs more than once or a label is empty.
    """
    for column in (case_col, slide_col, label_col):
        if column not in raw.columns:
            raise KeyError(f"column {column!r} not in labels file; available: {raw.columns}")
    frame = raw.select(
        pl.col(case_col).alias("case_id"),
        pl.col(slide_col)
        .map_elements(strip_slide_extension, return_dtype=pl.String)
        .alias("slide_id"),
        pl.col(label_col).alias("label"),
    )
    empty_labels = frame.filter(pl.col("label").fill_null("").eq(""))
    if empty_labels.height:
        raise ValueError(f"{empty_labels.height} rows have an empty label")
    duplicates = frame.filter(pl.col("slide_id").is_duplicated())["slide_id"].unique().to_list()
    if duplicates:
        raise ValueError(f"duplicate slide ids: {duplicates[:10]}")
    return frame


def load_labels(path: Path, case_col: str, slide_col: str, label_col: str) -> pl.DataFrame:
    """Read and normalise a raw labels file in one step."""
    return normalise_labels(read_raw_labels(path), case_col, slide_col, label_col)


def write_labels(frame: pl.DataFrame, path: Path) -> None:
    """Write a normalised labels frame as the contract CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.select(LABEL_COLUMNS).write_csv(path)


def read_contract_labels(path: Path) -> pl.DataFrame:
    """Read a labels CSV that already follows the contract, as strings."""
    frame = pl.read_csv(path, infer_schema_length=0)
    missing = [column for column in LABEL_COLUMNS if column not in frame.columns]
    if missing:
        raise KeyError(f"{path}: missing columns {missing}")
    return frame.select(LABEL_COLUMNS)
