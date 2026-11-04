"""Run TRIDENT over a folder of slides.

TRIDENT lives in its own checkout and virtual environment because it caps Python at 3.12 and
pulls in a large, loosely pinned model stack. This module only builds the command line and runs
it; every TRIDENT flag that matters for the study is a field of :class:`ExtractConfig`.
"""

import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from aaimcoc_pipeline.assemble import features_dir_for


class TridentSettings(BaseSettings):
    """Where the TRIDENT checkout and its interpreter live, from the environment."""

    model_config = SettingsConfigDict(env_prefix="AAIMCOC_")

    trident_dir: Path = Path(__file__).resolve().parents[3] / "TRIDENT"
    trident_python: Path = Path(__file__).resolve().parents[2] / ".trident-venv" / "bin" / "python"


@dataclass(frozen=True)
class ExtractConfig:
    """Study-level TRIDENT parameters; identical at every site."""

    wsi_dir: Path
    job_dir: Path
    encoder: str = "uni_v2"
    mag: float = 20.0
    patch_size: int = 256
    segmenter: str = "hest"
    gpus: tuple[int, ...] = (0,)
    batch_size: int = 64
    max_workers: int | None = None
    reader_type: str | None = None
    mpp: float | None = None
    slide_list: Path | None = None
    reuse_contours_from: Path | None = None
    extra_args: tuple[str, ...] = field(default_factory=tuple)


def build_command(config: ExtractConfig, settings: TridentSettings) -> list[str]:
    """Translate an :class:`ExtractConfig` into TRIDENT's batch command line."""
    script = settings.trident_dir / "run_batch_of_slides.py"
    command = [
        str(settings.trident_python),
        str(script),
        "--task",
        "all",
        "--wsi_dir",
        str(config.wsi_dir),
        "--job_dir",
        str(config.job_dir),
        "--patch_encoder",
        config.encoder,
        "--mag",
        f"{config.mag:g}",
        "--patch_size",
        str(config.patch_size),
        "--segmenter",
        config.segmenter,
        "--gpus",
        *[str(gpu) for gpu in config.gpus],
        "--batch_size",
        str(config.batch_size),
        "--skip_errors",
    ]
    if config.max_workers is not None:
        command += ["--max_workers", str(config.max_workers)]
    if config.reader_type:
        command += ["--reader_type", config.reader_type]
    if config.slide_list:
        command += ["--custom_list_of_wsis", str(config.slide_list)]
    command += list(config.extra_args)
    return command


def reuse_contours(config: ExtractConfig) -> int:
    """Copy existing tissue contours into the job dir so TRIDENT skips segmentation."""
    if config.reuse_contours_from is None:
        return 0
    source = config.reuse_contours_from
    target = config.job_dir / "contours_geojson"
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for path in source.glob("*.geojson"):
        destination = target / path.name
        if not destination.exists():
            shutil.copy2(path, destination)
            copied += 1
    return copied


def run(config: ExtractConfig, settings: TridentSettings | None = None) -> Path:
    """Run TRIDENT and return the folder holding the per-slide feature files.

    Raises:
        FileNotFoundError: when the checkout or interpreter is missing.
        subprocess.CalledProcessError: when TRIDENT exits non-zero.
    """
    settings = settings or TridentSettings()
    if not settings.trident_python.exists():
        raise FileNotFoundError(
            f"TRIDENT interpreter not found at {settings.trident_python}; "
            "run scripts/setup_trident_env.sh first"
        )
    if not (settings.trident_dir / "run_batch_of_slides.py").exists():
        raise FileNotFoundError(f"TRIDENT checkout not found at {settings.trident_dir}")
    config.job_dir.mkdir(parents=True, exist_ok=True)
    reuse_contours(config)
    subprocess.run(build_command(config, settings), check=True)
    return features_dir_for(config.job_dir, config.encoder, config.mag, config.patch_size)
