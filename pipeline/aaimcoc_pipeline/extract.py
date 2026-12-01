"""Run TRIDENT over a folder of slides.

TRIDENT lives in its own checkout and virtual environment because it caps Python at 3.12 and
pulls in a large, loosely pinned model stack. This module only builds the command line and runs
it; every TRIDENT flag that matters for the study is a field of :class:`ExtractConfig`.
"""

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO

from pydantic_settings import BaseSettings, SettingsConfigDict

from aaimcoc_pipeline.assemble import features_dir_for

KILL_GRACE_SECONDS = 20.0
CANCELLED_EXIT_CODE = 130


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
    slide_list: Path | None = None
    reuse_contours_from: Path | None = None
    task: str = "all"
    wsi_cache: Path | None = None
    cache_batch_size: int | None = None
    remove_penmarks: bool = False
    seg_conf_thresh: float | None = None
    patch_encoder_ckpt_path: Path | None = None
    search_nested: bool = False
    extra_args: tuple[str, ...] = field(default_factory=tuple)


def build_command(config: ExtractConfig, settings: TridentSettings) -> list[str]:
    """Translate an :class:`ExtractConfig` into TRIDENT's batch command line."""
    script = settings.trident_dir / "run_batch_of_slides.py"
    command = [
        str(settings.trident_python),
        str(script),
        "--task",
        config.task,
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
    if config.wsi_cache:
        command += ["--wsi_cache", str(config.wsi_cache)]
        if config.cache_batch_size is not None:
            command += ["--cache_batch_size", str(config.cache_batch_size)]
    if config.remove_penmarks:
        command.append("--remove_penmarks")
    if config.seg_conf_thresh is not None:
        command += ["--seg_conf_thresh", f"{config.seg_conf_thresh:g}"]
    if config.patch_encoder_ckpt_path:
        command += ["--patch_encoder_ckpt_path", str(config.patch_encoder_ckpt_path)]
    if config.search_nested:
        command.append("--search_nested")
    command += list(config.extra_args)
    return command


def reuse_contours(config: ExtractConfig) -> int:
    """Copy existing tissue contours into the job dir so TRIDENT can skip segmentation.

    TRIDENT only honours reused contours when coords and features run as separate tasks, so
    :func:`run` splits the work into ``coords`` then ``feat`` whenever contours are reused.
    """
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


def check_installation(settings: TridentSettings) -> None:
    """Raise ``FileNotFoundError`` when the TRIDENT checkout or interpreter is missing."""
    if not settings.trident_python.exists():
        raise FileNotFoundError(
            f"TRIDENT interpreter not found at {settings.trident_python}; "
            "run scripts/setup_trident_env.sh first"
        )
    if not (settings.trident_dir / "run_batch_of_slides.py").exists():
        raise FileNotFoundError(f"TRIDENT checkout not found at {settings.trident_dir}")


def terminate_process_group(process: subprocess.Popen, grace_seconds: float) -> None:
    """Send SIGTERM to the child's process group, then SIGKILL after ``grace_seconds``."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_seconds
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.2)
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _pump(source: IO[bytes], sinks: list[IO[str]]) -> None:
    for raw in iter(source.readline, b""):
        line = raw.decode("utf-8", errors="replace")
        for sink in sinks:
            sink.write(line)
            sink.flush()


def run_command(
    command: list[str],
    log_path: Path | None = None,
    cancel: threading.Event | None = None,
    env: dict[str, str] | None = None,
) -> int:
    """Run ``command`` in its own process group, teeing its output to stdout and ``log_path``.

    When ``cancel`` is set while the command runs, the whole process group is terminated and
    :data:`CANCELLED_EXIT_CODE` is returned. ``cancel`` is set from the SIGTERM and SIGINT
    handlers installed for the duration of the call.
    """
    cancel = cancel or threading.Event()
    sinks: list[IO[str]] = [sys.stdout]
    log_handle = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("a", encoding="utf-8")
        sinks.append(log_handle)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    previous = {
        signum: signal.signal(signum, lambda *_: cancel.set())
        for signum in (signal.SIGTERM, signal.SIGINT)
    }
    assert process.stdout is not None
    pump = threading.Thread(target=_pump, args=(process.stdout, sinks), daemon=True)
    pump.start()
    try:
        while process.poll() is None:
            if cancel.wait(0.5):
                terminate_process_group(process, KILL_GRACE_SECONDS)
                break
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        pump.join(timeout=5)
        if log_handle is not None:
            log_handle.close()
    return CANCELLED_EXIT_CODE if cancel.is_set() else int(process.returncode)


Runner = Callable[[ExtractConfig], int]


def trident_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for the TRIDENT subprocess: the caller's, with library deprecation noise off.

    TRIDENT's Otsu segmenter triggers one scikit-image ``FutureWarning`` per tissue region,
    which floods a site's console. ``PYTHONWARNINGS`` is left alone when already set.
    """
    env = dict(os.environ if base is None else base)
    env.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
    return env


def run(
    config: ExtractConfig,
    settings: TridentSettings | None = None,
    log_path: Path | None = None,
    cancel: threading.Event | None = None,
) -> int:
    """Run TRIDENT and return its exit code (``0`` on success).

    Reused contours force two passes, ``coords`` then ``feat``, because TRIDENT re-segments
    under ``--task all`` whenever the contour thumbnail is missing.

    Raises:
        FileNotFoundError: when the checkout or interpreter is missing.
    """
    settings = settings or TridentSettings()
    check_installation(settings)
    config.job_dir.mkdir(parents=True, exist_ok=True)
    copied = reuse_contours(config)
    tasks = ["coords", "feat"] if copied or config.reuse_contours_from else [config.task]
    for task in tasks:
        command = build_command(replace(config, task=task), settings)
        code = run_command(command, log_path=log_path, cancel=cancel, env=trident_env())
        if code != 0:
            return code
    return 0


def run_and_locate(config: ExtractConfig, settings: TridentSettings | None = None) -> Path:
    """Run TRIDENT and return the folder holding the per-slide feature files.

    Raises:
        subprocess.CalledProcessError: when TRIDENT exits non-zero.
    """
    code = run(config, settings)
    if code != 0:
        raise subprocess.CalledProcessError(code, "run_batch_of_slides.py")
    return features_dir_for(config.job_dir, config.encoder, config.mag, config.patch_size)
