"""Turn a folder of slides plus a labels file into a validated node data folder, in one go.

This is the entry point of the encoder image. Every step is idempotent so a cancelled or
crashed run resumes from where it stopped: TRIDENT skips slides whose outputs exist, the
assembler overwrites, and the validator only reads. Progress is mirrored into a JSON file that
a user interface can poll.
"""

import hashlib
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from pydantic_settings import BaseSettings, SettingsConfigDict

from aaimcoc_pipeline import extract
from aaimcoc_pipeline.assemble import assemble, features_dir_for, format_magnification
from aaimcoc_pipeline.h5io import read_info
from aaimcoc_pipeline.labels import load_labels, read_contract_labels
from aaimcoc_pipeline.validate import ValidationReport, validate_folder

PROGRESS_SCHEMA = 1
TOOL_NAME = "aaimcoc-encoder"
WSI_EXTENSIONS = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".bif", ".vms", ".vmu")
GATED_ENCODERS = {"uni_v2": ("MahmoodLab/UNI2-h", "pytorch_model.bin")}
STANDIN_MARKER = ".synthetic"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_PREFLIGHT = 2


class PreflightError(Exception):
    """A condition the site must fix before a run can start."""


class PrepareSettings(BaseSettings):
    """Everything the encoder run needs, from ``AAIMCOC_PREPARE_*`` or command-line flags.

    Paths default to the mount points of the encoder image.
    """

    model_config = SettingsConfigDict(env_prefix="AAIMCOC_PREPARE_", extra="ignore")

    wsi_dir: Path = Path("/slides")
    labels: Path = Path("/inputs/labels.csv")
    slides_csv: Path | None = None
    out: Path = Path("/out")
    state_dir: Path = Path("/tool")
    job_dir: Path = Path("/job")
    wsi_cache: Path | None = Path("/cache")
    cache_batch_size: int = 8
    encoder: str = "uni_v2"
    mag: float = 20.0
    patch_size: int = 256
    segmenter: str = "hest"
    remove_penmarks: bool = True
    seg_conf_thresh: float | None = None
    batch_size: str = "auto"
    max_workers: int | None = None
    reader_type: str | None = None
    default_mpp: float | None = None
    case_col: str = "case_id"
    slide_col: str = "slide_id"
    label_col: str = "label"
    expected_labels: str = "HRP,HRD"
    weights_file: Path = Path("/tool/weights/uni_v2/pytorch_model.bin")
    gpus: str = "0"
    allow_cpu: bool = False
    search_nested: bool = False
    prune_standin: bool = True
    progress_interval_s: float = 5.0

    @property
    def gpu_ids(self) -> tuple[int, ...]:
        """GPU indices as integers; ``-1`` means CPU."""
        return tuple(int(part) for part in self.gpus.replace(";", ",").split(",") if part.strip())

    @property
    def expected_label_set(self) -> set[str]:
        """Label values a slide may carry; empty means any value is accepted."""
        return {part.strip() for part in self.expected_labels.split(",") if part.strip()}

    @property
    def log_dir(self) -> Path:
        """Where run logs and TRIDENT summaries are kept for the site."""
        return self.state_dir / "log"

    @property
    def progress_path(self) -> Path:
        """The JSON file a user interface polls."""
        return self.state_dir / "progress.json"

    @property
    def coords_scope(self) -> str:
        """TRIDENT's name for this patching grid, used in folder and state names."""
        return f"{format_magnification(self.mag)}x_{self.patch_size}px_0px_overlap"


@dataclass
class Progress:
    """Mirror of the run state written atomically to ``progress.json``."""

    path: Path
    status: str = "running"
    phase: str = "preflight"
    started_at: str = field(default_factory=lambda: _now())
    slides: dict[str, Any] = field(
        default_factory=lambda: {
            "total": 0,
            "listed": 0,
            "missing_slides": [],
            "segmented": 0,
            "patched": 0,
            "featurised": 0,
            "errors": 0,
            "error_slides": {},
        }
    )
    rate_slides_per_min: float | None = None
    eta_seconds: float | None = None
    validate: dict[str, Any] = field(
        default_factory=lambda: {
            "ok": None,
            "n_slides": None,
            "dim": None,
            "encoders": [],
            "errors": [],
        }
    )
    message: str = ""
    exit_code: int | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict[str, Any]:
        """The JSON document, schema version first."""
        return {
            "schema": PROGRESS_SCHEMA,
            "tool": TOOL_NAME,
            "status": self.status,
            "phase": self.phase,
            "started_at": self.started_at,
            "updated_at": _now(),
            "slides": self.slides,
            "rate_slides_per_min": self.rate_slides_per_min,
            "eta_seconds": self.eta_seconds,
            "validate": self.validate,
            "message": self.message,
            "exit_code": self.exit_code,
        }

    def write(self) -> None:
        """Write the document via a temporary file so readers never see a partial write."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.as_dict(), indent=2))
            os.replace(tmp, self.path)

    def update(self, **changes: Any) -> None:
        """Set fields and write."""
        for key, value in changes.items():
            setattr(self, key, value)
        self.write()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_study_labels(settings: PrepareSettings) -> pl.DataFrame:
    """Read the site's labels file into the contract and reject unexpected label values.

    Raises:
        PreflightError: when the file is missing, a column is missing or a label is unexpected.
    """
    if not settings.labels.is_file():
        raise PreflightError(f"labels file not found: {settings.labels}")
    columns = (settings.case_col, settings.slide_col, settings.label_col)
    try:
        if columns == ("case_id", "slide_id", "label"):
            try:
                frame = read_contract_labels(settings.labels)
            except (KeyError, ValueError):
                frame = load_labels(settings.labels, *columns)
        else:
            frame = load_labels(settings.labels, *columns)
    except (KeyError, ValueError) as exc:
        raise PreflightError(f"cannot read {settings.labels}: {exc}") from exc
    expected = settings.expected_label_set
    if expected:
        found = set(frame["label"].to_list())
        unexpected = sorted(found - expected)
        if unexpected:
            raise PreflightError(
                f"labels {unexpected} are not in the expected set {sorted(expected)}; "
                "fix the labels file or set AAIMCOC_PREPARE_EXPECTED_LABELS"
            )
    return frame


def find_slides(wsi_dir: Path, slide_ids: list[str], search_nested: bool) -> dict[str, Path]:
    """Map each slide id to its file under ``wsi_dir`` by file stem, ignoring extension."""
    if not wsi_dir.is_dir():
        raise PreflightError(f"slides folder not found: {wsi_dir}")
    candidates = wsi_dir.rglob("*") if search_nested else wsi_dir.glob("*")
    by_stem: dict[str, Path] = {}
    for path in sorted(candidates):
        if path.is_file() and path.suffix.lower() in WSI_EXTENSIONS and path.stem not in by_stem:
            by_stem[path.stem] = path
    return {slide_id: by_stem[slide_id] for slide_id in slide_ids if slide_id in by_stem}


def write_slide_list(
    path: Path, slides: dict[str, Path], wsi_dir: Path, default_mpp: float | None
) -> Path:
    """Write TRIDENT's ``--custom_list_of_wsis`` CSV with relative paths and an optional mpp."""
    rows = {"wsi": [str(p.relative_to(wsi_dir)) for p in slides.values()]}
    if default_mpp is not None:
        rows["mpp"] = [default_mpp] * len(slides)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(path)
    return path


def job_dir_for(settings: PrepareSettings) -> Path:
    """A job dir keyed by the segmentation settings, since they decide the contours."""
    key = f"{settings.segmenter}|{settings.remove_penmarks}|{settings.seg_conf_thresh}"
    return settings.job_dir / hashlib.sha1(key.encode()).hexdigest()[:8]


@dataclass(frozen=True)
class ReconcileResult:
    """What a pre-run clean-up removed from the job dir."""

    locks_removed: int
    corrupt_features_removed: list[str]


def reconcile(job_dir: Path, features_dir: Path) -> ReconcileResult:
    """Remove every lock file (no other run owns this job dir) and every unreadable h5."""
    locks = 0
    for lock in job_dir.rglob("*.lock"):
        lock.unlink(missing_ok=True)
        locks += 1
    corrupt: list[str] = []
    if features_dir.is_dir():
        for h5 in features_dir.glob("*.h5"):
            try:
                info = read_info(h5)
                if info.n_patches == 0:
                    raise ValueError("no patches")
            except (OSError, ValueError):
                h5.unlink(missing_ok=True)
                corrupt.append(h5.stem)
    return ReconcileResult(locks_removed=locks, corrupt_features_removed=sorted(corrupt))


def cached_snapshot_file(hub_cache: Path, repo_id: str, filename: str) -> Path | None:
    """The file inside the Hugging Face hub cache for ``repo_id``, if a snapshot holds it."""
    repo_dir = hub_cache / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not repo_dir.is_dir():
        return None
    for candidate in sorted(repo_dir.glob(f"*/{filename}")):
        if candidate.is_file():
            return candidate
    return None


def resolve_weights(
    settings: PrepareSettings,
    env: dict[str, str],
    download: Callable[[str, str, str], Path] | None = None,
) -> Path | None:
    """Find the encoder weights: a dropped-in file, the hub cache, or a one-off token download.

    Returns ``None`` for encoders whose weights are baked into the image.

    Raises:
        PreflightError: when a gated encoder has no weights and no token.
    """
    if settings.encoder not in GATED_ENCODERS:
        return None
    repo_id, filename = GATED_ENCODERS[settings.encoder]
    if settings.weights_file.is_file():
        return settings.weights_file
    hub_cache = Path(env.get("HF_HUB_CACHE") or Path(env.get("HF_HOME", "/hf")) / "hub")
    cached = cached_snapshot_file(hub_cache, repo_id, filename)
    if cached is not None:
        return cached
    token = env.get("HF_TOKEN", "").strip()
    if token:
        download = download or _hub_download
        try:
            return download(repo_id, filename, token)
        except Exception as exc:
            raise PreflightError(
                f"downloading {repo_id}/{filename} with the given token failed: {exc}. "
                f"Request access at https://huggingface.co/{repo_id} with the same account."
            ) from exc
    raise PreflightError(
        f"no weights for {settings.encoder}: put {filename} at {settings.weights_file}, or "
        f"request access at https://huggingface.co/{repo_id} and pass HF_TOKEN once; the "
        "download is cached for later runs."
    )


def _hub_download(repo_id: str, filename: str, token: str) -> Path:
    from huggingface_hub import (  # ty: ignore[unresolved-import] — only in the encoder env
        hf_hub_download,
    )

    return Path(hf_hub_download(repo_id=repo_id, filename=filename, token=token))


@dataclass(frozen=True)
class GpuInfo:
    """What torch sees on this machine."""

    available: bool
    names: tuple[str, ...] = ()
    vram_gb: float | None = None


def probe_gpu() -> GpuInfo:
    """Query torch for CUDA devices; importing torch is slow, so this runs once."""
    try:
        import torch
    except ImportError:
        return GpuInfo(available=False)
    if not torch.cuda.is_available():
        return GpuInfo(available=False)
    names = tuple(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    return GpuInfo(available=True, names=names, vram_gb=round(vram, 1))


def auto_batch_size(vram_gb: float | None) -> int:
    """Batch size from VRAM: 256 at 16 GB or more, 128 at 12 GB or more, else 64."""
    if vram_gb is None:
        return 64
    if vram_gb >= 16:
        return 256
    if vram_gb >= 12:
        return 128
    return 64


def resolve_batch_size(settings: PrepareSettings, gpu: GpuInfo) -> int:
    """The explicit batch size, or one derived from VRAM when set to ``auto``."""
    if settings.batch_size.strip().lower() == "auto":
        return auto_batch_size(gpu.vram_gb if gpu.available else None)
    return int(settings.batch_size)


def _task_done(task: dict[str, Any] | None) -> bool:
    if not isinstance(task, dict):
        return False
    status = task.get("status")
    return status == "completed" or (status == "skipped" and task.get("reason") != "locked")


def aggregate_states(job_dir: Path, encoder: str, scope: str) -> dict[str, Any]:
    """Count slides per stage from TRIDENT's ``wsi_states/*.json``."""
    counts = {"segmented": 0, "patched": 0, "featurised": 0, "errors": 0, "error_slides": {}}
    states_dir = job_dir / "wsi_states"
    if not states_dir.is_dir():
        return counts
    for state_file in states_dir.glob("*.json"):
        try:
            state = json.loads(state_file.read_text())
        except (OSError, ValueError):
            continue
        name = (state.get("slide") or {}).get("name") or state_file.stem
        tasks = state.get("tasks") or {}
        if _task_done(tasks.get("segmentation")):
            counts["segmented"] += 1
        if _task_done(tasks.get(f"coords:{scope}")):
            counts["patched"] += 1
        if _task_done(tasks.get(f"patch_features:{encoder}:{scope}")):
            counts["featurised"] += 1
        failed = [t for t in tasks.values() if isinstance(t, dict) and t.get("status") == "error"]
        last_error = (state.get("resume") or {}).get("last_error") or {}
        if failed or last_error:
            counts["errors"] += 1
            message = last_error.get("error") or last_error.get("message") or "error"
            counts["error_slides"][name] = str(message)[:300]
    return counts


class ProgressReporter:
    """Background thread that folds TRIDENT's state files into ``progress.json``."""

    def __init__(
        self, progress: Progress, job_dir: Path, settings: PrepareSettings, done_before: int
    ) -> None:
        """Remember what was already featurised so the rate only counts this run's work."""
        self.progress = progress
        self.job_dir = job_dir
        self.settings = settings
        self.done_before = done_before
        self.started = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def tick(self) -> None:
        """Aggregate once and write."""
        counts = aggregate_states(self.job_dir, self.settings.encoder, self.settings.coords_scope)
        total = self.progress.slides["listed"]
        self.progress.slides.update(counts)
        elapsed_min = (time.monotonic() - self.started) / 60
        done_now = counts["featurised"] - self.done_before
        if done_now > 0 and elapsed_min > 0:
            rate = done_now / elapsed_min
            remaining = max(total - counts["featurised"] - counts["errors"], 0)
            self.progress.rate_slides_per_min = round(rate, 2)
            self.progress.eta_seconds = round(remaining / rate * 60)
        self.progress.write()

    def _loop(self) -> None:
        while not self._stop.wait(self.settings.progress_interval_s):
            self.tick()

    def __enter__(self) -> "ProgressReporter":
        """Start the thread."""
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the thread and write a final aggregate."""
        self._stop.set()
        self._thread.join(timeout=self.settings.progress_interval_s + 5)
        self.tick()


def prune_standin(out: Path) -> bool:
    """Remove a stand-in folder (marked ``.synthetic``) before real data is written."""
    marker = out / STANDIN_MARKER
    if not marker.exists():
        return False
    shutil.rmtree(out / "features", ignore_errors=True)
    (out / "labels.csv").unlink(missing_ok=True)
    marker.unlink()
    return True


def copy_trident_logs(job_dir: Path, log_dir: Path) -> list[Path]:
    """Copy TRIDENT's summary and per-task logs next to the run log."""
    log_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for source in [job_dir / "summary.md", *job_dir.rglob("_logs_*.txt")]:
        if source.is_file():
            target = log_dir / source.relative_to(job_dir).as_posix().replace("/", "__")
            shutil.copy2(source, target)
            copied.append(target)
    return copied


def validate_report_dict(report: ValidationReport) -> dict[str, Any]:
    """The validator's outcome as the ``validate`` block of the progress document."""
    return {
        "ok": report.ok,
        "n_slides": report.n_slides,
        "dim": report.dim,
        "encoders": sorted(report.encoders),
        "errors": [*report.errors, *[f"missing feature file: {s}" for s in report.missing_files]],
    }


def default_runner(settings: PrepareSettings, log_path: Path, cancel: threading.Event) -> Callable:
    """The real TRIDENT runner, bound to the run log and the cancel flag."""

    def runner(config: extract.ExtractConfig) -> int:
        return extract.run(config, log_path=log_path, cancel=cancel)

    return runner


def run_prepare(
    settings: PrepareSettings,
    runner: Callable[[extract.ExtractConfig], int] | None = None,
    env: dict[str, str] | None = None,
    gpu: GpuInfo | None = None,
    download: Callable[[str, str, str], Path] | None = None,
) -> int:
    """Run preflight, extraction, assembly and validation; return the process exit code."""
    env = dict(os.environ if env is None else env)
    cancel = threading.Event()
    progress = Progress(path=settings.progress_path)
    log_path = settings.log_dir / "prepare.log"
    runner = runner or default_runner(settings, log_path, cancel)
    try:
        return _run_prepare(settings, runner, env, gpu, download, progress, cancel)
    except PreflightError as exc:
        progress.update(status="failed", message=str(exc), exit_code=EXIT_PREFLIGHT)
        print(f"preflight failed: {exc}")
        return EXIT_PREFLIGHT
    except Exception as exc:
        progress.update(status="failed", message=f"{type(exc).__name__}: {exc}", exit_code=1)
        raise


def _run_prepare(
    settings: PrepareSettings,
    runner: Callable[[extract.ExtractConfig], int],
    env: dict[str, str],
    gpu: GpuInfo | None,
    download: Callable[[str, str, str], Path] | None,
    progress: Progress,
    cancel: threading.Event,
) -> int:
    progress.update(phase="preflight", message="checking labels, weights and hardware")
    labels = load_study_labels(settings)
    slide_ids = labels["slide_id"].to_list()
    progress.slides["total"] = len(slide_ids)

    gpu = gpu if gpu is not None else probe_gpu()
    gpus = settings.gpu_ids
    if not gpu.available:
        if not settings.allow_cpu:
            raise PreflightError(
                "no CUDA GPU visible inside the container; install the NVIDIA driver and run "
                "with --gpus all, or set AAIMCOC_PREPARE_ALLOW_CPU=1 for a slow CPU run"
            )
        gpus = (-1,)
    remove_penmarks = settings.remove_penmarks
    if gpus == (-1,) and remove_penmarks:
        print("CPU run: pen-mark removal is skipped (TRIDENT's artifact remover needs CUDA)")
        remove_penmarks = False
    weights = resolve_weights(settings, env, download)

    slides = find_slides(settings.wsi_dir, slide_ids, settings.search_nested)
    missing = sorted(set(slide_ids) - slides.keys())
    progress.slides["listed"] = len(slides)
    progress.slides["missing_slides"] = missing
    if not slides:
        raise PreflightError(
            f"none of the {len(slide_ids)} labelled slides was found in {settings.wsi_dir}; "
            "slide ids must match the file names without extension"
        )
    if missing:
        print(f"{len(missing)} labelled slides have no file in {settings.wsi_dir}: {missing[:10]}")

    job_dir = job_dir_for(settings)
    job_dir.mkdir(parents=True, exist_ok=True)
    features_dir = features_dir_for(job_dir, settings.encoder, settings.mag, settings.patch_size)
    cleaned = reconcile(job_dir, features_dir)
    if cleaned.locks_removed or cleaned.corrupt_features_removed:
        print(
            f"reconciled job dir: {cleaned.locks_removed} locks removed, "
            f"{len(cleaned.corrupt_features_removed)} unreadable feature files removed"
        )
    slide_list = write_slide_list(
        job_dir / "slide_list.csv", slides, settings.wsi_dir, settings.default_mpp
    )
    config = extract.ExtractConfig(
        wsi_dir=settings.wsi_dir,
        job_dir=job_dir,
        encoder=settings.encoder,
        mag=settings.mag,
        patch_size=settings.patch_size,
        segmenter=settings.segmenter,
        gpus=gpus,
        batch_size=resolve_batch_size(settings, gpu),
        max_workers=settings.max_workers,
        reader_type=settings.reader_type,
        slide_list=slide_list,
        wsi_cache=settings.wsi_cache,
        cache_batch_size=settings.cache_batch_size if settings.wsi_cache else None,
        remove_penmarks=remove_penmarks,
        seg_conf_thresh=settings.seg_conf_thresh,
        patch_encoder_ckpt_path=weights,
        search_nested=settings.search_nested,
    )

    progress.update(phase="extract", message=f"running TRIDENT on {len(slides)} slides")
    before = aggregate_states(job_dir, settings.encoder, settings.coords_scope)["featurised"]
    with ProgressReporter(progress, job_dir, settings, before):
        code = runner(config)
    copy_trident_logs(job_dir, settings.log_dir)
    if code == extract.CANCELLED_EXIT_CODE or cancel.is_set():
        progress.update(status="cancelled", message="cancelled; re-run to resume", exit_code=code)
        return extract.CANCELLED_EXIT_CODE
    if code != 0:
        progress.update(status="failed", message=f"TRIDENT exited with code {code}", exit_code=1)
        return EXIT_FAILED

    progress.update(phase="assemble", message="copying feature files into the node folder")
    if settings.prune_standin and prune_standin(settings.out):
        print(f"removed stand-in data from {settings.out}")
    result = assemble(labels, features_dir, settings.out)
    if result.missing_features:
        print(
            f"{len(result.missing_features)} labelled slides have no features: "
            f"{result.missing_features[:10]}"
        )

    progress.update(phase="validate", message="validating the node folder")
    report = validate_folder(settings.out)
    print(report.summary())
    progress.validate = validate_report_dict(report)
    progress.validate["errors"] += [
        f"labelled slide without features: {slide_id}" for slide_id in result.missing_features
    ]
    ok = report.ok and not result.missing_features
    progress.update(
        status="done" if ok else "failed",
        message="node folder ready" if ok else "node folder incomplete; see validate.errors",
        exit_code=EXIT_OK if ok else EXIT_FAILED,
    )
    return EXIT_OK if ok else EXIT_FAILED
