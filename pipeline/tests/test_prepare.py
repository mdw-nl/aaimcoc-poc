import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest

from aaimcoc_pipeline import extract
from aaimcoc_pipeline.h5io import write_features
from aaimcoc_pipeline.prepare import (
    GpuInfo,
    PreflightError,
    PrepareSettings,
    ReconcileResult,
    auto_batch_size,
    find_slides,
    job_dir_for,
    load_study_labels,
    reconcile,
    resolve_weights,
    run_prepare,
)

SLIDES = {"s1": "HRD", "s2": "HRP", "s3": "HRD"}


class FakeTridentRunner:
    """Pretends to be TRIDENT: writes contours, states and feature files for listed slides."""

    def __init__(self, dim: int = 16, fail: set[str] | None = None, exit_code: int = 0) -> None:
        self.dim = dim
        self.fail = fail or set()
        self.exit_code = exit_code
        self.calls: list[extract.ExtractConfig] = []

    def __call__(self, config: extract.ExtractConfig) -> int:
        self.calls.append(config)
        assert config.slide_list is not None
        listed = pl.read_csv(config.slide_list)["wsi"].to_list()
        scope = f"{int(config.mag)}x_{config.patch_size}px_0px_overlap"
        features_dir = config.job_dir / scope / f"features_{config.encoder}"
        states_dir = config.job_dir / "wsi_states"
        states_dir.mkdir(parents=True, exist_ok=True)
        (config.job_dir / "contours").mkdir(exist_ok=True)
        (config.job_dir / "_logs_segmentation.txt").write_text("seg ok\n")
        (config.job_dir / "summary.md").write_text("# run\n")
        for rel in listed:
            stem = Path(rel).stem
            (config.job_dir / "contours" / f"{stem}.jpg").write_bytes(b"jpg")
            tasks = {"segmentation": {"status": "completed"}}
            if stem in self.fail:
                tasks[f"coords:{scope}"] = {"status": "error"}
                state = {
                    "slide": {"name": stem},
                    "tasks": tasks,
                    "resume": {"last_error": {"error": "boom"}},
                }
            else:
                tasks[f"coords:{scope}"] = {"status": "completed"}
                tasks[f"patch_features:{config.encoder}:{scope}"] = {"status": "completed"}
                state = {"slide": {"name": stem}, "tasks": tasks}
                target = features_dir / f"{stem}.h5"
                if not target.exists():
                    n = 5 + len(stem)
                    write_features(
                        target,
                        np.random.default_rng(len(stem)).standard_normal((n, self.dim)),
                        np.zeros((n, 2), dtype=np.int64),
                        config.encoder,
                    )
            (states_dir / f"{stem}__abc.json").write_text(json.dumps(state))
        return self.exit_code


@pytest.fixture
def site(tmp_path: Path) -> PrepareSettings:
    wsi_dir = tmp_path / "slides"
    wsi_dir.mkdir()
    for stem in SLIDES:
        (wsi_dir / f"{stem}.svs").write_bytes(b"svs")
    labels = tmp_path / "labels.csv"
    rows = [f"c{i},{stem},{label}" for i, (stem, label) in enumerate(SLIDES.items())]
    labels.write_text("case_id,slide_id,label\n" + "\n".join(rows) + "\n")
    return PrepareSettings(
        wsi_dir=wsi_dir,
        labels=labels,
        out=tmp_path / "out",
        state_dir=tmp_path / "tool",
        job_dir=tmp_path / "job",
        wsi_cache=None,
        encoder="resnet50",
        mag=5,
        segmenter="otsu",
        allow_cpu=True,
        progress_interval_s=0.05,
    )


NO_GPU = GpuInfo(available=False)


def read_progress(settings: PrepareSettings) -> dict:
    return json.loads(settings.progress_path.read_text())


def test_full_run_writes_validated_folder(site: PrepareSettings) -> None:
    runner = FakeTridentRunner()
    assert run_prepare(site, runner=runner, env={}, gpu=NO_GPU) == 0
    assert (site.out / "labels.csv").is_file()
    assert sorted(p.stem for p in (site.out / "features").glob("*.h5")) == sorted(SLIDES)
    progress = read_progress(site)
    assert progress["status"] == "done" and progress["phase"] == "validate"
    assert progress["slides"]["featurised"] == 3 and progress["slides"]["listed"] == 3
    assert progress["validate"]["ok"] is True and progress["validate"]["dim"] == 16
    assert progress["exit_code"] == 0
    assert not list(site.state_dir.glob("*.tmp"))
    assert (site.log_dir / "summary.md").is_file()
    assert (site.log_dir / "_logs_segmentation.txt").is_file()
    config = runner.calls[0]
    assert config.gpus == (-1,) and config.batch_size == 64
    assert config.remove_penmarks is False


def test_gpu_run_keeps_penmark_removal_and_auto_batch(site: PrepareSettings) -> None:
    runner = FakeTridentRunner()
    gpu = GpuInfo(available=True, names=("fake",), vram_gb=24.0)
    assert run_prepare(site, runner=runner, env={}, gpu=gpu) == 0
    config = runner.calls[0]
    assert config.gpus == (0,) and config.batch_size == 256
    assert config.remove_penmarks is True
    assert config.slide_list == job_dir_for(site) / "slide_list.csv"


def test_cpu_refused_without_allow_cpu(site: PrepareSettings) -> None:
    settings = site.model_copy(update={"allow_cpu": False})
    assert run_prepare(settings, runner=FakeTridentRunner(), env={}, gpu=NO_GPU) == 2
    assert read_progress(settings)["status"] == "failed"
    assert "CUDA" in read_progress(settings)["message"]


def test_unexpected_label_is_rejected(site: PrepareSettings) -> None:
    site.labels.write_text("case_id,slide_id,label\nc1,s1,HRD\nc2,s2,maybe\n")
    with pytest.raises(PreflightError, match="maybe"):
        load_study_labels(site)
    assert run_prepare(site, runner=FakeTridentRunner(), env={}, gpu=NO_GPU) == 2


def test_raw_label_columns_are_normalised(site: PrepareSettings) -> None:
    site.labels.write_text("Patient ID;Slide ID;HRD status\r\np1;s1.svs;HRD\r\np2;s2.svs;HRP\r\n")
    settings = site.model_copy(
        update={"case_col": "Patient ID", "slide_col": "Slide ID", "label_col": "HRD status"}
    )
    frame = load_study_labels(settings)
    assert frame["slide_id"].to_list() == ["s1", "s2"]


def test_missing_slide_file_is_reported(site: PrepareSettings) -> None:
    (site.wsi_dir / "s3.svs").unlink()
    code = run_prepare(site, runner=FakeTridentRunner(), env={}, gpu=NO_GPU)
    assert code == 1
    progress = read_progress(site)
    assert progress["slides"]["missing_slides"] == ["s3"]
    assert progress["status"] == "failed"
    assert any("s3" in error for error in progress["validate"]["errors"])


def test_find_slides_matches_by_stem_and_nested(tmp_path: Path) -> None:
    (tmp_path / "a.SVS").write_bytes(b"")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.ndpi").write_bytes(b"")
    (tmp_path / "c.txt").write_bytes(b"")
    flat = find_slides(tmp_path, ["a", "b", "c"], search_nested=False)
    assert list(flat) == ["a"]
    nested = find_slides(tmp_path, ["a", "b", "c"], search_nested=True)
    assert sorted(nested) == ["a", "b"]


def test_slide_errors_are_counted(site: PrepareSettings) -> None:
    runner = FakeTridentRunner(fail={"s2"})
    assert run_prepare(site, runner=runner, env={}, gpu=NO_GPU) == 1
    progress = read_progress(site)
    assert progress["slides"]["errors"] == 1
    assert progress["slides"]["error_slides"] == {"s2": "boom"}


def test_rerun_resumes_and_keeps_outputs(site: PrepareSettings) -> None:
    first = FakeTridentRunner()
    assert run_prepare(site, runner=first, env={}, gpu=NO_GPU) == 0
    features_dir = first.calls[0].job_dir / "5x_256px_0px_overlap" / "features_resnet50"
    before = {p.name: p.stat().st_mtime_ns for p in features_dir.glob("*.h5")}
    second = FakeTridentRunner()
    assert run_prepare(site, runner=second, env={}, gpu=NO_GPU) == 0
    after = {p.name: p.stat().st_mtime_ns for p in features_dir.glob("*.h5")}
    assert before == after
    assert second.calls[0].job_dir == first.calls[0].job_dir


def test_reconcile_removes_locks_and_corrupt_features(tmp_path: Path) -> None:
    job = tmp_path / "job"
    features = job / "5x_256px_0px_overlap" / "features_resnet50"
    features.mkdir(parents=True)
    (job / "contours").mkdir()
    (job / "contours" / "x.jpg.lock").write_text("123 host")
    (features / "good.h5").touch()
    write_features(
        features / "good.h5", np.ones((3, 4), dtype=np.float32), np.zeros((3, 2)), "resnet50"
    )
    (features / "bad.h5").write_bytes(b"not an hdf5 file")
    with h5py.File(features / "empty.h5", "w") as handle:
        handle.create_dataset("features", data=np.zeros((0, 4), dtype=np.float32))
    result = reconcile(job, features)
    assert result == ReconcileResult(locks_removed=1, corrupt_features_removed=["bad", "empty"])
    assert sorted(p.name for p in features.glob("*.h5")) == ["good.h5"]
    assert not list(job.rglob("*.lock"))


def test_standin_is_pruned_only_with_marker(site: PrepareSettings) -> None:
    site.out.mkdir()
    (site.out / "features").mkdir()
    (site.out / "features" / "fake.h5").write_bytes(b"x")
    (site.out / ".synthetic").touch()
    assert run_prepare(site, runner=FakeTridentRunner(), env={}, gpu=NO_GPU) == 0
    assert not (site.out / "features" / "fake.h5").exists()
    assert not (site.out / ".synthetic").exists()


def test_cancelled_run_reports_cancelled(site: PrepareSettings) -> None:
    runner = FakeTridentRunner(exit_code=extract.CANCELLED_EXIT_CODE)
    assert run_prepare(site, runner=runner, env={}, gpu=NO_GPU) == 130
    progress = read_progress(site)
    assert progress["status"] == "cancelled" and progress["exit_code"] == 130


def test_run_command_terminates_process_group_on_cancel(tmp_path: Path) -> None:
    cancel = threading.Event()
    log = tmp_path / "run.log"
    command = [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"]
    threading.Timer(0.5, cancel.set).start()
    started = time.monotonic()
    code = extract.run_command(command, log_path=log, cancel=cancel)
    assert code == extract.CANCELLED_EXIT_CODE
    assert time.monotonic() - started < 10
    assert "started" in log.read_text()


def test_run_command_sigterm_handler_cancels(tmp_path: Path) -> None:
    command = [sys.executable, "-c", "import time; time.sleep(30)"]

    main_ident = threading.main_thread().ident
    assert main_ident is not None

    def send_term() -> None:
        time.sleep(0.5)
        signal.pthread_kill(main_ident, signal.SIGTERM)

    threading.Thread(target=send_term).start()
    assert extract.run_command(command) == extract.CANCELLED_EXIT_CODE


def test_run_command_returns_exit_code_and_tees(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    command = [sys.executable, "-c", "print('hello'); raise SystemExit(3)"]
    assert extract.run_command(command, log_path=log) == 3
    assert log.read_text().strip() == "hello"


def test_weights_precedence(tmp_path: Path) -> None:
    weights_file = tmp_path / "w" / "pytorch_model.bin"
    settings = PrepareSettings(encoder="uni_v2", weights_file=weights_file)
    hub = tmp_path / "hub"
    env = {"HF_HUB_CACHE": str(hub)}
    with pytest.raises(PreflightError, match="HF_TOKEN"):
        resolve_weights(settings, env)
    downloaded = tmp_path / "downloaded.bin"
    downloaded.touch()
    calls: list[tuple[str, str, str]] = []

    def fake_download(repo_id: str, filename: str, token: str) -> Path:
        calls.append((repo_id, filename, token))
        return downloaded

    assert resolve_weights(settings, {**env, "HF_TOKEN": "tok"}, fake_download) == downloaded
    assert calls == [("MahmoodLab/UNI2-h", "pytorch_model.bin", "tok")]
    cached = hub / "models--MahmoodLab--UNI2-h" / "snapshots" / "abc" / "pytorch_model.bin"
    cached.parent.mkdir(parents=True)
    cached.touch()
    assert resolve_weights(settings, {**env, "HF_TOKEN": "tok"}, fake_download) == cached
    weights_file.parent.mkdir()
    weights_file.touch()
    assert resolve_weights(settings, env, fake_download) == weights_file
    assert resolve_weights(PrepareSettings(encoder="resnet50"), env) is None


def test_download_failure_names_access_request(tmp_path: Path) -> None:
    settings = PrepareSettings(encoder="uni_v2", weights_file=tmp_path / "none.bin")

    def failing(repo_id: str, filename: str, token: str) -> Path:
        raise RuntimeError("403 gated")

    with pytest.raises(PreflightError, match="Request access"):
        resolve_weights(settings, {"HF_HUB_CACHE": str(tmp_path), "HF_TOKEN": "x"}, failing)


def test_auto_batch_size() -> None:
    assert auto_batch_size(None) == 64
    assert auto_batch_size(8) == 64
    assert auto_batch_size(12) == 128
    assert auto_batch_size(24) == 256


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AAIMCOC_PREPARE_GPUS", "0,1")
    monkeypatch.setenv("AAIMCOC_PREPARE_EXPECTED_LABELS", "neg, pos")
    monkeypatch.setenv("AAIMCOC_PREPARE_ALLOW_CPU", "1")
    settings = PrepareSettings()
    assert settings.gpu_ids == (0, 1)
    assert settings.expected_label_set == {"neg", "pos"}
    assert settings.allow_cpu is True
    assert settings.coords_scope == "20x_256px_0px_overlap"


def test_job_dir_depends_on_segmentation_only() -> None:
    base = PrepareSettings(segmenter="hest")
    assert job_dir_for(base) == job_dir_for(base.model_copy(update={"encoder": "resnet50"}))
    assert job_dir_for(base) != job_dir_for(base.model_copy(update={"segmenter": "otsu"}))


def test_cli_prepare_flags_override_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from aaimcoc_pipeline.cli import _settings_from_args, build_parser

    monkeypatch.setenv("AAIMCOC_PREPARE_ENCODER", "uni_v2")
    args = build_parser().parse_args(
        ["prepare", "--encoder", "resnet50", "--allow-cpu", "--out", str(tmp_path)]
    )
    settings = _settings_from_args(args)
    assert settings.encoder == "resnet50"
    assert settings.allow_cpu is True
    assert settings.out == tmp_path
    assert settings.segmenter == "hest"


def test_subprocess_module_importable_in_fresh_interpreter() -> None:
    code = subprocess.run(
        [sys.executable, "-c", "import aaimcoc_pipeline.prepare, aaimcoc_pipeline.doctor"],
        check=False,
    ).returncode
    assert code == 0
