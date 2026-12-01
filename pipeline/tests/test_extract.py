from pathlib import Path

from aaimcoc_pipeline import extract
from aaimcoc_pipeline.extract import ExtractConfig, TridentSettings, build_command


def settings(tmp_path: Path) -> TridentSettings:
    return TridentSettings(trident_dir=tmp_path / "TRIDENT", trident_python=tmp_path / "py")


def test_build_command_minimal(tmp_path: Path) -> None:
    config = ExtractConfig(wsi_dir=tmp_path / "s", job_dir=tmp_path / "j")
    command = build_command(config, settings(tmp_path))
    assert command[:2] == [str(tmp_path / "py"), str(tmp_path / "TRIDENT/run_batch_of_slides.py")]
    assert command[2:4] == ["--task", "all"]
    assert "--skip_errors" in command
    absent = ("--wsi_cache", "--remove_penmarks", "--patch_encoder_ckpt_path", "--search_nested")
    for flag in absent:
        assert flag not in command


def test_build_command_all_flags(tmp_path: Path) -> None:
    config = ExtractConfig(
        wsi_dir=tmp_path / "s",
        job_dir=tmp_path / "j",
        encoder="uni_v2",
        mag=20,
        patch_size=256,
        segmenter="hest",
        gpus=(0, 1),
        batch_size=256,
        max_workers=16,
        reader_type="openslide",
        slide_list=tmp_path / "list.csv",
        task="coords",
        wsi_cache=tmp_path / "cache",
        cache_batch_size=8,
        remove_penmarks=True,
        seg_conf_thresh=0.5,
        patch_encoder_ckpt_path=tmp_path / "w.bin",
        search_nested=True,
        extra_args=("--overlap", "0"),
    )
    command = build_command(config, settings(tmp_path))
    text = " ".join(command)
    assert "--task coords" in text
    assert "--gpus 0 1" in text
    assert "--max_workers 16" in text
    assert "--reader_type openslide" in text
    assert f"--custom_list_of_wsis {tmp_path / 'list.csv'}" in text
    assert f"--wsi_cache {tmp_path / 'cache'} --cache_batch_size 8" in text
    assert "--remove_penmarks" in text
    assert "--seg_conf_thresh 0.5" in text
    assert f"--patch_encoder_ckpt_path {tmp_path / 'w.bin'}" in text
    assert "--search_nested" in text
    assert text.endswith("--overlap 0")


def test_run_splits_tasks_when_reusing_contours(tmp_path: Path, monkeypatch) -> None:
    trident_dir = tmp_path / "TRIDENT"
    trident_dir.mkdir()
    (trident_dir / "run_batch_of_slides.py").touch()
    python = tmp_path / "py"
    python.touch()
    contours = tmp_path / "old"
    contours.mkdir()
    (contours / "a.geojson").write_text("{}")
    seen: list[str] = []

    def fake_run_command(command, log_path=None, cancel=None, env=None) -> int:
        seen.append(command[command.index("--task") + 1])
        return 0

    monkeypatch.setattr(extract, "run_command", fake_run_command)
    config = ExtractConfig(wsi_dir=tmp_path, job_dir=tmp_path / "job", reuse_contours_from=contours)
    assert extract.run(config, TridentSettings(trident_dir=trident_dir, trident_python=python)) == 0
    assert seen == ["coords", "feat"]
    assert (tmp_path / "job" / "contours_geojson" / "a.geojson").is_file()


def test_run_stops_at_first_failure(tmp_path: Path, monkeypatch) -> None:
    trident_dir = tmp_path / "TRIDENT"
    trident_dir.mkdir()
    (trident_dir / "run_batch_of_slides.py").touch()
    python = tmp_path / "py"
    python.touch()
    monkeypatch.setattr(extract, "run_command", lambda *a, **k: 7)
    config = ExtractConfig(wsi_dir=tmp_path, job_dir=tmp_path / "job")
    assert extract.run(config, TridentSettings(trident_dir=trident_dir, trident_python=python)) == 7


def test_trident_env_silences_future_warnings_unless_set() -> None:
    assert extract.trident_env({})["PYTHONWARNINGS"] == "ignore::FutureWarning"
    kept = extract.trident_env({"PYTHONWARNINGS": "error"})
    assert kept["PYTHONWARNINGS"] == "error"
