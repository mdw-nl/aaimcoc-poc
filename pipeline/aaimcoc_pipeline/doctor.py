"""Report what the encoder image can see: torch, GPUs, TRIDENT, weights and caches."""

import importlib.metadata
import json
import os
import platform
from pathlib import Path
from typing import Any

from aaimcoc_pipeline.extract import TridentSettings
from aaimcoc_pipeline.prepare import GATED_ENCODERS, PrepareSettings, cached_snapshot_file


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_report() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"version": None, "cuda_available": False, "gpus": []}
    gpus = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpus.append({"name": props.name, "vram_gb": round(props.total_memory / 2**30, 1)})
    return {
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpus": gpus,
    }


def _baked_weights(trident_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for family in ("segmentation_models", "patch_encoder_models"):
        registry = trident_dir / "trident" / family / "local_ckpts.json"
        if not registry.is_file():
            out[family] = None
            continue
        entries = json.loads(registry.read_text())
        out[family] = {
            name: {"path": path, "present": bool(path) and Path(path).is_file()}
            for name, path in entries.items()
            if path
        }
    return out


def report(settings: PrepareSettings | None = None, env: dict[str, str] | None = None) -> dict:
    """Collect the diagnostic document."""
    settings = settings or PrepareSettings()
    env = dict(os.environ if env is None else env)
    trident = TridentSettings()
    hub_cache = Path(env.get("HF_HUB_CACHE") or Path(env.get("HF_HOME", "/hf")) / "hub")
    repo_id, filename = GATED_ENCODERS["uni_v2"]
    return {
        "python": platform.python_version(),
        "torch": _torch_report(),
        "openslide": _version("openslide-bin"),
        "trident": {
            "version": _version("trident"),
            "commit": env.get("AAIMCOC_TRIDENT_COMMIT"),
            "checkout": str(trident.trident_dir),
            "script_present": (trident.trident_dir / "run_batch_of_slides.py").is_file(),
            "baked_weights": _baked_weights(trident.trident_dir),
        },
        "uni_v2": {
            "weights_file": str(settings.weights_file),
            "weights_file_present": settings.weights_file.is_file(),
            "hub_cache": str(hub_cache),
            "cached": cached_snapshot_file(hub_cache, repo_id, filename) is not None,
            "token_given": bool(env.get("HF_TOKEN")),
        },
        "mounts": {
            name: {"path": str(path), "present": path.exists()}
            for name, path in {
                "slides": settings.wsi_dir,
                "labels": settings.labels,
                "out": settings.out,
                "state": settings.state_dir,
                "job": settings.job_dir,
            }.items()
        },
    }
