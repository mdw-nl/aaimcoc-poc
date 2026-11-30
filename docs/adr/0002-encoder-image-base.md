# 0002 Encoder image: python:3.12-slim with uv and PyTorch wheels

Date: 2026-11-19. Status: accepted.

## Context

Sites must run TRIDENT feature extraction without installing Python, a virtual environment or
a TRIDENT checkout. The image must run on Linux and on Windows through Docker Desktop with the
WSL2 backend and an NVIDIA GPU, build within a GitHub-hosted runner's disk, and be reproducible
from a lock file. TRIDENT caps Python at `<3.13`, while the MDW default is 3.13 or newer.

## Decision

- Base `python:3.12-slim`, pinned by digest, with `uv` copied from its official image.
- Dependencies from `encoder/uv.lock` via `uv sync --frozen`; torch and torchvision come from the
  PyTorch index as a `cu128` extra (GPU) or a `cpu` extra (CI and GPU-less machines), the same
  torch version in both.
- TRIDENT is locked to one git commit and installed as a package; the same commit is also cloned
  to `/opt/TRIDENT` because `run_batch_of_slides.py` lives at the repository root and is not in
  the wheel. The clone's `trident/` package shadows the installed one at runtime.
- Segmentation weights (HEST, GrandQC) and ResNet50 are downloaded at build time from
  non-gated Hugging Face repositories at pinned revisions and registered in TRIDENT's
  `local_ckpts.json`. Gated UNI2-h weights are never in the image.
- `pipeline/` is installed into the same environment, so the package must stay free of
  3.13-only syntax even though the rest of the repository targets 3.13.

## Options rejected

- **`pytorch/pytorch` base images.** They fix the Python minor version to whatever PyTorch
  chose and ship conda, which doubles the image size and sidesteps the lock file.
- **`nvidia/cuda` base images.** The torch wheels bundle the CUDA libraries they need, so a CUDA
  base duplicates hundreds of megabytes and adds a second thing to pin.
- **Vendoring TRIDENT into this repository.** Its licence is CC BY-NC-ND; pulling it at build
  time keeps the licence boundary at the image and avoids a fork.

## Consequences

- Two image variants are published, `cuda-*` and `cpu-*`; wrappers and the node-setup project
  pin the cuda digest.
- Bumping TRIDENT means changing one commit hash in `encoder/pyproject.toml` and the Dockerfile
  and re-locking.
