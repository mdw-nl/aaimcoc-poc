# Session 1 — Dockerized TRIDENT encoder: raw slides to a validated node data folder

Part of the four-session programme in `docs/plans/README.md` of `mdw-nl/v6-node-setup`
(sessions 2–4 live there). This session touches only this repo. Written 2026-11-17 after a full
read of both repos and TRIDENT; the facts below are verified and need no re-exploration.

## Goal

One Docker image and one command that take a folder of whole-slide images plus a labels file and
produce `labels.csv` + `features/<slide_id>.h5` in the node's `data/aaimcoc/` folder, validated,
resumable, on Linux and on Windows (Docker Desktop, WSL2 backend, NVIDIA GPU). No Python on the
host, no venv, no TRIDENT checkout at the site.

Priority 1 of the programme. The UI (session 3) will later run the same image; nothing here may
depend on the UI or on v6-node-setup.

## Decisions already taken

- **D10 One folder database `aaimcoc`** (`labels.csv` + `features/`), the algorithm reads
  `labels.csv` itself. Resolves the mismatch between this repo (two databases, `default` csv +
  `features` folder via `FEATURES_DATABASE_URI`) and the node-setup project file (one folder).
  Reasons: the pipeline's `assemble` already writes and `validate` already checks exactly this
  layout; a folder in vantage6 `copy` mode is bind-mounted rw anyway, so `ro` (what the installer
  renders) is strictly better; one `.synthetic` marker; one folder for the site to fill.
- **D11 Image: `python:3.12-slim` + `uv sync --frozen`, torch `cu128` wheels**, TRIDENT locked by
  git commit `bdeeb74b7eaad8d48bda232bde7de66cae980918` and also cloned to `/opt/TRIDENT`
  (`run_batch_of_slides.py` lives at the repo root and is not in a wheel), `aaimcoc-pipeline`
  installed in the same 3.12 env (no 3.13-only syntax in `pipeline/`), HEST/GrandQC segmentation
  weights and `resnet50` baked in through `local_ckpts.json`, a `cpu` variant for CI and GPU-less
  machines. Rejected: `pytorch/pytorch` base (fixes the Python minor, adds conda), `nvidia/cuda`
  base (duplicates CUDA libs the torch wheel brings).
- **Gated weights are never inside any MDW artefact.** UNI2-h (CC-BY-NC-ND, gated) comes from the
  site's own approved Hugging Face account (token used once, then offline cache) or from a weights
  file the site drops in. TRIDENT itself is CC BY-NC-ND; it is pulled at build time, not vendored.
- **Inputs are env vars and mounts, `command` is a fixed argv.** No shell interpolation of user
  text. Secrets (HF token) only through the process environment, never on disk.
- **Job dir and caches are named volumes**, only slides, labels and the output folder are bind
  mounts (NTFS bind mounts are slow for TRIDENT's many small lock/JSON writes and OpenSlide's
  random tile reads).

## Verified facts (file paths as of 2026-11-17)

- `pipeline/aaimcoc_pipeline/extract.py`: pydantic settings prefix `AAIMCOC_` (`TRIDENT_DIR`,
  `TRIDENT_PYTHON`); builds `run_batch_of_slides.py --task all --wsi_dir --job_dir
  --patch_encoder --mag --patch_size --segmenter --gpus --batch_size --skip_errors [--max_workers]
  [--reader_type] [--custom_list_of_wsis] [extra]`. Two dead features: `ExtractConfig.mpp` is never
  used; `--reuse-contours-from` copies geojson but TRIDENT re-segments with `--task all` because it
  tests `contours/<stem>.jpg` (`TRIDENT/run_batch_of_slides.py:396-402`, `trident/Processor.py:324`);
  reuse only works with `--task coords` then `--task feat`.
- `assemble.py`: `--features-dir` or `--job-dir`+encoder/mag/patch; copies each h5 as float32
  (`h5io.copy_as_float32`), writes `labels.csv`, runs validate; `--sites` splits by sha256(case_id).
  `labels.py`: delimiter sniffing, BOM/CRLF, strips `.svs .tif .tiff .ndpi .mrxs .scn .h5 .pt`,
  `--case-col/--slide-col/--label-col`; a file already headed `case_id,slide_id,label` takes the
  contract path (no extension stripping). `validate.py`: labels present, columns, unique ids, every
  labelled slide has an h5, 2-D float32, n>0 patches, consistent `dim` and `encoder` attr.
- `scripts/setup_trident_env.sh`: `uv venv --python 3.12`, `cu124` index (too old for Blackwell;
  use cu128), unpinned torch; commit only mentioned, not enforced.
- `algorithm/v6_aaimcoc/config.py:8-17` (`FEATURES_DATABASE_URI`), `algorithm/v6_aaimcoc/__init__.py:396-404`
  (`@with_data(1)` on `partial`/`evaluate`), `README.md:27-42`, `tests/infra/nodes.aaimcoc.env.template`,
  `tests/integration/test_fedavg_roundtrip.py:47`, `scripts/run_study.py:228` all encode the
  two-database contract. Default `label_map` is `{"HRP":0,"HRD":1}` (`__init__.py:31`).
- `.github/workflows/build-algorithm-image.yml`: ubuntu-24.04, 30 min timeout, SHA-pinned actions,
  tags `sha-<12>`/`latest`/semver, pushes `ghcr.io/${{ github.repository }}/v6-aaimcoc`, GHA cache
  `mode=max`, digest in the job summary, no disk-freeing step. Copy its shape.
- TRIDENT (`/home/dev/source/public/TRIDENT`, 0.3.2, Poetry, python `>=3.10,<3.13`, deps mostly
  unpinned): weights lookup `--patch_encoder_ckpt_path` → `patch_encoder_models/local_ckpts.json`
  → Hugging Face; `uni_v2` = `timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True)` or a
  local `pytorch_model.bin` (strict); token via `HF_TOKEN`, cache via `HF_HOME`/`HF_HUB_CACHE`.
  Segmentation weights (`hest`: `deeplabv3_seg_v4.ckpt`; `grandqc`: `Tissue_Detection_MPP10.pth`;
  artifact remover `GrandQC_MPP1_state_dict.pth`) from `MahmoodLab/hest-tissue-seg` (not gated)
  via `snapshot_download` into `$TRIDENT_HOME`; `segmentation_models/local_ckpts.json` keys
  `hest`, `grandqc`, `grandqc_artifact`; `get_weights_path` (`trident/IO.py:200-230`) accepts
  absolute paths. `otsu` needs no weights. Base classes probe `huggingface.co:443` on import (3 s).
  Resume: `get_pending_slides` skips slides whose outputs exist; `.lock` files hold pid+hostname
  and `--clear_dead_locks` only clears same-host dead pids or locks older than 24 h. Per-slide
  state in `wsi_states/*.json` (`summary` keys `segmentation`, `coords[<scope>]`,
  `patch_features[<enc>:<scope>]`; file names hash the slide path, so keep the mount path stable).
  Runtime: `--gpus all`, `--shm-size 8g` (DataLoader workers), `openslide-bin` wheel (no apt),
  opencv needs `libgl1 libglib2.0-0`, pyvips imports libvips at module import. Several `--gpus`
  entries spawn one process per GPU. Working venv versions: torch 2.15.0, torchvision 0.29.2,
  timm 1.0.30, transformers 4.57.6, huggingface-hub 0.36.2, h5py 3.16.0, numpy 2.5.4.
- Partner's HPC settings: `--reader_type openslide --mag 5|10|20 (0.5 µm/px per cohort)
  --segmenter hest --remove_penmarks --patch_encoder uni_v2 --max_workers 16 --batch_size 256`.
- Measured: 189 MSKCC slides, 85 GB; ResNet50 at 5x on CPU 18.5 h; at 5x mean 588 / p90 1,349 /
  max 2,616 patches per slide (`data/trident_resnet50_5x`), so at 20x roughly ×16 and 1536 dims:
  ~58 MB mean, 257 MB max per slide, ~11 GB for 189 slides.
- Windows: `docker run` from the Windows CLI translates `C:\...` bind sources, so the wrappers
  here have no path problem (the installer in session 2 does, because its node passes paths
  through the socket). GPU needs the WSL2 backend and the NVIDIA Windows driver only.
- GitHub runners: ~25–29 GB free; a cuda image is 7–8 GB; GHA cache is capped at 10 GB.

## Work, in order

1. **Contract fix (D10).** `config.py`: `data_dir: Path = Path("/mnt/aaimcoc")`, env
   `AAIMCOC_DATABASE_URI`. `__init__.py`: drop `@with_data(1)`; `partial`/`evaluate` read
   `labels.csv` with `pd.read_csv(dtype=str)` from `data_dir` and pass `features_dir = data_dir /
   "features"`; keep `run_partial`/`run_evaluate` frame parameters so unit tests stand. Update
   README, env template (`{org}|{key}|{data}|folder|aaimcoc`), integration test and `run_study.py`
   (`databases=[{"label": "aaimcoc"}]`). Confirm the harness accepts a folder primary
   (`v6-infrastructure-sh/infrastructure/functions.sh:380-400`). Rebuild and run
   `uv run pytest -x -m integration`.
2. **`encoder/pyproject.toml` + `uv.lock`.** Standalone (`requires-python = "==3.12.*"`; the root
   workspace is `>=3.13`): deps `aaimcoc-pipeline` (path `../pipeline`), `trident @ git+...@bdeeb74...`,
   `huggingface_hub[cli]`; torch/torchvision through extras `cpu`/`cu128` with `[tool.uv]
   conflicts` and two explicit `[[tool.uv.index]]` entries. Relax `pipeline/pyproject.toml` to
   `>=3.12`, root ruff `target-version = "py312"`.
3. **`encoder/Dockerfile`** (context repo root, `ARG VARIANT=cu128`): pinned base and uv; apt
   `git libgl1 libglib2.0-0 libvips42`; `uv sync --frozen --no-dev --extra $VARIANT`; clone
   TRIDENT at the commit to `/opt/TRIDENT`, drop `.git`; `huggingface-cli download --revision
   <pinned>` the three segmentation files and `timm/resnet50.tv_in1k` into `/opt/trident-weights`
   and write absolute paths into both `local_ckpts.json` files of the installed package;
   `mkdir -p /job /hf /cache /tool /out /slides /inputs` (1777 on volume dirs); env
   `AAIMCOC_TRIDENT_DIR=/opt/TRIDENT AAIMCOC_TRIDENT_PYTHON=/app/.venv/bin/python HF_HOME=/hf
   HF_HUB_CACHE=/hf/hub TORCH_HOME=/hf/torch HOME=/tmp XDG_CACHE_HOME=/tmp PYTHONUNBUFFERED=1`;
   `ENTRYPOINT ["aaimcoc-pipeline"]`, `CMD ["prepare"]`; OCI labels incl. variant and commit.
4. **`pipeline/aaimcoc_pipeline/prepare.py`** and `cli.py` subcommands `prepare`, `doctor`.
   `PrepareSettings` (prefix `AAIMCOC_PREPARE_`, argparse overrides): `wsi_dir=/slides`,
   `labels=/inputs/labels.csv`, `slides_csv=None`, `out=/out`, `state_dir=/tool`, `job_dir=/job`,
   `wsi_cache=/cache`, `cache_batch_size=8`, `encoder=uni_v2`, `mag=20`, `patch_size=256`,
   `segmenter=hest`, `remove_penmarks=True`, `batch_size="auto"` (256 if VRAM ≥16 GB, 128 if ≥12,
   else 64), `max_workers`, `reader_type`, `default_mpp`, `case_col/slide_col/label_col`,
   `expected_labels="HRP,HRD"`, `weights_file=/tool/weights/uni_v2/pytorch_model.bin`, `gpus=[0]`,
   `allow_cpu=False`, `search_nested=False`, `prune_standin=True`.
   Flow, each step idempotent: preflight (labels loaded, restricted to expected values; weights
   resolved file → HF cache present (`HF_HUB_OFFLINE=1`) → `HF_TOKEN` → clear error naming the
   access-request step; GPU check unless `allow_cpu`) → slide list of labelled slides found by
   stem with an `mpp` column (replaces the dead `mpp` field; TRIDENT reads it in
   `Processor.__init__`, `Processor.py:160-183`) → job dir keyed by `sha1(segmenter,
   remove_penmarks, seg_conf)[:8]` → reconcile (delete every `*.lock`; delete unreadable h5) →
   extract (extend `build_command` with `--wsi_cache`, `--cache_batch_size`,
   `--custom_list_of_wsis`, `--remove_penmarks`, `--patch_encoder_ckpt_path`, `--search_nested`;
   contours reuse becomes `coords` then `feat`) with stdout/stderr tee'd to `/tool/log/prepare.log`
   → progress thread every 5 s aggregating `wsi_states/*.json` into `/tool/progress.json` (tmp +
   `os.replace`) → assemble (wipe a stand-in `features/` first; h5 copies first, `labels.csv`
   last) → validate → copy `summary.md` and `_logs_*.txt` into `/tool/log/` → exit 0 only if ok.
   SIGTERM terminates the TRIDENT process group (kill after 20 s), writes `status: cancelled`,
   exits 130; a re-run resumes. `doctor` prints JSON: torch/cuda/GPU name/VRAM, openslide,
   trident, baked weights present, HF cache has `models--MahmoodLab--UNI2-h`, weights file present.
   Progress schema:
   `{"schema":1,"tool":"aaimcoc-encoder","status":"running|done|failed|cancelled",
   "phase":"preflight|extract|assemble|validate","started_at":...,"updated_at":...,
   "slides":{"total":..,"listed":..,"missing_slides":[..],"segmented":..,"patched":..,
   "featurised":..,"errors":..,"error_slides":{}},"rate_slides_per_min":..,"eta_seconds":..,
   "validate":{"ok":null,"n_slides":null,"dim":null,"encoders":[],"errors":[]},
   "message":"...","exit_code":null}`.
5. **Passing fixes.** `scripts/setup_trident_env.sh` → cu128 and enforce the commit via
   `git rev-parse HEAD`; remove `ExtractConfig.mpp`; document contours reuse.
6. **Wrappers for sites without the UI**: `encoder/run-encoder.sh` and `encoder/run-encoder.cmd`
   (ASCII, CRLF, no PowerShell). Both: check `docker version`; ask for the slides folder, the labels
   file, the output folder (default `~/vantage6/<node>/data/aaimcoc` or
   `%USERPROFILE%\vantage6\<node>\data\aaimcoc`), the three column names with defaults, and the HF
   token (hidden input; empty allowed if the weights file exists); then
   `docker run --rm -it --name aaimcoc-encoder --hostname aaimcoc-encoder --gpus all --shm-size 8g
   --init -e HF_TOKEN -e AAIMCOC_PREPARE_... -v <slides>:/slides:ro -v <labels>:/inputs/labels.csv:ro
   -v <out>:/out -v <out>/../../tools/aaimcoc-encoder:/tool -v v6-aaimcoc-job:/job
   -v v6-aaimcoc-hf-cache:/hf -v v6-aaimcoc-wsi-cache:/cache <image@sha256> prepare`.
   Image digest baked in; a `--no-gpu` switch sets `allow_cpu` and drops `--gpus`. Ctrl-C cancels
   cleanly; re-running resumes. Linux adds `--user $(id -u):$(id -g)`.
7. **`.github/workflows/build-encoder-image.yml`**: matrix `cpu`/`cu128`, `timeout-minutes: 120`,
   `jlumbroso/free-disk-space` (SHA-pinned) first, registry inline cache (no GHA cache),
   `provenance: mode=max` + `sbom` on publish, cpu variant loaded for smoke (`doctor` + the
   tiny-slide run), digest per variant in the job summary with "pin the cuda digest in
   `v6-node-setup/projects/aaimcoc/project.yaml tools[].image` (session 2) and in the wrappers".
   Tags `cuda-sha-<12>`, `cpu-sha-<12>`, `cuda-latest`, `cpu-latest`, semver.
8. **Tests.** `pipeline/tests/test_prepare.py` with a `FakeTridentRunner` that writes contours,
   h5 files and `wsi_states` (plus a corrupt h5 and a stale lock): slide list, reconcile,
   progress counts and atomic writes, resume, assemble order, stand-in pruning, SIGTERM, label
   rejection, weights precedence (file > cache > token > error). `encoder/tests/test_image_smoke.sh`:
   OpenSlide test slide `https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs`
   (~2 MB) copied twice, a two-row labels file, cpu image with resnet50 / mag 5 / otsu /
   `allow_cpu=1` → `progress.json` done, `validate.ok`, two h5 of dim 1024.
9. **`encoder/README.md`** for sites: what the tool does, the Hugging Face access request (do it
   days before the call), the token used once, the weights-file fallback, hardware guidance (NVIDIA
   ≥ 8 GB VRAM, 12–16 GB for batch 256; ≥ 8 cores, 32 GB RAM; slides on a local SSD; ~0.15 GB disk
   per slide plus a WSI cache of about 2 × 8 × largest slide; 1–2 min per slide on a 3090/4090
   class card), the Windows prerequisites (Docker Desktop WSL2 backend, NVIDIA Windows driver, no
   Linux driver inside WSL), and the "encode elsewhere and copy the output folder" fallback.

## Verification

- `uv run pytest -x` in the root and in `pipeline/`; `uv run pytest -x -m integration` after the
  contract fix.
- `docker build --build-arg VARIANT=cpu -f encoder/Dockerfile -t aaimcoc-encoder:cpu .` then
  `docker run --rm aaimcoc-encoder:cpu doctor` and `encoder/tests/test_image_smoke.sh`.
- On this VM (no GPU): `encoder/run-encoder.sh --no-gpu` with `AAIMCOC_PREPARE_ENCODER=resnet50
  AAIMCOC_PREPARE_MAG=5 AAIMCOC_PREPARE_SEGMENTER=otsu` on a 4-slide MSKCC subset
  (`MSKCC/slides`, `MSKCC/hrd_labels.csv`, columns `Patient ID`/`Slide ID`/`HRD status`); Ctrl-C
  mid-run and re-run resumes; output folder passes `aaimcoc-pipeline validate`; a harness run
  (`scripts/run_study.py --rounds 2 --embed-dim 1024`) with that folder as `alpha` completes.
- On a Windows machine with an NVIDIA GPU: `run-encoder.cmd` end to end with real slides.

## Hand-off to session 2

Record in `docs/plans/README.md` of v6-node-setup (or in the session 2 brief): the cuda and cpu
digests, the full env var list of `PrepareSettings`, the mount points (`/slides`, `/inputs/labels.csv`,
`/out`, `/tool`, `/job`, `/hf`, `/cache`), the progress schema, and the wrapper command line, so the
`tools:` entry in `projects/aaimcoc/project.yaml` can be written without reading this repo.

## Results (2026-11-19)

Implemented in this repo; see `docs/adr/0001-single-folder-node-database.md` and
`docs/adr/0002-encoder-image-base.md`. Corrections to the brief found while implementing:

- The harness rejects a non-csv primary database while vantage6's experimental
  `run_context_file` is on, so `tests/integration/harness.py` sets `RUN_CONTEXT_FILE=false`.
- TRIDENT has no `--mpp` flag; a per-slide `mpp` column in the `--custom_list_of_wsis` CSV is
  what `Processor.__init__` reads. `prepare` writes it when `AAIMCOC_PREPARE_DEFAULT_MPP` is set.
- TRIDENT's pen-mark remover ignores the device and needs CUDA (`Processor.py:376-381`), so
  `prepare` skips it on CPU runs and says so. GPU runs keep it.
- A container started with `--user <uid>` has no passwd entry; torch asks for the user name, so
  the image sets `USER`, `LOGNAME` and `TORCHINDUCTOR_CACHE_DIR`.
- `.synthetic` did not exist anywhere. `prepare` now treats an `/out/.synthetic` marker as "stand-in
  data, wipe before writing" so the installer (session 2) can create it with the stand-in folder.
- The Dockerfile uses no BuildKit-only features (no cache mounts, no heredocs): the dev VM has no
  buildx, and sites may build locally with the legacy builder.

### Images

Workflow `.github/workflows/build-encoder-image.yml` publishes
`ghcr.io/mdw-nl/aaimcoc-poc/aaimcoc-encoder` with tags `cuda-sha-<12>`, `cpu-sha-<12>`,
`cuda-latest`, `cpu-latest` and `cuda-<semver>` / `cpu-<semver>`; the job summary prints both
digests. The wrappers carry the cuda digest.

- cuda digest: `ghcr.io/mdw-nl/aaimcoc-poc/aaimcoc-encoder@sha256:2ba429024b69ad0f475453e7d51c126d8a2b25480631c4d1a0a114e36afb6f3c` (build 004ce9e, 2026-12-01)
- cpu digest: `ghcr.io/mdw-nl/aaimcoc-poc/aaimcoc-encoder@sha256:70e7cd4312c5208330a8130bf59faa620de58687d77a486af0cd93238c29231f` (build 004ce9e, 2026-12-01)

Local builds: `docker build --build-arg VARIANT=cpu -f encoder/Dockerfile -t aaimcoc-encoder:cpu .`
(4.7 GB). The cu128 variant has not been built yet anywhere; CI will.

### Container contract (for `projects/aaimcoc/project.yaml` `tools:` in session 2)

| Mount | Mode | Host side |
| ----- | ---- | --------- |
| `/slides` | ro | the site's slide folder |
| `/inputs/labels.csv` | ro | the site's labels file |
| `/out` | rw | `<node>/data/aaimcoc` (the node's folder database) |
| `/tool` | rw | `<node>/tools/aaimcoc-encoder` (`progress.json`, `log/`, `weights/uni_v2/pytorch_model.bin`) |
| `/job` | volume | `v6-aaimcoc-job` |
| `/hf` | volume | `v6-aaimcoc-hf-cache` |
| `/cache` | volume | `v6-aaimcoc-wsi-cache` |

Run flags: `--rm --init --gpus all --shm-size 8g --name aaimcoc-encoder --hostname aaimcoc-encoder`
(Linux adds `--user $(id -u):$(id -g)`), `-e HF_TOKEN` (empty allowed when the weights file is
present), command `prepare` (the entrypoint is `aaimcoc-pipeline`; `doctor` prints a JSON report).
Exit codes: 0 done, 1 some slides failed or the folder is incomplete, 2 preflight (fix and
re-run), 130 cancelled (re-run resumes).

Environment variables (`AAIMCOC_PREPARE_<NAME>`, all optional; the UI should set the column names):
`WSI_DIR=/slides`, `LABELS=/inputs/labels.csv`, `SLIDES_CSV`, `OUT=/out`, `STATE_DIR=/tool`,
`JOB_DIR=/job`, `WSI_CACHE=/cache`, `CACHE_BATCH_SIZE=8`, `ENCODER=uni_v2`, `MAG=20`,
`PATCH_SIZE=256`, `SEGMENTER=hest`, `REMOVE_PENMARKS=true`, `SEG_CONF_THRESH`,
`BATCH_SIZE=auto`, `MAX_WORKERS`, `READER_TYPE`, `DEFAULT_MPP`, `CASE_COL=case_id`,
`SLIDE_COL=slide_id`, `LABEL_COL=label`, `EXPECTED_LABELS=HRP,HRD`,
`WEIGHTS_FILE=/tool/weights/uni_v2/pytorch_model.bin`, `GPUS=0`, `ALLOW_CPU=false`,
`SEARCH_NESTED=false`, `PRUNE_STANDIN=true`, `PROGRESS_INTERVAL_S=5`.

Progress document `/tool/progress.json` (written atomically every 5 s):

```json
{"schema": 1, "tool": "aaimcoc-encoder",
 "status": "running|done|failed|cancelled",
 "phase": "preflight|extract|assemble|validate",
 "started_at": "...", "updated_at": "...",
 "slides": {"total": 0, "listed": 0, "missing_slides": [], "segmented": 0, "patched": 0,
            "featurised": 0, "errors": 0, "error_slides": {"<slide_id>": "<message>"}},
 "rate_slides_per_min": null, "eta_seconds": null,
 "validate": {"ok": null, "n_slides": null, "dim": null, "encoders": [], "errors": []},
 "message": "...", "exit_code": null}
```

Wrapper command line (`encoder/run-encoder.sh`, `encoder/run-encoder.cmd`): see the scripts;
they prompt for slides, labels, output folder (default `~/vantage6/<node>/data/aaimcoc`), the
three column names and the token, then run exactly the `docker run` above with the pinned digest.

### Verified on 2026-11-19 (VM, no GPU)

- `uv run pytest -x`: 58 unit tests pass (root, `algorithm/tests`, `pipeline/tests`); ruff and
  ty clean on `pipeline/`.
- `uv run pytest -x -m integration tests/integration`: the FedAvg roundtrip passes on the
  single-folder contract (`RUN_CONTEXT_FILE=false`).
- cpu image built with the legacy builder (4.7 GB); `doctor` lists all baked weights;
  `encoder/tests/test_image_smoke.sh` passes (2 slides, dim 1024, 0 errors).
- `encoder/run-encoder.sh --no-gpu` on 4 MSKCC slides (`resnet50`, 5x, otsu, raw
  `Patient ID;Slide ID;HRD status` labels): fresh run 4/4 slides in 33 s, Ctrl-C mid-run gives
  exit 130 and `status: cancelled`, re-run resumes without re-extracting (12 s), the folder
  passes `aaimcoc-pipeline validate`, and a 2-round `run_study.py --embed-dim 1024` on the
  harness with that folder as `alpha` completes.
- Not done: the cu128 build and a Windows run with real slides need a GPU machine.
