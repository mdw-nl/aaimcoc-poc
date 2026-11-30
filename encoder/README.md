# AAIMCOC encoder

One Docker image and one command that turn your folder of whole-slide images plus a labels
file into the data folder your vantage6 node serves to the AAIMCOC study. Nothing else is
installed on your machine: no Python, no model code. The image runs
[TRIDENT](https://github.com/mahmoodlab/TRIDENT) with the UNI2-h encoder, checks the result
and writes `labels.csv` and `features/<slide_id>.h5` into the node's `data/aaimcoc` folder.

## Before the call: request the UNI2-h weights

The encoder weights are gated by their authors. Do this a few days ahead:

1. Create or use a [Hugging Face](https://huggingface.co) account for your institute.
2. Open <https://huggingface.co/MahmoodLab/UNI2-h> and click **Request access**. Approval is
   manual and can take days.
3. Once approved, create a read token under *Settings → Access tokens*.

The token is used once: the weights are downloaded into a cache on your machine and later runs
work offline. If your institute cannot use tokens, download `pytorch_model.bin` from the same
page on any approved machine and copy it to `<node>/tools/aaimcoc-encoder/weights/uni_v2/`
before running; the wrapper then asks for no token.

## Hardware

| What | Minimum | Comfortable |
| ---- | ------- | ----------- |
| GPU | NVIDIA, 8 GB VRAM | 12–16 GB (batch 256, 1–2 min per slide on a 3090/4090 class card) |
| CPU, RAM | 8 cores, 32 GB | 16 cores, 64 GB |
| Disk | slides on a local SSD; ~0.15 GB per slide of output and job data | plus a slide cache of about 2 × 8 × the largest slide |

A CPU-only run works with `--no-gpu` but takes hours per slide at 20x; use it for tests only.

### Windows

- Docker Desktop with the **WSL2 backend** (Settings → General).
- The current NVIDIA **Windows** driver. Do not install a Linux driver inside WSL.
- Check with `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`.

### Linux

Docker Engine plus the NVIDIA Container Toolkit (`nvidia-ctk runtime configure`).

## Run

Linux and macOS:

```bash
./run-encoder.sh
```

Windows (Command Prompt or double-click):

```text
run-encoder.cmd
```

The wrapper asks for the slides folder, the labels file, the output folder (default
`~/vantage6/<node>/data/aaimcoc` or `%USERPROFILE%\vantage6\<node>\data\aaimcoc`), the three
column names and, the first time, the Hugging Face token. It then starts the container with the
pinned image digest. Progress is written to `<node>/tools/aaimcoc-encoder/progress.json` and logs
to `<node>/tools/aaimcoc-encoder/log/`.

- **Ctrl-C** stops the run cleanly. Running the wrapper again resumes: finished slides are kept.
- The labels file may be a plain CSV or a semicolon-separated Excel export. Slide ids must equal
  the slide file names without extension (`123456.svs` is slide `123456`); an extension in the
  id is stripped. Labels must be `HRP` or `HRD`.
- The run ends with a validation summary. Exit code 0 means the folder is ready; 2 means
  something needs fixing before extraction can start (the message says what); 1 means some
  slides failed, see `validate.errors` in `progress.json` and the logs.

Expert settings are environment variables `AAIMCOC_PREPARE_<NAME>` read by the tool; the
wrapper passes any that are set. The defaults match the study protocol:

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `ENCODER` | `uni_v2` | patch encoder (`resnet50` for tests) |
| `MAG` | `20` | magnification |
| `PATCH_SIZE` | `256` | tile size in pixels |
| `SEGMENTER` | `hest` | tissue segmentation (`hest`, `grandqc`, `otsu`) |
| `REMOVE_PENMARKS` | `true` | drop pen-marked tissue (skipped automatically on CPU runs, where TRIDENT's remover needs CUDA) |
| `BATCH_SIZE` | `auto` | 256 at ≥16 GB VRAM, 128 at ≥12 GB, else 64 |
| `MAX_WORKERS` | unset | data-loader workers |
| `READER_TYPE` | unset | force a slide reader (`openslide`, `image`, ...) |
| `DEFAULT_MPP` | unset | microns per pixel for slides whose metadata lacks it |
| `EXPECTED_LABELS` | `HRP,HRD` | accepted label values |
| `GPUS` | `0` | GPU indices, comma-separated |
| `ALLOW_CPU` | `false` | run without a GPU |
| `SEARCH_NESTED` | `false` | also look for slides in subfolders |

## Encode elsewhere

If the machine with the slides has no GPU, run the encoder on any machine that does (a workstation,
a cluster node with Docker) and copy the resulting `data/aaimcoc` folder to the node machine. The
folder is self-contained; `labels.csv` and `features/` are all the node needs.

## Mount points and files (for integrators)

| Container path | Host | Purpose |
| -------------- | ---- | ------- |
| `/slides` (ro) | slides folder | whole-slide images |
| `/inputs/labels.csv` (ro) | labels file | case, slide and label columns |
| `/out` | `<node>/data/aaimcoc` | the node data folder |
| `/tool` | `<node>/tools/aaimcoc-encoder` | `progress.json`, `log/`, `weights/uni_v2/` |
| `/job` | volume `v6-aaimcoc-job` | TRIDENT job directory (resume state) |
| `/hf` | volume `v6-aaimcoc-hf-cache` | Hugging Face cache (UNI2-h after first download) |
| `/cache` | volume `v6-aaimcoc-wsi-cache` | slide copies for fast tiling |

`docker run <image> doctor` prints a JSON report of GPUs, versions, baked weights and caches.
The progress document has `schema: 1`, `status` (`running`, `done`, `failed`, `cancelled`),
`phase` (`preflight`, `extract`, `assemble`, `validate`), per-stage slide counts, a rate and
ETA, the validation outcome and the exit code.

## Building the image

From the repository root:

```bash
docker build --build-arg VARIANT=cpu   -f encoder/Dockerfile -t aaimcoc-encoder:cpu .
docker build --build-arg VARIANT=cu128 -f encoder/Dockerfile -t aaimcoc-encoder:cuda .
encoder/tests/test_image_smoke.sh aaimcoc-encoder:cpu
```

CI builds both variants and publishes `cuda-*` and `cpu-*` tags with their digests in the job
summary. Decisions behind the image are in `docs/adr/0002-encoder-image-base.md`.
