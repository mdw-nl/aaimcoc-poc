# AAIMCOC federated HRD classifier

Federated training, on vantage6, of a slide-level classifier that predicts homologous
recombination deficiency (HRD) from routine H&E whole-slide images. The design follows the
grimoire note `docs/aaimcoc-algorithm-design.md`: feature extraction with TRIDENT is a local,
one-time step per site; only the small attention-MIL head (CLAM, single branch) is trained
federated with federated averaging.

```text
slides + labels  --(pipeline: extract, assemble)-->  node folder  --(vantage6 node)-->  algorithm
                                                     labels.csv                      central: FedAvg rounds
                                                     features/<slide_id>.h5          partial: local epochs
                                                                                     evaluate: metrics only
```

## Layout

| Path | What |
| --- | --- |
| `pipeline/` | `aaimcoc-pipeline` CLI: `prepare` (the encoder image's entry point), `doctor`, `extract` (runs TRIDENT), `assemble` (features + labels to node folders), `synth` (synthetic node folders), `validate` |
| `encoder/` | Docker image for sites (TRIDENT + pipeline, Python 3.12), wrappers `run-encoder.sh` / `run-encoder.cmd`, site README |
| `algorithm/` | `v6_aaimcoc` package and Dockerfile: `central`, `partial`, `evaluate`, `predict`, `predict_partial` for vantage6 4.14 |
| `tests/integration/` | end-to-end test on the `v6-infrastructure-sh` harness (server + one node per site) |
| `scripts/run_study.py` | submit a training run to a running harness and save the weights |
| `scripts/setup_trident_env.sh` | build the Python 3.12 virtualenv TRIDENT runs in for local development |
| `docs/adr/` | architecture decision records |
| `reference/partner-scripts/` | the partner's SLURM scripts this replaces, unchanged |

## Node data contract

Each site's node declares one read-only folder database:

```yaml
databases:
  - label: aaimcoc     # type folder, mounted at /mnt/aaimcoc
    type: folder
    uri: /path/to/aaimcoc
```

The folder holds `labels.csv` with columns `case_id, slide_id, label` and `features/<slide_id>.h5`
for every labelled slide. `aaimcoc-pipeline assemble` writes this layout and `aaimcoc-pipeline
validate` checks it.

A feature file is TRIDENT's layout: dataset `features` of shape `(n_patches, dim)` in float32,
dataset `coords` of shape `(n_patches, 2)`, attribute `encoder` on `features`. Every site must
use the same encoder, magnification and tile size, because `dim` fixes the first layer of the
head; the algorithm checks this against the weights it receives and fails with a clear message.
`case_id` groups slides of one patient so the per-site train/validation split never separates
them. Labels are mapped with the task parameter `label_map` (default `{"HRP": 0, "HRD": 1}`).

## Quick start

```bash
uv sync                                   # Python 3.13 workspace: pipeline, algorithm, tests
uv run pytest -x                          # unit tests, no Docker
uv run pytest -x -m integration tests/integration   # harness up, 3 rounds, harness down
```

The integration test needs Docker, a `python3.12` on PATH, and the harness checkout next to
this repo (or `V6_INFRA_DIR`). `KEEP_ENV=1` leaves the harness running and the synthetic data
in `data/synth/` so you can submit more runs:

```bash
uv run python scripts/run_study.py --rounds 5 --orgs alpha beta
```

The same script submits a run to any vantage6 4.14 server once the sites' nodes are online,
the image is allowed and their `aaimcoc` folder database is attached; it prompts for the password
(`V6_PASSWORD` skips the prompt), and `central` runs on the first organisation unless
`--aggregator` says otherwise:

```bash
uv run python scripts/run_study.py --server https://server.example --port 443 \
    --collaboration aaimcoc --image ghcr.io/mdw-nl/aaimcoc-poc/v6-aaimcoc@sha256:... \
    --user you --orgs site-a site-b --rounds 3 --embed-dim 1536 --out data/weights.pt
```

## Real data

```bash
scripts/setup_trident_env.sh cpu           # once; use `cuda` on a GPU machine
uv run aaimcoc-pipeline extract --wsi-dir MSKCC/slides --job-dir data/trident_resnet50_5x \
    --encoder resnet50 --mag 5 --patch-size 256 --segmenter otsu --gpus -1 -1 -1 -1
uv run aaimcoc-pipeline assemble --job-dir data/trident_resnet50_5x --encoder resnet50 --mag 5 \
    --labels MSKCC/hrd_labels.csv --case-col "Patient ID" --slide-col "Slide ID" \
    --label-col "HRD status" --out data/mskcc_resnet50 --sites alpha beta
uv run aaimcoc-pipeline validate data/mskcc_resnet50/alpha data/mskcc_resnet50/beta
```

ResNet50 at 5x runs on CPU and proves the plumbing on real slides; it is not a model of HRD.
The study encoder is UNI2-h at 20x (`--encoder uni_v2 --mag 20 --gpus 0`), which needs a GPU
and an approved HuggingFace account for `MahmoodLab/UNI2-h`.

## Algorithm image

The workflow in `.github/workflows/build-algorithm-image.yml` builds `algorithm/Dockerfile` on
every pull request and publishes it to `ghcr.io/mdw-nl/aaimcoc-poc/v6-aaimcoc` on pushes to
`main` (tags `latest` and `sha-<commit>`) and on version tags `vX.Y.Z` (tag `X.Y.Z`), with
provenance and SBOM attestations. The job summary prints the digest to pin in node allowlists.
The integration test keeps using the locally built `v6-aaimcoc:test`.

## Algorithm parameters

`central` accepts `n_rounds`, `local_epochs`, `learning_rate`, `weight_decay`, `bag_weight`,
`k_sample`, `dropout`, `embed_dim`, `label_map`, `val_frac`, `min_val_slides`, `num_threads`,
`seed`, `initial_state_dict` (gzip + base64 of a `torch.save` state dict, same key names as the
reference CLAM implementation) and `organizations`. Each round, every site evaluates the
incoming global weights on its held-out cases, trains, and returns updated weights with slide
counts and aggregate metrics; sites with fewer than `min_val_slides` validation slides return no
validation metrics. Nothing per slide leaves a node.

The task input's `method` is the switch between training and inference. `predict` takes
`state_dict` (same encoding), `label_map`, `organizations`, an optional `threshold` on the
probability of class 1, `return_slides` and `min_labelled`; it sends the weights to every site
and returns, per site, aggregate metrics over the labelled slides and one row per slide with the
class probabilities and the predicted label. Slides without a label in `labels.csv` are
predicted too. A site that may not share per-slide output passes `return_slides=false` and
returns the aggregate only. From the host:

```bash
uv run python scripts/run_study.py --mode predict --weights data/aaimcoc_trained_weights.pt \
    --orgs site-a site-b --out data/aaimcoc_predictions.csv   # plus the server flags above
```

## Licensing notes

The head is an original implementation of the CLAM architecture (the reference code is GPLv3,
non-commercial). TRIDENT is CC BY-NC-ND 4.0 and the UNI2-h weights are CC-BY-NC-ND and gated.
Fine for this research consortium; revisit before any commercial use.
