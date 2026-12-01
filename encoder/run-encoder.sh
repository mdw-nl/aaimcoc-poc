#!/usr/bin/env bash
# Run the AAIMCOC encoder on this machine: a folder of slides plus a labels file become the
# node's data folder. Needs Docker and, unless --no-gpu is given, an NVIDIA GPU with the
# driver installed. Re-running resumes; Ctrl-C stops cleanly.
#
#   ./run-encoder.sh            # GPU
#   ./run-encoder.sh --no-gpu   # slow CPU run, for tests and machines without a GPU
#
# Answers can be given up front through the environment: AAIMCOC_SLIDES, AAIMCOC_LABELS,
# AAIMCOC_OUT, AAIMCOC_NODE, AAIMCOC_CASE_COL, AAIMCOC_SLIDE_COL, AAIMCOC_LABEL_COL, HF_TOKEN.
# Any AAIMCOC_PREPARE_* variable is passed through to the tool as well.
set -euo pipefail

IMAGE="${AAIMCOC_ENCODER_IMAGE:-ghcr.io/mdw-nl/aaimcoc-poc/aaimcoc-encoder@sha256:2ba429024b69ad0f475453e7d51c126d8a2b25480631c4d1a0a114e36afb6f3c}"

use_gpu=1
for arg in "$@"; do
  case "$arg" in
    --no-gpu) use_gpu=0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

if ! docker version >/dev/null 2>&1; then
  echo "Docker is not running or not installed; start Docker and try again." >&2
  exit 1
fi

ask() {  # ask VAR "prompt" "default"
  local var="$1" prompt="$2" default="${3:-}" value
  if [ -n "${!var:-}" ]; then return; fi
  if [ -n "$default" ]; then
    read -r -p "$prompt [$default]: " value
    value="${value:-$default}"
  else
    read -r -p "$prompt: " value
  fi
  printf -v "$var" '%s' "$value"
}

ask AAIMCOC_NODE "Node name (the folder under ~/vantage6)" "aaimcoc-node"
ask AAIMCOC_SLIDES "Folder with the whole-slide images"
ask AAIMCOC_LABELS "Labels file (CSV or semicolon-separated export)"
ask AAIMCOC_OUT "Output folder" "$HOME/vantage6/$AAIMCOC_NODE/data/aaimcoc"
ask AAIMCOC_CASE_COL "Column with the patient/case id" "case_id"
ask AAIMCOC_SLIDE_COL "Column with the slide id (file name without extension)" "slide_id"
ask AAIMCOC_LABEL_COL "Column with the label (HRP/HRD)" "label"

slides="$(cd "$AAIMCOC_SLIDES" && pwd)"
labels="$(cd "$(dirname "$AAIMCOC_LABELS")" && pwd)/$(basename "$AAIMCOC_LABELS")"
mkdir -p "$AAIMCOC_OUT"
out="$(cd "$AAIMCOC_OUT" && pwd)"
tool="$(dirname "$(dirname "$out")")/tools/aaimcoc-encoder"
mkdir -p "$tool/weights/uni_v2" "$tool/log"
[ -f "$labels" ] || { echo "labels file not found: $labels" >&2; exit 1; }

if [ -z "${HF_TOKEN:-}" ] && [ ! -f "$tool/weights/uni_v2/pytorch_model.bin" ]; then
  echo "The UNI2-h encoder weights are gated. Either paste a Hugging Face token of an account"
  echo "that was granted access to MahmoodLab/UNI2-h (used once, then cached), or press Enter"
  echo "if you copied pytorch_model.bin into $tool/weights/uni_v2/."
  read -r -s -p "Hugging Face token: " HF_TOKEN; echo
fi
export HF_TOKEN="${HF_TOKEN:-}"

docker_args=(run --rm -it --init --name aaimcoc-encoder --hostname aaimcoc-encoder --shm-size 8g)
if [ "$use_gpu" = 1 ]; then
  docker_args+=(--gpus all)
else
  docker_args+=(-e AAIMCOC_PREPARE_ALLOW_CPU=1)
fi
docker_args+=(--user "$(id -u):$(id -g)")
docker_args+=(-e HF_TOKEN)
for name in $(env | grep -o '^AAIMCOC_PREPARE_[A-Z0-9_]*' || true); do
  docker_args+=(-e "$name")
done
docker_args+=(
  -e "AAIMCOC_PREPARE_CASE_COL=$AAIMCOC_CASE_COL"
  -e "AAIMCOC_PREPARE_SLIDE_COL=$AAIMCOC_SLIDE_COL"
  -e "AAIMCOC_PREPARE_LABEL_COL=$AAIMCOC_LABEL_COL"
  -v "$slides:/slides:ro"
  -v "$labels:/inputs/labels.csv:ro"
  -v "$out:/out"
  -v "$tool:/tool"
  -v v6-aaimcoc-job:/job
  -v v6-aaimcoc-hf-cache:/hf
  -v v6-aaimcoc-wsi-cache:/cache
  "$IMAGE" prepare
)

echo "Running the encoder; progress is in $tool/progress.json, logs in $tool/log/"
exec docker "${docker_args[@]}"
