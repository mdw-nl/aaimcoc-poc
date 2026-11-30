#!/usr/bin/env bash
# Create the Python 3.12 virtual environment that runs TRIDENT on a developer machine (it caps
# Python at <3.13 and pulls a large model stack, so it stays out of our own packages). Sites use
# the encoder image instead; see encoder/README.md.
#
#   scripts/setup_trident_env.sh cpu     # this VM, CPU wheels
#   scripts/setup_trident_env.sh cuda    # a machine with an NVIDIA GPU
#
# Override the checkout or target with TRIDENT_DIR / TRIDENT_VENV. The checkout must be at the
# commit pinned in encoder/pyproject.toml so local runs match the image.
set -euo pipefail

mode="${1:-cpu}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
trident_dir="${TRIDENT_DIR:-$repo_root/../TRIDENT}"
venv="${TRIDENT_VENV:-$repo_root/.trident-venv}"
pinned_commit="bdeeb74b7eaad8d48bda232bde7de66cae980918"
torch_version="2.11.0"
torchvision_version="0.26.0"

if [ ! -f "$trident_dir/run_batch_of_slides.py" ]; then
  echo "TRIDENT checkout not found at $trident_dir (clone github.com/mahmoodlab/TRIDENT at $pinned_commit)" >&2
  exit 1
fi
actual_commit="$(git -C "$trident_dir" rev-parse HEAD)"
if [ "$actual_commit" != "$pinned_commit" ]; then
  echo "TRIDENT checkout at $trident_dir is at $actual_commit, expected $pinned_commit" >&2
  echo "run: git -C $trident_dir checkout $pinned_commit" >&2
  exit 1
fi

case "$mode" in
  cpu)  torch_index="https://download.pytorch.org/whl/cpu" ;;
  cuda) torch_index="https://download.pytorch.org/whl/cu128" ;;
  *) echo "usage: $0 [cpu|cuda]" >&2; exit 1 ;;
esac

uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" \
  "torch==$torch_version" "torchvision==$torchvision_version" --index-url "$torch_index"
uv pip install --python "$venv/bin/python" -e "$trident_dir"
"$venv/bin/python" -c "import torch, trident; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "TRIDENT environment ready at $venv"
