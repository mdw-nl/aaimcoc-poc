#!/usr/bin/env bash
# Create the Python 3.12 virtual environment that runs TRIDENT (it caps Python at <3.13 and
# pulls a large model stack, so it stays out of our own packages).
#
#   scripts/setup_trident_env.sh cpu     # this VM, CPU wheels
#   scripts/setup_trident_env.sh cuda    # a machine with an NVIDIA GPU
#
# Override the checkout or target with TRIDENT_DIR / TRIDENT_VENV.
set -euo pipefail

mode="${1:-cpu}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
trident_dir="${TRIDENT_DIR:-$repo_root/../TRIDENT}"
venv="${TRIDENT_VENV:-$repo_root/.trident-venv}"
pinned_commit="bdeeb74"

if [ ! -f "$trident_dir/run_batch_of_slides.py" ]; then
  echo "TRIDENT checkout not found at $trident_dir (clone github.com/mahmoodlab/TRIDENT at $pinned_commit)" >&2
  exit 1
fi

case "$mode" in
  cpu)  torch_index="https://download.pytorch.org/whl/cpu" ;;
  cuda) torch_index="https://download.pytorch.org/whl/cu124" ;;
  *) echo "usage: $0 [cpu|cuda]" >&2; exit 1 ;;
esac

uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" torch torchvision --index-url "$torch_index"
uv pip install --python "$venv/bin/python" -e "$trident_dir"
"$venv/bin/python" -c "import torch, trident; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "TRIDENT environment ready at $venv"
