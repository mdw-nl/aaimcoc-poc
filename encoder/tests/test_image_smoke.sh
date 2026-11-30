#!/usr/bin/env bash
# Smoke test of a built encoder image: two copies of a tiny public test slide, a two-row labels
# file, ResNet50 at 5x with Otsu segmentation on CPU. Asserts the run finished, the folder
# validates and both feature files have 1024 columns.
#
#   encoder/tests/test_image_smoke.sh [image]        default aaimcoc-encoder:cpu
set -euo pipefail

image="${1:-aaimcoc-encoder:cpu}"
slide_url="https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/slides" "$work/inputs" "$work/out" "$work/tool" "$work/job" "$work/cache"
chmod 777 "$work/out" "$work/tool" "$work/job" "$work/cache"

cache_dir="${SMOKE_SLIDE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/aaimcoc-smoke}"
mkdir -p "$cache_dir"
if [ ! -s "$cache_dir/CMU-1-Small-Region.svs" ]; then
  curl -fsSL "$slide_url" -o "$cache_dir/CMU-1-Small-Region.svs"
fi
cp "$cache_dir/CMU-1-Small-Region.svs" "$work/slides/slide_a.svs"
cp "$cache_dir/CMU-1-Small-Region.svs" "$work/slides/slide_b.svs"
printf 'case_id,slide_id,label\nc1,slide_a,HRP\nc2,slide_b,HRD\n' > "$work/inputs/labels.csv"

echo "== doctor"
docker run --rm "$image" doctor | head -40

echo "== prepare"
docker run --rm --init --user "$(id -u):$(id -g)" \
  -e AAIMCOC_PREPARE_ENCODER=resnet50 -e AAIMCOC_PREPARE_MAG=5 \
  -e AAIMCOC_PREPARE_SEGMENTER=otsu -e AAIMCOC_PREPARE_ALLOW_CPU=1 \
  -e AAIMCOC_PREPARE_BATCH_SIZE=32 -e AAIMCOC_PREPARE_MAX_WORKERS=2 \
  -v "$work/slides:/slides:ro" -v "$work/inputs/labels.csv:/inputs/labels.csv:ro" \
  -v "$work/out:/out" -v "$work/tool:/tool" -v "$work/job:/job" -v "$work/cache:/cache" \
  "$image" prepare

echo "== checks"
python3 - "$work" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
progress = json.loads((work / "tool" / "progress.json").read_text())
assert progress["status"] == "done", progress
assert progress["validate"]["ok"] is True, progress["validate"]
assert progress["validate"]["n_slides"] == 2, progress["validate"]
assert progress["validate"]["dim"] == 1024, progress["validate"]
assert progress["slides"]["featurised"] == 2, progress["slides"]
assert progress["slides"]["errors"] == 0, progress["slides"]
assert sorted(p.name for p in (work / "out" / "features").glob("*.h5")) == ["slide_a.h5", "slide_b.h5"]
assert (work / "out" / "labels.csv").read_text().splitlines()[0] == "case_id,slide_id,label"
assert (work / "tool" / "log" / "prepare.log").is_file()
print("smoke test passed:", json.dumps(progress["validate"]))
PY
