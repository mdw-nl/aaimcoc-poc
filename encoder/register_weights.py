"""Point TRIDENT's checkpoint registries at the weights baked into the encoder image.

Runs once at image build time against both copies of ``local_ckpts.json``: the clone under
``/opt/TRIDENT`` (which the batch script imports) and the installed package.
"""

import importlib.util
import json
import sys
from pathlib import Path

WEIGHTS = Path("/opt/trident-weights")
REGISTRY = {
    "segmentation_models": {
        "hest": WEIGHTS / "hest-tissue-seg" / "deeplabv3_seg_v4.ckpt",
        "grandqc": WEIGHTS / "hest-tissue-seg" / "Tissue_Detection_MPP10.pth",
        "grandqc_artifact": WEIGHTS / "hest-tissue-seg" / "GrandQC_MPP1_state_dict.pth",
    },
    "patch_encoder_models": {"resnet50": WEIGHTS / "resnet50" / "model.safetensors"},
}


def package_roots(clone: Path) -> list[Path]:
    """The ``trident`` package folders to patch: the clone first, then the installed one."""
    roots = [clone / "trident"]
    spec = importlib.util.find_spec("trident")
    if spec is not None and spec.submodule_search_locations:
        installed = Path(next(iter(spec.submodule_search_locations)))
        if installed.resolve() != roots[0].resolve():
            roots.append(installed)
    return roots


def register(root: Path) -> None:
    """Write absolute weight paths into the registries under ``root``."""
    for family, entries in REGISTRY.items():
        registry = root / family / "local_ckpts.json"
        data = json.loads(registry.read_text())
        for name, path in entries.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            data[name] = str(path)
        registry.write_text(json.dumps(data, indent=2) + "\n")
        print(f"registered {', '.join(entries)} in {registry}")


def main(argv: list[str]) -> int:
    """Patch every registry; the only argument is the clone directory."""
    clone = Path(argv[1] if len(argv) > 1 else "/opt/TRIDENT")
    for root in package_roots(clone):
        register(root)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
