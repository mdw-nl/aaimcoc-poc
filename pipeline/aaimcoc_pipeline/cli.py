"""Command-line entry point ``aaimcoc-pipeline``: prepare, doctor, extract, assemble, validate."""

import argparse
import json
import sys
from pathlib import Path

from aaimcoc_pipeline import assemble as assemble_mod
from aaimcoc_pipeline import doctor as doctor_mod
from aaimcoc_pipeline import extract as extract_mod
from aaimcoc_pipeline import prepare as prepare_mod
from aaimcoc_pipeline import synth as synth_mod
from aaimcoc_pipeline.labels import load_labels, read_contract_labels
from aaimcoc_pipeline.validate import validate_folder


def _add_extract(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("extract", help="run TRIDENT over a folder of slides")
    parser.add_argument("--wsi-dir", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    parser.add_argument("--encoder", default="uni_v2")
    parser.add_argument("--mag", type=float, default=20.0)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--segmenter", default="hest", choices=["hest", "grandqc", "otsu"])
    parser.add_argument(
        "--gpus", type=int, nargs="+", default=[0], help="-1 for CPU; repeat for workers"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--reader-type", default=None)
    parser.add_argument("--slide-list", type=Path, default=None, help="CSV with a 'wsi' column")
    parser.add_argument("--reuse-contours-from", type=Path, default=None)
    parser.add_argument("extra", nargs="*", help="extra TRIDENT flags after --")
    parser.set_defaults(func=_run_extract)


def _run_extract(args: argparse.Namespace) -> int:
    config = extract_mod.ExtractConfig(
        wsi_dir=args.wsi_dir,
        job_dir=args.job_dir,
        encoder=args.encoder,
        mag=args.mag,
        patch_size=args.patch_size,
        segmenter=args.segmenter,
        gpus=tuple(args.gpus),
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        reader_type=args.reader_type,
        slide_list=args.slide_list,
        reuse_contours_from=args.reuse_contours_from,
        extra_args=tuple(args.extra),
    )
    features_dir = extract_mod.run_and_locate(config)
    print(f"features written to {features_dir}")
    return 0


def _add_assemble(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("assemble", help="build node folders from features and labels")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--features-dir", type=Path, help="folder of <slide_id>.h5 files")
    source.add_argument(
        "--job-dir", type=Path, help="TRIDENT job dir (with --encoder/--mag/--patch-size)"
    )
    parser.add_argument("--encoder", default="uni_v2")
    parser.add_argument("--mag", type=float, default=20.0)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--case-col", default="case_id")
    parser.add_argument("--slide-col", default="slide_id")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--sites", nargs="*", default=None, help="pseudo-site names to split by case"
    )
    parser.set_defaults(func=_run_assemble)


def _run_assemble(args: argparse.Namespace) -> int:
    features_dir = args.features_dir or assemble_mod.features_dir_for(
        args.job_dir, args.encoder, args.mag, args.patch_size
    )
    if (args.case_col, args.slide_col, args.label_col) == ("case_id", "slide_id", "label"):
        try:
            labels = read_contract_labels(args.labels)
        except (KeyError, ValueError):
            labels = load_labels(args.labels, args.case_col, args.slide_col, args.label_col)
    else:
        labels = load_labels(args.labels, args.case_col, args.slide_col, args.label_col)
    result = assemble_mod.assemble(labels, features_dir, args.out, args.sites)
    print(f"matched {result.matched} labelled slides to feature files")
    if result.missing_features:
        print(
            f"labelled slides without features ({len(result.missing_features)}): "
            f"{result.missing_features[:10]}"
        )
    if result.unlabelled_features:
        print(
            f"feature files without a label ({len(result.unlabelled_features)}): "
            f"{result.unlabelled_features[:10]}"
        )
    for report in result.reports:
        print(report.summary())
    return 0 if all(report.ok for report in result.reports) else 1


def _add_synth(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("synth", help="generate synthetic node folders")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--orgs", nargs="+", default=["alpha", "beta"])
    parser.add_argument("--slides-per-org", type=int, default=48)
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--patches", type=int, nargs=2, default=[64, 256], metavar=("MIN", "MAX"))
    parser.add_argument("--signal", type=float, default=4.0)
    parser.add_argument("--prevalence", type=float, default=0.4)
    parser.add_argument("--seed", type=int, default=1)
    parser.set_defaults(func=_run_synth)


def _run_synth(args: argparse.Namespace) -> int:
    config = synth_mod.SynthConfig(
        out_dir=args.out,
        orgs=tuple(args.orgs),
        slides_per_org=args.slides_per_org,
        dim=args.dim,
        min_patches=args.patches[0],
        max_patches=args.patches[1],
        signal=args.signal,
        prevalence=args.prevalence,
        seed=args.seed,
    )
    frames = synth_mod.generate(config)
    for org, frame in frames.items():
        counts = frame["label"].value_counts().sort("label").to_dicts()
        print(f"{org}: {frame.height} slides, {counts}")
    return 0


def _add_validate(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("validate", help="check node folders against the contract")
    parser.add_argument("folders", type=Path, nargs="+")
    parser.set_defaults(func=_run_validate)


def _run_validate(args: argparse.Namespace) -> int:
    reports = [validate_folder(folder) for folder in args.folders]
    for report in reports:
        print(report.summary())
    return 0 if all(report.ok for report in reports) else 1


def _add_prepare(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "prepare",
        help="slides + labels -> validated node folder (the encoder image's entry point)",
        description=(
            "Every flag has an AAIMCOC_PREPARE_<NAME> environment variable; flags win. "
            "Defaults are the mount points of the encoder image."
        ),
    )
    for name, info in prepare_mod.PrepareSettings.model_fields.items():
        flag = "--" + name.replace("_", "-")
        if info.annotation is bool:
            parser.add_argument(flag, dest=name, action="store_true", default=None)
            parser.add_argument(
                "--no-" + name.replace("_", "-"), dest=name, action="store_false", default=None
            )
        else:
            parser.add_argument(flag, dest=name, default=None, help=f"default {info.default}")
    parser.set_defaults(func=_run_prepare)


def _settings_from_args(args: argparse.Namespace) -> prepare_mod.PrepareSettings:
    overrides = {
        name: value
        for name, value in vars(args).items()
        if name in prepare_mod.PrepareSettings.model_fields and value is not None
    }
    return prepare_mod.PrepareSettings(**overrides)


def _run_prepare(args: argparse.Namespace) -> int:
    return prepare_mod.run_prepare(_settings_from_args(args))


def _add_doctor(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("doctor", help="print what the encoder image can see, as JSON")
    parser.set_defaults(func=_run_doctor)


def _run_doctor(args: argparse.Namespace) -> int:
    print(json.dumps(doctor_mod.report(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser with all subcommands."""
    parser = argparse.ArgumentParser(prog="aaimcoc-pipeline", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_prepare(subparsers)
    _add_doctor(subparsers)
    _add_extract(subparsers)
    _add_assemble(subparsers)
    _add_synth(subparsers)
    _add_validate(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
