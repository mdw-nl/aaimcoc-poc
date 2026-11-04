"""Submit a federated training run to a running harness and save the trained weights.

Usage, with the harness up (``./infra.sh up`` with an aaimcoc node profile, or the integration
test left running with ``KEEP_ENV=1``)::

    uv run python scripts/run_study.py --rounds 5 --embed-dim 1536 --orgs alpha beta

Everything else (image, server, collaboration) comes from ``tests/infra/config.env``.
"""

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path

from vantage6.client import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.integration import harness  # noqa: E402 — needs the repo root on sys.path first


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--embed-dim", type=int, default=1536)
    parser.add_argument("--orgs", nargs="+", default=["alpha", "beta"])
    parser.add_argument("--user", default=None, help="defaults to <first org>-user")
    parser.add_argument("--password", default=None, help="defaults to <first org>-password")
    parser.add_argument(
        "--initial-weights", type=Path, default=None, help="a torch state dict (.pt) to start from"
    )
    parser.add_argument("--out", type=Path, default=Path("data/aaimcoc_trained_weights.pt"))
    parser.add_argument("--deadline", type=int, default=3600, help="seconds to wait")
    return parser.parse_args()


def main() -> int:
    """Create the central task, wait, print metrics and write the weights."""
    args = parse_args()
    config = harness.HarnessConfig.load()
    client = Client(config.server_url, config.server_port, config.api_path, log_level="warn")
    client.authenticate(
        args.user or f"{args.orgs[0]}-user", args.password or f"{args.orgs[0]}-password"
    )
    client.setup_encryption(None)

    collaboration = next(
        c for c in client.collaboration.list()["data"] if c["name"] == config.collaboration
    )
    organizations = {o["name"]: o["id"] for o in client.organization.list()["data"]}
    kwargs = {
        "n_rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "embed_dim": args.embed_dim,
        "organizations": args.orgs,
    }
    if args.initial_weights:
        kwargs["initial_state_dict"] = base64.b64encode(
            gzip.compress(args.initial_weights.read_bytes())
        ).decode("ascii")

    task = client.task.create(
        collaboration=collaboration["id"],
        organizations=[organizations[args.orgs[0]]],
        name="aaimcoc federated training",
        description=f"{args.rounds} rounds on {args.orgs}",
        image=config.image,
        input_={"method": "central", "kwargs": kwargs},
        databases=[{"label": "default"}],
    )
    print(f"task {task['id']} created; waiting up to {args.deadline}s")
    status = harness.wait_for_task(client, task["id"], args.deadline, interval_s=10)
    print(f"status: {status}")
    results = harness.decode_results(client, task["id"])
    result = results[0] if results else None
    if not isinstance(result, dict) or "error" in (result or {}):
        print(json.dumps(result, indent=2))
        return 1

    for round_record in result["rounds"]:
        for site in round_record["sites"]:
            print(
                f"round {round_record['round']} {site['site']}: n_train={site['n_train']} "
                f"loss={site['train_loss']:.4f} val_before={site['val_before']}"
            )
    for entry in result["final"]:
        print(f"final {entry['site']}: {entry['val']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.decompress(base64.b64decode(result["state_dict"])))
    print(f"weights written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
