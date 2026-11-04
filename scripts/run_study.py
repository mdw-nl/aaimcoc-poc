"""Submit a federated training run and save the trained weights.

Against the local harness (``./infra.sh up`` with an aaimcoc node profile, or the integration
test left running with ``KEEP_ENV=1``) the defaults from ``tests/infra/config.env`` apply::

    uv run python scripts/run_study.py --rounds 5 --embed-dim 1536 --orgs alpha beta

Against a real server, name it, the collaboration, the published image and your user; the
password is read from ``V6_PASSWORD`` so it never lands in shell history::

    V6_PASSWORD=... uv run python scripts/run_study.py --server https://server.example
        --port 443 --collaboration aaimcoc --image ghcr.io/mdw-nl/aaimcoc-poc/v6-aaimcoc@sha256:...
        --user tim --orgs site-a site-b --rounds 3 --embed-dim 1536

``central`` runs on the first organisation in ``--orgs`` unless ``--aggregator`` names another;
that organisation needs a running node with a ``default`` database. Pass ``--private-key`` when
the collaboration is encrypted.
"""

import argparse
import base64
import gzip
import json
import os
import sys
from pathlib import Path

from vantage6.client import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.integration import harness  # noqa: E402 — needs the repo root on sys.path first


def parse_args() -> argparse.Namespace:
    """Command-line options; server, collaboration and image default to the harness."""
    defaults = harness.HarnessConfig.load()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    server = parser.add_argument_group("server")
    server.add_argument("--server", default=defaults.server_url, help="scheme and host")
    server.add_argument("--port", type=int, default=defaults.server_port)
    server.add_argument("--api-path", default=defaults.api_path)
    server.add_argument("--collaboration", default=defaults.collaboration, help="by name")
    server.add_argument("--image", default=defaults.image, help="algorithm image reference")
    server.add_argument("--user", default=None, help="defaults to <aggregator>-user (harness)")
    server.add_argument(
        "--private-key", type=Path, default=None, help="RSA key for an encrypted collaboration"
    )
    study = parser.add_argument_group("study")
    study.add_argument("--orgs", nargs="+", default=["alpha", "beta"], help="sites, by name")
    study.add_argument("--aggregator", default=None, help="organisation that runs central")
    study.add_argument("--rounds", type=int, default=3)
    study.add_argument("--local-epochs", type=int, default=1)
    study.add_argument("--embed-dim", type=int, default=1536)
    study.add_argument(
        "--initial-weights", type=Path, default=None, help="a torch state dict (.pt) to start from"
    )
    study.add_argument("--out", type=Path, default=Path("data/aaimcoc_trained_weights.pt"))
    study.add_argument("--deadline", type=int, default=3600, help="seconds to wait")
    return parser.parse_args()


def connect(args: argparse.Namespace) -> Client:
    """Authenticate; the harness password convention is the fallback for the harness only."""
    aggregator = args.aggregator or args.orgs[0]
    user = args.user or f"{aggregator}-user"
    password = os.environ.get("V6_PASSWORD")
    if password is None:
        if args.user is not None:
            raise SystemExit("set V6_PASSWORD for --user")
        password = f"{aggregator}-password"
    client = Client(args.server, args.port, args.api_path, log_level="warn")
    client.authenticate(user, password)
    client.setup_encryption(str(args.private_key) if args.private_key else None)
    return client


def list_collaborations(client: Client) -> list[dict]:
    """Every collaboration the user may see, falling back to their organisation's own."""
    try:
        return client.collaboration.list(scope="global", per_page=100)["data"]
    except Exception:
        return client.collaboration.list(per_page=100)["data"]


def main() -> int:
    """Create the central task, wait, print metrics and write the weights."""
    args = parse_args()
    client = connect(args)
    aggregator = args.aggregator or args.orgs[0]

    collaborations = {c["name"]: c["id"] for c in list_collaborations(client)}
    if args.collaboration not in collaborations:
        raise SystemExit(
            f"collaboration {args.collaboration!r} not found; have {sorted(collaborations)}"
        )
    organizations = {o["name"]: o["id"] for o in client.organization.list(per_page=100)["data"]}
    unknown = [org for org in [aggregator, *args.orgs] if org not in organizations]
    if unknown:
        raise SystemExit(f"organisations {unknown} not found; have {sorted(organizations)}")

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
        collaboration=collaborations[args.collaboration],
        organizations=[organizations[aggregator]],
        name="aaimcoc federated training",
        description=f"{args.rounds} rounds on {args.orgs}, aggregated at {aggregator}",
        image=args.image,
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
