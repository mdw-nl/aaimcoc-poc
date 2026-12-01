"""Submit a federated training run and save the trained weights, or predict with fixed weights.

``--mode train`` (the default) runs federated averaging and writes the weights; ``--mode predict
--weights file.pt`` sends those weights to the sites and writes one CSV row per slide with the
probability of the positive class and the predicted label.

Against the local harness (``./infra.sh up`` with an aaimcoc node profile, or the integration
test left running with ``KEEP_ENV=1``) the defaults from ``tests/infra/config.env`` apply::

    uv run python scripts/run_study.py --rounds 5 --embed-dim 1536 --orgs alpha beta

Against a real server, name it, the collaboration, the published image and your user; the
script prompts for the password (or reads ``V6_PASSWORD`` when set, for unattended runs)::

    uv run python scripts/run_study.py --server https://server.example
        --port 443 --collaboration aaimcoc --image ghcr.io/mdw-nl/aaimcoc-poc/v6-aaimcoc@sha256:...
        --user tim --orgs site-a site-b --rounds 3 --embed-dim 1536
        --label-map HRD_neg=0 HRD_pos=1

``central`` runs on the first organisation in ``--orgs`` unless ``--aggregator`` names another;
that organisation needs a running node with an ``aaimcoc`` folder database. Pass
``--private-key`` when the collaboration is encrypted.
"""

import argparse
import base64
import csv
import getpass
import gzip
import json
import os
import sys
from pathlib import Path
from typing import Any

from vantage6.client import Client
from vantage6.common.encryption import RSACryptor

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
    server.add_argument(
        "--port", type=int, default=None, help="defaults to 443 for https, 80 for http"
    )
    server.add_argument("--api-path", default=defaults.api_path)
    server.add_argument("--collaboration", default=defaults.collaboration, help="by name")
    server.add_argument("--image", default=defaults.image, help="algorithm image reference")
    server.add_argument("--user", default=None, help="defaults to <aggregator>-user (harness)")
    server.add_argument(
        "--private-key", type=Path, default=None, help="RSA key for an encrypted collaboration"
    )
    server.add_argument(
        "--upload-public-key",
        action="store_true",
        help="replace your organisation's public key on the server with this key's public half",
    )
    server.add_argument(
        "--ignore-offline", action="store_true", help="submit even if a site's node is offline"
    )
    study = parser.add_argument_group("study")
    study.add_argument(
        "--mode",
        choices=("train", "predict"),
        default="train",
        help="train: federated averaging (method central); predict: fixed weights (method predict)",
    )
    study.add_argument(
        "--weights", type=Path, default=None, help="predict: the torch state dict (.pt) to apply"
    )
    study.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="predict: call a slide positive at or above this probability (default: argmax)",
    )
    study.add_argument("--orgs", nargs="+", default=["alpha", "beta"], help="sites, by name")
    study.add_argument("--aggregator", default=None, help="organisation that runs central")
    study.add_argument("--rounds", type=int, default=3)
    study.add_argument("--local-epochs", type=int, default=1)
    study.add_argument("--embed-dim", type=int, default=1536)
    study.add_argument(
        "--label-map",
        nargs="+",
        default=["HRP=0", "HRD=1"],
        metavar="LABEL=CLASS",
        help="label strings in the sites' labels.csv and their class index (1 = HRD positive)",
    )
    study.add_argument(
        "--initial-weights", type=Path, default=None, help="a torch state dict (.pt) to start from"
    )
    study.add_argument(
        "--out",
        type=Path,
        default=None,
        help="train: weights file (default data/aaimcoc_trained_weights.pt); "
        "predict: CSV of predictions (default data/aaimcoc_predictions.csv)",
    )
    study.add_argument("--deadline", type=int, default=3600, help="seconds to wait")
    args = parser.parse_args()
    if args.mode == "predict" and args.weights is None:
        parser.error("--mode predict needs --weights")
    if args.out is None:
        args.out = Path(
            "data/aaimcoc_predictions.csv"
            if args.mode == "predict"
            else "data/aaimcoc_trained_weights.pt"
        )
    if args.port is None:
        if args.server == defaults.server_url:
            args.port = defaults.server_port
        else:
            args.port = 443 if args.server.startswith("https://") else 80
    return args


def parse_label_map(entries: list[str]) -> dict[str, int]:
    """Turn ``LABEL=CLASS`` entries into the algorithm's label map."""
    label_map: dict[str, int] = {}
    for entry in entries:
        label, _, index = entry.partition("=")
        if not label or not index.isdigit():
            raise SystemExit(f"--label-map entry {entry!r} must look like LABEL=CLASS")
        label_map[label] = int(index)
    if sorted(set(label_map.values())) != [0, 1]:
        raise SystemExit("--label-map must map labels onto exactly the classes 0 and 1")
    return label_map


def connect(args: argparse.Namespace) -> Client:
    """Authenticate; prompt for the password unless running against the harness defaults."""
    aggregator = args.aggregator or args.orgs[0]
    user = args.user or f"{aggregator}-user"
    if args.user is None:
        password = f"{aggregator}-password"
    else:
        password = os.environ.get("V6_PASSWORD") or getpass.getpass(f"password for {user}: ")
    client = Client(args.server, args.port, args.api_path, log_level="warn")
    client.authenticate(user, password)
    if args.private_key:
        check_public_key(client, args.private_key, args.upload_public_key)
    client.setup_encryption(str(args.private_key) if args.private_key else None)
    return client


def check_public_key(client: Client, private_key: Path, upload: bool) -> None:
    """Refuse a key whose public half differs from the server's, unless told to upload it.

    The vantage6 client silently uploads the local public key on a mismatch, which breaks every
    node of the organisation that still uses the old key.
    """
    cryptor = RSACryptor(private_key)
    organization = client.organization.get(client.whoami.organization_id)
    server_key = organization.get("public_key")
    if not server_key:
        print(f"organisation {organization['name']!r} has no public key yet; uploading this one")
        return
    if cryptor.verify_public_key(server_key):
        return
    if upload:
        print(f"replacing the public key of {organization['name']!r} on the server")
        return
    raise SystemExit(
        f"{private_key} does not match the public key the server holds for organisation "
        f"{organization['name']!r}. Use the key that organisation's node runs with, or pass "
        "--upload-public-key to replace the server's key (every node of the organisation must "
        "then use this key file)."
    )


def check_nodes_online(client: Client, collaboration_id: int, org_ids: dict[str, int]) -> list[str]:
    """Names of the organisations without an online node in the collaboration."""
    nodes = client.node.list(collaboration=collaboration_id, per_page=100)["data"]
    online = {node["organization"]["id"] for node in nodes if node.get("status") == "online"}
    for name, org_id in org_ids.items():
        print(f"node {name}: {'online' if org_id in online else 'OFFLINE'}")
    return [name for name, org_id in org_ids.items() if org_id not in online]


def list_collaborations(client: Client) -> list[dict]:
    """Every collaboration the user may see, falling back to their organisation's own."""
    try:
        return client.collaboration.list(scope="global", per_page=100)["data"]
    except Exception:
        return client.collaboration.list(per_page=100)["data"]


def print_run_logs(client: Client, task_id: int, tail: int = 60) -> None:
    """Show status and the last log lines of every run of a task and its subtasks."""
    runs = client.run.list(task=task_id, per_page=100)["data"]
    children = client.task.list(parent=task_id, per_page=100)["data"]
    for child in children:
        runs += client.run.list(task=child["id"], per_page=100)["data"]
    for run in runs:
        org = (
            run.get("organization", {}).get("id")
            if isinstance(run.get("organization"), dict)
            else None
        )
        print(f"\nrun {run['id']} task {run['task']['id']} org {org}: {run.get('status')}")
        log = (run.get("log") or "").strip()
        if log:
            print("\n".join(log.splitlines()[-tail:]))
        else:
            print("(no log returned; see the node's own log on its host)")


def encode_weights(path: Path) -> str:
    """Serialise a torch state dict file the way the algorithm expects it."""
    return base64.b64encode(gzip.compress(path.read_bytes())).decode("ascii")


def task_input(args: argparse.Namespace) -> tuple[str, dict[str, Any], str]:
    """The method, its kwargs and a task name for the chosen mode."""
    label_map = parse_label_map(args.label_map)
    if args.mode == "predict":
        kwargs: dict[str, Any] = {
            "state_dict": encode_weights(args.weights),
            "label_map": label_map,
            "organizations": args.orgs,
        }
        if args.threshold is not None:
            kwargs["threshold"] = args.threshold
        return "predict", kwargs, "aaimcoc inference"
    kwargs = {
        "n_rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "embed_dim": args.embed_dim,
        "label_map": label_map,
        "organizations": args.orgs,
    }
    if args.initial_weights:
        kwargs["initial_state_dict"] = encode_weights(args.initial_weights)
    return "central", kwargs, "aaimcoc federated training"


def write_predictions(result: dict[str, Any], out: Path) -> int:
    """Write one CSV row per predicted slide across sites; return the number of rows."""
    out.parent.mkdir(parents=True, exist_ok=True)
    positive = next(
        (label for label, index in result["label_map"].items() if index == 1), "positive"
    )
    columns = ["site", "case_id", "slide_id", f"p_{positive}", "predicted_label", "label"]
    rows = 0
    with out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for site in result["sites"]:
            print(f"{site['site']}: {site['n_slides']} slides, metrics={site['metrics']}")
            for row in site["slides"] or []:
                writer.writerow(
                    [
                        site["site"],
                        row["case_id"],
                        row["slide_id"],
                        f"{row['probabilities'][1]:.4f}",
                        row["predicted_label"],
                        row["label"] if row["label"] is not None else "",
                    ]
                )
                rows += 1
    return rows


def main() -> int:
    """Create the task for the chosen mode, wait, print metrics and write the output file."""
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

    offline = check_nodes_online(
        client,
        collaborations[args.collaboration],
        {name: organizations[name] for name in dict.fromkeys([aggregator, *args.orgs])},
    )
    if offline and not args.ignore_offline:
        raise SystemExit(
            f"no online node for {offline}; the run would wait on them until the deadline. "
            "Pass --ignore-offline to submit anyway."
        )

    method, kwargs, task_name = task_input(args)
    task = client.task.create(
        collaboration=collaborations[args.collaboration],
        organizations=[organizations[aggregator]],
        name=task_name,
        description=f"{method} on {args.orgs}, driven from {aggregator}",
        image=args.image,
        input_={"method": method, "kwargs": kwargs},
        databases=[{"label": "aaimcoc"}],
    )
    print(f"task {task['id']} created; waiting up to {args.deadline}s")
    status = harness.wait_for_task(client, task["id"], args.deadline, interval_s=10)
    print(f"status: {status}")
    if status != "completed":
        print_run_logs(client, task["id"])
        return 1
    results = harness.decode_results(client, task["id"])
    result = results[0] if results else None
    if not isinstance(result, dict) or "error" in (result or {}):
        print(json.dumps(result, indent=2))
        return 1

    if args.mode == "predict":
        rows = write_predictions(result, args.out)
        print(f"{rows} predictions written to {args.out}")
        return 0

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
