"""Helpers to drive the ``v6-infrastructure-sh`` harness from Python.

The harness is referenced by path, never vendored. Everything it needs from us is a node profile
file with absolute paths, handed over through the ``NODES_CONFIG`` environment variable, so the
harness checkout stays untouched.
"""

import json
import os
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INFRA_CONFIG = REPO_ROOT / "tests" / "infra" / "config.env"
NODES_TEMPLATE = REPO_ROOT / "tests" / "infra" / "nodes.aaimcoc.env.template"
TERMINAL_STATUSES = {
    "completed",
    "failed",
    "crashed",
    "killed",
    "start failed",
    "non-existing Docker image",
}


def read_env_file(path: Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines, ignoring comments and blanks."""
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class HarnessConfig:
    """Resolved locations and names for one harness session."""

    infra_dir: Path
    pinned_sha: str
    image: str
    server_url: str
    server_port: int
    api_path: str
    collaboration: str

    @classmethod
    def load(cls) -> "HarnessConfig":
        """Read ``tests/infra/config.env`` with environment overrides."""
        values = read_env_file(INFRA_CONFIG)
        infra_dir = Path(os.environ.get("V6_INFRA_DIR", values["V6_INFRA_DIR"]))
        if not infra_dir.is_absolute():
            infra_dir = (REPO_ROOT / infra_dir).resolve()
        return cls(
            infra_dir=infra_dir,
            pinned_sha=values["V6_INFRA_SHA"],
            image=os.environ.get("ALGORITHM_IMAGE", values["ALGORITHM_IMAGE"]),
            server_url=values["SERVER_URL"],
            server_port=int(values["SERVER_PORT"]),
            api_path=values["API_PATH"],
            collaboration=values["COLLABORATION_NAME"],
        )

    @property
    def infrastructure_dir(self) -> Path:
        """The folder holding ``infra.sh``."""
        return self.infra_dir / "infrastructure"

    def head_sha(self) -> str | None:
        """Current commit of the harness checkout, if it is a git repository."""
        try:
            return subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.infra_dir,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None


def render_nodes_file(sites: dict[str, Path], target: Path) -> dict[str, str]:
    """Write a harness node profile for ``sites`` (org name to node folder); return api keys."""
    template = [
        line
        for line in NODES_TEMPLATE.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ][0]
    api_keys = {org: str(uuid.uuid4()) for org in sites}
    lines = [
        template.format(org=org, api_key=api_keys[org], data=str(folder.resolve()))
        for org, folder in sites.items()
    ]
    target.write_text("\n".join(lines) + "\n")
    return api_keys


def harness_env(nodes_file: Path, venv_path: Path | None = None) -> dict[str, str]:
    """Environment for ``infra.sh`` calls: CI mode, no UI, our node profile.

    ``RUN_CONTEXT_FILE`` is off because the harness only accepts csv primaries with the
    experimental run-context feature, and the algorithm reads its folder database directly.
    """
    env = {
        **os.environ,
        "NODES_CONFIG": str(nodes_file.resolve()),
        "ENVIRONMENT": "CI",
        "UI_ENABLED": "false",
        "RUN_CONTEXT_FILE": "false",
        "PYTHON_INTERPRETER": os.environ.get("PYTHON_INTERPRETER", "python3.12"),
    }
    if venv_path is not None:
        env["VENV_PATH"] = str(venv_path)
    return env


def infra(config: HarnessConfig, command: str, env: dict[str, str], timeout: int = 1800) -> None:
    """Run one ``infra.sh`` command, streaming its output, and fail loudly on error."""
    subprocess.run(
        ["./infra.sh", command],
        cwd=config.infrastructure_dir,
        env=env,
        check=True,
        timeout=timeout,
    )


def docker_build(config: HarnessConfig) -> None:
    """Build the algorithm image from ``algorithm/``."""
    subprocess.run(
        ["docker", "build", "-t", config.image, str(REPO_ROOT / "algorithm")],
        check=True,
        timeout=1800,
    )


def wait_for_nodes(client, expected: int, deadline_s: float = 300) -> None:
    """Block until ``expected`` nodes report online, or raise."""
    start = time.monotonic()
    while time.monotonic() - start < deadline_s:
        nodes = client.node.list(is_online=True)
        online = nodes.get("data", nodes) if isinstance(nodes, dict) else nodes
        if len(online) >= expected:
            return
        time.sleep(3)
    raise TimeoutError(f"fewer than {expected} nodes came online within {deadline_s:.0f}s")


def wait_for_task(client, task_id: int, deadline_s: float, interval_s: float = 5) -> str:
    """Poll a task until it reaches a terminal status; return that status."""
    start = time.monotonic()
    while True:
        task = client.task.get(task_id)
        status = str(task.get("status", "")).lower()
        if status in TERMINAL_STATUSES:
            return status
        if time.monotonic() - start > deadline_s:
            raise TimeoutError(f"task {task_id} still '{status}' after {deadline_s:.0f}s")
        time.sleep(interval_s)


def decode_results(client, task_id: int) -> list[dict]:
    """Fetch and JSON-decode every run result of a task."""
    payload = client.result.from_task(task_id)
    runs = payload.get("data", payload) if isinstance(payload, dict) else payload
    decoded = []
    for run in runs:
        raw = run.get("result") if isinstance(run, dict) else run
        if raw is None:
            decoded.append(None)
        elif isinstance(raw, str):
            decoded.append(json.loads(raw))
        else:
            decoded.append(raw)
    return decoded
