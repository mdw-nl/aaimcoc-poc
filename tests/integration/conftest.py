"""Session fixture that brings up server plus nodes on synthetic data and tears them down."""

import os
import shutil
import warnings
from pathlib import Path

import pytest

from aaimcoc_pipeline.synth import SynthConfig, generate
from tests.integration import harness

ORGS = tuple(os.environ.get("AAIMCOC_TEST_ORGS", "alpha,beta").split(","))
KEEP_ENV = os.environ.get("KEEP_ENV") == "1"


@pytest.fixture(scope="session")
def harness_config() -> harness.HarnessConfig:
    config = harness.HarnessConfig.load()
    if not (config.infrastructure_dir / "infra.sh").exists():
        pytest.skip(f"harness not found at {config.infra_dir}; set V6_INFRA_DIR")
    if shutil.which("docker") is None:
        pytest.skip("docker is not available")
    head = config.head_sha()
    if head and head != config.pinned_sha:
        warnings.warn(
            f"harness at {config.infra_dir} is {head[:12]}, verified against "
            f"{config.pinned_sha[:12]}",
            stacklevel=1,
        )
    return config


@pytest.fixture(scope="session")
def synthetic_sites(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = (
        harness.REPO_ROOT / "data" / "synth"
        if KEEP_ENV
        else tmp_path_factory.mktemp("aaimcoc-synth")
    )
    if root.exists():
        shutil.rmtree(root)
    generate(SynthConfig(out_dir=root, orgs=ORGS, seed=1))
    return {org: root / org for org in ORGS}


@pytest.fixture(scope="session")
def federation(
    harness_config: harness.HarnessConfig,
    synthetic_sites: dict[str, Path],
    tmp_path_factory: pytest.TempPathFactory,
):
    """A running harness with one node per synthetic site; yields an authenticated client."""
    from vantage6.client import Client

    work = tmp_path_factory.mktemp("aaimcoc-harness")
    nodes_file = work / "nodes.aaimcoc.env"
    harness.render_nodes_file(synthetic_sites, nodes_file)
    env = harness.harness_env(nodes_file)

    harness.docker_build(harness_config)
    harness.infra(harness_config, "preflight", env, timeout=300)
    harness.infra(harness_config, "up", env)
    try:
        client = Client(
            harness_config.server_url,
            harness_config.server_port,
            harness_config.api_path,
            log_level="warn",
        )
        first = ORGS[0]
        client.authenticate(f"{first}-user", f"{first}-password")
        client.setup_encryption(None)
        harness.wait_for_nodes(client, expected=len(ORGS))
        yield client
    finally:
        if KEEP_ENV:
            print(f"\nKEEP_ENV=1: harness left running; node profile at {nodes_file}")
        else:
            harness.infra(harness_config, "down", env, timeout=600)
