"""Drive central() through a fake client that runs the partial functions in-process."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from v6_aaimcoc import run_central, run_evaluate, run_partial
from v6_aaimcoc.model import ClamSB
from v6_aaimcoc.serialize import state_dict_from_str, state_dict_to_str


class FakeTaskApi:
    def __init__(self, parent: "FakeClient") -> None:
        self.parent = parent

    def create(self, input_: dict, organizations: list[int], name: str, description: str) -> dict:
        task_id = len(self.parent.results) + 1
        (org_id,) = organizations
        folder, frame = self.parent.sites[org_id]
        kwargs = {**input_["kwargs"], "features_dir": str(folder / "features")}
        function = run_partial if input_["method"] == "partial" else run_evaluate
        self.parent.results[task_id] = [function(frame, **kwargs)]
        return {"id": task_id}


class FakeOrgApi:
    def __init__(self, parent: "FakeClient") -> None:
        self.parent = parent

    def list(self) -> list[dict]:
        return [{"id": org_id, "name": name} for org_id, (name, _) in self.parent.names.items()]


class FakeClient:
    def __init__(self, sites: dict[str, tuple[Path, pd.DataFrame]]) -> None:
        self.names = {index + 1: (name, None) for index, name in enumerate(sites)}
        self.sites = {index + 1: sites[name] for index, name in enumerate(sites)}
        self.results: dict[int, list[Any]] = {}
        self.task = FakeTaskApi(self)
        self.organization = FakeOrgApi(self)

    def wait_for_results(self, task_id: int) -> list[Any]:
        return self.results[task_id]


def test_central_runs_rounds_and_returns_weights(two_sites, monkeypatch) -> None:
    client = FakeClient(two_sites)
    result = run_central(
        client,
        n_rounds=2,
        local_epochs=2,
        embed_dim=24,
        val_frac=0.25,
        min_val_slides=1,
        learning_rate=1e-3,
        dropout=0.0,
        k_sample=4,
        seed=3,
    )
    assert result["n_rounds_completed"] == 2
    assert [site["site"] for site in result["rounds"][0]["sites"]] == ["alpha", "beta"]
    assert all("state_dict" not in site for site in result["rounds"][0]["sites"])
    state = state_dict_from_str(result["state_dict"])
    ClamSB(embed_dim=24).load_state_dict(state, strict=True)
    assert {entry["site"] for entry in result["final"]} == {"alpha", "beta"}
    assert all(entry["val"]["n"] >= 1 for entry in result["final"])


def test_central_rejects_unknown_organization(two_sites) -> None:
    client = FakeClient(two_sites)
    with pytest.raises(ValueError, match="unknown organizations"):
        run_central(client, organizations=["gamma"], embed_dim=24)


def test_central_rejects_mismatched_initial_state(two_sites) -> None:
    client = FakeClient(two_sites)
    wrong = state_dict_to_str(ClamSB(embed_dim=8).state_dict())
    with pytest.raises(ValueError, match="embed_dim"):
        run_central(client, embed_dim=24, initial_state_dict=wrong)


def test_partial_hides_small_validation_sets(site) -> None:
    folder, frame = site
    state = state_dict_to_str(ClamSB(embed_dim=24).state_dict())
    result = run_partial(
        frame,
        state,
        val_frac=0.1,
        min_val_slides=50,
        features_dir=str(folder / "features"),
        site="alpha",
    )
    assert result["val_before"] is None
    assert result["n_train"] > 0 and result["site"] == "alpha"
