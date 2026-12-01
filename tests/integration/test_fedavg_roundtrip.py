"""Three federated rounds on synthetic sites, then inference with the trained weights."""

import math

import pytest
import torch

from tests.integration import harness
from tests.integration.conftest import ORGS
from v6_aaimcoc.model import ClamSB
from v6_aaimcoc.serialize import state_dict_from_str

N_ROUNDS = 3
MIN_FINAL_AUC = 0.75
TASK_DEADLINE_S = 900


@pytest.mark.integration
def test_fedavg_roundtrip(federation, harness_config: harness.HarnessConfig) -> None:
    client = federation
    collaborations = client.collaboration.list()
    collaboration = next(
        c for c in collaborations["data"] if c["name"] == harness_config.collaboration
    )
    organizations = {o["name"]: o["id"] for o in client.organization.list()["data"]}
    initiating = organizations[ORGS[0]]

    task = client.task.create(
        collaboration=collaboration["id"],
        organizations=[initiating],
        name="aaimcoc integration",
        description="FedAvg of the attention-MIL head on synthetic feature folders",
        image=harness_config.image,
        input_={
            "method": "central",
            "kwargs": {
                "n_rounds": N_ROUNDS,
                "local_epochs": 2,
                "embed_dim": 1536,
                "val_frac": 0.25,
                "min_val_slides": 5,
                "num_threads": 4,
                "seed": 1,
                "organizations": list(ORGS),
            },
        },
        databases=[{"label": "aaimcoc"}],
    )
    status = harness.wait_for_task(client, task["id"], TASK_DEADLINE_S)
    assert status == "completed", f"central task ended with status {status!r}"

    results = harness.decode_results(client, task["id"])
    assert len(results) == 1 and isinstance(results[0], dict), results
    result = results[0]
    assert "error" not in result, result.get("error")
    assert result["n_rounds_completed"] == N_ROUNDS
    assert [r["round"] for r in result["rounds"]] == list(range(1, N_ROUNDS + 1))

    for round_record in result["rounds"]:
        assert sorted(site["site"] for site in round_record["sites"]) == sorted(ORGS)
        for site in round_record["sites"]:
            assert "state_dict" not in site
            assert site["n_train"] > 0
            assert math.isfinite(site["train_loss"])
            assert set(site) <= {
                "site",
                "n_slides",
                "n_train",
                "n_val",
                "encoders",
                "dim",
                "train_loss",
                "val_before",
                "round",
            }

    state = state_dict_from_str(result["state_dict"])
    model = ClamSB(embed_dim=1536)
    model.load_state_dict(state, strict=True)
    assert all(torch.isfinite(value).all() for value in state.values())

    final = {entry["site"]: entry["val"] for entry in result["final"]}
    assert set(final) == set(ORGS)
    for site, metrics in final.items():
        assert metrics is not None, f"{site}: no validation metrics returned"
        assert metrics["auc"] is not None and metrics["auc"] >= MIN_FINAL_AUC, (site, metrics)

    predict_task = client.task.create(
        collaboration=collaboration["id"],
        organizations=[initiating],
        name="aaimcoc integration inference",
        description="predict every synthetic slide with the trained head",
        image=harness_config.image,
        input_={
            "method": "predict",
            "kwargs": {
                "state_dict": result["state_dict"],
                "min_labelled": 1,
                "organizations": list(ORGS),
            },
        },
        databases=[{"label": "aaimcoc"}],
    )
    status = harness.wait_for_task(client, predict_task["id"], TASK_DEADLINE_S)
    assert status == "completed", f"predict task ended with status {status!r}"
    predictions = harness.decode_results(client, predict_task["id"])[0]
    assert "error" not in predictions, predictions.get("error")
    assert predictions["embed_dim"] == 1536
    assert [site["site"] for site in predictions["sites"]] == sorted(ORGS)
    for site in predictions["sites"]:
        assert site["n_slides"] == site["n_labelled"] > 0
        assert len(site["slides"]) == site["n_slides"]
        assert {row["predicted_label"] for row in site["slides"]} <= {"HRP", "HRD"}
        assert site["metrics"]["auc"] is not None and site["metrics"]["auc"] >= MIN_FINAL_AUC
