"""vantage6 algorithm: federated training and inference of a CLAM-style attention-MIL head.

The task input's ``method`` selects the mode. Training:

- ``central`` runs on one node, drives federated averaging over rounds and returns the final
  weights with per-round metrics.
- ``partial`` runs on every data node: it evaluates the incoming global weights on the node's
  validation slides, trains for a few epochs on its training slides and returns the updated
  weights plus aggregate metrics.
- ``evaluate`` runs on every data node and returns aggregate metrics of given weights only.

Inference with fixed weights:

- ``predict`` runs on one node, sends the weights to every site and collects their answers.
- ``predict_partial`` runs on every data node and returns one probability and predicted label
  per slide, plus aggregate metrics over the slides that have a label. Slides without a label
  are predicted too. Per-slide output leaves the node only when ``return_slides`` is true,
  which is the default; sites that must not share it ask for the aggregate only.

Training shares only state dicts and aggregate numbers. The plain ``run_*`` functions hold the
logic so tests can call them without the vantage6 wrapper.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import torch
from vantage6.algorithm.client import AlgorithmClient
from vantage6.algorithm.tools.decorators import algorithm_client
from vantage6.algorithm.tools.util import info, warn

from v6_aaimcoc.config import NodeSettings
from v6_aaimcoc.data import (
    Slide,
    check_feature_files,
    labelled,
    manifest_from_frame,
    split_cases,
)
from v6_aaimcoc.model import ClamSB, embed_dim_of, expected_state_dict_keys
from v6_aaimcoc.serialize import fedavg, state_dict_from_str, state_dict_to_str
from v6_aaimcoc.train import evaluate as evaluate_slides
from v6_aaimcoc.train import predict_probabilities, train_epoch

DEFAULT_LABEL_MAP = {"HRP": 0, "HRD": 1}


def _resolve_organizations(client: AlgorithmClient, organizations: list[str] | None) -> list[dict]:
    """Pick the organisations to train on, by name, or all in the collaboration."""
    available = client.organization.list()
    if organizations is None:
        if not available:
            raise ValueError("the collaboration has no organizations")
        return available
    if not organizations:
        raise ValueError("organizations must not be empty")
    by_name = {org["name"]: org for org in available}
    unknown = [name for name in organizations if name not in by_name]
    if unknown:
        raise ValueError(f"unknown organizations {unknown}; available: {sorted(by_name)}")
    return [by_name[name] for name in organizations]


def _initial_state(
    initial_state_dict: str | None,
    embed_dim: int,
    n_classes: int,
    dropout: float,
    k_sample: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build or load the round-zero weights and verify their shape."""
    if initial_state_dict is None:
        torch.manual_seed(seed)
        return ClamSB(embed_dim, n_classes, dropout, k_sample).state_dict()
    state = state_dict_from_str(initial_state_dict)
    missing = set(expected_state_dict_keys(n_classes)) - set(state)
    if missing:
        raise ValueError(f"initial_state_dict is missing keys {sorted(missing)}")
    if embed_dim_of(state) != embed_dim:
        raise ValueError(
            f"initial_state_dict expects embed_dim {embed_dim_of(state)}, task says {embed_dim}"
        )
    return state


def _dispatch(
    client: AlgorithmClient, method: str, orgs: list[dict], kwargs: dict[str, Any], name: str
) -> list[dict[str, Any]]:
    """Run one task per organisation so every result carries its site name, and collect them."""
    tasks = []
    for org in orgs:
        task = client.task.create(
            input_={"method": method, "kwargs": {**kwargs, "site": org["name"]}},
            organizations=[org["id"]],
            name=f"{name} ({org['name']})",
            description=name,
        )
        tasks.append((org["name"], task["id"]))
    results = []
    for site, task_id in tasks:
        payload = client.wait_for_results(task_id=task_id)
        result = payload[0] if isinstance(payload, list) and payload else payload
        if not isinstance(result, dict):
            raise RuntimeError(f"{site}: {method} returned no result (node failed?)")
        results.append(result)
    results.sort(key=lambda result: result["site"])
    return results


def run_central(
    client: AlgorithmClient,
    n_rounds: int = 3,
    local_epochs: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    bag_weight: float = 0.7,
    k_sample: int = 8,
    dropout: float = 0.25,
    embed_dim: int = 1536,
    label_map: dict[str, int] | None = None,
    val_frac: float = 0.2,
    min_val_slides: int = 5,
    num_threads: int = 4,
    seed: int = 1,
    initial_state_dict: str | None = None,
    organizations: list[str] | None = None,
) -> dict[str, Any]:
    """Federated averaging of the attention-MIL head across organisations.

    Args:
        client: vantage6 algorithm client (or a test double with the same surface).
        n_rounds: number of federated rounds.
        local_epochs: training epochs per node per round.
        learning_rate: Adam learning rate on every node.
        weight_decay: L2 regularisation on every node.
        bag_weight: weight of the slide-level loss versus the instance-level loss.
        k_sample: patches per side used by the instance-level loss.
        dropout: dropout rate inside the head.
        embed_dim: feature width written by the patch encoder; must match every site.
        label_map: label string to class index, identical at every site.
        val_frac: fraction of cases each node holds out for validation.
        min_val_slides: nodes with fewer validation slides return no validation metrics.
        num_threads: torch CPU threads per node container.
        seed: seed for initial weights, splits and sampling.
        initial_state_dict: optional serialised weights to start from.
        organizations: organisation names to train on; all in the collaboration by default.

    Returns:
        the final serialised weights, per-round site metrics and the final evaluation.
    """
    label_map = label_map or DEFAULT_LABEL_MAP
    n_classes = len(set(label_map.values()))
    orgs = _resolve_organizations(client, organizations)
    info(
        f"Federated AAIMCOC training on {[org['name'] for org in orgs]}: "
        f"{n_rounds} rounds x {local_epochs} local epochs, embed_dim={embed_dim}"
    )
    global_state = _initial_state(initial_state_dict, embed_dim, n_classes, dropout, k_sample, seed)
    shared = {
        "local_epochs": local_epochs,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "bag_weight": bag_weight,
        "k_sample": k_sample,
        "dropout": dropout,
        "label_map": label_map,
        "val_frac": val_frac,
        "min_val_slides": min_val_slides,
        "num_threads": num_threads,
        "seed": seed,
    }

    rounds: list[dict[str, Any]] = []
    for round_num in range(1, n_rounds + 1):
        info(f"Round {round_num}/{n_rounds}")
        partials = _dispatch(
            client,
            "partial",
            orgs,
            {**shared, "state_dict": state_dict_to_str(global_state), "round_num": round_num},
            f"aaimcoc partial round {round_num}",
        )
        trained = [p for p in partials if p["n_train"] > 0]
        if not trained:
            raise RuntimeError(f"round {round_num}: no site had training slides")
        global_state = fedavg(
            [(state_dict_from_str(p["state_dict"]), float(p["n_train"])) for p in trained]
        )
        sites = [{k: v for k, v in p.items() if k != "state_dict"} for p in partials]
        rounds.append(
            {
                "round": round_num,
                "n_train_total": sum(p["n_train"] for p in trained),
                "sites": sites,
            }
        )
        for site in sites:
            info(
                f"  {site['site']}: n_train={site['n_train']} loss={site['train_loss']} "
                f"val_before={site['val_before']}"
            )

    info("Final evaluation of the aggregated weights")
    final = _dispatch(
        client,
        "evaluate",
        orgs,
        {
            "state_dict": state_dict_to_str(global_state),
            "label_map": label_map,
            "val_frac": val_frac,
            "min_val_slides": min_val_slides,
            "num_threads": num_threads,
            "seed": seed,
            "dropout": dropout,
            "k_sample": k_sample,
        },
        "aaimcoc final evaluation",
    )
    return {
        "state_dict": state_dict_to_str(global_state),
        "embed_dim": embed_dim,
        "label_map": label_map,
        "n_rounds_completed": len(rounds),
        "rounds": rounds,
        "final": final,
    }


def _prepare(
    frame: pd.DataFrame,
    state_dict: str,
    label_map: dict[str, int],
    val_frac: float,
    seed: int,
    dropout: float,
    k_sample: int,
    num_threads: int,
    features_dir: Path,
    site: str,
) -> tuple[ClamSB, list[Slide], list[Slide], dict[str, Any]]:
    """Shared setup of partial and evaluate: model, slides, split and provenance."""
    torch.set_num_threads(max(1, num_threads))
    torch.use_deterministic_algorithms(True)
    state = state_dict_from_str(state_dict)
    n_classes = len(set(label_map.values()))
    model = ClamSB(embed_dim_of(state), n_classes, dropout, k_sample)
    model.load_state_dict(state, strict=True)
    slides = manifest_from_frame(frame, label_map, features_dir)
    check = check_feature_files(slides, model.embed_dim)
    train, val = split_cases(slides, val_frac, seed)
    provenance = {
        "site": site,
        "n_slides": len(slides),
        "n_train": len(train),
        "n_val": len(val),
        "encoders": list(check.encoders),
        "dim": check.dim,
    }
    return model, train, val, provenance


def _val_metrics(model: ClamSB, val: list[Slide], min_val_slides: int) -> dict[str, Any] | None:
    """Validation metrics, or ``None`` when the set is too small to share safely."""
    if len(val) < min_val_slides:
        return None
    return evaluate_slides(model, val).as_dict()


def run_partial(
    df: pd.DataFrame,
    state_dict: str,
    round_num: int = 1,
    local_epochs: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    bag_weight: float = 0.7,
    k_sample: int = 8,
    dropout: float = 0.25,
    label_map: dict[str, int] | None = None,
    val_frac: float = 0.2,
    min_val_slides: int = 5,
    num_threads: int = 4,
    seed: int = 1,
    site: str = "site",
    *,
    features_dir: str,
) -> dict[str, Any]:
    """Evaluate the incoming weights, train locally and return the update.

    Args:
        df: the node's manifest (``case_id, slide_id, label``).
        state_dict: serialised global weights from the central function.
        round_num: current round, used to vary the sampling order per round.
        local_epochs: passes over the training slides.
        learning_rate: Adam learning rate.
        weight_decay: L2 regularisation.
        bag_weight: weight of the slide-level loss versus the instance-level loss.
        k_sample: patches per side used by the instance-level loss.
        dropout: dropout rate inside the head.
        label_map: label string to class index.
        val_frac: fraction of cases held out for validation.
        min_val_slides: below this many validation slides no validation metrics are returned.
        num_threads: torch CPU threads.
        seed: seed for the split and the sampling.
        site: name the central function gave this site, echoed back.
        features_dir: folder of ``<slide_id>.h5`` feature files.

    Returns:
        serialised updated weights, slide counts, training loss and validation metrics of the
        incoming weights.
    """
    label_map = label_map or DEFAULT_LABEL_MAP
    model, train, val, provenance = _prepare(
        df,
        state_dict,
        label_map,
        val_frac,
        seed,
        dropout,
        k_sample,
        num_threads,
        Path(features_dir),
        site,
    )
    info(
        f"{site}: {provenance['n_train']} train / {provenance['n_val']} val slides, "
        f"dim={provenance['dim']}, encoders={provenance['encoders']}"
    )
    val_before = _val_metrics(model, val, min_val_slides)
    if not train:
        warn(f"{site}: no training slides; returning the incoming weights")
        return {
            **provenance,
            "state_dict": state_dict,
            "train_loss": None,
            "val_before": val_before,
            "round": round_num,
        }

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    generator = torch.Generator().manual_seed(seed * 100_003 + round_num)
    torch.manual_seed(seed * 100_003 + round_num)
    losses = [
        train_epoch(model, train, optimizer, bag_weight, generator) for _ in range(local_epochs)
    ]
    info(f"{site}: round {round_num} epoch losses {[round(x, 4) for x in losses]}")
    return {
        **provenance,
        "state_dict": state_dict_to_str(model.state_dict()),
        "train_loss": losses[-1],
        "val_before": val_before,
        "round": round_num,
    }


def run_evaluate(
    df: pd.DataFrame,
    state_dict: str,
    label_map: dict[str, int] | None = None,
    val_frac: float = 0.2,
    min_val_slides: int = 5,
    num_threads: int = 4,
    seed: int = 1,
    dropout: float = 0.25,
    k_sample: int = 8,
    site: str = "site",
    *,
    features_dir: str,
) -> dict[str, Any]:
    """Return validation metrics of the given weights on this node, nothing per slide.

    Args:
        df: the node's manifest.
        state_dict: serialised weights to evaluate.
        label_map: label string to class index.
        val_frac: fraction of cases held out for validation; the same split as in training.
        min_val_slides: below this many validation slides no metrics are returned.
        num_threads: torch CPU threads.
        seed: seed of the split.
        dropout: dropout rate inside the head (inactive in evaluation).
        k_sample: patches per side used by the instance-level loss (unused here).
        site: name the central function gave this site, echoed back.
        features_dir: folder of ``<slide_id>.h5`` feature files.
    """
    label_map = label_map or DEFAULT_LABEL_MAP
    model, _, val, provenance = _prepare(
        df,
        state_dict,
        label_map,
        val_frac,
        seed,
        dropout,
        k_sample,
        num_threads,
        Path(features_dir),
        site,
    )
    return {**provenance, "val": _val_metrics(model, val, min_val_slides)}


def run_predict_partial(
    df: pd.DataFrame,
    state_dict: str,
    label_map: dict[str, int] | None = None,
    threshold: float | None = None,
    return_slides: bool = True,
    min_labelled: int = 5,
    num_threads: int = 4,
    dropout: float = 0.25,
    k_sample: int = 8,
    site: str = "site",
    *,
    features_dir: str,
) -> dict[str, Any]:
    """Predict every slide on this node with fixed weights.

    Args:
        df: the node's manifest; the ``label`` column may be absent or partly empty.
        state_dict: serialised weights to predict with.
        label_map: label string to class index; also used to name the predicted class.
        threshold: for two classes, the probability of class 1 at or above which a slide is
            called positive; ``None`` means the most probable class.
        return_slides: include one row per slide in the result. ``False`` returns only the
            aggregate metrics, for sites that may not share per-slide output.
        min_labelled: below this many labelled slides no metrics are returned.
        num_threads: torch CPU threads.
        dropout: dropout rate inside the head (inactive in prediction).
        k_sample: patches per side used by the instance-level loss (unused here).
        site: name the central function gave this site, echoed back.
        features_dir: folder of ``<slide_id>.h5`` feature files.

    Returns:
        provenance, ``metrics`` over the labelled slides or ``None``, and ``slides``: rows with
        ``slide_id``, ``case_id``, ``probabilities``, ``predicted``, ``predicted_label`` and the
        given ``label`` (``None`` when the manifest had none).
    """
    label_map = label_map or DEFAULT_LABEL_MAP
    torch.set_num_threads(max(1, num_threads))
    state = state_dict_from_str(state_dict)
    n_classes = len(set(label_map.values()))
    model = ClamSB(embed_dim_of(state), n_classes, dropout, k_sample)
    model.load_state_dict(state, strict=True)
    slides = manifest_from_frame(df, label_map, Path(features_dir), require_labels=False)
    check = check_feature_files(slides, model.embed_dim)
    with_label = labelled(slides)
    info(
        f"{site}: predicting {len(slides)} slides ({len(with_label)} labelled), "
        f"dim={check.dim}, encoders={list(check.encoders)}"
    )
    if threshold is not None and n_classes != 2:
        raise ValueError("threshold applies to two-class models only")
    names = {index: label for label, index in label_map.items()}
    rows = []
    for slide, probabilities in zip(slides, predict_probabilities(model, slides), strict=True):
        if threshold is None:
            predicted = max(range(n_classes), key=lambda index: probabilities[index])
        else:
            predicted = int(probabilities[1] >= threshold)
        rows.append(
            {
                "slide_id": slide.slide_id,
                "case_id": slide.case_id,
                "probabilities": probabilities,
                "predicted": predicted,
                "predicted_label": names[predicted],
                "label": names[slide.label] if slide.label is not None else None,
            }
        )
    metrics = (
        evaluate_slides(model, with_label).as_dict() if len(with_label) >= min_labelled else None
    )
    return {
        "site": site,
        "n_slides": len(slides),
        "n_labelled": len(with_label),
        "encoders": list(check.encoders),
        "dim": check.dim,
        "metrics": metrics,
        "slides": rows if return_slides else None,
    }


def run_predict(
    client: AlgorithmClient,
    state_dict: str,
    label_map: dict[str, int] | None = None,
    threshold: float | None = None,
    return_slides: bool = True,
    min_labelled: int = 5,
    num_threads: int = 4,
    dropout: float = 0.25,
    k_sample: int = 8,
    organizations: list[str] | None = None,
) -> dict[str, Any]:
    """Send fixed weights to every site and collect their per-slide predictions.

    Args:
        client: vantage6 algorithm client (or a test double with the same surface).
        state_dict: serialised weights to predict with; the embedding width is read from it.
        label_map: label string to class index, identical at every site.
        threshold: see :func:`run_predict_partial`.
        return_slides: see :func:`run_predict_partial`.
        min_labelled: see :func:`run_predict_partial`.
        num_threads: torch CPU threads per node container.
        dropout: dropout rate inside the head (inactive in prediction).
        k_sample: patches per side used by the instance-level loss (unused here).
        organizations: organisation names to predict on; all in the collaboration by default.

    Returns:
        ``embed_dim``, ``label_map`` and ``sites``: one :func:`run_predict_partial` result per
        organisation, sorted by site name.
    """
    label_map = label_map or DEFAULT_LABEL_MAP
    n_classes = len(set(label_map.values()))
    state = state_dict_from_str(state_dict)
    missing = set(expected_state_dict_keys(n_classes)) - set(state)
    if missing:
        raise ValueError(f"state_dict is missing keys {sorted(missing)}")
    embed_dim = embed_dim_of(state)
    orgs = _resolve_organizations(client, organizations)
    info(f"AAIMCOC inference on {[org['name'] for org in orgs]}, embed_dim={embed_dim}")
    sites = _dispatch(
        client,
        "predict_partial",
        orgs,
        {
            "state_dict": state_dict,
            "label_map": label_map,
            "threshold": threshold,
            "return_slides": return_slides,
            "min_labelled": min_labelled,
            "num_threads": num_threads,
            "dropout": dropout,
            "k_sample": k_sample,
        },
        "aaimcoc inference",
    )
    for site in sites:
        info(f"  {site['site']}: {site['n_slides']} slides, metrics={site['metrics']}")
    return {"embed_dim": embed_dim, "label_map": label_map, "sites": sites}


@algorithm_client
def central(client: AlgorithmClient, **kwargs: Any) -> dict[str, Any]:
    """vantage6 entry point wrapping :func:`run_central` with the injected client."""
    return run_central(client, **kwargs)


def _read_manifest(settings: NodeSettings) -> pd.DataFrame:
    """Read ``labels.csv`` from the node's folder database, every column as text."""
    if not settings.labels_path.is_file():
        raise FileNotFoundError(
            f"no labels.csv in the node's aaimcoc database at {settings.data_dir}; "
            "the folder must hold labels.csv and features/<slide_id>.h5"
        )
    return pd.read_csv(settings.labels_path, dtype=str)


def partial(state_dict: str, **kwargs: Any) -> dict[str, Any]:
    """vantage6 entry point wrapping :func:`run_partial` with the node's folder database."""
    settings = NodeSettings()
    frame = _read_manifest(settings)
    return run_partial(frame, state_dict, features_dir=str(settings.features_dir), **kwargs)


def evaluate(state_dict: str, **kwargs: Any) -> dict[str, Any]:
    """vantage6 entry point wrapping :func:`run_evaluate` with the node's folder database."""
    settings = NodeSettings()
    frame = _read_manifest(settings)
    return run_evaluate(frame, state_dict, features_dir=str(settings.features_dir), **kwargs)


@algorithm_client
def predict(client: AlgorithmClient, state_dict: str, **kwargs: Any) -> dict[str, Any]:
    """vantage6 entry point wrapping :func:`run_predict` with the injected client."""
    return run_predict(client, state_dict, **kwargs)


def predict_partial(state_dict: str, **kwargs: Any) -> dict[str, Any]:
    """vantage6 entry point wrapping :func:`run_predict_partial` with the node's folder database."""
    settings = NodeSettings()
    frame = _read_manifest(settings)
    return run_predict_partial(frame, state_dict, features_dir=str(settings.features_dir), **kwargs)
