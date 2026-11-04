"""Move model weights through vantage6 task inputs and results, and average them.

Results travel as JSON, so a state dict becomes a gzip-compressed, base64-encoded ``torch.save``
blob. Federated averaging weights each site's tensors by its number of training slides.
"""

import base64
import gzip
import io

import torch

StateDict = dict[str, torch.Tensor]


def state_dict_to_str(state_dict: StateDict) -> str:
    """Serialise a state dict to a compact ASCII string."""
    buffer = io.BytesIO()
    torch.save({key: value.detach().cpu() for key, value in state_dict.items()}, buffer)
    return base64.b64encode(gzip.compress(buffer.getvalue())).decode("ascii")


def state_dict_from_str(serial: str) -> StateDict:
    """Inverse of :func:`state_dict_to_str`."""
    raw = gzip.decompress(base64.b64decode(serial.encode("ascii")))
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def fedavg(updates: list[tuple[StateDict, float]]) -> StateDict:
    """Weighted average of state dicts.

    Args:
        updates: pairs of state dict and non-negative weight, in a deterministic order.

    Raises:
        ValueError: on an empty list, zero total weight or mismatched keys.
    """
    if not updates:
        raise ValueError("no updates to average")
    total = float(sum(weight for _, weight in updates))
    if total <= 0:
        raise ValueError("total weight must be positive")
    keys = list(updates[0][0].keys())
    for state, _ in updates[1:]:
        if list(state.keys()) != keys:
            raise ValueError("state dicts have different keys")
    averaged: StateDict = {}
    for key in keys:
        first = updates[0][0][key]
        if not first.is_floating_point():
            averaged[key] = first.clone()
            continue
        accumulator = torch.zeros_like(first, dtype=torch.float64)
        for state, weight in updates:
            accumulator += state[key].to(torch.float64) * (weight / total)
        averaged[key] = accumulator.to(first.dtype)
    return averaged
