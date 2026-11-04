import torch

from v6_aaimcoc.model import ClamSB, embed_dim_of, expected_state_dict_keys
from v6_aaimcoc.serialize import fedavg, state_dict_from_str, state_dict_to_str


def test_state_dict_keys_match_reference_layout() -> None:
    model = ClamSB(embed_dim=32, n_classes=2)
    assert sorted(model.state_dict()) == sorted(expected_state_dict_keys(2))
    assert embed_dim_of(model.state_dict()) == 32


def test_forward_shapes_and_instance_loss() -> None:
    model = ClamSB(embed_dim=16, n_classes=2, k_sample=4)
    features = torch.randn(20, 16)
    logits, attention, instance_loss = model(features, torch.tensor(1))
    assert logits.shape == (1, 2)
    assert attention.shape == (1, 20)
    assert torch.isclose(attention.sum(), torch.tensor(1.0))
    assert instance_loss.item() > 0
    _, _, no_loss = model(features)
    assert no_loss.item() == 0


def test_tiny_bag_does_not_crash() -> None:
    model = ClamSB(embed_dim=8, n_classes=2, k_sample=8)
    logits, _, loss = model(torch.randn(1, 8), torch.tensor(0))
    assert logits.shape == (1, 2)
    assert loss.item() == 0


def test_serialize_roundtrip() -> None:
    model = ClamSB(embed_dim=8)
    restored = state_dict_from_str(state_dict_to_str(model.state_dict()))
    for key, value in model.state_dict().items():
        assert torch.equal(restored[key], value)


def test_fedavg_is_weighted() -> None:
    a = {"w": torch.tensor([0.0, 0.0]), "n": torch.tensor(1)}
    b = {"w": torch.tensor([4.0, 8.0]), "n": torch.tensor(2)}
    averaged = fedavg([(a, 1.0), (b, 3.0)])
    assert torch.allclose(averaged["w"], torch.tensor([3.0, 6.0]))
    assert averaged["n"].item() == 1
