"""Checkpoints describe themselves and refuse an encoder contract they were not trained on."""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import checkpoint  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.checkpoint import CheckpointMismatchError  # noqa: E402


def test_a_checkpoint_rebuilds_its_network_without_the_run(tiny_checkpoint: Path) -> None:
    payload = checkpoint.load(tiny_checkpoint)
    net = checkpoint.model(payload)
    obs = torch.rand(3, payload["arch"]["kwargs"]["obs_size"])
    mask = torch.ones(3, payload["arch"]["kwargs"]["n_actions"], dtype=torch.bool)
    logits, value, margin = net(obs, mask)
    assert logits.shape == mask.shape and value.shape == margin.shape == (3,)
    again, _, _ = checkpoint.model(checkpoint.load(tiny_checkpoint))(obs, mask)
    assert torch.equal(logits, again)


@pytest.mark.parametrize(
    ("field", "value"),
    [("obs_version", 99), ("obs_layout", "0" * 32), ("n_actions", 1), ("contract_version", 0)],
)
def test_a_different_contract_is_refused(
    tiny_checkpoint: Path, tmp_path: Path, field: str, value: object
) -> None:
    payload = torch.load(tiny_checkpoint, weights_only=False)
    payload["contract"][field] = value
    bad = tmp_path / "bad.pt"
    torch.save(payload, bad)
    with pytest.raises(CheckpointMismatchError, match=field):
        checkpoint.load(bad)


def test_an_unknown_format_is_refused(tiny_checkpoint: Path, tmp_path: Path) -> None:
    payload = torch.load(tiny_checkpoint, weights_only=False)
    payload["format_version"] = 0
    bad = tmp_path / "old.pt"
    torch.save(payload, bad)
    with pytest.raises(CheckpointMismatchError, match="format"):
        checkpoint.load(bad)
