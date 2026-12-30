"""Self-describing checkpoints (PLAN.md §10).

A checkpoint carries everything needed to rebuild and judge its network without the run
that made it: the architecture, the encoder contract it was trained against, the config,
the optimizer, the step, provenance, and its last panel rating. Loading under a different
contract -- a changed feature, a reshaped observation, another board -- is a hard error,
because the alternative is a checkpoint that silently plays garbage and corrupts every
rating it touches. An observation that only *gained* features at its end is not different:
the network goes on reading the ones it learned (`encode.leading`). It can play and be
played against, but not trained further, since a trainer builds the full-size network.

Writes go to a temporary file and are renamed into place, so a run killed mid-save leaves
the previous file intact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ticket_to_ride.rl import nets
from ticket_to_ride.rl.encode import Contract, leading

FORMAT_VERSION = 1


class CheckpointMismatchError(RuntimeError):
    """A checkpoint trained against a different encoder contract than this build's."""


def save(path: Path, payload: dict[str, Any]) -> None:
    """Write `payload` atomically. It must hold at least `arch`, `contract`, `model`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"format_version": FORMAT_VERSION, **payload}, tmp)
    tmp.replace(path)


def load(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Read a checkpoint and check it against this build's contract."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("format_version") != FORMAT_VERSION:
        raise CheckpointMismatchError(
            f"{path}: checkpoint format {payload.get('format_version')!r}, this build reads "
            f"{FORMAT_VERSION}"
        )
    saved = Contract(**payload["contract"])
    if problems := leading(saved).mismatch(saved):
        raise CheckpointMismatchError(
            f"{path} was trained against a different encoder contract than this build's "
            f"({'; '.join(problems)}). Refusing to load it: it would play on inputs it "
            "never learned."
        )
    return payload


def model(payload: dict[str, Any], device: str = "cpu") -> nn.Module:
    """The network a loaded checkpoint describes, weights in, in eval mode."""
    net = nets.build(payload["arch"])
    net.load_state_dict(payload["model"])
    return net.to(device).eval()
