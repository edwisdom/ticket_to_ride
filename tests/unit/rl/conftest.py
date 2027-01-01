"""Fixtures for the trainer's tests: an untrained checkpoint, written the way `ttr train`
writes one."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    """A small, untrained mini network as a self-describing checkpoint."""
    torch = pytest.importorskip("torch")
    from ticket_to_ride.rl import checkpoint, nets  # noqa: PLC0415 -- needs torch
    from ticket_to_ride.rl.encode import before_claims, reading  # noqa: PLC0415

    torch.manual_seed(7)
    terms = reading("mini", before_claims("mini"))
    arch = nets.arch(terms.obs_size, terms.n_actions, [32])
    path = tmp_path / "tiny.pt"
    checkpoint.save(
        path,
        {
            "arch": arch,
            "contract": terms.to_dict(),
            "model": nets.build(arch).state_dict(),
            "config": {"margin_scale": 40.0},
            "step": 0,
        },
    )
    return path
