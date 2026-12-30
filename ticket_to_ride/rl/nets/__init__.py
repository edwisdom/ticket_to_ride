"""The policy-value networks, built from a self-describing `arch` dict.

A checkpoint stores `{"class": ..., "kwargs": ...}` and `build` turns it back into the
module, so any checkpoint can be loaded months later without the training config that made
it (PLAN.md §10).

Phase 6.0 runs a plain MLP: the observation is already engineered (`remaining_cost`,
the plan, fragility; §6.1), and the 3.4 spike's 2x512 reached H6's level in 23M steps.
§6.2's entity encoder waits until the MLP stalls.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

#: Masked logits. Finite, so `log_softmax` and the entropy stay NaN-free; small enough that
#: `exp` underflows to exactly zero.
MASKED = -1e9


class MLPPolicy(nn.Module):
    """Observation -> ReLU MLP trunk -> masked policy logits, `V_win` and `V_margin`.

    It reads the first `obs_size` features and ignores any after them, which is how a
    checkpoint from before the observation grew still plays (`encode.leading`).

    `V_win` predicts the acting seat's return (+1 win, 0 draw, -1 loss) and drives GAE.
    `V_margin` predicts `tanh(margin / scale)` of the final score margin: an auxiliary head
    (PLAN.md §6.3), trained alongside, never part of the policy's objective.
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: list[int]) -> None:
        super().__init__()
        self.obs_size = obs_size
        layers: list[nn.Module] = []
        width = obs_size
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.trunk = nn.Sequential(*layers)
        self.logits = nn.Linear(width, n_actions)
        self.value = nn.Linear(width, 1)
        self.margin = nn.Linear(width, 1)

    def forward(
        self, obs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(obs[:, : self.obs_size])
        logits = self.logits(h).masked_fill(~mask, MASKED)
        return logits, self.value(h).squeeze(-1), self.margin(h).squeeze(-1)


CLASSES: dict[str, type[nn.Module]] = {"mlp": MLPPolicy}


def arch(obs_size: int, n_actions: int, hidden: list[int]) -> dict[str, Any]:
    """The self-description of an MLP, as checkpoints store it."""
    return {
        "class": "mlp",
        "kwargs": {"obs_size": obs_size, "n_actions": n_actions, "hidden": list(hidden)},
    }


def build(description: dict[str, Any]) -> nn.Module:
    """A fresh module from an `arch` dict."""
    cls = CLASSES.get(description["class"])
    if cls is None:
        raise ValueError(f"unknown network class {description['class']!r}; known: {list(CLASSES)}")
    return cls(**description["kwargs"])


def parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def sample(logits: torch.Tensor) -> torch.Tensor:
    """Gumbel-max over masked logits.

    `Categorical.sample` on MPS returned masked actions (an illegal move, measured in Phase
    3.4; GOTCHAS); an argmax can never pick a `MASKED` logit, on any device.
    """
    noise = torch.rand_like(logits).clamp_(1e-12, 1.0 - 1e-7)
    return (logits - torch.log(-torch.log(noise))).argmax(-1)
