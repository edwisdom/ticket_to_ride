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

    With `tickets`, the number on the board, it also guesses the other side's hand
    (`guess`): another auxiliary head. Nothing that plays reads it.
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: list[int], tickets: int = 0) -> None:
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
        self.tickets = nn.Linear(width, tickets) if tickets else None
        if self.tickets is not None:
            # From zero, so at first it doesn't move the trunk that a trained network brings.
            nn.init.zeros_(self.tickets.weight)
            nn.init.zeros_(self.tickets.bias)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        """The trunk's last layer: what every head reads."""
        return self.trunk(obs[:, : self.obs_size])

    def heads(
        self, h: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.logits(h).masked_fill(~mask, MASKED)
        return logits, self.value(h).squeeze(-1), self.margin(h).squeeze(-1)

    def guess(self, h: torch.Tensor) -> torch.Tensor:
        """For each ticket, how likely the other side is to hold it, as a logit."""
        assert self.tickets is not None, "this network was not trained to guess tickets"
        return self.tickets(h)

    def forward(
        self, obs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.heads(self.features(obs), mask)


class Critic(nn.Module):
    """What the other seat holds, in points of value: a correction to the policy network's own
    value heads from the opponent's cards and tickets. **In training only.**

    A player cannot know how good its position is without knowing what it plays against, so
    much of a game's result looks like luck to its own value head. A value that sees the
    hidden half explains more of the result, and the advantages computed from it (`ppo.py`)
    carry less noise. The policy still reads nothing hidden, and this module is never part of
    what plays.

    Reads the trunk's features, which it does not train, and `VecEnv.observe_hidden`. The last
    layer starts at zero, so training starts from the value the policy network already has.
    """

    def __init__(self, features: int, hidden_size: int, widths: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = features + hidden_size
        for w in widths:
            layers += [nn.Linear(width, w), nn.ReLU()]
            width = w
        last = nn.Linear(width, 2)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.body = nn.Sequential(*layers, last)

    def forward(self, h: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(value, margin)` to add to the network's own."""
        out = self.body(torch.cat([h.detach(), hidden], dim=1))
        return out[:, 0], out[:, 1]


CLASSES: dict[str, type[MLPPolicy]] = {"mlp": MLPPolicy}


def arch(obs_size: int, n_actions: int, hidden: list[int], tickets: int = 0) -> dict[str, Any]:
    """The self-description of an MLP, as checkpoints store it. A network that guesses no
    tickets is described as it was before any did, so its content address stays the same."""
    kwargs: dict[str, Any] = {"obs_size": obs_size, "n_actions": n_actions, "hidden": list(hidden)}
    return {"class": "mlp", "kwargs": kwargs | ({"tickets": tickets} if tickets else {})}


def build(description: dict[str, Any]) -> MLPPolicy:
    """A fresh module from an `arch` dict."""
    cls = CLASSES.get(description["class"])
    if cls is None:
        raise ValueError(f"unknown network class {description['class']!r}; known: {list(CLASSES)}")
    return cls(**description["kwargs"])


def without_guess(description: dict[str, Any]) -> dict[str, Any]:
    """An `arch` dict less the guess at tickets: what two networks share when one can start from
    the other."""
    kwargs = {k: v for k, v in description["kwargs"].items() if k != "tickets"}
    return {**description, "kwargs": kwargs}


def start_from(net: MLPPolicy, weights: dict[str, torch.Tensor]) -> None:
    """Take over the weights of a network that is the same but perhaps for the guess at tickets:
    that one output then starts anew, or is left behind."""
    net.load_state_dict({k: weights.get(k, new) for k, new in net.state_dict().items()})


def parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def sample(logits: torch.Tensor) -> torch.Tensor:
    """Gumbel-max over masked logits.

    `Categorical.sample` on MPS returned masked actions (an illegal move, measured in Phase
    3.4; GOTCHAS); an argmax can never pick a `MASKED` logit, on any device.
    """
    noise = torch.rand_like(logits).clamp_(1e-12, 1.0 - 1e-7)
    return (logits - torch.log(-torch.log(noise))).argmax(-1)
