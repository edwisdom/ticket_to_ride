"""Potential-based shaping on ticket progress (PLAN.md §6.3, scheme B).

Between a seat's consecutive decisions the reward gains `F = Φ(s') - Φ(s)`, and
**`Φ(terminal) ≡ 0`**. Over a game the terms telescope to `-Φ(first decision)`, which is 0
because nothing is held before the opening keep, so the return the policy optimizes is
still the win (Ng, Harada & Russell 1999). Leave the terminal potential non-zero and the
sum becomes `+Φ(end)`: the run would silently be optimizing win plus ticket points.

`Φ` is `coef` times the tickets' estimated settlement, in points, from the seat's own
observation (`remaining_cost` is the encoder's): for each held ticket worth `p`,

    +p once connected, -p once dead, and p - 2 * min(cost, p) cars in between.

So keeping a ticket costs its distance from the network at once, every car of progress on
a ticket within `p` cars of done pays 2 points, and connecting it pays the rest -- the
paper's "-points when kept, +2 x points when completed" (§1), spread over the claims that
earn it.

The value head then learns the shaped value `V - Φ`; `potential` puts `Φ` back wherever
the raw value is wanted (the bootstrap's zero-sum negation, a learned agent's win
probability).
"""

from __future__ import annotations

import torch

from ticket_to_ride.rl.encode import ticket_fields


class TicketPotential:
    def __init__(self, map_name: str, coef: float) -> None:
        self.fields = ticket_fields(map_name)
        self.coef = coef

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        f = self.fields
        block = obs[:, f.offset : f.offset + f.count * f.stride].reshape(-1, f.count, f.stride)
        points = block[..., f.points] * f.max_points
        cost = block[..., f.remaining_cost] * f.trains
        dead = block[..., f.is_dead].bool()
        settle = torch.where(dead, -points, points - 2.0 * torch.minimum(cost, points))
        return self.coef * (block[..., f.held] * settle).sum(-1)
