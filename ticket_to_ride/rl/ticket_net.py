"""What track says of tickets: a small network's guess at the other side's hand.

A hand's score is the sum of a score for each of its tickets and one for each two of them. That is
simple enough for `ttr_rust.score_hands` to list every hand there is, and it can say what scores
of single tickets cannot: two tickets that one claim was made for explain it only once.

**It reads every ticket alike:** what the ticket still costs the other side, and for each claim,
how long a detour the ticket's way would have made through it. It cannot learn which tickets a
player likes or where on the board they lie, so what it has learned holds for players it never saw,
as long as they lay track for their tickets. A network a hundred times its size that sees the whole
board does better on the players it was fitted on, and worse on H6, which neither was. Of a player
who hardly makes a ticket it knows less than even odds do (docs/WORKLOG.md, 2026-12-31).

It starts out from the trains that a hand would have wasted. Untrained, it is a rule of thumb:
nobody lays track for nothing.

`tools/fit_tickets.py` plays the games it is fitted on, and writes `data/tickets.pt`.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np
import torch
import ttr_rust
from torch import nn
from torch.nn import functional

import ticket_to_ride

WEIGHTS = Path(ticket_to_ride.__file__).parent / "data" / "tickets.pt"

#: What `Record.features` writes, in its order, and what to divide it by to bring it all to one
#: size: numbers about the game, about each ticket, about each claim, and then about each ticket
#: beside each claim, the detours first and what the tickets cost after.
GAME = (80, 45, 45, 20, 20, 5, 3, 1, 3, 80, 3)
TICKET = (20, 1)
CLAIM = (10, 80, 6, 6, 5)
DETOUR, COST = 10, 20
CLAIMS = 20

#: How much less likely a hand is for each train wasted, before any training.
BETA = 0.4


class TicketNet(nn.Module):
    """A score for every ticket, and one for every two."""

    def __init__(self) -> None:
        super().__init__()
        self.ticket = nn.Sequential(
            nn.Linear(len(TICKET) + 1 + len(GAME), 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        beside = 5 + len(TICKET) + len(CLAIM) + 1 + len(GAME)
        self.claim = nn.Sequential(nn.Linear(beside, 32), nn.ReLU(), nn.Linear(32, 8))
        # Zero here and not in `claim`, or neither would ever move.
        self.one = nn.Parameter(torch.zeros(8))
        self.two = nn.Parameter(torch.zeros(8))
        self.beta = nn.Parameter(torch.tensor(BETA).expm1().log())
        for start in self.ticket[-1].parameters():
            nn.init.zeros_(start)

    def forward(
        self, features: torch.Tensor, waste: torch.Tensor, held: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`[B, T]` and `[B, T, T]` from `Record.features` `[B, F]`, `Record.pair_waste`
        `[B, T, T]` and how many tickets the other side holds `[B]`."""
        n = waste.shape[-1]
        sizes = [len(GAME), n * len(TICKET), CLAIMS * len(CLAIM), CLAIMS * n, CLAIMS * n]
        game, ticket, claims, detours, costs = features.split(sizes, 1)
        game = game / game.new_tensor(GAME)
        ticket = ticket.unflatten(1, (n, -1)) / ticket.new_tensor(TICKET)
        claims = claims.unflatten(1, (CLAIMS, -1)) / claims.new_tensor(CLAIM)

        alone = waste.diagonal(dim1=1, dim2=2)[..., None] / 10
        every = game[:, None].expand(-1, n, -1)
        single = self.ticket(torch.cat([ticket, alone, every], 2))[..., 0]

        # Every claim beside every ticket. A claim is made for one ticket, or for two at once.
        row, c = torch.nonzero(claims[..., 0], as_tuple=True)
        claim = claims[row, c]
        detour = detours.unflatten(1, (CLAIMS, n))[row, c] / DETOUR
        cost = costs.unflatten(1, (CLAIMS, n))[row, c] / COST
        of_use = (claim[:, :1] - detour).clamp_min(0)
        beside = torch.stack([detour, detour == 0, of_use, cost, cost == 0], 2)
        its = torch.cat([claim, c[:, None] / 10], 1)[:, None].expand(-1, n, -1)
        says = self.claim(torch.cat([beside, ticket[row], its, every[row]], 2))
        single = single.index_add(0, row, says @ self.one)
        pair = torch.zeros_like(waste).index_add(0, row, (says * self.two) @ says.mT)

        # A pair's waste counts once for each ticket beside it.
        return single, pair - functional.softplus(self.beta) * waste / (held - 1)[:, None, None]

    def guess(self, record: ttr_rust.Record) -> tuple[np.ndarray, np.ndarray]:
        """Every hand the other side may hold (uint32 masks, ascending), and how likely each is
        (float64)."""
        features = np.frombuffer(record.features(), np.uint8)
        waste = np.frombuffer(record.pair_waste(), np.int16)
        n = round(len(waste) ** 0.5)
        return self.hands(features, waste.reshape(n, n), record.held, record.possible)

    @torch.inference_mode()
    def hands(
        self, features: np.ndarray, waste: np.ndarray, held: int, possible: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """The same, from what `Record` says."""
        single, pair = self(
            torch.tensor(features[None], dtype=torch.float32),
            torch.tensor(waste[None], dtype=torch.float32),
            torch.tensor([held]),
        )
        hands, scores = ttr_rust.score_hands(
            possible, held, single[0].double().numpy(), pair[0].double().numpy()
        )
        logits = torch.frombuffer(bytearray(scores), dtype=torch.float64)
        return np.frombuffer(hands, np.uint32), logits.softmax(0).numpy()


@cache
def load(path: Path = WEIGHTS) -> TicketNet:
    """The network as it was fitted. Read once, like the code it goes with: a server that runs on
    while the file is written anew plays on as it did."""
    net = TicketNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()
