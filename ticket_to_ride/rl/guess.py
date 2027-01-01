"""A guess at the other side's tickets: how likely each hand of them is, from how it has played.

Look-ahead (`lookahead.py`) plays on from redeals of what its seat cannot see. Dealt evenly,
the other side's tickets seldom fit the track it has built, and the playouts then misjudge it
(docs/GOTCHAS.md, "A playout's win rate is not a chance of winning"). This says how likely each
hand is, and the redeals are drawn from that.

It asks two who know different things:

* **Our own network**, by Bayes' rule. With this hand, how likely would it have been to choose as
  the other side did at the opening, and then to make every claim the other side made? Nothing
  says better how our network plays. Of a stranger it knows no more than even odds do.
* **A small network that knows what track says of tickets** (`ticket_net.py`), of anyone who lays
  track for them.

The better our network explains the other side's play, the more its answer counts: as much as
the chance it gives the whole of it, against that of a stranger who makes each claim with a
chance of e^-4. After a few claims the guess is nearly all the one or nearly all the other.

**A guess reads a `ttr_rust.Record`, which is all that a seat has seen of a game, and a random
stream of its own.** One that reads anything else does not look broken, it looks strong.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
import ttr_rust
from torch.nn import functional

from ticket_to_ride.rl import nets, ticket_net
from ticket_to_ride.rl.encode import contract, width


@dataclass(frozen=True)
class Settings:
    """A guess's numbers."""

    #: The share of even odds mixed in, for what both get wrong. 1 deals evenly, which is what a
    #: guess has to beat.
    even: float = 0.05
    #: The chance that the opening choice had nothing to do with our network's opinion of it.
    #: Without it, a side that keeps three tickets, as our network never does, could hold only
    #: what our network happens to hate least.
    opening: float = 0.05
    #: The same for each claim.
    claim: float = 0.01
    #: A stranger's chance of making the claim it made, as a logarithm. Our network gives its own
    #: claims about -1.6 on average, and those of the heuristic bots about -7.5. DeepTTR's get
    #: -4.5, and there the guess is better off without our network: -3 is on trial
    #: (`lookahead.BOLD`).
    stranger: float = -4.0
    #: How many ways the other side's cards may have come to it.
    histories: int = 32
    #: Our network tries every hand on this many of them, and only this many of the likeliest on
    #: the rest. The others are out of it by then, and most of the work would go into them.
    screen: int = 2
    finalists: int = 200


class Guess:
    """How likely each hand of tickets is to be the other side's, from what a seat has seen."""

    def __init__(self, net: nets.MLPPolicy, map_name: str, settings: Settings) -> None:
        self.settings = settings
        self.ours = Ours(net, map_name, settings)
        self.anyone = ticket_net.load()

    def __call__(
        self, record: ttr_rust.Record, rng: ttr_rust.Rng
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Every hand it may hold (uint32 masks, ascending) and how likely each is (float64,
        adding up to 1). `None` if it has not chosen yet, or holds too many to list its hands."""
        if not 1 < record.held <= ttr_rust.LISTED:
            return None
        hands, p = self.anyone.guess(record)
        # Our network never draws tickets later on, so of a side that has it knows nothing.
        if record.held == record.kept:
            ours, trust = self.ours(record, hands, rng)
            p = trust * ours + (1.0 - trust) * p
        return hands, (1.0 - self.settings.even) * p + self.settings.even / len(hands)


class Ours:
    """What our own network makes of each hand the other side may have held since the opening.

    Only claims count. A card drawn says little about tickets, and a guess at the cards that is
    a little off then blames the tickets for it.
    """

    def __init__(self, net: nets.MLPPolicy, map_name: str, settings: Settings) -> None:
        assert settings.histories > settings.screen
        self.settings = settings
        self.net, self.first, self.rest = net, net.trunk[0], net.trunk[1:]
        self.width = width(map_name, net.reads)
        self.board = contract(map_name)
        game = ttr_rust.Game(map_name)
        moves = [game.decode_action(action) for action in range(self.board.n_actions)]
        self.claims = {a for a, move in enumerate(moves) if move.kind == "claim"}
        #: What each KEEP keeps of an offer.
        self.keeps = {a: move.offer_indices for a, move in enumerate(moves) if move.kind == "keep"}

    def __call__(
        self, record: ttr_rust.Record, hands: np.ndarray, rng: ttr_rust.Rng
    ) -> tuple[np.ndarray, float]:
        """How likely each of `hands` is if the other side plays as our network does, and how
        likely it is that it does."""
        numbers = self.settings
        cards = np.frombuffer(record.card_histories(numbers.histories, rng), np.uint8)
        cards = cards.reshape(numbers.histories, 1 + len(record.actions()), -1)
        # Whole histories are averaged, never one claim at a time: the cards that explain one
        # claim are the cards it had left for the next.
        claims = self.played(record, hands, cards)
        logp = np.logaddexp.reduce(claims, axis=0) - np.log(len(claims))
        kept = self.kept(record, hands, cards[:, 0])
        logp += np.log((1.0 - numbers.opening) * kept + numbers.opening / len(hands))

        total = np.logaddexp.reduce(logp)
        stranger = numbers.stranger * sum(a in self.claims for a in record.actions())
        return np.exp(logp - total), float(np.exp(total - np.logaddexp(total, stranger)))

    @torch.inference_mode()
    def kept(self, record: ttr_rust.Record, hands: np.ndarray, cards: np.ndarray) -> np.ndarray:
        """How likely our network was to keep each of `hands` at the opening: the mean over
        every offer the other side may have had."""
        tickets = [t for t in range(record.offered.bit_length()) if record.offered >> t & 1]
        offers = np.array(list(combinations(tickets, 3)), np.uint8)
        obs = np.empty((len(offers), self.width), np.float32)
        mask = np.empty((1, self.board.n_actions), np.uint8)
        record.encode_opening(offers, cards, obs, mask)
        seen = torch.from_numpy(obs)
        legal, p = self.policy(self.net.features(seen)[None], seen, mask)

        total = np.zeros(len(hands))
        bits = np.uint32(1) << offers.astype(np.uint32)
        for action, chance in zip(legal.tolist(), p[0].double().numpy().T, strict=True):
            slots = self.keeps[action]
            if len(slots) == record.kept:
                hand = bits[:, slots].sum(1)
                at = np.searchsorted(hands, hand).clip(max=len(hands) - 1)
                listed = hands[at] == hand  # Not if one of its tickets has been seen since.
                total += np.bincount(at[listed], chance[listed], len(hands))
        return total / len(offers)

    def played(self, record: ttr_rust.Record, hands: np.ndarray, cards: np.ndarray) -> np.ndarray:
        """How likely our network was to make all the claims since, `[card histories, hands]`, as
        a logarithm. Most hands are tried on the first few histories only."""
        screen = self.settings.screen

        def chances(hands: np.ndarray, cards: np.ndarray) -> np.ndarray:
            total = np.zeros((len(cards), len(hands)))
            floor = self.settings.claim
            for i, action in enumerate(record.actions()):
                if action in self.claims:
                    p = self.claimed(record, i, action, hands, cards[:, 1 + i])
                    total += np.log((1.0 - floor) * p + floor / 20)  # One of some 20 legal moves.
            return total

        # Repeated, so that being tried on fewer histories does not itself count against a hand.
        out = np.resize(chances(hands, cards[:screen]), (len(cards), len(hands)))
        order = np.argsort(-np.logaddexp.reduce(out[:screen]), kind="stable")
        best = order[: self.settings.finalists]
        out[screen:, best] = chances(hands[best], cards[screen:])
        return out

    @torch.inference_mode()
    def claimed(
        self, record: ttr_rust.Record, i: int, claim: int, hands: np.ndarray, cards: np.ndarray
    ) -> np.ndarray:
        """How likely our network was to make `claim` at decision `i`, for each of `cards` with
        each of `hands`: `[cards, hands]`.

        What it reads is a part for the tickets plus a part for the cards
        (`ttr_core::hands::encode_decision`), and so is what its first layer makes of it. That
        layer runs once for each hand and once for each of `cards`, and the rest of the network
        on every sum of the two. Its route scorer, if it has one, reads nothing of the cards
        (`encode.route_inputs`) and runs once for each hand too.
        """
        cards, which = np.unique(cards, axis=0, return_inverse=True)  # Many histories agree.
        obs = np.empty((len(hands) + len(cards), self.width), np.float32)
        mask = np.empty((len(cards), self.board.n_actions), np.uint8)
        record.encode_decision(i, hands, cards, obs, mask)
        seen = torch.from_numpy(obs)
        x = self.first(seen[:, : self.net.obs_size])
        h = self.rest(x[: len(hands)] + (x[len(hands) :] - x[0])[:, None])
        legal, p = self.policy(h, seen[: len(hands)], mask)
        return p[..., np.searchsorted(legal, claim)].double().numpy()[which]

    def policy(
        self, h: torch.Tensor, seen: torch.Tensor, mask: np.ndarray
    ) -> tuple[np.ndarray, torch.Tensor]:
        """The moves that are legal in any row of `mask`, and how likely our network is to make
        each after `h` (`[rows of mask, hands, width]`), which is what it makes of a hand seen as
        in `seen` (`[hands, ...]`): `[rows of mask, hands, moves]`. The other moves are most of
        them, and most of the work."""
        legal = np.flatnonzero(mask.any(0))
        head = self.net.logits
        logits = functional.linear(h, head.weight[legal], head.bias[legal])
        illegal = torch.from_numpy(mask[:, None, legal] == 0)
        logits.masked_fill_(illegal, nets.MASKED)
        if self.net.routes is not None and self.net.routes.late(seen).any():
            logits += self.net.claims(seen, logits, torch.from_numpy(legal))
            logits.masked_fill_(illegal, nets.MASKED)
        return legal, torch.softmax(logits, -1)
