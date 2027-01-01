#!/usr/bin/env python3
"""Fit the small network that says what track tells of tickets (`ticket_to_ride/rl/ticket_net.py`).

    uv run python tools/fit_tickets.py CHECKPOINT    # rewrite ticket_to_ride/data/tickets.pt

It plays 30,000 games between the network of CHECKPOINT and the heuristic bots, takes some
positions from each, where it knows the real tickets, and fits the small network to them: about
ten minutes in all. People keep three tickets, or draw more of them later on, and the network does
neither, so in some of the games it is made to.

Then it prints how much better than even odds the small network is on new games, by itself. H6 is
in none of the games it is fitted on, so its hands stand for those of a player nobody has seen.
They flatter it a little: H6 is H5 with a plan of its own, and H5 is in them.

The file is a part of who every `look:` agent is (`lookahead.fingerprint`). A new one makes new
players of them all, once the server is started again, and their unfinished games there cannot be
played on.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import ttr_rust
from torch.nn import functional

from ticket_to_ride.rl import checkpoint, nets
from ticket_to_ride.rl.encode import KINDS, action_kinds, before_claims
from ticket_to_ride.rl.guess import Settings
from ticket_to_ride.rl.lookahead import RULE
from ticket_to_ride.rl.ticket_net import WEIGHTS, TicketNet

#: Who plays whom, and how many games. `net` plays the network's favourite moves, and `drawn`
#: draws them from its policy. `three` is `net` made to keep all three of its first tickets, and
#: `late` is `net` made to draw tickets once more, at any time, and to keep any of them.
FITTED = {
    ("net", "net"): 12_000,
    ("drawn", "drawn"): 4_000,
    ("three", "net"): 3_200,
    ("late", "net"): 3_200,
    ("late", "three"): 2_400,
    ("net", "h3"): 1_600,
    ("net", "h5"): 1_600,
    ("h3", "h4"): 1_600,
}
#: It is judged on new games of all those and of these.
UNSEEN = (("net", "h6"), ("h5", "h6"))
JUDGED = 800

#: The first deck of all, and how far apart those of two pairs of players are; the decks to judge
#: by come after the ones to fit on. No match and no training run is dealt from these.
DECKS, APART = 4_000_000_000, 1_000_000
#: Games played by one process at a time.
SHARE = 400

#: Look-ahead begins once either side is down to this many trains, so most positions are from then
#: on: up to three of each side in a game, and one from before.
LATE = RULE.trains
TAKEN = {True: 3, False: 1}

PASSES = 4
BATCH = 512

GAME = ttr_rust.Game("usa", 2)
TICKETS = 30


# -- Games ---------------------------------------------------------------------


@torch.inference_mode()
def play(
    net: nets.MLPPolicy, players: tuple[str, str], root: int, games: int
) -> list[tuple[int, list[int]]]:
    """The seed and the moves of every game with a deck from `root` on."""
    kinds = action_kinds("usa")
    (draw,) = np.flatnonzero(kinds == KINDS.index("draw_tickets"))
    keep = np.flatnonzero(kinds == KINDS.index("keep"))
    env = ttr_rust.VecEnv("usa", 2, games, root, track_history=True)
    for e in range(games):
        env.assign(e, [who if who in ttr_rust.tier_names() else "learner" for who in players])
    obs = np.zeros((games, before_claims("usa")), np.float32)
    mask = np.zeros((games, env.n_actions), np.uint8)
    rng = np.random.default_rng(root)
    torch.manual_seed(root)
    # The turn of its own at which `late` draws tickets.
    when, turn = rng.integers(8, 45, (games, 2)), np.zeros((games, 2), int)
    drew = np.zeros((games, 2), bool)
    while not all(env.terminal_flags()):
        env.observe_current(obs)
        env.legal_masks(mask)
        seat = np.frombuffer(env.current_players(), np.uint8).astype(int)
        at, who = (np.arange(games), seat), np.array(players)[seat]
        logits, _, _ = net(torch.from_numpy(obs)[:, : net.obs_size], torch.from_numpy(mask).bool())
        action = np.where(who == "drawn", nets.sample(logits), logits.argmax(-1))
        keeps = mask[:, keep] > 0
        action[(who == "three") & keeps.any(1)] = keep[-1]
        for e in np.flatnonzero((who == "late") & drew[at] & keeps.any(1)):
            action[e] = rng.choice(keep[keeps[e]])
        now = (who == "late") & ~drew[at] & (turn[at] >= when[at]) & (mask[:, draw] > 0)
        action[now] = draw
        drew[at] |= now
        turn[at] += 1
        env.step(action.tolist())
    return [(seed, moves) for _, seed, moves in env.finished_games()]


# -- Positions -----------------------------------------------------------------


@dataclass
class Rows:
    """Positions, and what the other side really held in each."""

    #: `Record.features` and `Record.pair_waste`.
    features: np.ndarray
    waste: np.ndarray
    #: How many tickets the other side holds, those it may hold, and its real ones.
    held: np.ndarray
    possible: np.ndarray
    real: np.ndarray
    late: np.ndarray
    #: The game, and the other side's seat in it.
    game: np.ndarray
    seat: np.ndarray

    def __len__(self) -> int:
        return len(self.held)

    @staticmethod
    def joined(parts: list[Rows]) -> Rows:
        return Rows(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Rows)))


def positions(seed: int, moves: list[int]) -> Iterator[ttr_rust.State]:
    """Some of the positions of one game in which a side has its turn, not a choice of tickets."""
    state = GAME.new_initial_state(seed)
    turns = defaultdict(list)
    for move in moves:
        if state.phase in (1, 2):
            turns[state.current_player(), min(state.trains) <= LATE].append(state.clone())
        state.step(move)
    rng = np.random.default_rng(seed)
    for (_, late), states in turns.items():
        yield from (states[i] for i in rng.permutation(len(states))[: TAKEN[late]])


def rows_of(path: Path, players: tuple[str, str], root: int, games: int) -> Rows:
    """The positions of some games, played here."""
    torch.set_num_threads(1)
    net = checkpoint.model(checkpoint.load(path))
    assert isinstance(net, nets.MLPPolicy)
    kept = defaultdict(list)
    for seed, moves in play(net, players, root, games):
        for state in positions(seed, moves):
            seat = state.current_player()
            record = GAME.record(state, seat)
            if record.held > ttr_rust.LISTED:
                continue
            waste = np.frombuffer(record.pair_waste(), np.int16).reshape(TICKETS, TICKETS)
            kept["features"].append(np.frombuffer(record.features(), np.uint8))
            kept["waste"].append(waste.astype(np.int8))
            kept["held"].append(record.held)
            kept["possible"].append(record.possible)
            kept["real"].append(sum(1 << t for t in state.tickets_of(1 - seat)))
            kept["late"].append(min(state.trains) <= LATE)
            kept["game"].append(seed)
            kept["seat"].append(1 - seat)
    return Rows(**{name: np.array(values) for name, values in kept.items()})


def gather(pool: ProcessPoolExecutor, path: Path, wanted: dict, skip: int) -> dict:
    """The positions of `wanted` games of every pair of players. The first deck of each is `skip`
    after its first of all."""
    order = [*FITTED, *UNSEEN]
    work = {
        players: [
            pool.submit(rows_of, path, players, root + at, min(SHARE, games - at))
            for root in [DECKS + APART * order.index(players) + skip]
            for at in range(0, games, SHARE)
        ]
        for players, games in wanted.items()
    }
    return {
        players: Rows.joined([part.result() for part in parts]) for players, parts in work.items()
    }


# -- Fitting -------------------------------------------------------------------

TWO = 2
PAIRS = torch.tensor(list(combinations(range(TICKETS), TWO)))
TRIPLES = torch.tensor(list(combinations(range(TICKETS), 3)))
#: The place of each pair in `PAIRS`, and of each three in `TRIPLES`.
PAIR_AT = torch.zeros(TICKETS, TICKETS, dtype=torch.long)
PAIR_AT[PAIRS[:, 0], PAIRS[:, 1]] = torch.arange(len(PAIRS))
TRIPLE_AT = torch.zeros(TICKETS, TICKETS, TICKETS, dtype=torch.long)
TRIPLE_AT[TRIPLES[:, 0], TRIPLES[:, 1], TRIPLES[:, 2]] = torch.arange(len(TRIPLES))


def bits(masks: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(masks[:, None] >> np.arange(TICKETS) & 1).bool()


def chances(net: TicketNet, rows: Rows, at: np.ndarray, rng: np.random.Generator) -> tuple:
    """How likely `net` finds each hand at the positions `at`, `[B, hands]`, as logarithms, and
    which one is real `[B]`. They hold two tickets each, or more than that each.

    Of a hand of more than three the others are given away, new ones every time: every hand of
    three beside them can be listed, every hand of six could not.
    """
    held = torch.from_numpy(rows.held[at])
    single, pair = net(
        torch.from_numpy(rows.features[at]).float(),
        torch.from_numpy(rows.waste[at]).float(),
        held,
    )
    real, possible = bits(rows.real[at]), bits(rows.possible[at])
    order = torch.from_numpy(rng.random(real.shape)).masked_fill(~real, 2).argsort(1).argsort(1)
    given = order < (held - 3)[:, None]
    possible &= ~given
    find = (real & ~given).nonzero()[:, 1].view(len(at), -1)

    single = single + (pair @ given.float()[..., None])[..., 0]
    a, b = PAIRS.T
    # Every ticket's score is split among the pairs it is in.
    both = pair[:, a, b] + (single[:, a] + single[:, b]) / (find.shape[1] - 1)
    both = both.masked_fill(~(possible[:, a] & possible[:, b]), -torch.inf)
    if find.shape[1] == TWO:
        return both.log_softmax(1), PAIR_AT[tuple(find.T)]
    a, b, c = TRIPLES.T
    three = sum(both.index_select(1, PAIR_AT[two]) for two in ((a, b), (a, c), (b, c)))
    return three.log_softmax(1), TRIPLE_AT[tuple(find.T)]


def batches(rows: Rows, some: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """The positions `some` is true for in batches, shuffled, two tickets apart from more."""
    out = []
    for kind in (rows.held == TWO, rows.held > TWO):
        at = rng.permutation(np.flatnonzero(some & kind))
        out += [part for part in np.array_split(at, max(1, len(at) // BATCH)) if len(part)]
    return [out[i] for i in rng.permutation(len(out))]


def fit(rows: Rows) -> TicketNet:
    torch.manual_seed(0)
    net, rng, every = TicketNet(), np.random.default_rng(0), np.ones(len(rows), bool)
    # Tables of weights decay, single numbers do not.
    groups = [
        {"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": 1e-2},
        {"params": [p for p in net.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=2e-3)
    steps = PASSES * len(batches(rows, every, rng))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, 2e-5)
    for number in range(1, PASSES + 1):
        total = 0.0
        for at in batches(rows, every, rng):
            loss = functional.nll_loss(*chances(net, rows, at, rng))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item() * len(at)
        print(f"pass {number} of {PASSES}: loss {total / len(rows):.3f}", flush=True)
    return net.eval()


def report(net: TicketNet, judged: dict[tuple[str, str], Rows]) -> None:
    """What `net` gains by itself over even odds late in new games: the mean of the logarithm of
    how many times likelier it finds the real hand."""
    even = Settings().even
    print("hands of up to six tickets, 30 trains and fewer, this network by itself:")
    print("the real hand is e^x times as likely as by even odds; x ± its error")
    for players, rows in judged.items():
        gain = np.full(len(rows), np.nan)
        for at in np.flatnonzero(rows.late):
            hands, p = net.hands(
                rows.features[at], rows.waste[at], rows.held[at], rows.possible[at]
            )
            likelier = p[np.searchsorted(hands, rows.real[at])] * len(hands)
            gain[at] = np.log((1.0 - even) * likelier + even)
        for who in dict.fromkeys(players):
            some = rows.late & np.isin(rows.seat, [s for s in (0, 1) if players[s] == who])
            _, game = np.unique(rows.game[some], return_inverse=True)
            mean = np.bincount(game, gain[some]) / np.bincount(game)
            error = mean.std() / len(mean) ** 0.5
            against = players[1 - players.index(who)]
            print(f"  {who:>5} against {against:5} {gain[some].mean():+.2f} ± {error:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path, help="the network whose games it is fitted on")
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--threads", type=int, default=ttr_rust.performance_threads())
    given = parser.parse_args()

    began = time.time()
    os.environ["TTR_THREADS"] = "1"  # The engine's in each process, which there are enough of.
    with ProcessPoolExecutor(given.threads) as pool:
        fitted = gather(pool, given.checkpoint, FITTED, skip=0)
        new = gather(pool, given.checkpoint, dict.fromkeys([*FITTED, *UNSEEN], JUDGED), APART // 2)
    rows = Rows.joined(list(fitted.values()))
    print(f"{len(rows):,} positions, {time.time() - began:.0f} s", flush=True)
    torch.set_num_threads(given.threads)
    net = fit(rows)
    torch.save(net.state_dict(), given.out)
    report(net, new)
    print(f"{given.out}, {time.time() - began:.0f} s in all")


if __name__ == "__main__":
    main()
