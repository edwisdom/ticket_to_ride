"""What track says of tickets (`rl/ticket_net.py`).

Mostly with made-up weights: what is tested is that the network reads a record right and gives
every hand a chance.
"""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import ticket_net  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.ticket_net import (  # noqa: E402
    BETA,
    CLAIM,
    CLAIMS,
    GAME,
    TICKET,
    TicketNet,
)


def _seen(board: str) -> list[ttr_rust.Record]:
    """What the player to move has seen, now and then in a few games between random players."""
    game, rng, out = ttr_rust.Game(board, 2), random.Random(3), []
    for seed in range(4):
        state = game.new_initial_state(seed)
        while not state.is_terminal():
            if state.phase == 1 and state.turn % 8 == 0:
                record = game.record(state, state.current_player())
                if record.held <= 4:
                    out.append(record)
            state.step(rng.choice(state.legal_actions()))
    assert {record.held for record in out} >= {2, 3, 4}
    return out


@pytest.fixture(scope="module", params=["usa", "mini"])
def records(request: pytest.FixtureRequest) -> list[ttr_rust.Record]:
    return _seen(request.param)


def _shaken() -> TicketNet:
    """A network whose every weight has moved."""
    torch.manual_seed(1)
    net = TicketNet()
    with torch.no_grad():
        for weights in net.parameters():
            weights.add_(torch.randn_like(weights), alpha=0.05)
    return net


def test_an_untrained_network_is_a_rule_of_thumb(records: list[ttr_rust.Record]) -> None:
    """Every train a hand would have wasted makes it `BETA` less likely, and nothing else
    counts."""
    net = TicketNet()
    for record in records:
        waste = np.frombuffer(record.pair_waste(), np.int16).astype(np.float64)
        n = round(len(waste) ** 0.5)
        rule = ttr_rust.score_hands(
            record.possible, record.held, np.zeros(n), -BETA * waste / (record.held - 1)
        )
        hands, p = net.guess(record)
        logp = np.log(p)
        assert hands.tobytes() == rule[0]
        expected = np.frombuffer(rule[1], np.float64)
        assert np.allclose(logp - logp.max(), expected - expected.max(), atol=1e-4)


def test_every_hand_has_a_chance_and_the_same_one_whoever_asks(
    records: list[ttr_rust.Record], tmp_path: Path
) -> None:
    """Look-ahead asks from several threads, and a match has to be repeatable. And a network is the
    same once it has been saved."""
    net = _shaken()
    torch.save(net.state_dict(), tmp_path / "net.pt")
    again = ticket_net.load(tmp_path / "net.pt")
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(again.guess, records))
    for record, (hands, p) in zip(records, answers, strict=True):
        assert len(hands) == comb(record.possible.bit_count(), record.held)
        assert (np.diff(hands.astype(np.int64)) > 0).all()
        assert not (hands & ~np.uint32(record.possible)).any()
        assert (p > 0).all() and p.sum() == pytest.approx(1.0) and p.std() > 0
        assert np.array_equal(p, net.guess(record)[1])


def test_the_one_that_plays_finds_the_hands_it_was_fitted_on() -> None:
    """It reads what it was fitted on, in the same order: late in games between H5s, the hand the
    other side really holds is many times likelier than by even odds."""
    net, game, gains = ticket_net.load(), ttr_rust.Game("usa", 2), []
    for seed in range(6):
        bots = [ttr_rust.Heuristic("h5"), ttr_rust.Heuristic("h5")]
        for seat, bot in enumerate(bots):
            bot.begin_game(seat, seed)
        state = game.new_initial_state(seed)
        while not state.is_terminal():
            seat = state.current_player()
            if min(state.trains) <= 30 and state.phase == 1 and state.turn % 6 < 2:
                record = game.record(state, seat)
                if record.held <= 4:
                    hands, p = net.guess(record)
                    real = sum(1 << ticket for ticket in state.tickets_of(1 - seat))
                    gains.append(np.log(len(hands) * p[hands == real][0]))
            state.step(bots[seat].act(state))
    # Read a little wrong, it would still be good. A new fit has a number of its own.
    assert np.mean(gains) == pytest.approx(4.0023, abs=5e-4)


def test_it_knows_no_ticket_by_name() -> None:
    """Hand it the tickets in another order and its scores come in that order: it cannot have
    learned who likes which."""
    net, n = _shaken(), 14
    claims = torch.rand(3, CLAIMS, len(CLAIM)) * (torch.rand(3, CLAIMS, 1) < 0.5)
    tickets = torch.rand(3, n, len(TICKET))
    detours, costs = torch.rand(2, 3, CLAIMS, n)
    game, waste, held = torch.rand(3, len(GAME)), torch.rand(3, n, n), torch.tensor([2, 3, 4])

    def ask(order: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beside = detours[..., order], costs[..., order]
        parts = [game, tickets[:, order], claims, *beside]
        read = torch.cat([part.flatten(1) for part in parts], 1)
        with torch.inference_mode():
            return net(read, waste[:, order][:, :, order], held)

    order = torch.randperm(n)
    single, pair = ask(torch.arange(n))
    again, two = ask(order)
    assert single.std() > 0 and pair.std() > 0
    assert torch.allclose(again, single[:, order], atol=1e-5)
    assert torch.allclose(two, pair[:, order][:, :, order], atol=1e-5)
