"""The ticket potential reads the engine's own ticket progress (rl/shaping.py)."""

from __future__ import annotations

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl.shaping import TicketPotential  # noqa: E402 -- after the torch skip


def settlement(state: ttr_rust.State, seat: int, points: list[int]) -> float:
    """The estimate `Φ` is documented to be, from `State.ticket_progress`."""
    total = 0.0
    for ticket, connected, cars in state.ticket_progress(seat):
        p = points[ticket]
        if connected:
            total += p
        elif cars is None:
            total -= p
        else:
            total += p - 2 * min(cars, p)
    return total


@pytest.mark.parametrize("map_name", ["usa", "mini"])
def test_the_potential_is_the_documented_settlement(map_name: str) -> None:
    game = ttr_rust.Game(map_name, 2)
    points = [p for _, _, p in ttr_rust.board_data(map_name)["tickets"]]
    potential = TicketPotential(map_name, coef=0.01)
    rng = np.random.default_rng(0)
    for seed in range(3):
        state = game.new_initial_state(seed)
        first = True
        while not state.is_terminal():
            seat = state.current_player()
            obs = torch.tensor([state.observation(seat)], dtype=torch.float32)
            got = float(potential(obs)[0])
            assert got == pytest.approx(0.01 * settlement(state, seat, points), abs=1e-4)
            if first:
                assert got == 0.0, "something is held before the opening keep"
                first = False
            legal = state.legal_actions()
            state.step(legal[int(rng.integers(len(legal)))])
