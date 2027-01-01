"""Playing many positions on at once ends every game as playing it alone would."""

from __future__ import annotations

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import nets  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.agent import GreedyPolicy  # noqa: E402
from ticket_to_ride.rl.encode import before_claims  # noqa: E402
from ticket_to_ride.rl.playouts import Playouts  # noqa: E402

PLAYOUTS = Playouts("mini")


def positions(n: int) -> list[ttr_rust.State]:
    """`n` positions out of random games, a few of them over."""
    rng = np.random.default_rng(0)
    out = []
    for seed in range(n):
        out.append(PLAYOUTS.game.new_initial_state(seed))
        for _ in range(int(rng.integers(60))):
            if not out[-1].is_terminal():
                out[-1].step(int(rng.choice(out[-1].legal_actions())))
    return out


def alone(policy: GreedyPolicy, state: ttr_rust.State) -> tuple[float, int, int]:
    """One game, one move at a time, each the network's first choice. Seat 0's win and margin, and
    how often the network was asked."""
    asked = 0
    while not state.is_terminal():
        env = ttr_rust.VecEnv.from_states(PLAYOUTS.game, [state])
        obs = np.empty((1, env.obs_size), np.float32)
        mask = np.empty((1, env.n_actions), np.uint8)
        env.observe_current(obs)
        env.legal_masks(mask)
        state.step(int(policy.act_batch(obs, mask)[0]))
        asked += 1
    mine, theirs = state.final_scores()
    return (state.returns()[0] + 1) / 2, mine - theirs, asked


def test_games_end_as_they_do_one_at_a_time() -> None:
    """More games than the smallest batch, so that they go on in fewer as games end."""
    torch.manual_seed(3)
    n_actions = PLAYOUTS.game.num_distinct_actions
    policy = GreedyPolicy(nets.MLPPolicy(before_claims("mini"), n_actions, [32]))
    games = positions(150)
    before = [game.serialize() for game in games]
    ends = PLAYOUTS.finish(policy, games)
    assert [game.serialize() for game in games] == before
    one_by_one = [alone(policy, game.clone()) for game in games]
    win, margin, asked = zip(*one_by_one, strict=True)
    assert ends.win.tolist() == list(win)
    assert ends.margin.tolist() == list(margin)
    assert ends.decisions == sum(asked)
    other_win, other_margin = ends.seen_from(1)
    assert other_win.tolist() == [1 - x for x in win]
    assert other_margin.tolist() == [-x for x in margin]
    assert {0.0, 1.0} <= set(win)
