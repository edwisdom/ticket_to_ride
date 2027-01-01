"""Playing positions on to the end: what looking ahead (`lookahead.py`) and lessons (`lessons.py`)
have in common."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import ttr_rust

from ticket_to_ride.rl.agent import GreedyPolicy


@dataclass(frozen=True)
class Ends:
    """How games ended for seat 0. For seat 1 it is the other way round (`seen_from`)."""

    #: Per game: 1 for a win, 0.5 for a draw, 0 for a loss.
    win: np.ndarray
    #: Per game: the final score difference.
    margin: np.ndarray
    #: How many decisions the network took to get there, in all of them together.
    decisions: int

    def seen_from(self, seat: int) -> tuple[np.ndarray, np.ndarray]:
        """`(win, margin)` of `seat`."""
        return (self.win, self.margin) if seat == 0 else (1.0 - self.win, -self.margin)


class Playouts:
    """Plays positions of one two-player game to the end, many at once."""

    def __init__(self, map_name: str) -> None:
        self.game = ttr_rust.Game(map_name, 2)
        #: Per action, the route it claims; `None` for any other move.
        self.route = [
            self.game.decode_action(action).segment
            for action in range(self.game.num_distinct_actions)
        ]

    def moves(self, state: ttr_rust.State, logits: np.ndarray) -> list[int]:
        """Every legal move, each route with the one payment the network likes best."""
        best: dict[tuple[str, int], int] = {}
        for action in state.legal_actions():
            route = self.route[action]
            key = ("move", action) if route is None else ("route", route)
            if key not in best or logits[action] > logits[best[key]]:
                best[key] = action
        return list(best.values())

    def finish(self, policy: GreedyPolicy, games: Sequence[ttr_rust.State]) -> Ends:
        """Play `games` out, both seats by the network's first choice. `games` stay as they
        are."""
        win, margin = np.zeros(len(games)), np.zeros(len(games))
        ids = np.arange(len(games))
        decisions = 0
        env = ttr_rust.VecEnv.from_states(self.game, games)
        while True:
            over = np.frombuffer(env.terminal_flags(), dtype=np.uint8) == 1
            live = np.flatnonzero(~over)
            if len(live) == 0 or _batch(len(live)) < _batch(env.n_envs):
                # Settle the games that are over, and go on with fewer.
                win[ids[over]], margin[ids[over]] = (x[over] for x in _results(env))
                if len(live) == 0:
                    return Ends(win, margin, decisions)
                ids = ids[live]
                env = ttr_rust.VecEnv.from_states(self.game, [env.state(int(i)) for i in live])
                live = np.arange(len(live))
            env.step(self._first_choices(policy, env, live).tolist())
            decisions += len(live)

    def _first_choices(
        self, policy: GreedyPolicy, env: ttr_rust.VecEnv, live: np.ndarray
    ) -> np.ndarray:
        """The network's favourite move in every game of `live`; anything in the others."""
        obs = np.empty((env.n_envs, policy.width(self.game.map_name)), dtype=np.float32)
        mask = np.empty((env.n_envs, env.n_actions), dtype=np.uint8)
        env.observe_current(obs)
        env.legal_masks(mask)
        rows = live
        if policy.device != "cpu":
            # A graphics chip compiles its programs anew for every size it meets, so some rows are
            # read twice to make up one of a few sizes.
            rows = np.resize(live, _batch(len(live)))
        chosen = np.zeros(env.n_envs, dtype=np.int64)
        chosen[live] = policy.act_batch(obs[rows], mask[rows])[: len(live)]
        return chosen


def _results(env: ttr_rust.VecEnv) -> tuple[np.ndarray, np.ndarray]:
    """Seat 0's `(win, margin)` in every game. Only a finished game's means anything."""
    returns = np.zeros((env.n_envs, 2), dtype=np.float32)
    env.returns(returns)
    scores = np.array(env.final_scores(), dtype=np.float64).reshape(-1, 2)
    return (returns[:, 0].astype(np.float64) + 1.0) / 2.0, scores[:, 0] - scores[:, 1]


def _batch(n: int) -> int:
    """The size of a batch that holds `n`: 64, 96, 128, 192, 256 and so on."""
    size = 64
    while size < n:
        size = size * 3 // 2 if size & (size - 1) == 0 else size * 4 // 3
    return size
