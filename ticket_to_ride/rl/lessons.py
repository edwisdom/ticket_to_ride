"""Lessons: what the moves of a position led to, also the moves self-play never makes.

Self-play teaches a network about the moves it makes. A move that looks a little worse is soon
never made again, and then nothing can show that it is better after all: of the moves look-ahead
plays instead of our network's own, half had less than one chance in 100,000 of being tried
(docs/WORKLOG.md, 2027-01-01). More self-play does not find them.

With `TrainConfig.lessons`, training takes some of the positions its games are in and tries many
moves in each: it plays every one of them on to the end, both seats by the first choice of the
network that plays, and notes how they did. Trying several moves from one position with the same
luck is the "vine" of Schulman et al. 2015 (TRPO); learning from games played on and then playing
on with what was learned is expert iteration (Anthony et al. 2017), with a quick look for an expert.

Only the route scorer learns from them (`nets.RouteScorer`), one small part of the network that
rates every route by the same rule. The network as a whole learned nothing from 20,000 lessons that
held for other positions, and 200 steps on lessons alone left one that won 37% against what it had
been.

**No move is ever named the best one.** A game is played on from the real position, with both sides'
cards and tickets as they are and only the luck to come dealt anew (`State.redeal_future`). So it
knows what the mover does not, and a lesson "this was the move to make" would teach the network to
act on what it can't see. Instead every move tried counts with what it led to, bad results as much
as good ones, and which moves are tried never depends on what is hidden. What fits them best (`loss`
is least squares) is what the move is worth on average over all the games in which a seat sees the
same, and that is what the move is worth to a seat that sees just that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import ttr_rust

from ticket_to_ride.rl import nets
from ticket_to_ride.rl.agent import GreedyPolicy
from ticket_to_ride.rl.encode import width
from ticket_to_ride.rl.playouts import Playouts

#: The most games played on at once.
LARGEST = 16_384

#: Nobody learns before there are this many: from a few lessons there is only to learn how those
#: happened to go.
ENOUGH = 10_000

#: Only positions in which either side has at most this many trains left give lessons, and only
#: there does the route scorer speak. The look-ahead that plays starts there too (`lookahead.py`).
TRAINS = 30


@dataclass
class Tried:
    """Some lessons as the network reads them: a row per position, a column per move tried."""

    obs: torch.Tensor
    mask: torch.Tensor
    #: The moves, the network's own first and short rows filled up with -1, and what each led to.
    moves: torch.Tensor
    worth: torch.Tensor

    def chosen(self, logits: torch.Tensor) -> torch.Tensor:
        """Those of the moves tried."""
        return logits.gather(1, self.moves.clamp_min(0)).masked_fill(self.moves < 0, nets.MASKED)


def loss(added: torch.Tensor, lessons: Tried, scale: float) -> torch.Tensor:
    """How far what is `added` to the logits is from saying what the moves are worth, `scale` wins
    to a step of 1, each against the average of the moves tried.

    Unlike the policy's own odds, this minds a move with one chance in a billion as much as any
    other, which is why it can bring back what self-play can't. And it stops: once as much is added
    as a move is worth, more of the same results push no further.
    """
    tried = (lessons.moves >= 0).float()
    off = (scale * lessons.chosen(added) - lessons.worth) * tried
    each = tried / tried.sum(1, keepdim=True)
    off = (off - (off * each).sum(1, keepdim=True)) * tried
    return (off.square() * each).sum(1).mean() / scale


class Lessons:
    """Makes lessons out of the positions training's games are in, and keeps the newest."""

    def __init__(
        self,
        map_name: str,
        device: str,
        *,
        seed: int,
        tries: tuple[int, int] = (8, 4),
        trains: int = TRAINS,
        margin_weight: float = 0.005,
        store: int = 100_000,
    ) -> None:
        self.playouts = Playouts(map_name)
        self.device = device
        #: Besides the network's own move, how many of its next favourites are tried, and how many
        #: of the rest, at random.
        self.favourites, self.others = tries
        self.trains = trains
        #: What a point of the final margin adds to a win, which counts 1.
        self.margin_weight = margin_weight
        self.rng = np.random.default_rng([seed, 3])
        self.luck = ttr_rust.Rng.stream(seed, "lessons")
        #: How many are kept, and how many there have been.
        self.size = store
        self.made = 0
        self.states: list[ttr_rust.State] = []
        self.moves = np.full((store, 1 + sum(tries)), -1, np.int64)
        self.worth = np.zeros(self.moves.shape, np.float32)
        #: The work done since `metrics` was last asked.
        self.positions = self.decisions = 0

    def __len__(self) -> int:
        return len(self.states)

    # -- making them -----------------------------------------------------

    def make(self, net: nets.MLPPolicy, env: ttr_rust.VecEnv, n: int) -> None:
        """Turn `n` of the positions `env` is in into lessons, or as many as are far enough on."""
        states = self._positions(env, n)
        if not states:
            return
        logits = _logits(net, *self._read(net, states)).cpu().numpy()
        tries = [self._tries(state, row) for state, row in zip(states, logits, strict=True)]
        for state, tried, worth in zip(
            states, tries, self._play_on(net, states, tries), strict=True
        ):
            at = self.made % self.size
            if at == len(self.states):
                self.states.append(state)
            else:
                self.states[at] = state
            self.moves[at] = -1
            self.moves[at, : len(tried)], self.worth[at, : len(tried)] = tried, worth
            self.made += 1
        self.positions += len(states)

    def _positions(self, env: ttr_rust.VecEnv, n: int) -> list[ttr_rust.State]:
        """Up to `n` of them at random: late enough, and with more than one move to choose from."""
        out: list[ttr_rust.State] = []
        for i in self.rng.permutation(env.n_envs):
            if len(out) == n:
                break
            state = env.state(int(i))
            late = not state.is_terminal() and min(state.trains) <= self.trains
            if late and len(state.legal_actions()) > 1:
                out.append(state)
        return out

    def _tries(self, state: ttr_rust.State, logits: np.ndarray) -> list[int]:
        """The moves to try, the network's own first. A route counts once, with the payment the
        network likes best."""
        ranked = sorted(self.playouts.moves(state, logits), key=lambda action: -logits[action])
        liked, rest = ranked[: 1 + self.favourites], ranked[1 + self.favourites :]
        return liked + self.rng.permutation(rest)[: self.others].astype(int).tolist()

    def _read(
        self, net: nets.MLPPolicy, states: list[ttr_rust.State]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """What each position's mover sees, or as much of it as `net` reads, and may do."""
        env = ttr_rust.VecEnv.from_states(self.playouts.game, states)
        size = width(self.playouts.game.map_name, net.reads)
        obs = np.empty((env.n_envs, size), np.float32)
        mask = np.empty((env.n_envs, env.n_actions), np.uint8)
        env.observe_current(obs)
        env.legal_masks(mask)
        return (
            torch.from_numpy(obs).to(self.device),
            torch.from_numpy(mask).to(self.device).bool(),
        )

    def _play_on(
        self, net: nets.MLPPolicy, states: list[ttr_rust.State], tries: list[list[int]]
    ) -> list[np.ndarray]:
        """What each of `tries[i]` led to from `states[i]`, to the side that made it: 1 for a win
        and 1/2 for a draw, plus what the margin adds. All the moves of a position get the same
        luck, so that they differ by what they are."""
        games: list[ttr_rust.State] = []
        for state, moves in zip(states, tries, strict=True):
            deal = state.redeal_future(self.luck)
            for move in moves:
                games.append(deal.clone())
                games[-1].step(move)
        worth = np.empty((2, len(games)))  # To either seat.
        for at in range(0, len(games), LARGEST):
            part = slice(at, at + LARGEST)
            ends = self.playouts.finish(GreedyPolicy(net, self.device), games[part])
            for seat in (0, 1):
                win, margin = ends.seen_from(seat)
                worth[seat, part] = win + self.margin_weight * margin
            self.decisions += ends.decisions
        cuts = np.cumsum([len(moves) for moves in tries])[:-1]
        return [
            of[state.current_player()]
            for state, of in zip(states, np.split(worth, cuts, axis=1), strict=True)
        ]

    # -- learning from them ----------------------------------------------

    def draw(self, net: nets.MLPPolicy, n: int) -> Tried | None:
        """`n` lessons at random, for `net` to learn from. `None` while there are too few."""
        if len(self) < ENOUGH:
            return None
        rows = self.rng.integers(len(self), size=n)
        obs, mask = self._read(net, [self.states[i] for i in rows])
        return Tried(
            obs,
            mask,
            torch.from_numpy(self.moves[rows]).to(self.device),
            torch.from_numpy(self.worth[rows]).to(self.device),
        )

    def metrics(self) -> dict[str, float]:
        """The work done since last asked. What came of it only games can tell: of two scorers that
        rated moves equally well one won 57% of them and the other 50% (docs/WORKLOG.md,
        2027-01-01)."""
        out = {
            "lessons/positions": float(self.positions),
            "lessons/decisions": float(self.decisions),
        }
        self.positions = self.decisions = 0
        return out


@torch.inference_mode()
def _logits(net: nets.MLPPolicy, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits, _, _ = net(obs, mask)
    return logits
