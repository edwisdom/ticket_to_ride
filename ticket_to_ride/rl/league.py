"""Who the learner plays: one opponent per game, chosen as the game starts.

Three kinds of opponent, mixed by `TrainConfig.opponents`:

* **scripted** -- a heuristic tier, which moves inside Rust (`VecEnv.assign`), so Python
  only ever sees the learner's turns. Tiers are drawn with weight `p(1 - p) + floor`, `p`
  being the learner's recent score against the tier: the tiers it beats about half the
  time teach the most, and the floor keeps every tier in the mix.
* **self** -- the current policy in both seats. Both seats are learner seats and both
  produce training data; GAE runs per seat (`ppo.advantages`).
* **frozen** -- a past checkpoint, a permanent population member (an exploiter, a style
  specialist, an earlier champion; `TrainConfig.population`), or the exploitability probe's
  target, played by its own network in Python. Members are drawn by PFSP, weight
  `(1 - p)^2` (PLAN.md §7.1, AlphaStar's main agents): the ones the learner still loses to
  come up most. Permanent members are never evicted.

Modes: `scripted`; `league` (PLAN.md §7.1's mix: current, past, scripted); and
`frozen:<checkpoint>`, the exploitability probe (§11), where the target is the only
opponent.

Each opponent's score estimate is an exponential moving average over the learner's games
against it, with weight `ema` per game.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ticket_to_ride.rl import checkpoint
from ticket_to_ride.rl.nets import MLPPolicy

#: Seat roles. A frozen opponent's role is its pool id, which is positive.
LEARNER = 0
SCRIPTED = -1


@dataclass
class Member:
    """One frozen opponent: a checkpoint, and the learner's recent score against it."""

    uid: int
    path: str
    step: int
    score: float = 0.5
    games: int = 0
    #: What its games are logged under: `past` for a snapshot, else the member's name.
    label: str = "past"
    permanent: bool = False


@dataclass
class League:
    mode: str
    tiers: tuple[str, ...]
    floor: float
    ema: float
    #: `league` mode's mix, per game.
    p_self: float
    p_past: float
    pool_size: int
    active: int
    #: `sample` or `greedy`: how frozen opponents choose.
    frozen_mode: str
    device: str
    rng: np.random.Generator
    tier_score: dict[str, float] = field(default_factory=dict)
    tier_games: dict[str, int] = field(default_factory=dict)
    pool: list[Member] = field(default_factory=list)
    #: Evicted from the pool but perhaps still mid-game: kept until `release` finds them
    #: unused, then their files go.
    retired: list[Member] = field(default_factory=list)
    #: Pool ids new games may draw (league mode), refreshed by `refresh`.
    drawable: list[int] = field(default_factory=list)
    next_uid: int = 1
    _nets: dict[int, MLPPolicy] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for tier in self.tiers:
            self.tier_score.setdefault(tier, 0.5)
            self.tier_games.setdefault(tier, 0)

    # -- the pool --------------------------------------------------------

    def add(
        self, path: str | Path, step: int, *, label: str = "past", permanent: bool = False
    ) -> Member:
        member = Member(
            uid=self.next_uid, path=str(path), step=step, label=label, permanent=permanent
        )
        self.next_uid += 1
        self.pool.append(member)
        return member

    def evict(self) -> None:
        """Retire the oldest snapshots beyond `pool_size`: new games stop drawing them.
        Permanent members stay."""
        snapshots = [m for m in self.pool if not m.permanent]
        while len(snapshots) > self.pool_size:
            member = snapshots.pop(0)
            self.pool.remove(member)
            self.retired.append(member)
            if member.uid in self.drawable:
                self.drawable.remove(member.uid)

    def permanent_paths(self) -> set[str]:
        return {m.path for m in self.pool if m.permanent}

    def refresh(self) -> None:
        """Choose which pool members new games may draw: up to `active` of them, by PFSP.

        Bounding this bounds the number of distinct networks a rollout step runs; games
        already under way keep their opponent until they end.
        """
        if not self.pool:
            self.drawable = []
            return
        weights = np.array([(1.0 - m.score) ** 2 + 1e-3 for m in self.pool])
        k = min(self.active, len(self.pool))
        picks = self.rng.choice(len(self.pool), size=k, replace=False, p=weights / weights.sum())
        self.drawable = [self.pool[int(i)].uid for i in picks]

    def net(self, uid: int) -> MLPPolicy:
        """A frozen member's network, loaded on first use and kept while in use."""
        net = self._nets.get(uid)
        if net is None:
            member = next(m for m in (*self.pool, *self.retired) if m.uid == uid)
            net = checkpoint.model(checkpoint.load(member.path), self.device)
            for p in net.parameters():
                p.requires_grad_(False)
            self._nets[uid] = net
        return net

    def release(self, in_use: set[int]) -> None:
        """Unload networks no game is using or may draw, and delete retired members'
        files once no game is using them."""
        keep = in_use | set(self.drawable)
        for uid in list(self._nets):
            if uid not in keep:
                del self._nets[uid]
        for member in list(self.retired):
            if member.uid not in in_use:
                self.retired.remove(member)
                Path(member.path).unlink(missing_ok=True)

    # -- choosing ---------------------------------------------------------

    def draw(self) -> tuple[str, int]:
        """One game's opponent: `(label, role)`. Role `LEARNER` for self-play."""
        if self.mode.startswith("frozen:"):
            return "target", self.pool[0].uid
        if self.mode == "league":
            u = self.rng.random()
            if u < self.p_self:
                return "self", LEARNER
            if u < self.p_self + self.p_past and self.drawable:
                uid = int(self.rng.choice(self.drawable))
                return next(m.label for m in self.pool if m.uid == uid), uid
        return self._tier(), SCRIPTED

    def _tier(self) -> str:
        p = np.array([self.tier_score[t] for t in self.tiers])
        weights = p * (1.0 - p) + self.floor
        return str(self.tiers[self.rng.choice(len(self.tiers), p=weights / weights.sum())])

    def record(self, label: str, role: int, score: float) -> None:
        """The learner scored `score` (1 win, 0.5 draw, 0 loss) against this opponent."""
        if role == SCRIPTED:
            self.tier_score[label] += self.ema * (score - self.tier_score[label])
            self.tier_games[label] += 1
        elif role > 0:
            for member in (*self.pool, *self.retired):
                if member.uid == role:
                    member.score += self.ema * (score - member.score)
                    member.games += 1

    def metrics(self) -> dict[str, float]:
        out = {f"league/p_{t}": self.tier_score[t] for t in self.tiers}
        if self.pool:
            out["league/pool_size"] = len(self.pool)
            out["league/pool_score_mean"] = float(np.mean([m.score for m in self.pool]))
            out["league/pool_score_min"] = float(np.min([m.score for m in self.pool]))
        for m in self.pool:
            if m.permanent:
                out[f"league/p_{m.label}"] = m.score
        return out

    # -- checkpointing ----------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "tier_score": dict(self.tier_score),
            "tier_games": dict(self.tier_games),
            "pool": [vars(m).copy() for m in self.pool],
            "next_uid": self.next_uid,
            "rng": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """A resumed run starts fresh games, so nothing retired is still in use."""
        self.tier_score.update(state["tier_score"])
        self.tier_games.update(state["tier_games"])
        self.pool = [Member(**m) for m in state["pool"]]
        self.next_uid = state["next_uid"]
        self.rng.bit_generator.state = state["rng"]
        self._nets.clear()
        self.refresh()
