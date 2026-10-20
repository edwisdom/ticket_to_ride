"""A learned agent against a fixed panel of heuristics, on the README's rating scale.

The training curve's yardstick (Phase 6.0). The agent plays every panel member on the same
seed blocks, both seatings of each (PLAN.md §11), greedily. Two numbers come out:

* **its score against each member**, the mean over blocks of the block's mean score (win 1,
  draw 0.5), with a percentile interval from resampling blocks;
* **an implied rating**: one Bradley-Terry fit (`stats.bradley_terry`) over its games and
  the panel's games against each other, anchored at H3 = `ANCHOR_ELO`, with intervals from
  `stats.bootstrap_elo`. The panel's own games are played once per seed root, over more
  blocks than the agent's, so its members' relative ratings are pinned well and the
  agent's rating moves only with its own results.

The blocks are fixed by `seed_root`, so successive points on a curve face the same decks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache

import numpy as np
import ttr_rust

from ticket_to_ride.eval.lockstep import BatchPolicy, Played, Player, play_lineup, play_lineups
from ticket_to_ride.eval.stats import (
    block_pair_matrix,
    bootstrap_elo,
    bootstrap_mean,
    bradley_terry,
    pair_counts,
)

#: The default panel: the anchor, and the two strongest tiers.
PANEL = ("h3", "h5", "h6")
ANCHOR = "h3"


@dataclass(frozen=True)
class Versus:
    """The agent against one panel member."""

    opponent: str
    score: float
    lo: float
    hi: float
    win_rate: float
    margin: float
    games: int


@dataclass(frozen=True)
class PanelResult:
    elo: float
    lo: float
    hi: float
    versus: list[Versus]
    #: The panel members' own fitted ratings, a check on the scale.
    panel_elo: dict[str, float] = field(default_factory=dict)
    seconds: float = 0.0

    def metrics(self, prefix: str = "eval") -> dict[str, float]:
        """Flat numbers for the metrics record."""
        out = {f"{prefix}/elo": self.elo, f"{prefix}/elo_lo": self.lo, f"{prefix}/elo_hi": self.hi}
        for v in self.versus:
            out |= {
                f"{prefix}/vs_{v.opponent}/score": v.score,
                f"{prefix}/vs_{v.opponent}/score_lo": v.lo,
                f"{prefix}/vs_{v.opponent}/score_hi": v.hi,
                f"{prefix}/vs_{v.opponent}/win": v.win_rate,
                f"{prefix}/vs_{v.opponent}/margin": v.margin,
            }
        out |= {f"{prefix}/panel/{k}": v for k, v in self.panel_elo.items()}
        out[f"{prefix}/seconds"] = self.seconds
        return out


@cache
def panel_games(
    map_name: str, panel: tuple[str, ...], seed_root: int, blocks: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The panel's round robin on `blocks` seed blocks: `(block_seed, agent, rank)`, with
    `agent` indexing `panel` and the last two shaped `(games, 2)`. Played inside Rust."""
    seeds, agents, ranks = [], [], []
    payload = [(tier, None, 0) for tier in panel]
    for i in range(len(panel)):
        for j in range(i + 1, len(panel)):
            games, seats = ttr_rust.run_arena(map_name, 2, payload, [i, j], seed_root, blocks)
            seeds.append(np.asarray(games.block_seed, dtype=np.int64))
            agents.append(np.asarray(seats.agent, dtype=np.int64).reshape(-1, 2))
            ranks.append(np.asarray(list(seats.rank), dtype=np.int64).reshape(-1, 2))
    return np.concatenate(seeds), np.concatenate(agents), np.concatenate(ranks)


def score_of(played: Played, entry: int) -> np.ndarray:
    """Per game, the pairwise score of lineup entry `entry` against the other seat."""
    mine = played.seats["rank"][played.agent == entry]
    theirs = played.seats["rank"][played.agent != entry]
    return np.where(mine < theirs, 1.0, np.where(mine > theirs, 0.0, 0.5))


def versus(played: Played, label: str, resamples: int = 1000) -> Versus:
    """Lineup entry 0's results against entry 1, from a two-seat lineup's games."""
    score = score_of(played, 0)
    order = np.argsort(played.block_seed, kind="stable")
    per_block = score[order].reshape(-1, 2).mean(axis=1)
    mean, lo, hi = bootstrap_mean(per_block, resamples=resamples)
    mine = played.of(0, "score").astype(np.float64)
    theirs = played.seats["score"][played.agent != 0].astype(np.float64)
    return Versus(
        opponent=label,
        score=mean,
        lo=lo,
        hi=hi,
        win_rate=float((score == 1.0).mean()),
        margin=float((mine - theirs).mean()),
        games=played.n_games,
    )


def head_to_head(
    policy: BatchPolicy,
    opponent: Player,
    label: str,
    map_name: str = "usa",
    *,
    seed_root: int = 1_000_000_000,
    blocks: int = 256,
    resamples: int = 1000,
) -> Versus:
    """`policy` against one opponent -- a tier or another policy -- both seatings."""
    played = play_lineup(map_name, 2, [policy, opponent], seed_root=seed_root, blocks=blocks)
    return versus(played, label, resamples)


def evaluate(
    policy: BatchPolicy,
    map_name: str = "usa",
    *,
    panel: Sequence[str] = PANEL,
    seed_root: int = 1_000_000_000,
    blocks: int = 256,
    panel_blocks: int = 2000,
    resamples: int = 1000,
) -> PanelResult:
    """Play `policy` against every panel member and fit its rating."""
    panel = tuple(panel)
    if ANCHOR not in panel:
        raise ValueError(f"the panel must include the anchor {ANCHOR!r} to read on its scale")
    played = play_lineups(
        map_name, 2, [[policy, tier] for tier in panel], seed_root=seed_root, blocks=blocks
    )

    results = [versus(games, tier, resamples) for tier, games in zip(panel, played, strict=True)]

    # One table: the agent is competitor 0, panel member k is competitor k + 1.
    p_seeds, p_agents, p_ranks = panel_games(map_name, panel, seed_root, panel_blocks)
    seeds = [p_seeds]
    agents = [p_agents + 1]
    ranks = [p_ranks]
    for k, games in enumerate(played):
        seeds.append(games.block_seed)
        agents.append(np.where(games.agent == 0, 0, k + 1))
        ranks.append(games.seats["rank"])
    all_seeds = np.concatenate(seeds)
    keys, block_of_game = np.unique(all_seeds, return_inverse=True)
    n = len(panel) + 1
    matrix = block_pair_matrix(
        block_of_game, np.concatenate(agents), np.concatenate(ranks), n, len(keys)
    )
    anchor = panel.index(ANCHOR) + 1
    elo = bradley_terry(pair_counts(matrix, n), anchor)
    lo, hi = bootstrap_elo(matrix, n, anchor, resamples=resamples)
    return PanelResult(
        elo=float(elo[0]),
        lo=float(lo[0]),
        hi=float(hi[0]),
        versus=results,
        panel_elo={tier: float(elo[k + 1]) for k, tier in enumerate(panel)},
        seconds=max(g.seconds for g in played),
    )
