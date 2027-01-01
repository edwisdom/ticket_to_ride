"""Matches with learned agents: `VecEnv`s stepped in lockstep, scripted seats inside Rust.

A heuristic-only lineup is played entirely inside Rust (`ttr_rust.run_arena`). One with a
learned agent cannot be: its decisions come from a network in Python. This module plays
such lineups on the arena's own schedule -- seed block `seed_root + b`, every rotation,
rotation `r` seating lineup entry `i` at seat `(i + r) % P` -- with one `VecEnv` per
rotation, all stepped together. Each learned agent sees **one batch per step** across every
lineup, rotation and block, and scripted seats move inside Rust between batches, so Python
never loops over games. (One that searches is handed the positions instead, and that is a
loop: `PositionPolicy`.) Each game is recorded by the arena's own code (`VecEnv.outcomes`,
which is `arena::outcome`), so the results go into the store exactly as heuristic matches
do, and a learned agent's ratings sit on the same scale.

`eval/` does not import `rl/` (PLAN.md §2, boundary 3): a learned player is anything with
an `act_batch` or an `act_positions` method, which is what `agents/registry.py` builds for a
`ppo:` or a `look:` spec.

A scripted seat here is a tier at its default constants and agent seed 0, which is what
`VecEnv.assign` plays; a lineup naming a tuned heuristic (`h3@file.toml`) goes to the arena.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import ttr_rust

#: `ArenaSeats` columns that are per-seat outcomes, in the store's order (`SEAT_COLUMNS`
#: after `agent_id`).
SEAT_FIELDS = (
    "score",
    "ret",
    "rank",
    "won",
    "tickets_kept",
    "tickets_made",
    "ticket_points",
    "routes_claimed",
    "trains_left",
    "cards_left",
    "longest_trail",
    "longest_bonus",
    "n_claim",
    "n_claim_wild",
    "n_claim_double",
    "n_draw_faceup",
    "n_draw_blind",
    "n_draw_tickets",
    "n_keep",
    "n_keep_extra",
    "n_pass",
)


@runtime_checkable
class BatchPolicy(Protocol):
    """A learned player: one action per row of observations and legal masks."""

    def width(self, map_name: str) -> int:
        """How much of the observation it needs, from the start, in a length `VecEnv` can write."""
        ...

    def act_batch(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class PositionPolicy(Protocol):
    """A learned player that plays on from the positions themselves, which carry their games'
    moves so far: one action for each, with the seed of the game it is in, as `Bot.begin_game`
    gets it."""

    def act_positions(
        self, states: Sequence[ttr_rust.State], game_ids: Sequence[int]
    ) -> Sequence[int]: ...


type Policy = BatchPolicy | PositionPolicy

#: A lineup entry: a tier name, played inside Rust, or a learned policy.
type Player = str | Policy


@dataclass(frozen=True)
class Played:
    """Every game of one lineup. Per game: `(n_games,)`; per seat: `(n_games, P)`.

    `agent[g, s]` is the lineup index of whoever sat in seat `s` of game `g`.
    """

    block_seed: np.ndarray
    rotation: np.ndarray
    turns: np.ndarray
    decisions: np.ndarray
    final_hash: list[int]
    agent: np.ndarray
    seats: dict[str, np.ndarray]
    seconds: float

    @property
    def n_games(self) -> int:
        return int(self.block_seed.shape[0])

    def of(self, entry: int, field: str) -> np.ndarray:
        """`field` for lineup entry `entry`, one value per game."""
        return self.seats[field][self.agent == entry]


@dataclass
class _Table:
    """One rotation of one lineup: its environments, and who sits where."""

    lineup: int
    rotation: int
    env: ttr_rust.VecEnv
    at: list[int]
    obs: np.ndarray
    mask: np.ndarray


def play_lineups(
    map_name: str,
    n_players: int,
    lineups: Sequence[Sequence[Player]],
    *,
    seed_root: int,
    blocks: int,
) -> list[Played]:
    """Play every rotation of `blocks` seed blocks for each lineup, all at once."""
    started = time.perf_counter()
    tables = [
        _table(map_name, n_players, index, lineup, rotation=r, seed_root=seed_root, blocks=blocks)
        for index, lineup in enumerate(lineups)
        for r in range(n_players)
    ]
    policies = {id(p): p for lineup in lineups for p in lineup if not isinstance(p, str)}
    while asks := _asks(tables, lineups, policies):
        actions = {id(table): np.zeros(blocks, dtype=np.int64) for table in tables}
        for key, wanted in asks.items():
            chosen = _decide(policies[key], wanted)
            start = 0
            for table, rows in wanted:
                actions[id(table)][rows] = chosen[start : start + len(rows)]
                start += len(rows)
        for table in tables:
            if not all(table.env.terminal_flags()):
                table.env.step(actions[id(table)].tolist())

    seconds = time.perf_counter() - started
    return [
        _collect([t for t in tables if t.lineup == index], n_players, seconds)
        for index in range(len(lineups))
    ]


def _table(
    map_name: str,
    n_players: int,
    index: int,
    lineup: Sequence[Player],
    *,
    rotation: int,
    seed_root: int,
    blocks: int,
) -> _Table:
    if len(lineup) != n_players:
        raise ValueError(f"lineup {index} has {len(lineup)} entries for {n_players} seats")
    # Seat `s` holds entry `(s - r) % P`: the inverse of "entry i sits at (i + r) % P", as
    # in `arena.rs`.
    at = [(s - rotation) % n_players for s in range(n_players)]
    # A player handed positions may ask what led to them (`Game.record`).
    env = ttr_rust.VecEnv(map_name, n_players, blocks, seed_root, track_history=True)
    seats = [p if isinstance(p, str) else "learner" for p in (lineup[i] for i in at)]
    for e in range(blocks):
        env.assign(e, seats)
    readers = [p for p in lineup if not isinstance(p, str | PositionPolicy)]
    width = max((p.width(map_name) for p in readers), default=env.obs_size)
    return _Table(
        lineup=index,
        rotation=rotation,
        env=env,
        at=at,
        obs=np.zeros((blocks, width), dtype=np.float32),
        mask=np.zeros((blocks, env.n_actions), dtype=np.uint8),
    )


def _asks(
    tables: list[_Table],
    lineups: Sequence[Sequence[Player]],
    policies: dict[int, Policy],
) -> dict[int, list[tuple[_Table, np.ndarray]]]:
    """Which rows each learned policy must decide this step: `(table, env indices)` lists,
    empty once every game is over."""
    asks: dict[int, list[tuple[_Table, np.ndarray]]] = {}
    for table in tables:
        live = ~np.frombuffer(table.env.terminal_flags(), dtype=np.uint8).astype(bool)
        if not live.any():
            continue
        table.env.observe_current(table.obs)
        table.env.legal_masks(table.mask)
        cur = np.frombuffer(table.env.current_players(), dtype=np.uint8)
        entries = np.array(table.at)[cur]
        lineup = lineups[table.lineup]
        for entry in np.unique(entries[live]):
            player = lineup[int(entry)]
            assert not isinstance(player, str), "a scripted seat surfaced to Python"
            assert id(player) in policies
            rows = np.flatnonzero(live & (entries == entry))
            asks.setdefault(id(player), []).append((table, rows))
    return asks


def _decide(policy: Policy, wanted: list[tuple[_Table, np.ndarray]]) -> np.ndarray:
    """`policy`'s action for every row it was asked for, in order."""
    if isinstance(policy, PositionPolicy):
        states, game_ids = [], []
        for table, rows in wanted:
            seeds = table.env.seeds
            states += [table.env.state(row) for row in rows.tolist()]
            game_ids += [seeds[row] for row in rows.tolist()]
        return np.asarray(policy.act_positions(states, game_ids), dtype=np.int64)
    obs = np.concatenate([t.obs[rows] for t, rows in wanted])
    mask = np.concatenate([t.mask[rows] for t, rows in wanted])
    return np.asarray(policy.act_batch(obs, mask), dtype=np.int64)


def play_lineup(
    map_name: str, n_players: int, lineup: Sequence[Player], *, seed_root: int, blocks: int
) -> Played:
    """`play_lineups` for one lineup."""
    return play_lineups(map_name, n_players, [lineup], seed_root=seed_root, blocks=blocks)[0]


def _collect(tables: list[_Table], n_players: int, seconds: float) -> Played:
    games: dict[str, list[np.ndarray]] = {k: [] for k in ("block_seed", "rotation", "turns")}
    games["decisions"] = []
    hashes: list[int] = []
    agent: list[np.ndarray] = []
    seats: dict[str, list[np.ndarray]] = {k: [] for k in SEAT_FIELDS}
    for table in tables:
        _, g, s = table.env.outcomes()
        n = len(g.block_seed)
        games["block_seed"].append(np.asarray(g.block_seed, dtype=np.int64))
        games["rotation"].append(np.full(n, table.rotation, dtype=np.int64))
        games["turns"].append(np.asarray(list(g.turns), dtype=np.int64))
        games["decisions"].append(np.asarray(g.decisions, dtype=np.int64))
        hashes.extend(g.final_hash)
        seat_of = np.asarray(list(s.seat), dtype=np.int64).reshape(n, n_players)
        agent.append(np.array(table.at)[seat_of])
        for field in SEAT_FIELDS:
            values = getattr(s, field)
            column = np.asarray(list(values) if isinstance(values, bytes) else values)
            seats[field].append(column.reshape(n, n_players))
    return Played(
        block_seed=np.concatenate(games["block_seed"]),
        rotation=np.concatenate(games["rotation"]),
        turns=np.concatenate(games["turns"]),
        decisions=np.concatenate(games["decisions"]),
        final_hash=hashes,
        agent=np.concatenate(agent),
        seats={k: np.concatenate(v) for k, v in seats.items()},
        seconds=seconds,
    )
