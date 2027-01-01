"""What the network reads and writes: the encoder contract, as Rust defines it.

The observation layout and the action layout both live in `ttr-core` (the feature-spec
table moved there in Phase 3.1, PLAN.md §8.2's note). This module is the one place Python
reads them, and the contract it reports goes into every checkpoint so that a checkpoint
trained against one layout refuses to load against another (§2, boundary 2) instead of
silently playing garbage.

`obs_version` is bumped by hand when a feature's meaning changes; the layout digest also
catches a reshaped table that nobody remembered to version.

A checkpoint trained on an observation that this build's *begins with* still plays: its
network reads only the features it learned (`leading`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from functools import cache

import numpy as np
import ttr_rust

#: What a chosen action was, for logging. A draw is split by face-up or blind.
KINDS = ("claim", "draw_faceup", "draw_blind", "draw_tickets", "keep", "pass")

#: The decision phases, in the engine's numbering (`State.phase`): which tickets to keep
#: from the opening deal, the turn's main choice, the second card of a draw, and which
#: tickets to keep from a draw. The fifth, game over, has no decisions.
PHASES = ("initial_keep", "main", "second_draw", "keep")

#: The hands a seat can keep of its three opening tickets, for logging: two of them, by what
#: they are worth, or all three.
OPENING_HANDS = ("cheapest_two", "middle_two", "dearest_two", "three")

#: The older observation versions each version begins with, value for value. Keyed by the
#: running version, so a bump refuses every older checkpoint until someone who knows what it
#: changed adds its line here.
BEGINS_WITH = {3: (2,)}


@dataclass(frozen=True)
class Contract:
    """What a network was trained to read and write. Equal contracts, compatible nets."""

    map_name: str
    n_players: int
    obs_version: int
    #: The action layout is part of the engine contract (CONTRACT.md); its version is the
    #: contract's.
    contract_version: int
    obs_size: int
    n_actions: int
    #: blake2b-128 over the observation spec, so a reshaped table fails loudly even if
    #: nobody bumped `obs_version`.
    obs_layout: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def mismatch(self, other: Contract) -> list[str]:
        """The fields on which `other` differs from this one."""
        mine, theirs = self.to_dict(), other.to_dict()
        return [f"{k}: {theirs[k]!r} != {mine[k]!r}" for k in mine if mine[k] != theirs[k]]


def _digest(blocks: list) -> str:
    layout = json.dumps(blocks, separators=(",", ":"))
    return hashlib.blake2b(layout.encode(), digest_size=16).hexdigest()


@cache
def contract(map_name: str, n_players: int = 2) -> Contract:
    """The running build's contract for a board and table size."""
    env = ttr_rust.VecEnv(map_name, n_players, 1, 0)
    return Contract(
        map_name=map_name,
        n_players=n_players,
        obs_version=ttr_rust.obs_version(),
        contract_version=ttr_rust.contract_version(),
        obs_size=env.obs_size,
        n_actions=env.n_actions,
        obs_layout=_digest(ttr_rust.obs_spec(map_name)),
    )


def leading(saved: Contract) -> Contract:
    """This build's contract, cut to the leading blocks a checkpoint's features cover.

    What `saved` must equal to play here. For a checkpoint of this build that is the whole
    contract. For an older one the digest covers exactly the blocks it was trained on, so a
    change to any of them still refuses it.
    """
    here = contract(saved.map_name, saved.n_players)
    # A block is `(name, count, stride, offset, fields)`.
    blocks = [b for b in ttr_rust.obs_spec(saved.map_name) if b[3] < saved.obs_size]
    older = saved.obs_version in BEGINS_WITH.get(here.obs_version, ())
    return replace(
        here,
        obs_version=saved.obs_version if older else here.obs_version,
        obs_size=sum(count * stride for _name, count, stride, _offset, _fields in blocks),
        obs_layout=_digest(blocks),
    )


@cache
def action_kinds(map_name: str, n_players: int = 2) -> np.ndarray:
    """`KINDS` index of every action id, decoded by the engine (`Game.decode_action`)."""
    game = ttr_rust.Game(map_name, n_players)
    out = np.empty(game.num_distinct_actions, dtype=np.int64)
    for action in range(game.num_distinct_actions):
        decoded = game.decode_action(action)
        kind = decoded.kind
        if kind == "draw":
            kind = "draw_blind" if decoded.blind else "draw_faceup"
        out[action] = KINDS.index(kind)
    return out


@cache
def phase_slice(map_name: str) -> slice:
    """Where the observation's phase one-hot lives (the `clock` block's `phase` field)."""
    for block, _count, _stride, offset, fields in ttr_rust.obs_spec(map_name):
        if block != "clock":
            continue
        for name, field_offset, width, _kind, _doc in fields:
            if name == "phase":
                start = offset + field_offset
                return slice(start, start + width)
    raise LookupError("the observation has no clock.phase field")


@dataclass(frozen=True)
class TicketFields:
    """Where the observation's per-ticket features live, and how to undo their scaling.

    `remaining_cost` is cars over the board's train supply and `points` is over the largest
    ticket's value (`obs.rs`), so `cost * trains` and `points * max_points` recover them.
    """

    offset: int
    count: int
    stride: int
    held: int
    connected: int
    remaining_cost: int
    is_dead: int
    points: int
    trains: float
    max_points: float


@cache
def ticket_fields(map_name: str) -> TicketFields:
    for block, count, stride, offset, fields in ttr_rust.obs_spec(map_name):
        if block == "tickets":
            at = {name: field_offset for name, field_offset, *_ in fields}
            data = ttr_rust.board_data(map_name)
            return TicketFields(
                offset=offset,
                count=count,
                stride=stride,
                held=at["held"],
                connected=at["connected"],
                remaining_cost=at["remaining_cost"],
                is_dead=at["is_dead"],
                points=at["points"],
                trains=float(data["trains_per_player"]),
                max_points=float(max(points for _, _, points in data["tickets"])),
            )
    raise LookupError("the observation has no tickets block")


@cache
def hidden_tickets(map_name: str) -> slice:
    """Where `VecEnv.observe_hidden` says which tickets the other seat of two holds: one flag for
    each ticket on the board. That view is the seat's own observation from `own_hand` on."""
    f = ticket_fields(map_name)
    start = f.offset + f.held - field_offset(map_name, "own_hand", "counts")
    return slice(start, start + f.count * f.stride, f.stride)


@cache
def opening_keeps(map_name: str) -> tuple[list[int], list[int], int]:
    """The three ways to keep two opening tickets, as actions and as where the observation says
    what each pair is worth, and the action that keeps all three."""
    (offset, stride), worth = next(
        ((offset, stride), {name: at for name, at, *_ in fields}["points"])
        for block, _count, stride, offset, fields in ttr_rust.obs_spec(map_name)
        if block == "keep"
    )
    first = int(np.flatnonzero(action_kinds(map_name) == KINDS.index("keep"))[0])
    # A keep's mask is its place among the keeps, from 1, and has a bit for each ticket.
    pairs = [mask - 1 for mask in (0b011, 0b101, 0b110)]
    return [first + i for i in pairs], [offset + i * stride + worth for i in pairs], first + 6


@cache
def field_offset(map_name: str, block_name: str, field_name: str) -> int:
    """The absolute observation index of a single-slot block's field."""
    for block, _count, _stride, offset, fields in ttr_rust.obs_spec(map_name):
        if block == block_name:
            for name, field_at, _width, _kind, _doc in fields:
                if name == field_name:
                    return offset + field_at
    raise LookupError(f"the observation has no {block_name}.{field_name}")
