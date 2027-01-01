"""Agents by name: the one place a spec string becomes a player.

A **spec** names an agent the same way on a command line, in a config file, in the arena's
store, on the web server and on a leaderboard row:

* `h0`, `h1`, ... -- the Rust heuristics, one per tier (`random` is an alias for `h0`);
* `h3@configs/agents/h3_v2.toml` -- a tier with parameter overrides, a `[params]` table or
  a bare one. A tuned agent is a *different spec*, never an edit to the anchor's constants:
  `h3` stays the anchor of the rating scale and `h3@...` is a new competitor rated against it;
* `ppo:runs/x/checkpoints/best.pt` -- a learned agent (Phase 6): a checkpoint written by
  `ttr train`, played greedily on the CPU. Building one imports torch lazily, so nothing
  that only needs heuristics (the arena, the web server, `ttr --help`) ever pays for it
  (PLAN.md §2, boundary 3). A checkpoint plays the board it was trained on;
* `look:runs/x/checkpoints/best.pt` -- the same checkpoint looking ahead late in the game
  (`rl/lookahead.py`). Two-player checkpoints only.

An agent's identity is what it plays, not what it is called: `(family, params_hash,
behaviour_hash, checkpoint)`, the key of the results store (`eval/store.py`). So one bot is
one identity everywhere -- in the arena, across the table from a human, on the combined
leaderboard.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import ttr_rust

from ticket_to_ride.eval.lockstep import Player
from ticket_to_ride.eval.store import AgentRow

if TYPE_CHECKING:
    from ticket_to_ride.rl.lookahead import LookAheadAgent

#: Tiers `ttr_rust` knows, weakest first. Rust's list is the only one.
TIERS = tuple(ttr_rust.tier_names())

#: Other names for a tier.
ALIASES = {"random": "h0"}

#: The permanent Elo anchor (PLAN.md §11). Its identity is held by
#: `ttr_rust.behaviour_hash`, not by this string.
ANCHOR_FAMILY = "h3"

#: Learned agents: `ppo:<checkpoint>`, and `look:<checkpoint>` for one that looks ahead.
LEARNED = "ppo"
LOOK_AHEAD = "look"
LEARNED_FAMILIES = (LEARNED, LOOK_AHEAD)

#: What each tier is, in a sentence, for anyone choosing an opponent.
DESCRIPTIONS = {
    "h0": "Uniformly random legal moves: the floor every other agent must clear.",
    "h1": "Greedy: claims the route worth the most points it can afford, otherwise takes "
    "the face-up colour it holds most of.",
    "h2": "Ticket planner: plans the cheapest network for its tickets and claims its most "
    "contested segment first.",
    "h3": "H2 plus card and ticket values, a plan its cards can pay for, endgame and "
    "last-turn play, longest-route tiebreaks and ticket keeping by expected value. The "
    "rating scale's zero.",
    "h4": "H3 plus a plan that keeps what it needs: it will not spend the trains or cards its "
    "tickets still need on other routes. It also blocks routes that would join an "
    "opponent's network and holds claims that are safe to wait on.",
    "h5": "H4 plus tickets priced against its own network: early tickets are expensive and "
    "late ones nearly free, so it draws them late, when its network already reaches them. "
    "It also races for the longest route, against the longest trail on the board.",
    "h6": "H5 plus a network built for points: among the routes that would serve its "
    "tickets it prefers the long ones, which score far more per car.",
    LOOK_AHEAD: "A trained network that looks ahead: once either side has 30 trains or fewer, "
    "it plays its moves out to the end of the game, many times over, before it picks one.",
}


class Considered(Protocol):
    """One candidate in an explanation (`ttr_rust.Candidate`'s shape)."""

    @property
    def action(self) -> int: ...
    @property
    def total(self) -> float: ...
    @property
    def rule(self) -> str | None: ...
    @property
    def terms(self) -> list[tuple[str, float]]: ...
    @property
    def facts(self) -> list[tuple[str, float]]: ...


class Explained(Protocol):
    """One decision, explained (`ttr_rust.Explanation`'s shape)."""

    @property
    def tier(self) -> str: ...
    @property
    def seat(self) -> int: ...
    @property
    def phase(self) -> str: ...
    @property
    def chosen(self) -> int: ...
    @property
    def rule(self) -> str | None: ...
    @property
    def context(self) -> list[tuple[str, float]]: ...
    @property
    def candidates(self) -> Sequence[Considered]: ...


class Bot(Protocol):
    """What the web server needs of an agent: decide, and say why.

    `ttr_rust.Heuristic` is one. A learned agent (`rl/agent.py`) is another, its `explain`
    carrying policy probabilities and the value heads' reading in the same slots (PLAN.md
    §14.2).
    """

    def begin_game(self, seat: int, game_id: int) -> None: ...
    def act(self, state: ttr_rust.State) -> int: ...
    def explain(self, state: ttr_rust.State, top_k: int = 8) -> Explained: ...


class TicketGuess(Protocol):
    """What a bot took the other side's tickets to be (`rl/lookahead.py`'s `TicketGuess`)."""

    @property
    def chances(self) -> list[float] | None: ...
    @property
    def used(self) -> bool: ...
    @property
    def from_trains(self) -> int: ...


@runtime_checkable
class GuessesTickets(Protocol):
    """A bot that works out the other side's tickets from its play. What it takes them to be rules
    out the tickets it holds itself, so only the review of a finished game may ask."""

    def explain_with_guess(
        self, state: ttr_rust.State, top_k: int = 8
    ) -> tuple[Explained, TicketGuess]: ...


@dataclass(frozen=True)
class AgentSpec:
    """A resolved agent specification."""

    #: The spec string exactly as written, so a leaderboard row round-trips to a re-run.
    text: str
    family: str
    overrides: dict[str, Any] = field(default_factory=dict)
    #: A learned agent's weights; `None` for a heuristic.
    checkpoint: str | None = None
    #: The root of the agent's own random stream. Only H0 draws from it.
    seed: int = 0

    @property
    def is_anchor(self) -> bool:
        return self.family == ANCHOR_FAMILY and not self.overrides

    @property
    def name(self) -> str:
        """What a person reads: `H3`, or `H3 (h3_v2)` for a tuned variant."""
        base = "PPO + look-ahead" if self.family == LOOK_AHEAD else self.family.upper()
        if self.checkpoint:
            return f"{base} ({Path(self.checkpoint).stem})"
        if self.overrides:
            return f"{base} ({Path(self.text.partition('@')[2]).stem})"
        return base

    @property
    def description(self) -> str:
        text = DESCRIPTIONS.get(self.family, "")
        return f"{text} With tuned parameters." if self.overrides and text else text

    @property
    def learned(self) -> bool:
        return self.family in LEARNED_FAMILIES

    @property
    def maps(self) -> tuple[str, ...] | None:
        """The boards this agent plays; `None` for every board. A checkpoint plays the one
        it was trained on."""
        if not self.learned:
            return None
        return (_learned_facts(self.family, *_file_key(self.checkpoint))[2],)

    def identity(self) -> AgentRow:
        """The content address: what it plays, not where it came from.

        For a learned agent, its weights (`params_hash`) and the moves it makes in a fixed
        set of probe games (`behaviour_hash`), so the same weights at two paths are one
        player and an overwritten `best.pt` is a new one.
        """
        if self.learned:
            params, behaviour, _ = _learned_facts(self.family, *_file_key(self.checkpoint))
            return AgentRow(
                spec=self.text, family=self.family, params_hash=params, behaviour_hash=behaviour
            )
        overrides = self.overrides or None
        return AgentRow(
            spec=self.text,
            family=self.family,
            params_hash=ttr_rust.params_hash(self.family, overrides),
            behaviour_hash=_behaviour_hash(self.family, _frozen(self.overrides)),
        )

    def build(self) -> Bot:
        """A fresh agent, ready for `begin_game`."""
        if self.family == LOOK_AHEAD:
            return _looking_ahead(self)
        if self.learned:
            path = _checkpoint(self)
            from ticket_to_ride.rl.agent import LearnedAgent  # noqa: PLC0415 -- torch, lazily

            return LearnedAgent(path)
        return ttr_rust.Heuristic(self.family, self.overrides or None, self.seed)

    def player(self) -> Player:
        """What `eval/lockstep.py` seats: a tier name, which `VecEnv` plays inside Rust at
        its default constants and agent seed 0, or a learned agent's policy."""
        if self.family == LOOK_AHEAD:
            return _looking_ahead(self)
        if self.learned:
            path = _checkpoint(self)
            from ticket_to_ride.rl.agent import load_policy  # noqa: PLC0415 -- torch, lazily

            return load_policy(path)[0]
        if self.overrides or self.seed:
            raise ValueError(
                f"{self.text}: a match with a learned agent seats heuristics at their default "
                "constants and agent seed 0; play tuned heuristics in a heuristic-only lineup"
            )
        return self.family


def parse_spec(text: str, seed: int = 0) -> AgentSpec:
    """`h3`, `h3@path.toml`, `ppo:path`, or `look:path`."""
    family, colon, checkpoint = text.partition(":")
    if colon and family in LEARNED_FAMILIES:
        if not checkpoint:
            raise ValueError(f"{text!r} names no checkpoint; write {family}:path/to/weights.pt")
        return AgentSpec(text=text, family=family, checkpoint=checkpoint, seed=seed)
    name, _, path = text.partition("@")
    name = ALIASES.get(name, name)
    if name not in TIERS:
        raise ValueError(
            f"unknown agent {name!r}; available: {sorted((*TIERS, *ALIASES))}, "
            f"{LEARNED}:<checkpoint> or {LOOK_AHEAD}:<checkpoint>"
        )
    overrides: dict[str, Any] = {}
    if path:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        overrides = dict(data.get("params", data))
    return AgentSpec(text=text, family=name, overrides=overrides, seed=seed)


def _frozen(overrides: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(overrides.items()))


@cache
def _behaviour_hash(family: str, overrides: tuple[tuple[str, Any], ...]) -> str:
    """Memoized here as well as in Rust: the probe is a couple of hundred milliseconds of
    real games, and the server asks on every game it creates or rebuilds."""
    return ttr_rust.behaviour_hash(family, dict(overrides) or None)


def _checkpoint(spec: AgentSpec) -> str:
    assert spec.checkpoint is not None
    if not Path(spec.checkpoint).is_file():
        raise FileNotFoundError(f"{spec.text}: no checkpoint at {spec.checkpoint}")
    return spec.checkpoint


def _looking_ahead(spec: AgentSpec) -> LookAheadAgent:
    path = _checkpoint(spec)
    from ticket_to_ride.rl.lookahead import LookAheadAgent  # noqa: PLC0415 -- torch, lazily

    return LookAheadAgent(path)


def _file_key(path: str | None) -> tuple[str, int, int]:
    """A checkpoint file as a cache key: rewriting it in place is a new key."""
    assert path is not None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"no checkpoint at {path}")
    stat = resolved.stat()
    return str(resolved), stat.st_mtime_ns, stat.st_size


@cache
def _learned_facts(family: str, path: str, mtime_ns: int, size: int) -> tuple[str, str, str]:  # noqa: ARG001 -- cache key
    """`(params_hash, behaviour_hash, map)` of a checkpoint played as `family`. torch is
    imported here and nowhere above, so loading the registry -- and everything that only
    plays heuristics -- never imports it."""
    from ticket_to_ride.rl import agent, lookahead  # noqa: PLC0415 -- torch, lazily

    return (lookahead if family == LOOK_AHEAD else agent).fingerprint(path)
