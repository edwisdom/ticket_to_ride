"""The main rating: how an agent does against a fixed ladder of our own networks (USA, two players).

Against the scripted bots every good network wins about nine games in ten, so a rating from
them (`eval/panel.py`) stopped rising while the networks still got better. The bots also beat
each other in circles, which no single number can describe. The ladder's networks don't: their
ratings foretell their results to within about two points in a hundred.

The networks and their ratings are fixed. They were fitted once, on 2027-01-01, from games
against each other and DeepTTR, with DeepTTR's large network (not looking ahead) at 2200. An
agent plays them all on the same decks, both seatings, and only its own rating is fitted, so
no newcomer moves the scale. It is not the panel's scale: compare the two never.

An agent that looks ahead rates too high here: it guesses tickets best against networks like
its own. Rate those from matches against DeepTTR (docs/WORKLOG.md, 2027-01-01).

A scripted bot can be rated too. Its number says how it does against our networks, not
against other bots.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ticket_to_ride.eval.lockstep import Player, play_lineups
from ticket_to_ride.eval.panel import Versus, score_of, versus

MAP = "usa"


@dataclass(frozen=True)
class Rung:
    name: str
    rating: float
    #: The start of the file's SHA-256, so that the ladder can't change unnoticed.
    sha256: str


#: Three stages of the first night of self-play, then the three nights' final networks.
LADDER = (
    Rung("night-1-early", 1663, "7d8745d1326f4c5b"),
    Rung("night-1-half", 1889, "2a87cb5f9e83a914"),
    Rung("night-1-late", 1987, "8c1cca22228badf4"),
    Rung("night-1", 2036, "23cf6213540cb998"),
    Rung("night-2", 2112, "4dfa55ed7df9fe82"),
    Rung("night-3", 2155, "3ae1b00b1eaea42d"),
)


@dataclass(frozen=True)
class LadderResult:
    rating: float
    lo: float
    hi: float
    versus: list[Versus]

    def metrics(self, prefix: str = "eval") -> dict[str, float]:
        """Flat numbers for the metrics record."""
        out = {
            f"{prefix}/rating": self.rating,
            f"{prefix}/rating_lo": self.lo,
            f"{prefix}/rating_hi": self.hi,
        }
        return out | {f"{prefix}/ladder/{v.opponent}": v.score for v in self.versus}


def folder() -> Path:
    """`runs/ladder` here, or else in the main checkout: git keeps no networks, and a worktree
    starts without them."""
    here = Path("runs/ladder")
    if here.is_dir():
        return here
    git = ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"]
    found = subprocess.run(git, capture_output=True, text=True, check=False)
    return Path(found.stdout.strip()).parent / here if found.returncode == 0 else here


def load(path: str | Path, device: str = "cpu") -> list[Player]:
    """The ladder's networks, in `LADDER`'s order."""
    from ticket_to_ride.rl.agent import load_policy  # noqa: PLC0415 -- torch, lazily

    policies: list[Player] = []
    for rung in LADDER:
        file = Path(path) / f"{rung.name}.pt"
        if not hashlib.sha256(file.read_bytes()).hexdigest().startswith(rung.sha256):
            raise ValueError(f"{file} is not the network that the ladder was fitted with")
        policies.append(load_policy(file, device)[0])
    return policies


def fit(scores: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    """The rating at which the expected total equals the actual one, for each row of `scores`
    (one column per rung): Bradley-Terry with every rating but one fixed. Between 0 and 4000,
    where an agent that wins or loses everything ends up."""
    total = scores.sum(axis=1)
    lo, hi = np.zeros(len(scores)), np.full(len(scores), 4000.0)
    for _ in range(40):
        mid = (lo + hi) / 2
        expected = (1 / (1 + 10 ** ((ratings - mid[:, None]) / 400))).sum(axis=1)
        lo, hi = np.where(expected < total, mid, lo), np.where(expected < total, hi, mid)
    return (lo + hi) / 2


def rate(
    agent: Player,
    networks: Sequence[Player],
    *,
    seed_root: int = 1_000_000_000,
    blocks: int = 1000,
    resamples: int = 1000,
) -> LadderResult:
    """Play `agent` against every rung and fit its rating, with a 95% interval from resampling
    decks. The interval leaves out what the rungs' own ratings are unsure by, about 10 points."""
    played = play_lineups(
        MAP, 2, [[agent, network] for network in networks], seed_root=seed_root, blocks=blocks
    )
    per_deck = np.stack(
        [
            score_of(games, 0)[np.argsort(games.block_seed, kind="stable")]
            .reshape(-1, 2)
            .mean(axis=1)
            for games in played
        ],
        axis=1,
    )
    ratings = np.array([rung.rating for rung in LADDER])
    draws = np.random.default_rng(0).integers(0, blocks, (resamples, blocks))
    lo, hi = np.percentile(fit(per_deck[draws].mean(axis=1), ratings), [2.5, 97.5])
    return LadderResult(
        rating=float(fit(per_deck.mean(axis=0)[None], ratings)[0]),
        lo=float(lo),
        hi=float(hi),
        versus=[
            versus(games, rung.name, resamples) for rung, games in zip(LADDER, played, strict=True)
        ],
    )
