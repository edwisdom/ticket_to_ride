"""Look-ahead: late in the game, a network checks its move by playing on.

A learned agent (`agent.py`) plays its network's favourite move. This one does the same until
either side is down to 30 trains, and from then on:

1. It tries every legal move, each route with one payment, the network's favourite. A try
   deals again what the mover cannot see (`State.resample_from_infoset`), makes the move, and
   lets the network play both seats greedily to the end. The other side's tickets are drawn
   from a guess at them, from how it has played (`guess.py`). Every move is tried on the same
   redeals, so moves are compared on the same luck.
2. Every move gets 12 redeals. The best five, and the network's own, get 100 fresh ones.
3. It leaves the network's move only for one that wins at least 5 games in 100 more, and by
   more than 2.5 standard errors. Those numbers are from before the guess, when the playouts
   promised 83 wins in 100 where games gave 50. With it they promise 57, and a bolder rule is
   on trial (`BOLD`).

With the tickets dealt evenly it scored 0.66 against the same network that does not look ahead,
and gained next to nothing against H6. With the guess it scores 0.72 against itself dealt evenly,
and 0.94 against H6, up from 0.89 (docs/WORKLOG.md, 2026-12-30 and 2026-12-31).

**A decision depends on what its seat has seen, the game's id, the seat and the turn, and on
nothing else.** The redeals come from a stream named by those, and the guess from another,
never from one that runs on from the last decision, so the same question always gets the same
answer. The web server needs that: it rebuilds and reviews a game by asking for every past
decision again (PLAN.md §14.2).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import ttr_rust

from ticket_to_ride.rl import agent
from ticket_to_ride.rl.agent import Candidate, Explanation, GreedyPolicy, LearnedAgent
from ticket_to_ride.rl.encode import ticket_fields
from ticket_to_ride.rl.guess import Guess, Settings
from ticket_to_ride.rl.playouts import Playouts

#: Late positions in the behaviour probe, one from each game from `agent.PROBE_SEED_ROOT` on.
#: Fixed, like that probe: changing it makes every look-ahead agent a new player.
PROBE_LOOKS = 8


@dataclass(frozen=True)
class Rule:
    """When to look ahead, how hard, and what it takes to leave the network's move."""

    #: It looks once either side has this many trains or fewer.
    trains: int = 30
    #: Redeals every move is screened on.
    screen: int = 12
    #: How many moves the screening keeps, besides the network's own.
    finalists: int = 5
    #: Fresh redeals for those.
    deals: int = 100
    #: More rounds after that one, each with fewer moves and more redeals to tell them apart:
    #: how many of the best go on, besides the network's own, and how many more redeals they
    #: get. All the redeals since the screening count.
    then: tuple[tuple[int, int], ...] = ()
    #: The gain in win rate it takes to change the move, and in standard errors of the gain.
    min_gain: float = 0.05
    min_errors: float = 2.5
    #: What a point of final margin adds to a move's win rate when moves are ranked.
    margin_weight: float = 0.001
    #: The numbers of its guess at the other side's tickets.
    guess: Settings = field(default_factory=Settings)


RULE = Rule()

#: On trial, and played only by who asks for it: as many playouts, spent on telling the best moves
#: apart, and then it plays whichever won most. And its guess at the tickets asks our own network
#: only about a side that plays much like it (docs/WORKLOG.md, 2027-01-01).
BOLD = Rule(
    finalists=10,
    deals=20,
    then=((5, 40), (2, 60)),
    min_gain=0.0,
    min_errors=0.0,
    guess=Settings(stranger=-3.0),
)


@dataclass(frozen=True)
class Look:
    """One decision: the move to play, the network's own, and how the moves that passed the
    screening did."""

    chosen: int
    own: int
    #: Those moves. Empty when it did not look.
    moves: list[int] = field(default_factory=list)
    #: Per move and redeal: 1 for a win, 0.5 for a draw, 0 for a loss. NaN from the round on that
    #: went on without the move.
    win: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    #: Per move and redeal: the final score difference, or NaN.
    margin: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    #: What the other side's tickets were drawn from: `Guess`'s hands, and how likely each is.
    #: `None` when they were dealt evenly, or it did not look.
    guess: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class TicketGuess:
    """What it took the other side's tickets to be at one decision (`registry.TicketGuess`)."""

    #: Per ticket, how likely the other side is to hold it. `None` where it has no guess: the other
    #: side has not chosen yet, or holds too many tickets to list its hands.
    chances: list[float] | None
    #: Whether it looks ahead by now, which is all it needs a guess for.
    used: bool
    #: How many trains either side has left, at most, when it does.
    from_trains: int


class LookAheadAgent(LearnedAgent):
    """A checkpoint that looks ahead late in the game: a bot for the web server
    (`registry.Bot`) and a player for matches (`eval/lockstep.py`'s `PositionPolicy`)."""

    TIER = "look"

    def __init__(self, path: str | Path, rule: Rule | None = None) -> None:
        super().__init__(path)
        if self.contract.n_players != 2:  # noqa: PLR2004 -- what "the other side" means
            raise ValueError(f"{path}: look-ahead plays two-player games only")
        self.rule = rule or RULE
        self.policy = GreedyPolicy(self.net)
        self.playouts = Playouts(self.contract.map_name)
        self.game = self.playouts.game
        self.guess = Guess(self.net, self.contract.map_name, self.rule.guess)
        self.game_id = 0

    def begin_game(self, seat: int, game_id: int) -> None:
        super().begin_game(seat, game_id)
        self.game_id = game_id

    def act(self, state: ttr_rust.State) -> int:
        return self.look(state, self.game_id).chosen

    def act_positions(self, states: Sequence[ttr_rust.State], game_ids: Sequence[int]) -> list[int]:
        """One move per position, each decided exactly as the server's bot would decide it."""
        with ThreadPoolExecutor(ttr_rust.performance_threads()) as pool:
            return [look.chosen for look in pool.map(self.look, states, game_ids)]

    def explain(self, state: ttr_rust.State, top_k: int = 8) -> Explanation:
        """The network's own explanation until it looks; then each move's win rate, the one
        played first."""
        return self._explain(state, self.look(state, self.game_id), top_k)

    def explain_with_guess(
        self, state: ttr_rust.State, top_k: int = 8
    ) -> tuple[Explanation, TicketGuess]:
        """The same, and what it took the other side's tickets to be: the guess its look dealt by
        or, when it did not look, the one it would have. That rules out the tickets it holds
        itself, so it is for reviews, never for a game that is still being played."""
        look = self.look(state, self.game_id)
        guessed = look.guess if look.moves else self._guess(state, self.game_id)
        chances = None
        if guessed is not None:
            hands, p = guessed
            tickets = np.arange(ticket_fields(self.contract.map_name).count)
            chances = (p @ (hands[:, None] >> tickets & 1)).tolist()
        trains = self.rule.trains
        guess = TicketGuess(chances, used=min(state.trains) <= trains, from_trains=trains)
        return self._explain(state, look, top_k), guess

    def _explain(self, state: ttr_rust.State, look: Look, top_k: int) -> Explanation:
        """`explain`, of a look already made."""
        if not look.moves:
            return super().explain(state, top_k)
        alone = super().explain(state, self.contract.n_actions)
        of_network = {c.action: [*c.terms, *c.facts] for c in alone.candidates}
        candidates = [
            Candidate(
                action=move,
                total=float(np.nanmean(win)),
                rule=None,
                terms=[("win_rate", float(np.nanmean(win)))],
                facts=[("mean_margin", float(np.nanmean(margin))), *of_network[move]],
            )
            for move, win, margin in zip(look.moves, look.win, look.margin, strict=True)
        ]
        candidates.sort(key=lambda c: (c.action != look.chosen, -c.total))
        return replace(
            alone,
            chosen=look.chosen,
            rule="look_ahead_agrees" if look.chosen == look.own else "look_ahead_overrules",
            context=[*alone.context, ("playouts", float(look.win.shape[1]))],
            candidates=candidates[:top_k],
        )

    # -- the rule --------------------------------------------------------

    def look(self, state: ttr_rust.State, game_id: int) -> Look:
        """Decide `state` for the seat to move in game `game_id`."""
        logits, _, _ = self._forward(state)
        own = int(logits.argmax())
        if min(state.trains) > self.rule.trains:
            return Look(own, own)
        moves = self.playouts.moves(state, logits.numpy())
        if len(moves) == 1:
            return Look(own, own)

        guess = self._guess(state, game_id)
        odds = _odds(guess)
        rng = _stream(state, game_id, "look-ahead")
        if len(moves) > self.rule.finalists + 1:
            worth = self._worth(*self._play_out(state, moves, self.rule.screen, rng, odds))
            moves = [moves[i] for i in _best(worth, self.rule.finalists, moves.index(own))]
        win, margin = self._play_out(state, moves, self.rule.deals, rng, odds)
        mine, left = moves.index(own), np.arange(len(moves))
        for keep, deals in self.rule.then:
            worth = self._worth(win[left], margin[left])
            left = left[_best(worth, keep, int(np.flatnonzero(left == mine)[0]))]
            more = np.full((2, len(moves), deals), np.nan)
            more[:, left] = self._play_out(state, [moves[i] for i in left], deals, rng, odds)
            win, margin = np.hstack([win, more[0]]), np.hstack([margin, more[1]])
        best = left[self._worth(win[left], margin[left]).argmax()]
        clear = self._is_clear(win[best] - win[mine])
        return Look(moves[best] if clear else own, own, moves, win, margin, guess)

    def _guess(self, state: ttr_rust.State, game_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        """How likely each hand of tickets is to be the other side's; `None` to deal evenly."""
        record = self.game.record(state, state.current_player())
        return self.guess(record, _stream(state, game_id, "ticket-guess"))

    def _play_out(
        self,
        state: ttr_rust.State,
        moves: list[int],
        n: int,
        rng: ttr_rust.Rng,
        odds: ttr_rust.Odds | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`(win, margin)` of every move on the same `n` redeals, a row per move."""
        seat = state.current_player()
        games: list[ttr_rust.State] = []
        deals = [state.resample_from_infoset(seat, rng, odds) for _ in range(n)]
        for move in moves:
            for deal in deals:
                games.append(deal.clone())
                games[-1].step(move)
        win, margin = self.playouts.finish(self.policy, games).seen_from(seat)
        return win.reshape(len(moves), n), margin.reshape(len(moves), n)

    def _worth(self, win: np.ndarray, margin: np.ndarray) -> np.ndarray:
        """What moves are ranked by: how often each wins, then by how much."""
        return win.mean(axis=1) + self.rule.margin_weight * margin.mean(axis=1)

    def _is_clear(self, gain: np.ndarray) -> bool:
        """Whether `gain`, a win-rate difference per redeal, is large enough to act on and more
        than luck."""
        error = gain.std() / np.sqrt(len(gain))
        mean = gain.mean()
        return bool(mean >= self.rule.min_gain and mean > self.rule.min_errors * error)


def _best(worth: np.ndarray, n: int, own: int) -> np.ndarray:
    """Where in `worth` its `n` largest are, the largest first, and `own`."""
    best = np.argsort(-worth, kind="stable")[:n]
    return best if own in best else np.append(best, own)


def _odds(guess: tuple[np.ndarray, np.ndarray] | None) -> ttr_rust.Odds | None:
    """A guess as a redeal takes it."""
    return None if guess is None else ttr_rust.Odds(*guess)


def _stream(state: ttr_rust.State, game_id: int, purpose: str) -> ttr_rust.Rng:
    """A stream for one decision: a seat decides once per turn and phase."""
    seat = state.current_player()
    return ttr_rust.Rng.stream(game_id, purpose, seat, state.turn, state.phase)


def fingerprint(path: str | Path) -> tuple[str, str, str]:
    """`agent.fingerprint` of a checkpoint that looks ahead: `(params_hash, behaviour_hash,
    map)`.

    The rule's numbers and the weights of the guess join the network's. The first decision it
    looks at in each of a few games against itself joins the probe games: the move, the first
    redeal behind it, and the hand that the small network of its guess thinks likeliest. A changed
    sampler plays differently in the long run, and could still leave every one of so few moves
    standing. In such games the small network counts for nothing, against others for everything.
    """
    params, behaviour, map_name = agent.fingerprint(path)
    bot = LookAheadAgent(path)
    states, seeds = [], []
    for seed in range(agent.PROBE_SEED_ROOT, agent.PROBE_SEED_ROOT + PROBE_LOOKS):
        state = bot.game.new_initial_state(seed)
        while not state.is_terminal() and min(state.trains) > bot.rule.trains:
            state.step(LearnedAgent.act(bot, state))
        if not state.is_terminal():
            states.append(state)
            seeds.append(seed)
    redeals = [
        state.resample_from_infoset(
            state.current_player(),
            _stream(state, seed, "look-ahead"),
            _odds(bot._guess(state, seed)),
        ).position_hash()
        for state, seed in zip(states, seeds, strict=True)
    ]
    likeliest = []
    for state in states:
        hands, p = bot.guess.anyone.guess(bot.game.record(state, state.current_player()))
        likeliest.append((int(hands[p.argmax()]), round(float(p.max()), 2)))
    moves = bot.act_positions(states, seeds)
    weights = [w.tolist() for w in bot.guess.anyone.state_dict().values()]
    rule = asdict(bot.rule)
    if not bot.rule.then:  # As the rule was before it could have more rounds.
        del rule["then"]
    return (
        _digest([params, rule, weights], 16),
        _digest([behaviour, redeals, likeliest, moves], 8),
        map_name,
    )


def _digest(value: object, size: int) -> str:
    return hashlib.blake2b(json.dumps(value, sort_keys=True).encode(), digest_size=size).hexdigest()
