"""Look-ahead (`rl/lookahead.py`): the rule, what it may know, and `look:<checkpoint>` as a player.

On the mini board with an untrained network, and fewer redeals than it plays with: what is
tested is the machinery, not the strength.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.agents.registry import parse_spec  # noqa: E402 -- after the torch skip
from ticket_to_ride.eval.lockstep import play_lineup  # noqa: E402
from ticket_to_ride.rl import lookahead, ticket_net  # noqa: E402
from ticket_to_ride.rl.agent import LearnedAgent  # noqa: E402
from ticket_to_ride.rl.guess import Guess, Settings  # noqa: E402
from ticket_to_ride.rl.lookahead import BOLD, LookAheadAgent, Rule  # noqa: E402
from ticket_to_ride.ui.web import glossary  # noqa: E402

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

QUICK = Rule(trains=12, screen=2, deals=6, guess=Settings(histories=4))
NARROWING = replace(QUICK, deals=2, then=((3, 2), (1, 2)), min_gain=0.0, min_errors=0.0)


def _positions(bot: LookAheadAgent, seed: int) -> list[ttr_rust.State]:
    """Every decision of a game between random players."""
    rng = random.Random(seed)
    state = bot.game.new_initial_state(seed)
    out = []
    while not state.is_terminal():
        out.append(state.clone())
        state.step(rng.choice(state.legal_actions()))
    return out


@pytest.mark.parametrize("rule", [QUICK, NARROWING])
def test_a_decision_does_not_change_when_only_hidden_things_do(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, rule: Rule
) -> None:
    """The other side's cards and tickets and the deck, dealt again: the same move for the same
    seed, and every playout behind it ends the same. (`resample.rs` tests that a redeal keeps
    nothing real, the next reshuffle's order included; `record.rs`, that a record does not.)"""
    bot = LookAheadAgent(tiny_checkpoint, rule)
    rng = ttr_rust.Rng.stream(0, "hidden")
    looked, changed = 0, Counter[str]()
    for seed in range(3):
        for state in _positions(bot, seed)[::4]:
            me = state.current_player()
            other = state.resample_from_infoset(me, rng)
            real, record = bot.look(state, seed), bot.game.record(state, me)
            with monkeypatch.context() as patch:  # A redeal has no moves behind it to record.
                patch.setattr(ttr_rust.Game, "record", lambda *_, record=record: record)
                dealt = bot.look(other, seed)
            assert (real.chosen, real.own, real.moves) == (dealt.chosen, dealt.own, dealt.moves)
            assert np.array_equal(real.win, dealt.win, equal_nan=True)
            assert np.array_equal(real.margin, dealt.margin, equal_nan=True)
            if real.moves:
                looked += 1
                changed["hand"] += other.hand_of(1 - me) != state.hand_of(1 - me)
                changed["tickets"] += other.tickets_of(1 - me) != state.tickets_of(1 - me)
                changed["deck"] += other.deck_counts() != state.deck_counts()
    # Guard the guard: it looked, and at positions whose hidden things really differed.
    assert looked > 20 and all(changed[what] > looked / 2 for what in ("hand", "tickets", "deck"))


def test_it_is_the_plain_agent_until_either_side_runs_low_on_trains(tiny_checkpoint: Path) -> None:
    bot, plain = LookAheadAgent(tiny_checkpoint, QUICK), LearnedAgent(tiny_checkpoint)
    early = late = 0
    for state in _positions(bot, 1)[::3]:
        look = bot.look(state, 1)
        assert look.own == plain.act(state)
        if min(state.trains) > QUICK.trains:
            early += 1
            assert not look.moves and look.chosen == look.own
        else:
            late += len(state.legal_actions()) > 1
            assert bool(look.moves) or len(state.legal_actions()) == 1
            assert not look.moves or {look.own, look.chosen} <= set(look.moves)
    assert early > 5 and late > 5


def test_every_move_is_tried_and_each_route_with_the_networks_favourite_payment(
    tiny_checkpoint: Path,
) -> None:
    bot = LookAheadAgent(tiny_checkpoint, QUICK)
    several_payments = 0
    for state in _positions(bot, 2):
        legal = state.legal_actions()
        logits = np.random.default_rng(state.turn).normal(size=bot.contract.n_actions)
        routes: dict[int, list[int]] = {}
        for action in legal:
            if (route := bot.game.decode_action(action).segment) is not None:
                routes.setdefault(route, []).append(action)
        claims = {action for payments in routes.values() for action in payments}
        favourites = {max(payments, key=lambda a: logits[a]) for payments in routes.values()}
        moves = bot.playouts.moves(state, logits)
        assert sorted(moves) == sorted(favourites | (set(legal) - claims))
        several_payments += any(len(payments) > 1 for payments in routes.values())
    assert several_payments > 10


@pytest.mark.parametrize(
    ("won", "leaves"),
    [
        # Wins of the other move and of the network's own, out of 100 on the same redeals.
        ((54, 50), False),  # 4 in 100 is less than it takes
        ((56, 50), True),
        ((50, 56), False),
    ],
)
def test_it_leaves_the_networks_move_only_for_a_clear_gain(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, won: tuple[int, int], leaves: bool
) -> None:
    bot = LookAheadAgent(tiny_checkpoint, Rule(trains=20))
    state = next(s for s in _positions(bot, 3) if len(s.legal_actions()) > 20)
    own = LearnedAgent(tiny_checkpoint).act(state)
    rounds = []

    def play_out(
        state: ttr_rust.State, moves: list[int], n: int, rng: ttr_rust.Rng, odds: None
    ) -> tuple[np.ndarray, np.ndarray]:
        rounds.append((len(moves), n))
        # Screening ranks the network's own move last; the final round has the wins above.
        wins = [won[move == own] if n == 100 else n * (move != own) for move in moves]
        return np.array([[1.0] * w + [0.0] * (n - w) for w in wins]), np.zeros((len(moves), n))

    monkeypatch.setattr(bot, "_play_out", play_out)
    look = bot.look(state, 3)
    assert look.own == own and (look.chosen != own) == leaves
    # Every move on 12 redeals; then the best five, and the network's own all the same, on 100.
    (everything, screened), final = rounds
    assert everything > 6 and screened == 12 and final == (6, 100)


def test_later_rounds_go_on_with_the_best_and_count_every_redeal_since_the_screening(
    tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bot = LookAheadAgent(tiny_checkpoint, replace(BOLD, trains=20))
    state = next(s for s in _positions(bot, 3) if len(s.legal_actions()) > 20)
    own = LearnedAgent(tiny_checkpoint).act(state)
    rounds = []

    def play_out(
        state: ttr_rust.State, moves: list[int], n: int, rng: ttr_rust.Rng, odds: None
    ) -> tuple[np.ndarray, np.ndarray]:
        # One move wins 2 games in 3 and another half of them, until the last round: there the
        # second does better, but not by enough to catch up.
        rounds.append((moves, n))
        best, second = [move for move in rounds[0][0] if move != own][-2:]
        wins = {best: n // 2, second: n // 2 + 3} if n == 60 else {best: 2 * n // 3, second: n // 2}
        won = [wins.get(move, 0 if move == own else n // 4) for move in moves]
        return np.array([[1.0] * w + [0.0] * (n - w) for w in won]), np.zeros((len(moves), n))

    monkeypatch.setattr(bot, "_play_out", play_out)
    look = bot.look(state, 3)
    everything, first, second, last = (moves for moves, _ in rounds)
    assert [n for _, n in rounds] == [12, 20, 40, 60] and len(everything) > 11
    assert [len(first), len(second), len(last)] == [11, 6, 3]
    # The network's own move, the worst of them all, stays to be compared with.
    best, runner_up = [move for move in everything if move != own][-2:]
    assert last == [best, runner_up, own] and set(last) < set(second) < set(first)
    assert look.chosen == best and look.own == own and look.moves == first
    assert dict(zip(look.moves, np.isfinite(look.win).sum(axis=1).tolist(), strict=True)) == {
        move: 120 if move in last else 60 if move in second else 20 for move in first
    }
    assert np.nansum(look.win[look.moves.index(best)]) == 13 + 26 + 30


def test_a_gain_counts_only_if_it_is_large_and_more_than_luck(tiny_checkpoint: Path) -> None:
    clear = LookAheadAgent(tiny_checkpoint)._is_clear
    steady = np.array([1.0] * 8 + [0.0] * 92)
    noisy = np.array([1.0] * 54 + [-1.0] * 46)
    small = np.array([0.5] * 8 + [0.0] * 92)
    # The same gain of 0.08, 2.9 standard errors from zero and 0.8.
    assert steady.mean() == noisy.mean() == pytest.approx(0.08)
    assert clear(steady) and not clear(noisy)
    # As sure as the first, and only 0.04.
    assert small.mean() == pytest.approx(0.04) and not clear(small)
    # The bold rule takes any gain at all.
    bold = LookAheadAgent(tiny_checkpoint, BOLD)._is_clear
    assert bold(noisy) and bold(small) and not bold(0 * small) and not bold(-small)


def test_a_playout_is_the_plain_agents_own_game_from_there(tiny_checkpoint: Path) -> None:
    """The batch against the same games played one move at a time: every move on the same
    redeals, and the results from the mover's side."""
    bot, plain = LookAheadAgent(tiny_checkpoint, QUICK), LearnedAgent(tiny_checkpoint)
    seats, results = set(), set()
    for state in _positions(bot, 6)[::20]:
        me, moves = state.current_player(), state.legal_actions()[:3]
        win, margin = bot._play_out(state, moves, 2, ttr_rust.Rng.stream(6, "playouts"), None)
        rng = ttr_rust.Rng.stream(6, "playouts")
        deals = [state.resample_from_infoset(me, rng) for _ in range(2)]
        for row, move in enumerate(moves):
            for column, deal in enumerate(deals):
                game = deal.clone()
                game.step(move)
                while not game.is_terminal():
                    game.step(plain.act(game))
                scores = game.final_scores()
                assert margin[row, column] == scores[me] - scores[1 - me]
                assert win[row, column] == (game.returns()[me] + 1) / 2
                seats.add(me)
                results.add(float(win[row, column]))
    assert seats == {0, 1} and results >= {0.0, 1.0}


def test_asking_again_in_any_order_gets_the_same_answers(tiny_checkpoint: Path) -> None:
    """The server rebuilds a game by asking for its moves again, and reviews one with
    `explain`; matches ask for many positions at once."""
    bot = LookAheadAgent(tiny_checkpoint, QUICK)
    bot.begin_game(0, 5)
    states = [s for s in _positions(bot, 5) if min(s.trains) <= QUICK.trains][::4]
    first = [bot.act(state) for state in states]
    again = LookAheadAgent(tiny_checkpoint, QUICK)
    again.begin_game(0, 5)
    assert [again.explain(state).chosen for state in reversed(states)] == first[::-1]
    assert again.act_positions(states, [5] * len(states)) == first
    # And the redeals are the game's own: another game's are others.
    assert any(
        not np.array_equal(bot.look(state, 5).margin, bot.look(state, 6).margin) for state in states
    )


@pytest.mark.parametrize("rule", [QUICK, NARROWING])
def test_it_explains_what_it_plays_in_words_the_glossary_has(
    tiny_checkpoint: Path, rule: Rule
) -> None:
    bot = LookAheadAgent(tiny_checkpoint, rule)
    bot.begin_game(0, 4)
    rules = set()
    for state in _positions(bot, 4)[::3]:
        explained, look = bot.explain(state, top_k=4), bot.look(state, 4)
        assert explained.tier == "look" and explained.chosen == look.chosen
        assert explained.candidates[0].action == look.chosen and len(explained.candidates) <= 4
        for candidate in explained.candidates:
            assert candidate.total == pytest.approx(sum(value for _, value in candidate.terms))
            assert {name for name, _ in candidate.terms} <= set(glossary.TERMS)
            assert {name for name, _ in candidate.facts} <= set(glossary.FACTS)
        assert {name for name, _ in explained.context} <= set(glossary.CONTEXT)
        assert (explained.rule is not None) == bool(look.moves)
        rules.add(explained.rule)
    assert rules - {None} <= set(glossary.RULES) and len(rules) > 1


def test_a_checkpoint_for_three_players_is_refused(tiny_checkpoint: Path, tmp_path: Path) -> None:
    from ticket_to_ride.rl import checkpoint, nets  # noqa: PLC0415
    from ticket_to_ride.rl.encode import contract  # noqa: PLC0415

    terms = contract("mini", 3)
    arch = nets.arch(terms.obs_size, terms.n_actions, [8])
    path = tmp_path / "three.pt"
    checkpoint.save(
        path,
        {"arch": arch, "contract": terms.to_dict(), "model": nets.build(arch).state_dict()},
    )
    with pytest.raises(ValueError, match="two-player games only"):
        LookAheadAgent(path)


# -- `look:<checkpoint>` -------------------------------------------------------


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """The registry's agents play by `RULE`: make that one quick."""
    monkeypatch.setattr(lookahead, "RULE", Rule(trains=6, screen=1, deals=4))


@pytest.mark.usefixtures("quick")
def test_it_is_a_player_of_its_own_beside_the_same_checkpoint(
    tiny_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    look, plain = parse_spec(f"look:{tiny_checkpoint}"), parse_spec(f"ppo:{tiny_checkpoint}")
    assert (look.name, plain.name) == ("PPO + look-ahead (tiny)", "PPO (tiny)")
    assert look.learned and look.maps == plain.maps == ("mini",)
    mine, theirs = look.identity(), plain.identity()
    assert mine.family == "look" and len(mine.params_hash) == 32 and len(mine.behaviour_hash) == 16
    assert mine.params_hash != theirs.params_hash
    assert mine.behaviour_hash != theirs.behaviour_hash
    # Its rule is part of who it is.
    again = lookahead.fingerprint(tiny_checkpoint)
    assert again == (mine.params_hash, mine.behaviour_hash, "mini")
    monkeypatch.setattr(lookahead, "RULE", Rule(trains=6, screen=1, deals=5))
    assert lookahead.fingerprint(tiny_checkpoint)[0] != mine.params_hash
    # And so is its guess, which decides what it plays on from: its numbers and its weights.
    monkeypatch.setattr(
        lookahead, "RULE", Rule(trains=6, screen=1, deals=4, guess=Settings(even=0.5))
    )
    params, behaviour, _ = lookahead.fingerprint(tiny_checkpoint)
    assert params != mine.params_hash and behaviour != mine.behaviour_hash
    monkeypatch.setattr(lookahead, "RULE", Rule(trains=6, screen=1, deals=4))
    assert lookahead.fingerprint(tiny_checkpoint) == again
    monkeypatch.setattr(ticket_net, "load", ticket_net.TicketNet)
    params, behaviour, _ = lookahead.fingerprint(tiny_checkpoint)
    assert params != mine.params_hash and behaviour != mine.behaviour_hash


@pytest.mark.parametrize("other", ["ppo", "h3"])
@pytest.mark.usefixtures("quick")
def test_a_match_plays_the_moves_the_servers_bot_would(tiny_checkpoint: Path, other: str) -> None:
    """One decision function, so a rating earned in matches is the rating of the bot people
    meet: each game replayed one decision at a time ends in the same position. A guess reads the
    moves so far, a scripted seat's among them, which never pass through Python in a match."""
    look = parse_spec(f"look:{tiny_checkpoint}")
    plain = parse_spec(f"ppo:{tiny_checkpoint}" if other == "ppo" else other)
    played = play_lineup("mini", 2, [look.player(), plain.player()], seed_root=60, blocks=2)
    for seed, rotation, final in zip(
        played.block_seed.tolist(), played.rotation.tolist(), played.final_hash, strict=True
    ):
        bots = [look.build(), plain.build()]
        if rotation == 1:  # entry i sits at seat (i + rotation) % 2
            bots.reverse()
        for seat, bot in enumerate(bots):
            bot.begin_game(seat, seed)
        state = ttr_rust.Game("mini", 2).new_initial_state(seed)
        while not state.is_terminal():
            state.step(bots[state.current_player()].act(state))
        assert state.state_hash() == final


@pytest.mark.usefixtures("quick")
def test_the_panel_rates_it(tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`ttr panel` takes the same spec, and a bare checkpoint as ever."""
    from typer.testing import CliRunner  # noqa: PLC0415

    from ticket_to_ride.cli.app import app  # noqa: PLC0415

    monkeypatch.chdir(tiny_checkpoint.parent)
    for agent in (f"look:{tiny_checkpoint.name}", tiny_checkpoint.name):
        result = CliRunner().invoke(app, ["panel", agent, "--blocks", "2", "--panel-blocks", "4"])
        assert result.exit_code == 0, result.output
        assert f" {agent}: " in result.output and "h6" in result.output


def _server(checkpoint: Path, root: Path, *seeds: int) -> TestClient:
    """The web server with a checkpoint to play against, looking ahead and alone. Another one over
    the same folder is a restart."""
    from fastapi.testclient import TestClient  # noqa: PLC0415 -- the web extra
    from web_rig import Seeds  # noqa: PLC0415

    from ticket_to_ride.ui.web.app import create_app  # noqa: PLC0415

    return TestClient(
        create_app(
            db=root / "play.db",
            results=None,
            opponents=[f"look:{checkpoint}", f"ppo:{checkpoint}"],
            seed=Seeds(*seeds) if seeds else None,
            resamples=50,
            static=root / "no-client-built",
        )
    )


@pytest.mark.usefixtures("quick")
def test_the_server_seats_it_rebuilds_its_games_and_reviews_them(
    tiny_checkpoint: Path, tmp_path: Path
) -> None:
    """A person plays it across a server restart, which asks it for every past move again; the
    review asks once more, for its reasons."""
    from web_rig import new_game, new_player, play_out  # noqa: PLC0415 -- the web extra

    spec = f"look:{tiny_checkpoint}"
    rng = random.Random(1)
    with _server(tiny_checkpoint, tmp_path) as client:
        agents = {agent["spec"]: agent for agent in client.get("/api/agents").json()}
        assert agents[spec]["name"] == "PPO + look-ahead (tiny)" and agents[spec]["description"]
        assert len({agent["name"] for agent in agents.values()}) == 2
        game = new_game(client, new_player(client), "mini", spec, rated=False, seat=0)["id"]
        play_out(client, game, rng, stop_after=60)
    with _server(tiny_checkpoint, tmp_path) as client:
        assert play_out(client, game, rng).over is not None
        review = client.get(f"/api/games/{game}/review").json()
    explained = [ply["explanation"] for ply in review["plies"] if ply["explanation"]]
    assert explained and all(e["tier"] == "look" and e["agent"] == spec for e in explained)
    assert any(e["rule"] in glossary.RULES for e in explained)


@pytest.mark.usefixtures("quick")
def test_a_review_shows_the_very_guess_it_played_by(
    tiny_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each guess is noted down as it plays, and again worked out from the saved moves, by a server
    that has started anew. At its other moves the review has a guess too, and says it used none."""
    from web_rig import new_game, new_player, play_out  # noqa: PLC0415 -- the web extra

    spec, make = f"look:{tiny_checkpoint}", Guess.__call__
    tickets = range(len(ttr_rust.board_data("mini")["tickets"]))
    noted: list[list[float] | None] = []  # How likely each ticket was.
    by_luck = [0.0]  # How far from that it would have been by other random numbers.

    def note(
        self: Guess, record: ttr_rust.Record, rng: ttr_rust.Rng
    ) -> tuple[np.ndarray, np.ndarray] | None:
        made = make(self, record, rng)
        if made is None:
            noted.append(None)
            return None
        other = make(self, record, ttr_rust.Rng.stream(0, "other"))
        assert other is not None
        held = [made[0] >> ticket & 1 for ticket in tickets]
        noted.append([float(made[1] @ hands) for hands in held])
        by_luck.extend(abs(float((made[1] - other[1]) @ hands)) for hands in held)
        return made

    games = []
    with _server(tiny_checkpoint, tmp_path, 11, 12) as client, monkeypatch.context() as patch:
        patch.setattr(Guess, "__call__", note)
        for seat in (0, 1):
            game = new_game(client, new_player(client), "mini", spec, rated=False, seat=seat)["id"]
            noted.clear()  # The server asks who its bots are, and they try out a few positions.
            # It deals at random only for a side that still holds what it kept at the opening.
            play_out(client, game, random.Random(seat), more_tickets=seat == 0)
            games.append((game, noted.copy()))

    seen = Counter[str]()
    with _server(tiny_checkpoint, tmp_path) as client:
        reviews = [client.get(f"/api/games/{game}/review").json() for game, _ in games]
    for review, (_, in_play) in zip(reviews, games, strict=True):
        before = review["initial"]
        played_by = iter(in_play)
        for ply in review["plies"]:
            seats, guess, bot = before["seats"], ply["guess"], ply["entry"]["seat"]
            before = ply["view"]
            assert (guess is not None) == (ply["explanation"] is not None)
            if guess is None:
                continue
            assert guess["from_trains"] == 6
            assert guess["used"] == (min(seat["trains"] for seat in seats) <= 6)
            if ply["explanation"]["rule"]:  # It looked ahead.
                chances = next(played_by)
                assert guess["chances"] == (chances and pytest.approx(chances, abs=1e-4))
                seen["used"] += chances is not None
            held = len(seats[1 - bot]["tickets"])
            if guess["chances"] is None:
                assert not 1 < held <= ttr_rust.LISTED
            else:
                # As many as the other side holds, and none of its own.
                assert sum(guess["chances"]) == pytest.approx(held, abs=1e-2)
                assert not any(guess["chances"][t["ticket"]] for t in seats[bot]["tickets"])
                seen["not used"] += not guess["used"]
        assert next(played_by, "no more") == "no more"
    # Guard the guard: it made guesses of both kinds, and by other random numbers they would differ.
    assert seen["used"] > 5 and seen["not used"] > 5 and max(by_luck) > 5e-4, (seen, max(by_luck))


@pytest.mark.usefixtures("quick")
def test_a_game_still_being_played_never_tells_its_guess(
    tiny_checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It rules out the tickets the bot holds itself. Before the end nobody is sent one, neither who
    plays nor who watches, and the server does not even ask."""
    from web_rig import new_game, new_player, play_out  # noqa: PLC0415 -- the web extra

    spec, with_guess = f"look:{tiny_checkpoint}", LookAheadAgent.explain_with_guess
    asked = []

    def ask(self: LookAheadAgent, state: ttr_rust.State, top_k: int) -> object:
        asked.append(state)
        return with_guess(self, state, top_k)

    monkeypatch.setattr(LookAheadAgent, "explain_with_guess", ask)
    with _server(tiny_checkpoint, tmp_path, 13, 14) as client:
        player = new_player(client)
        played = new_game(client, player, "mini", spec, rated=False, seat=0)["id"]
        bots = {"mode": "spectate", "map": "mini", "agents": [spec, f"ppo:{tiny_checkpoint}"]}
        watched = client.post("/api/games", json=bots).json()["id"]
        sent = play_out(client, played, random.Random(2), stop_after=15).messages
        refused = client.get(f"/api/games/{played}/review")
        assert refused.status_code == 409
        paths = (f"games/{played}", f"games?player_id={player}", f"players/{player}", "agents")
        sent += [refused.text, *(client.get(f"/api/{path}").text for path in paths)]
        for game in (played, watched):
            sent += play_out(client, game, random.Random(3)).messages
            assert json.loads(sent[-1])["type"] == "over"
        assert not asked and not any('"guess"' in text or '"chances"' in text for text in sent)
        # Guard the guard: once the game is over its review asks, and tells.
        review = client.get(f"/api/games/{played}/review").text
        assert len(asked) > 10 and '"guess":{"chances":[' in review
