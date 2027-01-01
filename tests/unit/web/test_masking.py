"""Information-set masking is tested, not assumed (PLAN.md §14.2).

**The exact form of §12's "perfect test":** on real positions, a seat's view of a state
equals its view of `resample_from_infoset(seat)` of that state -- which keeps everything the
seat can see and redeals everything it cannot (opponents' blind-drawn cards, their tickets
and open offer, both decks). A view that read any of it would differ.

A bot's guess at the other side's tickets gives away its own, and no message but a review has
room for one.
"""

from __future__ import annotations

import json
import re
from collections import Counter

import pytest
import ttr_rust

from ticket_to_ride.ui.web import protocol as p
from ticket_to_ride.ui.web import views

#: Per map, PLAN.md §14.2's floor; each is checked from both seats.
POSITIONS = 1000


def _positions(map_name: str, count: int):  # noqa: ANN202 -- a generator of tuples
    """Positions from H3 against H3 and against H0 -- the trajectory the agents generate
    and the ragged one they do not."""
    game = ttr_rust.Game(map_name, 2)
    seen = 0
    for seed in range(10_000):
        tiers = ("h3", "h3" if seed % 2 else "h0")
        bots = [ttr_rust.Heuristic(tier, seed=seed) for tier in tiers]
        for seat, bot in enumerate(bots):
            bot.begin_game(seat, seed)
        state = game.new_initial_state(seed)
        while not state.is_terminal():
            yield game, state, seed, seen
            seen += 1
            if seen == count:
                return
            state.step(bots[state.current_player()].act(state))


@pytest.mark.parametrize("map_name", ["usa", "mini"])
def test_a_seat_sees_only_its_information_set(map_name: str) -> None:
    redealt: Counter[str] = Counter()
    for game, state, seed, index in _positions(map_name, POSITIONS):
        for seat in range(2):
            rng = ttr_rust.Rng.stream(seed, "masking", index, seat)
            sample = state.resample_from_infoset(seat, rng)
            sample.assert_consistent(state, seat)
            assert views.view(sample, seat) == views.view(state, seat), (
                f"{map_name} seed {seed} position {index}: seat {seat}'s view reads hidden state"
            )
            assert views.legal(game, sample, seat) == views.legal(game, state, seat)
            # Guard the guard: the comparison above proves nothing about a hidden thing the
            # resample left as it was.
            real, dealt = views.view(state, None), views.view(sample, None)
            theirs, theirs_dealt = real.seats[1 - seat], dealt.seats[1 - seat]
            redealt["hand"] += theirs_dealt.hand != theirs.hand
            redealt["tickets"] += theirs_dealt.tickets != theirs.tickets
            redealt["deck"] += dealt.deck_cards != real.deck_cards
            redealt["offer"] += dealt.offer != real.offer
    # An opponent has an offer open at about one position in forty.
    assert redealt.pop("offer") > POSITIONS / 40, "too few open offers were redealt"
    assert len(redealt) == 3 and min(redealt.values()) > POSITIONS, redealt


@pytest.mark.parametrize("map_name", ["usa", "mini"])
def test_the_log_tells_a_seat_only_what_it_saw(map_name: str) -> None:
    """A blind draw's card and a keep's tickets are the actor's alone: the same move,
    logged for the other seat, must not name them -- and the text must not either."""
    game = ttr_rust.Game(map_name, 2)
    info = views.board_info(map_name)
    names = ["One", "Two"]
    hidden_kinds = 0
    for _, state, _, _ in _positions(map_name, 600):
        actor = state.current_player()
        for action in state.legal_actions()[:3] + state.legal_actions()[-3:]:
            after = state.clone()
            after.step(action)
            mine = views.entry(game, state, action, after, viewer=actor, names=names)
            theirs = views.entry(game, state, action, after, viewer=1 - actor, names=names)
            match theirs.action.kind:
                case "draw" if theirs.action.slot is None:
                    hidden_kinds += 1
                    assert theirs.action.card is None
                    assert "from the deck" in theirs.text and " a card " in theirs.text
                    assert mine.action.card is not None  # ty: ignore[unresolved-attribute]
                case "keep" | "draw_tickets":
                    hidden_kinds += 1
                    assert theirs.action.tickets is None
                    for ticket in range(len(info.tickets)):
                        assert info.ticket(ticket) not in theirs.text
                case _:
                    assert (
                        json.loads(theirs.model_dump_json())["action"]
                        == json.loads(mine.model_dump_json())["action"]
                    )
    assert hidden_kinds > 100


def test_only_a_review_has_room_for_a_bots_guess() -> None:
    """Everything the server sends is one of these types, and they refuse fields they do not
    name. (`test_lookahead.py` listens in on a game played against a bot that guesses.)"""
    schema = p.json_schema()["$defs"]

    def within(name: str, seen: set[str]) -> set[str]:
        if name not in seen:
            seen.add(name)
            for inner in re.findall(r"#/\$defs/(\w+)", json.dumps(schema[name])):
                within(inner, seen)
        return seen

    carriers = {m.__name__ for m in p.TOP_LEVEL if "TicketGuess" in within(m.__name__, set())}
    assert carriers == {"Review"}
    assert all(d["additionalProperties"] is False for d in schema.values() if "properties" in d)
