"""The points a player sees while they play are the ones the score sheet settles.

The client adds the tickets a seat's view calls connected to its train points
(web/src/game/points.ts). That is right only if the view agrees with the scorer, and the two
are separate pieces of the engine: the view's flags are the observation's path costs, the
score asks the union-find.

The other seat's tickets are hidden until the end, and the screen calls its points "train points".
They must be exactly that: a completed ticket among them would give the ticket away.
"""

from __future__ import annotations

import pytest
import ttr_rust

from ticket_to_ride.ui.web import views

GAMES = 20


@pytest.mark.parametrize("map_name", ["usa", "mini"])
def test_a_seats_view_adds_up_to_its_score_at_every_move(map_name: str) -> None:
    """Trains and completed tickets, less the unfinished ones, plus any longest-route bonus.
    Scored at every position as if the game ended there, so a ticket counts from the very
    move that connects it."""
    game = ttr_rust.Game(map_name, 2)
    tickets = views.board_info(map_name).tickets
    finals = {"made": 0, "missed": 0, "longest": 0}
    for seed in range(GAMES):
        # H0 plays at random, so it leaves tickets unfinished that H3 would not.
        bots = [ttr_rust.Heuristic(tier, seed=seed) for tier in ("h3", "h0" if seed % 2 else "h3")]
        for seat, bot in enumerate(bots):
            bot.begin_game(seat, seed)
        state = game.new_initial_state(seed)
        while True:
            scores = views.scores(state)
            for score in scores:
                seats = views.view(state, score.seat).seats
                mine, theirs = seats[score.seat], seats[1 - score.seat]
                assert theirs.tickets is None
                assert theirs.score == scores[1 - score.seat].routes
                assert mine.tickets is not None
                made = sum(tickets[t.ticket][2] for t in mine.tickets if t.connected)
                missed = sum(tickets[t.ticket][2] for t in mine.tickets if not t.connected)
                assert mine.score == score.routes
                assert mine.score + made - missed + score.longest_bonus == score.total, (
                    f"{map_name} seed {seed} ply {len(state.history())} seat {score.seat}"
                )
                if state.is_terminal():
                    finals["made"] += made > 0
                    finals["missed"] += missed > 0
                    finals["longest"] += score.longest_bonus > 0
            if state.is_terminal():
                break
            state.step(bots[state.current_player()].act(state))
    # Every term must have been at work in some final score, or the sum proves nothing.
    assert all(finals.values()), finals
