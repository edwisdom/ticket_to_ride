"""Determinization: every sample must be consistent with what the observer can see, and what a
seat has seen of a game (`Game.record`) must reach Python as the engine means it.

The Phase 5 validator sweeps a million samples; this is the Phase 2 version, sized for
the fast suite. It exists now because `resample_from_infoset` is the one search hook that
constrains the **state layout** -- if the unseen-pool arithmetic did not close against the
fields the engine keeps, that is a second-port-pass problem, and PLAN.md §8.1 mitigation 2
exists to catch it while the layout is still free to change.

Checked from Python as well as from Rust because `assert_consistent` is what Phase 5's
validator will call, and a checker nobody exercises across the FFI boundary is a checker
that breaks the first time it is needed.
"""

from __future__ import annotations

from collections.abc import Iterable
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ticket_to_ride.engine import configurations

if TYPE_CHECKING:
    # The payoff of shipping a .pyi with py.typed: the Rust core is a typed module here,
    # so a wrong method name fails the build rather than the test run.
    from ttr_rust import State as RustState

ALL_CONFIGS = configurations()

#: Sample here rather than only at the start: an opening position has almost nothing
#: hidden, so a start-only sweep would barely exercise the sampler.
DEPTHS = (0, 25, 90, 250)


def _advance(state: RustState, steps: int) -> RustState:
    for _ in range(steps):
        if state.is_terminal():
            break
        legal = state.legal_actions()
        if not legal:
            break
        state.step(legal[len(legal) // 2])
    return state


@pytest.mark.parametrize(("map_name", "n_players"), ALL_CONFIGS)
def test_every_determinization_is_consistent(
    map_name: str, n_players: int, rust: ModuleType
) -> None:
    game = rust.Game(map_name, n_players)
    for seed in range(3):
        for depth in DEPTHS:
            state = _advance(game.new_initial_state(seed), depth)
            for observer in range(n_players):
                rng = rust.Rng.stream(seed, "determinize", observer)
                for _ in range(8):
                    sample = state.resample_from_infoset(observer, rng)
                    sample.assert_consistent(state, observer)
                    # A particle search will step must satisfy the engine's own laws too.
                    sample.validate()
                    assert sample.hand_of(observer) == state.hand_of(observer)


def test_determinizations_actually_vary(rust: ModuleType) -> None:
    """A sampler returning the true state every time passes every consistency check.

    So this is the guard on that: with a mid-game position and real hidden information,
    repeated draws must produce different positions.
    """
    state = _advance(rust.Game("usa", 3).new_initial_state(11), 80)
    rng = rust.Rng.stream(11, "vary")
    positions = {state.resample_from_infoset(0, rng).position_hash() for _ in range(25)}
    assert len(positions) > 1, "every determinization was identical"


def test_the_rng_advances_rather_than_being_copied(rust: ModuleType) -> None:
    """`Rng` must be taken by reference.

    PyO3 gives `Clone` pyclasses an automatic `FromPyObject`, which would let the stream be
    passed by value -- silently cloned at the boundary, leaving the caller's generator
    where it started and making every determinization identical. The binding opts out; this
    asserts the opt-out held.
    """
    state = _advance(rust.Game("usa", 2).new_initial_state(3), 60)
    rng = rust.Rng.stream(3, "advance")
    before = rng.state
    state.resample_from_infoset(0, rng)
    assert rng.state != before, "the sampler did not advance the caller's stream"


def test_an_inconsistent_sample_is_rejected(rust: ModuleType) -> None:
    """Guard the guard: a state from a different seed must not pass as a determinization."""
    game = rust.Game("usa", 2)
    state = _advance(game.new_initial_state(1), 60)
    impostor = _advance(game.new_initial_state(2), 60)
    with pytest.raises(RuntimeError):
        impostor.assert_consistent(state, 0)


def _mask(tickets: Iterable[int]) -> int:
    return sum(1 << t for t in tickets)


def test_a_record_crosses_to_python_whole(rust: ModuleType) -> None:
    """What Rust's tests of a record cannot see: the bytes' types, shapes and order.

    Given the tickets and cards the other side really had, its rows are what it really saw.
    """
    game = rust.Game("usa", 2)
    state = game.new_initial_state(4)
    rng = rust.Rng.stream(4, "record")
    theirs = []
    for _ in range(100):
        if state.current_player() == 1:
            theirs.append(state.clone())
        legal = state.legal_actions()
        state.step(legal[rng.below(len(legal))])
    record = game.record(state, 0)
    actions = record.actions()
    assert len(actions) == len(theirs) - 1
    assert None in actions, "it never drew tickets"

    cards = np.frombuffer(record.card_histories(3, rng), np.uint8).reshape(3, len(theirs), -1)
    sizes = [sum(then.hand_of(1)) for then in theirs]
    assert (cards.sum(axis=2) == sizes).all()

    opening = theirs[0]
    held = [np.frombuffer(then.hand_of(1), np.uint8)[None] for then in theirs]
    obs = np.empty((1, opening.observation_size), np.float32)
    mask = np.empty((1, game.num_distinct_actions), np.uint8)
    record.encode_opening(np.array([opening.offer()], np.uint8), held[0], obs, mask)
    assert (obs == opening.observation(1)).all()
    assert mask.tobytes() == opening.legal_action_mask()
    assert _mask(opening.offer()) & ~record.offered == 0
    assert record.kept == len(theirs[1].tickets_of(1))

    obs = np.empty((2, opening.observation_size), np.float32)
    for i, (action, then) in enumerate(zip(actions, theirs[1:], strict=True)):
        hand = np.array([_mask(then.tickets_of(1))], np.uint32)
        if action is None:
            with pytest.raises(ValueError, match="hidden"):
                record.encode_decision(i, hand, held[1 + i], obs, mask)
            continue
        record.encode_decision(i, hand, held[1 + i], obs, mask)
        assert (obs == then.observation(1)).all()
        assert mask.tobytes() == then.legal_action_mask()


def test_a_redeal_with_odds_holds_the_hand_they_are_on(rust: ModuleType) -> None:
    game = rust.Game("usa", 2)
    state = _advance(game.new_initial_state(4), 60)
    record = game.record(state, 0)
    n = 30
    waste = np.frombuffer(record.pair_waste(), np.int16).reshape(n, n).astype(np.float64)
    masks, scores = rust.score_hands(record.possible, record.held, waste.diagonal().copy(), waste)
    hands, sums = np.frombuffer(masks, np.uint32), np.frombuffer(scores, np.float64)
    assert (np.diff(hands.astype(np.int64)) > 0).all()

    real = _mask(state.tickets_of(1))
    (at,) = np.flatnonzero(hands == real)
    held = list(state.tickets_of(1))
    assert sums[at] == sum(waste[a, b] for a in held for b in held if a <= b)
    redeal = state.resample_from_infoset(
        0, rust.Rng.stream(4, "odds"), rust.Odds(hands, (hands == real).astype(np.float64))
    )
    assert redeal.tickets_of(1) == state.tickets_of(1)
    assert redeal.position_hash() != state.position_hash(), "the cards were not dealt again"


def test_records_and_odds_of_what_cannot_be_are_refused(rust: ModuleType) -> None:
    game = rust.Game("usa", 2)
    state = _advance(game.new_initial_state(4), 60)
    rng = rust.Rng.stream(4, "refused")
    with pytest.raises(ValueError, match="not its game's"):
        game.record(state.resample_from_infoset(0, rng), 0)
    forgetful = rust.Game("usa", 2, track_history=False)
    with pytest.raises(ValueError, match="keeps no history"):
        forgetful.record(_advance(forgetful.new_initial_state(4), 60), 0)
    three = rust.Game("usa", 3)
    with pytest.raises(ValueError, match="two-player"):
        three.record(_advance(three.new_initial_state(4), 60), 0)

    mine = np.array([_mask(state.tickets_of(0))], np.uint32)
    with pytest.raises(ValueError, match="cannot hold"):
        state.resample_from_infoset(0, rng, rust.Odds(mine, np.ones(1)))
    with pytest.raises(ValueError, match="not odds"):
        rust.Odds(mine, np.zeros(1))
