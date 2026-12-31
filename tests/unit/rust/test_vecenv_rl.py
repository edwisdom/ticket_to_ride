"""The `VecEnv` additions Phase 3.4 needs: scripted seats, returns, aux targets, records."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    import ttr_rust


def finish(env: ttr_rust.VecEnv, rng: np.random.Generator) -> None:
    mask = np.zeros((env.n_envs, env.n_actions), dtype=np.uint8)
    while not all(env.terminal_flags()):
        env.legal_masks(mask)
        env.step([int(rng.choice(np.flatnonzero(row))) if row.any() else 0 for row in mask])


def test_python_only_sees_the_learner_and_reads_results_before_reset(rust: ModuleType) -> None:
    env = rust.VecEnv("mini", 2, 4, 0, track_history=True)
    for i in range(4):
        env.assign(i, ["learner", "h1"] if i % 2 == 0 else ["h0", "learner"])
    seats = np.arange(4) % 2
    assert all(
        p == s
        for p, s, done in zip(env.current_players(), seats, env.terminal_flags(), strict=True)
        if not done
    )
    finish(env, np.random.default_rng(0))

    returns = np.zeros((4, 2), dtype=np.float32)
    env.returns(returns)
    assert set(np.abs(returns).ravel()) <= {0.0, 1.0}
    assert np.all(returns.sum(axis=1) == 0)
    scores = np.array(env.final_scores()).reshape(4, 2)
    assert np.all((scores[:, 0] > scores[:, 1]) == (returns[:, 0] > returns[:, 1]))

    status = np.zeros((4, 2, env.n_tickets), dtype=np.uint8)
    env.ticket_status(status)
    assert set(np.unique(status)) <= {0, 1, 2}
    assert np.all((status > 0).sum(axis=2) >= 1)  # everyone keeps a ticket

    records = env.finished_games()
    assert [r[0] for r in records] == [0, 1, 2, 3]
    assert all(seed == s for (_, seed, _), s in zip(records, env.seeds, strict=True))
    assert all(len(actions) > 0 for _, _, actions in records)

    env.auto_reset()
    env.returns(returns)
    assert not returns.any()


def test_a_batch_carries_on_from_positions_it_copied(rust: ModuleType) -> None:
    game = rust.Game("mini", 2)
    states = [game.new_initial_state(seed) for seed in (5, 9)]
    for state, moves in zip(states, (4, 11), strict=True):
        for _ in range(moves):
            state.step(state.legal_actions()[-1])
    before = [state.state_hash() for state in states]

    env = rust.VecEnv.from_states(game, states)
    assert (env.n_envs, env.seeds) == (2, [5, 9])
    assert [env.state(i).state_hash() for i in range(2)] == before
    # Copies both ways: neither the batch nor a position taken from it moves the other.
    env.state(0).step(env.state(0).legal_actions()[0])
    env.step([state.legal_actions()[0] for state in states])
    assert [state.state_hash() for state in states] == before
    for state in states:
        state.step(state.legal_actions()[0])
    assert [env.state(i).state_hash() for i in range(2)] == [s.state_hash() for s in states]
    with pytest.raises(ValueError, match="out of range"):
        env.state(2)


def test_a_bad_assignment_is_refused(rust: ModuleType) -> None:
    env = rust.VecEnv("mini", 2, 1, 0)
    with pytest.raises(ValueError, match="unknown seat"):
        env.assign(0, ["learner", "h9"])
    with pytest.raises(ValueError, match="2-player"):
        env.assign(0, ["learner"])


def test_outcomes_are_the_arenas_record_of_each_game(rust: ModuleType) -> None:
    """Scripted seats on the arena's seeds play the arena's games, and `outcomes` records
    them as `run_arena` does: one implementation of the table (`arena::outcome`)."""
    env = rust.VecEnv("mini", 2, 3, 70)
    for i in range(3):
        env.assign(i, ["h1", "h3"])
    envs, games, seats = env.outcomes()
    want, want_seats = rust.run_arena("mini", 2, [("h1", None, 0), ("h3", None, 0)], [0, 1], 70, 3)
    rotation0 = [g for g in range(len(want.block_seed)) if want.rotation[g] == 0]
    assert envs == [0, 1, 2]
    assert list(games.block_seed) == [want.block_seed[g] for g in rotation0]
    assert list(games.final_hash) == [want.final_hash[g] for g in rotation0]
    assert list(seats.agent) == [0, 1] * 3  # the seat, for the caller to map
    score = {g: [] for g in rotation0}
    for g, value in zip(want_seats.game, want_seats.score, strict=True):
        if g in score:
            score[g].append(value)
    assert list(seats.score) == [v for g in rotation0 for v in score[g]]


def test_outcomes_count_the_learners_moves_too(rust: ModuleType) -> None:
    env = rust.VecEnv("mini", 2, 2, 5)
    for i in range(2):
        env.assign(i, ["learner", "h1"])
    finish(env, np.random.default_rng(1))
    _, games, seats = env.outcomes()
    decisions = np.array(games.decisions)
    moves = (
        np.array(seats.n_claim)
        + np.array(seats.n_draw_faceup)
        + np.array(seats.n_draw_blind)
        + np.array(seats.n_draw_tickets)
        + np.array(seats.n_keep)
        + np.array(seats.n_pass)
    ).reshape(2, 2)
    assert (moves.sum(axis=1) == decisions).all()
    assert (moves[:, 0] > 0).all(), "the learner's moves were not counted"
