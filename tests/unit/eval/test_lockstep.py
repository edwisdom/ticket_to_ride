"""Learned-agent matches on batched `VecEnv`s keep the arena's schedule and its record."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import ttr_rust

from ticket_to_ride.eval.lockstep import play_lineup, play_lineups
from ticket_to_ride.eval.panel import evaluate, head_to_head
from ticket_to_ride.rl.encode import contract, width


class Uniform:
    """A stand-in learned player: uniformly random legal moves, from its own stream."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def width(self, map_name: str) -> int:
        return ttr_rust.VecEnv(map_name, 2, 1, 0).obs_size

    def act_batch(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        assert obs.shape[0] == mask.shape[0]
        return np.array([self.rng.choice(np.flatnonzero(row)) for row in mask])


def test_a_scripted_lineup_plays_the_arenas_games(rust: object) -> None:
    """Same blocks, same rotations, same games: every final state hash agrees."""
    import ttr_rust  # noqa: PLC0415

    played = play_lineup("mini", 2, ["h2", "h4"], seed_root=40, blocks=12)
    games, _ = ttr_rust.run_arena("mini", 2, [("h2", None, 0), ("h4", None, 0)], [0, 1], 40, 12)
    mine = sorted(
        zip(played.block_seed.tolist(), played.rotation.tolist(), played.final_hash, strict=True)
    )
    theirs = sorted(zip(games.block_seed, list(games.rotation), games.final_hash, strict=True))
    assert mine == theirs


def test_results_are_attributed_to_the_entry_not_the_seat() -> None:
    """Random play against H6 loses every game, in both seatings: a swapped attribution
    would show H6 losing instead."""
    weak = Uniform()
    first, second = play_lineups("usa", 2, [[weak, "h6"], ["h6", weak]], seed_root=3, blocks=8)
    for played, weak_entry in ((first, 0), (second, 1)):
        assert played.n_games == 16
        assert sorted(played.rotation.tolist()) == [0] * 8 + [1] * 8
        assert played.of(weak_entry, "won").sum() == 0
        assert played.of(1 - weak_entry, "won").sum() == 16
        # Each entry sits in each seat once per block.
        seats = np.argwhere(played.agent == weak_entry)[:, 1]
        assert sorted(seats.tolist()) == [0] * 8 + [1] * 8


def test_two_learned_players_take_turns_in_python() -> None:
    a, b = Uniform(1), Uniform(2)
    played = play_lineup("mini", 2, [a, b], seed_root=11, blocks=5)
    assert played.n_games == 10
    assert (played.seats["n_keep"] >= 1).all()  # both seats kept their opening tickets


def test_a_table_gets_as_long_an_observation_as_any_player_reads() -> None:
    class Reader(Uniform):
        def __init__(self, reads: int) -> None:
            super().__init__()
            self.reads, self.seen = reads, set[int]()

        def width(self, map_name: str) -> int:
            return width(map_name, self.reads)

        def act_batch(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
            self.seen.add(obs.shape[1])
            return super().act_batch(obs, mask)

    short, whole = width("mini", 1), contract("mini").obs_size
    one, other, all_of_it = Reader(1), Reader(short), Reader(whole)
    play_lineups("mini", 2, [[one, other], [all_of_it, "h2"]], seed_root=5, blocks=1)
    assert one.seen == other.seen == {short} and all_of_it.seen == {whole}
    play_lineup("mini", 2, [one, all_of_it], seed_root=5, blocks=1)
    assert one.seen == {short, whole}


def test_a_player_handed_positions_plays_the_games_of_one_handed_observations() -> None:
    """The same rule both ways, "the first legal move", against a tier and against itself."""

    class ByObservation(Uniform):
        def act_batch(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
            return mask.argmax(axis=1)

    class ByPosition:
        def act_positions(
            self, states: Sequence[ttr_rust.State], game_ids: Sequence[int]
        ) -> list[int]:
            assert [state.seed for state in states] == list(game_ids)
            return [min(state.legal_actions()) for state in states]

    seen, handed = ByObservation(), ByPosition()
    theirs = play_lineups("mini", 2, [[seen, "h2"], [seen, seen]], seed_root=70, blocks=6)
    mine = play_lineups("mini", 2, [[handed, "h2"], [handed, seen]], seed_root=70, blocks=6)
    for a, b in zip(theirs, mine, strict=True):
        assert a.n_games == 12 and a.final_hash == b.final_hash


def test_the_panel_reads_on_the_anchored_scale() -> None:
    result = evaluate(Uniform(), "mini", seed_root=500, blocks=8, panel_blocks=20, resamples=50)
    assert result.panel_elo["h3"] == 1500.0
    assert result.elo < 1500.0 and result.lo <= result.elo <= result.hi
    assert [v.opponent for v in result.versus] == ["h3", "h5", "h6"]
    for v in result.versus:
        assert v.games == 16 and 0.0 <= v.lo <= v.score <= v.hi <= 1.0 and v.margin < 0
    assert {"eval/elo", "eval/vs_h6/score", "eval/panel/h5"} <= set(result.metrics())


def test_head_to_head_takes_a_tier_or_a_policy() -> None:
    versus = head_to_head(Uniform(3), Uniform(4), "other", "mini", seed_root=9, blocks=6)
    assert versus.games == 12 and 0.0 <= versus.score <= 1.0
    assert head_to_head(Uniform(5), "h3", "h3", "mini", seed_root=9, blocks=4).score < 0.5
