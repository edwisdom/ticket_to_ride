"""A checkpoint as a player: `ppo:<checkpoint>` in the registry, the arena and the server."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import ttr_rust

pytestmark = pytest.mark.torch
pytest.importorskip("torch")

from ticket_to_ride.agents.registry import parse_spec  # noqa: E402 -- after the torch skip
from ticket_to_ride.eval.arena import run_round_robin  # noqa: E402
from ticket_to_ride.eval.leaderboard import fit  # noqa: E402
from ticket_to_ride.eval.store import Store  # noqa: E402


def test_it_plays_greedily_and_explains_what_it_plays(tiny_checkpoint: Path) -> None:
    bot = parse_spec(f"ppo:{tiny_checkpoint}").build()
    game = ttr_rust.Game("mini", 2)
    state = game.new_initial_state(5)
    bot.begin_game(0, 5)
    for _ in range(40):
        if state.is_terminal():
            break
        explained = bot.explain(state, top_k=5)
        chosen = bot.act(state)
        assert explained.chosen == chosen == explained.candidates[0].action
        assert chosen in state.legal_actions()
        totals = [c.total for c in explained.candidates]
        assert totals == sorted(totals, reverse=True) and sum(totals) <= 1.0 + 1e-6
        assert {name for name, _ in explained.context} == {"win_probability", "expected_margin"}
        state.step(chosen)


def test_it_plays_only_the_board_it_learned(tiny_checkpoint: Path) -> None:
    spec = parse_spec(f"ppo:{tiny_checkpoint}")
    assert spec.maps == ("mini",)
    usa = ttr_rust.Game("usa", 2).new_initial_state(1)
    with pytest.raises(ValueError, match="plays mini"):
        spec.build().act(usa)


def test_its_identity_is_its_weights_and_play_not_its_path(
    tiny_checkpoint: Path, tmp_path: Path
) -> None:
    row = parse_spec(f"ppo:{tiny_checkpoint}").identity()
    assert row.family == "ppo" and len(row.params_hash) == 32 and len(row.behaviour_hash) == 16
    copy = tmp_path / "elsewhere" / "copy.pt"
    copy.parent.mkdir()
    shutil.copy(tiny_checkpoint, copy)
    assert parse_spec(f"ppo:{copy}").identity().key == row.key


def test_the_arena_records_it_and_the_leaderboard_rates_it(
    tiny_checkpoint: Path, tmp_path: Path
) -> None:
    """Lineups with a learned agent run on batched `VecEnv`s and land in the store like any
    other match, so the agent shows on `ttr leaderboard` and the server's leaderboard."""
    specs = [parse_spec("h1"), parse_spec("h3"), parse_spec(f"ppo:{tiny_checkpoint}")]
    with Store(tmp_path / "results.db") as store:
        summaries = run_round_robin(store, "mini", 2, specs, blocks=6)
        assert [s.games for s in summaries] == [12, 12, 12]
        config = store.configs()[0]["config_id"]
        report = fit(store, config, resamples=50)
    spec = f"ppo:{tiny_checkpoint}"
    standing = next(s for s in report.standings if s.spec == spec)
    assert standing.games == 24
