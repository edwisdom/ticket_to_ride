"""A checkpoint as a player: `ppo:<checkpoint>` in the registry, the arena and the server."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.agents.registry import parse_spec  # noqa: E402 -- after the torch skip
from ticket_to_ride.eval.arena import run_round_robin  # noqa: E402
from ticket_to_ride.eval.leaderboard import fit  # noqa: E402
from ticket_to_ride.eval.store import Store  # noqa: E402
from ticket_to_ride.rl.agent import LearnedAgent  # noqa: E402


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


def test_it_lists_a_legal_move_whose_chance_is_nil(tiny_checkpoint: Path) -> None:
    """So far down that its probability is 0, as an illegal move's is."""
    bot = LearnedAgent(tiny_checkpoint)
    state = ttr_rust.Game("mini", 2).new_initial_state(5)
    buried = state.legal_actions()[0]
    with torch.no_grad():
        bot.net.logits.bias[buried] -= 150
    listed = bot.explain(state, top_k=1000).candidates
    assert {c.action for c in listed} == set(state.legal_actions())
    assert listed[-1].action == buried and listed[-1].total == 0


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


def test_the_server_seats_it_on_its_board_and_refuses_another(
    tiny_checkpoint: Path, tmp_path: Path
) -> None:
    """`ttr serve --agents ...,ppo:<checkpoint>`: a person plays it, a spectator watches it
    reason, the review replays it -- and a game on a board it never learned is refused."""
    import random  # noqa: PLC0415

    from fastapi.testclient import TestClient  # noqa: PLC0415 -- the web extra
    from web_rig import new_game, new_player, play_out  # noqa: PLC0415

    from ticket_to_ride.ui.web.app import create_app  # noqa: PLC0415

    spec = f"ppo:{tiny_checkpoint}"
    app = create_app(
        db=tmp_path / "play.db",
        results=None,
        opponents=["h3", spec],
        resamples=50,
        static=tmp_path / "no-client-built",
    )
    with TestClient(app) as client:
        names = {agent["spec"]: agent["name"] for agent in client.get("/api/agents").json()}
        assert names[spec] == "PPO (tiny)"
        player = new_player(client)
        refused = client.post(
            "/api/games",
            json={"mode": "play", "map": "usa", "opponent": spec, "player_id": player},
        )
        assert refused.status_code == 400 and "plays only mini" in refused.text

        game = new_game(client, player, "mini", spec, rated=False, seat=0)
        assert play_out(client, game["id"], random.Random(1)).over is not None
        review = client.get(f"/api/games/{game['id']}/review").json()
        explained = [ply["explanation"] for ply in review["plies"] if ply["explanation"]]
        assert explained and all(e["tier"] == "ppo" for e in explained)

        watch = client.post(
            "/api/games", json={"mode": "spectate", "map": "mini", "agents": [spec, "h3"]}
        )
        assert watch.status_code == 201, watch.text
        assert play_out(client, watch.json()["id"], random.Random(2)).over is not None
