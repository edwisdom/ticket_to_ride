"""Checkpoints describe themselves and refuse an encoder contract they were not trained on."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import checkpoint, nets  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.agent import LearnedAgent  # noqa: E402
from ticket_to_ride.rl.checkpoint import CheckpointMismatchError  # noqa: E402
from ticket_to_ride.rl.encode import Contract, contract, leading  # noqa: E402
from ticket_to_ride.rl.ppo import TrainConfig, train  # noqa: E402
from ticket_to_ride.tracking import read_metrics  # noqa: E402

#: What checkpoints older than this build recorded: `(map, obs_version, obs_size, layout)`.
#: Literals, because they are on disk in the checkpoints. If a digest stops matching, a
#: feature those networks read was changed -- its description counts -- and they no longer load.
OLDER = [
    ("usa", 2, 3355, "7574609bf5651443354d4e6b0365f600"),
    ("mini", 2, 1169, "db0ef92e187f3f3461840f9f6a3b6859"),
    # The trial build of version 3, which stopped after the `keep` block.
    ("usa", 3, 3499, "886c758ccbea41f3fd192c1a2d5e4cb8"),
    ("usa", 3, 3511, "5f48fff81b97580e5afb165a979a127a"),
    ("mini", 3, 1275, "bb414819981c8a820954733b259b511b"),
]


def older(map_name: str, version: int, size: int, layout: str) -> Contract:
    return replace(contract(map_name), obs_version=version, obs_size=size, obs_layout=layout)


@pytest.fixture
def older_checkpoint(tmp_path: Path) -> Path:
    """An untrained mini network from before the observation grew."""
    saved = older(*OLDER[1])
    arch = nets.arch(saved.obs_size, saved.n_actions, [32])
    path = tmp_path / "older.pt"
    checkpoint.save(
        path,
        {
            "arch": arch,
            "contract": saved.to_dict(),
            "model": nets.build(arch).state_dict(),
            "step": 0,
        },
    )
    return path


def test_a_checkpoint_rebuilds_its_network_without_the_run(tiny_checkpoint: Path) -> None:
    payload = checkpoint.load(tiny_checkpoint)
    net = checkpoint.model(payload)
    obs = torch.rand(3, payload["arch"]["kwargs"]["obs_size"])
    mask = torch.ones(3, payload["arch"]["kwargs"]["n_actions"], dtype=torch.bool)
    logits, value, margin = net(obs, mask)
    assert logits.shape == mask.shape and value.shape == margin.shape == (3,)
    again, _, _ = checkpoint.model(checkpoint.load(tiny_checkpoint))(obs, mask)
    assert torch.equal(logits, again)


@pytest.mark.parametrize(
    ("field", "value"),
    [("obs_version", 99), ("obs_layout", "0" * 32), ("n_actions", 1), ("contract_version", 0)],
)
def test_a_different_contract_is_refused(
    tiny_checkpoint: Path, tmp_path: Path, field: str, value: object
) -> None:
    payload = torch.load(tiny_checkpoint, weights_only=False)
    payload["contract"][field] = value
    bad = tmp_path / "bad.pt"
    torch.save(payload, bad)
    with pytest.raises(CheckpointMismatchError, match=field):
        checkpoint.load(bad)


@pytest.mark.parametrize(("map_name", "version", "size", "layout"), OLDER)
def test_this_build_begins_with_the_older_observations(
    map_name: str, version: int, size: int, layout: str
) -> None:
    saved = older(map_name, version, size, layout)
    assert leading(saved).mismatch(saved) == []
    # Version 1 had version 2's layout and other values: only the version tells them apart.
    first = replace(saved, obs_version=1)
    assert [problem.split(":")[0] for problem in leading(first).mismatch(first)] == ["obs_version"]
    # Reading part of a block is not reading the leading blocks.
    partial = replace(saved, obs_size=size - 1)
    assert any("obs_size" in problem for problem in leading(partial).mismatch(partial))


def test_an_older_checkpoint_plays_on_the_features_it_learned(older_checkpoint: Path) -> None:
    agent = LearnedAgent(older_checkpoint)
    net = checkpoint.model(checkpoint.load(older_checkpoint))
    size = agent.contract.obs_size
    game = ttr_rust.Game("mini", 2)
    state = game.new_initial_state(3)
    while not state.is_terminal():
        seen = torch.tensor(state.observation(state.current_player()))
        mask = torch.frombuffer(bytearray(state.legal_action_mask()), dtype=torch.uint8).bool()
        assert len(seen) > size
        logits, _, _ = net(seen[None, :size], mask[None])
        action = agent.act(state)
        assert action == int(logits.argmax())
        state.step(action)


def test_an_older_checkpoint_is_an_opponent_and_a_starting_point(
    tmp_path: Path, older_checkpoint: Path
) -> None:
    cfg = TrainConfig(
        map="mini",
        device="cpu",
        steps=1024,
        n_envs=16,
        horizon=8,
        minibatches=2,
        hidden=(32,),
        eval_every=0,
    )
    path = train(replace(cfg, opponents=f"frozen:{older_checkpoint}"), root=tmp_path)
    assert any("games/vs_target/score" in row for row in read_metrics(path, "games"))

    # Trained on, and resumed, it goes on reading the features it learned from.
    older = checkpoint.load(older_checkpoint)
    path = train(replace(cfg, init=str(older_checkpoint)), root=tmp_path)
    train(replace(cfg, init=str(older_checkpoint), steps=1500), resume=str(path))
    latest = checkpoint.load(path / "checkpoints" / "latest.pt")
    assert latest["step"] >= 1500
    assert (latest["arch"], latest["contract"]) == (older["arch"], older["contract"])
    assert json.loads((path / "manifest.json").read_text())["contract"] == older["contract"]
    assert any(not torch.equal(v, older["model"][k]) for k, v in latest["model"].items())


def test_an_unknown_format_is_refused(tiny_checkpoint: Path, tmp_path: Path) -> None:
    payload = torch.load(tiny_checkpoint, weights_only=False)
    payload["format_version"] = 0
    bad = tmp_path / "old.pt"
    torch.save(payload, bad)
    with pytest.raises(CheckpointMismatchError, match="format"):
        checkpoint.load(bad)
