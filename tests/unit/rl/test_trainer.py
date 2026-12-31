"""The trainer end to end: a run directory, the metrics record, checkpoints, resume, and
every opponent mode -- on mini, on the CPU, in seconds."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import checkpoint, nets  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.ppo import Learner, TrainConfig, Trainer, train  # noqa: E402
from ticket_to_ride.tracking import Run, read_metrics  # noqa: E402


def tiny(**overrides: object) -> TrainConfig:
    base = TrainConfig(
        name="tiny",
        map="mini",
        device="cpu",
        n_envs=16,
        horizon=8,
        minibatches=2,
        hidden=(32,),
        eval_every=256,
        eval_blocks=4,
        panel_blocks=10,
    )
    return base.with_overrides([f"{k}={v}" for k, v in overrides.items()])


def test_a_run_directory_holds_the_whole_record(tmp_path: Path) -> None:
    path = train(tiny(steps=512), root=tmp_path)

    manifest = json.loads((path / "manifest.json").read_text())
    for key in ("git_sha", "dirty", "obs_version", "contract", "device", "torch", "argv"):
        assert key in manifest
    assert Run.open(path).config()["map"] == "mini"

    kinds = {row["kind"] for row in read_metrics(path)}
    assert kinds == {"update", "games", "eval", "end"}
    updates = read_metrics(path, "update")
    assert all(row["policy/mask_violations"] == 0 for row in updates)
    for key in ("train/approx_kl", "train/clip_fraction", "train/explained_variance",
                "train/grad_norm", "entropy/main", "time/us_env", "time/us_network",
                "time/us_update", "policy/main_p_draw_tickets"):  # fmt: skip
        assert key in updates[-1], key
    games = read_metrics(path, "games")
    assert any(key.startswith("games/vs_h") for row in games for key in row)
    assert "games/points_per_train" in games[-1]
    evals = read_metrics(path, "eval")
    assert evals[0]["step"] == 0
    assert all("eval/elo" in row and "eval/vs_h6/score" in row for row in evals)

    final = updates[-1]["step"]
    for name in ("latest.pt", "best.pt", f"step_{final:012d}.pt"):
        assert (path / "checkpoints" / name).exists(), name
    latest = checkpoint.load(path / "checkpoints" / "latest.pt")
    assert latest["step"] == final
    assert latest["contract"]["map_name"] == "mini"
    assert {"arch", "model", "optimizer", "config", "progress", "league"} <= set(latest)


def test_resume_continues_the_same_run(tmp_path: Path) -> None:
    path = train(tiny(steps=256, eval_every=0), root=tmp_path)
    before = read_metrics(path, "update")

    cfg = TrainConfig.from_dict(Run.open(path).config()).with_overrides(["steps=640"])
    train(cfg, resume=str(path))
    after = read_metrics(path, "update")

    steps = [row["step"] for row in after]
    assert steps == sorted(steps) and steps[-1] >= 640
    resumed = after[len(before)]
    assert resumed["progress/updates"] == before[-1]["progress/updates"] + 1
    assert resumed["progress/games"] >= before[-1]["progress/games"]
    assert json.loads((path / "manifest.json").read_text())["resumes"]


def test_a_stop_file_ends_a_run_cleanly(tmp_path: Path) -> None:
    cfg = tiny(eval_every=0)
    run = Run.create("tiny", asdict(cfg), {}, root=tmp_path)
    trainer = Trainer(cfg, run)
    assert trainer.done() is None
    (run.path / "STOP").touch()
    assert trainer.train() == "stop file"
    run.close()
    assert read_metrics(run.path, "end")[-1]["reason"] == "stop file"
    assert (run.path / "checkpoints" / "latest.pt").exists()


def test_the_league_plays_itself_its_past_and_the_tiers(tmp_path: Path) -> None:
    path = train(
        tiny(steps=1024, opponents="league", snapshot_every=256, eval_every=0), root=tmp_path
    )
    labels = {key.split("/")[1] for row in read_metrics(path, "games") for key in row
              if key.startswith("games/vs_")}  # fmt: skip
    assert "vs_self" in labels and "vs_past" in labels
    assert any(label.startswith("vs_h") for label in labels)
    assert len(list((path / "checkpoints" / "pool").glob("*.pt"))) >= 2


def test_the_exploitability_probe_reports_its_target(tmp_path: Path, tiny_checkpoint: Path) -> None:
    path = train(
        tiny(steps=256, opponents=f"frozen:{tiny_checkpoint}", eval_every=256), root=tmp_path
    )
    evals = read_metrics(path, "eval")
    assert all("eval/vs_target/score" in row for row in evals)
    games = read_metrics(path, "games")
    assert {k for row in games for k in row if k.startswith("games/vs_")} <= {
        "games/vs_target/count",
        "games/vs_target/score",
        "games/vs_target/win",
        "games/vs_target/margin",
    }


def test_overrides_parse_by_type_and_refuse_unknown_keys() -> None:
    cfg = TrainConfig().with_overrides(["n_envs=8", "lr=0.001", "hidden=64,64", "tiers=h1,h6"])
    assert (cfg.n_envs, cfg.lr, cfg.hidden, cfg.tiers) == (8, 0.001, (64, 64), ("h1", "h6"))
    with pytest.raises(ValueError, match="bad override"):
        TrainConfig().with_overrides(["n_env=8"])
    with pytest.raises(ValueError, match="unknown config keys"):
        TrainConfig.from_dict({"nope": 1})


def test_ticket_shaping_runs_end_to_end(tmp_path: Path) -> None:
    path = train(tiny(steps=256, ticket_shaping=0.005, eval_every=0), root=tmp_path)
    updates = read_metrics(path, "update")
    assert updates and all(row["policy/mask_violations"] == 0 for row in updates)
    assert checkpoint.load(path / "checkpoints" / "latest.pt")["config"]["ticket_shaping"] == 0.005


def test_a_ticket_bonus_trains_a_style_specialist_against_the_tiers(tmp_path: Path) -> None:
    cfg = tiny(steps=256, ticket_shaping=0.02, ticket_bonus=True, eval_every=0)
    path = train(cfg, root=tmp_path)
    assert read_metrics(path, "update")[-1]["policy/mask_violations"] == 0
    with pytest.raises(ValueError, match="ticket_bonus"):
        train(tiny(steps=64, ticket_bonus=True, opponents="league"), root=tmp_path)


def test_the_magnet_and_the_entropy_floor_act(tmp_path: Path) -> None:
    """KL to the magnet is logged (and near 0 right after a refresh: only the update's own
    steps separate the two), and the entropy coefficient adapts inside its bounds."""
    cfg = tiny(
        steps=1024, kl_coef=0.1, magnet_every=256, entropy_target=5.0, entropy_bounds="0.001,0.05"
    )
    path = train(cfg.with_overrides(["eval_every=0"]), root=tmp_path)
    updates = read_metrics(path, "update")
    assert all("train/kl_magnet" in row for row in updates)
    assert 0.0 <= updates[0]["train/kl_magnet"] < 0.01
    coefs = [row["train/entropy_coef"] for row in updates]
    assert coefs[0] == 0.01 and coefs[-1] > coefs[0], "an unreachable target raises the coef"
    assert max(coefs) <= 0.05


def test_permanent_members_are_played_and_never_evicted(
    tmp_path: Path, tiny_checkpoint: Path
) -> None:
    cfg = tiny(
        steps=1024,
        opponents="league",
        population=str(tiny_checkpoint),
        league_self=0.0,
        league_past=1.0,
        snapshot_every=128,
        pool_size=1,
        active_opponents=4,
        eval_every=0,
    )
    path = train(cfg, root=tmp_path)
    labels = {k for row in read_metrics(path, "games") for k in row if k.startswith("games/vs_")}
    assert "games/vs_tiny/score" in labels
    latest = checkpoint.load(path / "checkpoints" / "latest.pt")
    members = latest["league"]["pool"]
    assert [m["label"] for m in members if m["permanent"]] == ["tiny"]
    assert sum(not m["permanent"] for m in members) == 1  # snapshots evicted to pool_size
    assert "league/p_tiny" in read_metrics(path, "update")[-1]


def test_the_fades_end_where_they_should_by_steps_or_by_the_clock() -> None:
    cfg = tiny(lr=1e-3, lr_final=1e-4, entropy=0.2, entropy_final=0.002, anneal_steps=1000)
    net = nets.build(nets.arch(4, 2, [2]))
    learner = Learner(cfg, net, "cpu")
    assert learner.schedule(0) == pytest.approx((1e-3, 0.2))
    # Halfway: the learning rate in the middle, the bonus a factor of ten from either end.
    assert learner.schedule(500) == pytest.approx((5.5e-4, 0.02))
    assert learner.schedule(5000) == pytest.approx((1e-4, 0.002))
    learner.cfg = replace(cfg, anneal_minutes=60.0)
    assert learner.schedule(0, minutes=30.0) == learner.schedule(500)
    assert learner.schedule(500, minutes=1.0) == learner.schedule(500), "the further one decides"
    learner.cfg = replace(cfg, anneal_steps=0)
    assert learner.schedule(10**9) == pytest.approx((1e-3, 0.2)), "off"
    with pytest.raises(ValueError, match="equal ratios"):
        Learner(replace(cfg, entropy_final=0.0), net, "cpu")
    unfaded = Learner(tiny(entropy=0.0), net, "cpu")
    assert unfaded.schedule(10**9)[1] == 0.0, "no bonus at all is a constant like any other"


def test_the_critic_learns_alone_first_and_never_joins_what_plays(tmp_path: Path) -> None:
    """The value that sees both hands: only it moves during its warm-up, the policy moves
    after, and a checkpoint's `model` is the plain network a player loads."""
    cfg = tiny(steps=256, critic="16", critic_warmup=256, ticket_shaping=0.01, eval_every=0)
    run = Run.create("tiny", asdict(cfg), {}, root=tmp_path)
    trainer = Trainer(cfg, run)
    assert trainer.critic is not None
    start = {k: v.clone() for k, v in trainer.net.state_dict().items()}
    trainer.train()
    assert all(torch.equal(v, start[k]) for k, v in trainer.net.state_dict().items())
    assert any(p.abs().sum() > 0 for p in trainer.critic.body[-1].parameters()), "it learned"

    trainer.cfg = trainer.learner.cfg = replace(cfg, steps=512)
    trainer.train()
    assert any(not torch.equal(v, start[k]) for k, v in trainer.net.state_dict().items())
    run.close()
    updates = read_metrics(run.path, "update")
    assert all(row["train/critic_loss"] > 0 for row in updates)
    latest = checkpoint.load(run.path / "checkpoints" / "latest.pt")
    assert set(latest["model"]) == set(start)
    assert {"critic", "critic_optimizer", "learner"} <= set(latest)


def test_what_plays_is_the_average_and_a_resume_carries_on_from_the_learner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tiny(steps=384, average=0.9, critic="16", eval_every=0)
    run = Run.create("tiny", asdict(cfg), {}, root=tmp_path)
    trainer = Trainer(cfg, run)
    average = {k: v.clone() for k, v in trainer.net.state_dict().items()}
    step = trainer.learner.update

    def spy(*args: Any) -> dict[str, float]:
        out = step(*args)
        for k, v in trainer.net.state_dict().items():
            average[k] += 0.1 * (v - average[k])
        return out

    monkeypatch.setattr(trainer.learner, "update", spy)
    trainer.train()
    run.close()
    latest = checkpoint.load(run.path / "checkpoints" / "latest.pt")
    for k, v in trainer.net.state_dict().items():
        torch.testing.assert_close(latest["learner"][k], v)
        torch.testing.assert_close(latest["model"][k], average[k])
    assert any(not torch.equal(latest["model"][k], latest["learner"][k]) for k in average)

    resumed = Trainer(cfg, Run.open(run.path), resume=True)
    for k, v in latest["learner"].items():
        torch.testing.assert_close(resumed.net.state_dict()[k], v)
        torch.testing.assert_close(resumed.playing.state_dict()[k], latest["model"][k])
    assert resumed.critic is not None
    for k, v in latest["critic"].items():
        torch.testing.assert_close(resumed.critic.state_dict()[k], v)

    faster = Trainer(replace(cfg, steps=512, critic_lr=0.01), Run.open(run.path), resume=True)
    faster.train()
    faster.run.close()
    assert faster.learner.critic_optim is not None
    assert faster.learner.critic_optim.param_groups[0]["lr"] == 0.01, "the new setting holds"


def test_a_run_without_a_critic_cannot_be_resumed_with_one(tmp_path: Path) -> None:
    cfg = tiny(steps=128, eval_every=0)
    path = train(cfg, root=tmp_path)
    with pytest.raises(ValueError, match="no critic"):
        Trainer(replace(cfg, critic=(16,)), Run.open(path), resume=True)


def test_forced_ticket_draws_explore_and_leave_the_keep_to_the_learner(tmp_path: Path) -> None:
    cfg = tiny(steps=512, forced_ticket_draws=0.3, forced_draw_trains=45, eval_every=0)
    path = train(cfg, root=tmp_path)
    updates = read_metrics(path, "update")
    assert sum(row["explore/forced_ticket_draws"] for row in updates) > 0
    assert all(row["policy/mask_violations"] == 0 for row in updates)
    # The keeps after forced draws are the learner's decisions.
    assert any(row.get("phase/keep", 0) > 0 for row in updates)
