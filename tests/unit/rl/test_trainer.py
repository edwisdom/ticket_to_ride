"""The trainer end to end: a run directory, the metrics record, checkpoints, resume, and
every opponent mode -- on mini, on the CPU, in seconds."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

pytestmark = pytest.mark.torch
pytest.importorskip("torch")

from ticket_to_ride.rl import checkpoint  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.ppo import TrainConfig, Trainer, train  # noqa: E402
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


def test_forced_ticket_draws_explore_and_leave_the_keep_to_the_learner(tmp_path: Path) -> None:
    cfg = tiny(steps=512, forced_ticket_draws=0.3, forced_draw_trains=45, eval_every=0)
    path = train(cfg, root=tmp_path)
    updates = read_metrics(path, "update")
    assert sum(row["explore/forced_ticket_draws"] for row in updates) > 0
    assert all(row["policy/mask_violations"] == 0 for row in updates)
    # The keeps after forced draws are the learner's decisions.
    assert any(row.get("phase/keep", 0) > 0 for row in updates)
