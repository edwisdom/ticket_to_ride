"""The trainer end to end: a run directory, the metrics record, checkpoints, resume, and
every opponent mode -- on mini, on the CPU, in seconds."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.eval import ladder  # noqa: E402
from ticket_to_ride.rl import checkpoint, nets  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.agent import LearnedAgent  # noqa: E402
from ticket_to_ride.rl.encode import OPENING_HANDS, hidden_tickets  # noqa: E402
from ticket_to_ride.rl.ppo import (  # noqa: E402
    Learner,
    Rollout,
    TrainConfig,
    Trainer,
    advantages,
    train,
)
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


def test_a_run_resumes_when_files_of_its_past_are_gone(tmp_path: Path) -> None:
    """As after a crash: the last checkpoint still names snapshots that were deleted since."""
    cfg = tiny(steps=256, opponents="league", league_self=1.0, league_past=0.0, eval_every=0)
    path = train(cfg, root=tmp_path)
    shutil.rmtree(path / "checkpoints" / "pool")
    train(replace(cfg, steps=512), resume=str(path))
    assert read_metrics(path, "update")[-1]["step"] >= 512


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


# -- hands it would not pick ---------------------------------------------------------------

GAME = ttr_rust.Game("mini", 2)
#: The action that keeps each set of offered tickets, by its mask.
KEEPS = {
    mask: action
    for action in range(GAME.num_distinct_actions)
    if (mask := GAME.decode_action(action).mask) is not None
}


def self_play(root: Path, **overrides: object) -> Trainer:
    cfg = tiny(eval_every=0, opponents="league", league_self=1.0, **overrides)
    return Trainer(cfg, Run.create("tiny", asdict(cfg), {}, root=root))


def test_picked_opening_hands_are_played_but_not_trained_on_as_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t = self_play(tmp_path, n_envs=128, horizon=96, random_opening_keeps=1.0)
    collector, played = t.collector, []
    advance = collector._advance

    def spy(rollout: Rollout, step: int, cur: Any, learner: Any, chosen: np.ndarray) -> None:
        played.append(chosen.copy())
        advance(rollout, step, cur, learner, chosen)

    monkeypatch.setattr(collector, "_advance", spy)
    collector.collect(t.net, t.rollout)
    opening = t.rollout.obs[..., collector.at_opening].numpy() == 1
    assert not t.rollout.valid[opening].any(), "a pick is not the learner's choice"
    assert t.rollout.valid[~opening].all(), "how it plays the hand is"
    assert collector.picks == opening.sum() > 256, "new games too"
    assert collector.mask_violations == 0

    # Every legal choice is as likely as any other, all three tickets among them.
    kept = np.stack(played)[opening]
    share = np.array([(kept == KEEPS[mask]).mean() for mask in (0b011, 0b101, 0b110, 0b111)])
    assert share.sum() == 1.0
    assert abs(share - 0.25).max() < 4 * (0.25 * 0.75 / len(kept)) ** 0.5

    games = collector.games.metrics()
    two, three = (games[f"games/picked_{n}/count"] for n in ("two", "three"))
    assert two + three == games["games/count"]
    assert games["games/picked_two/tickets_kept"] >= 2
    assert games["games/picked_three/tickets_kept"] >= 3


def test_opening_hands_are_picked_seat_by_seat(tmp_path: Path) -> None:
    """A big hand has to meet ordinary ones too, so one seat's pick says nothing of the other's."""
    n = 2048
    t = self_play(tmp_path, n_envs=n, horizon=2, random_opening_keeps=0.25)
    t.collector.collect(t.net, t.rollout)
    first, second = ~t.rollout.valid  # A game opens with each seat's choice.
    for picked, p in ((first, 1 / 4), (second, 1 / 4), (first & second, 1 / 16)):
        assert abs(picked.mean() - p) < 4 * (p * (1 - p) / n) ** 0.5
    sizes = [[len(t.env.state(e).tickets_of(seat)) for seat in (0, 1)] for e in range(n)]
    picked = t.collector.picked
    assert (picked[picked > 0] == np.array(sizes)[picked > 0]).all()


def test_the_log_says_which_opening_hands_the_policy_would_keep(tmp_path: Path) -> None:
    t = self_play(tmp_path, n_envs=64, random_opening_keeps=0.5)
    points = [p for *_, p in ttr_rust.board_data("mini")["tickets"]]
    probs = torch.rand(1, GAME.num_distinct_actions)
    for seed in range(40):
        state = GAME.new_initial_state(seed)
        worth = {
            m: sum(points[x] for i, x in enumerate(state.offer()) if m >> i & 1) for m in KEEPS
        }
        pairs = sorted((0b011, 0b101, 0b110), key=worth.__getitem__)
        if len({worth[m] for m in pairs}) == 3:  # Of two worth the same, either may come first.
            got = t.learner._opening_hands(torch.tensor(state.observation(0))[None], probs)
            assert got.tolist() == [[float(probs[0, KEEPS[m]]) for m in (*pairs, 0b111)]]

    t.collector.collect(t.net, t.rollout)
    stats = t.learner.update(t.rollout, 0, t.rng)
    assert sum(stats[f"policy/opening_p_{hand}"] for hand in OPENING_HANDS) == pytest.approx(1.0)


def test_a_larger_bonus_for_variety_acts_only_where_tickets_are_chosen(tmp_path: Path) -> None:
    """The same rollout, once with the bonus tenfold where tickets are chosen: every gradient of
    the other choices' outputs stays what it was."""
    grads = []
    for scale in (1.0, 10.0):
        t = self_play(tmp_path, n_envs=64, entropy=0.1, epochs=1, minibatches=1, lr=0.0)
        t.cfg = t.learner.cfg = replace(t.cfg, ticket_entropy=scale, max_grad_norm=0.0)
        torch.manual_seed(0)
        t.collector.collect(t.net, t.rollout)
        t.learner.update(t.rollout, 0, np.random.default_rng(0))
        assert t.net.logits.weight.grad is not None
        grads.append(t.net.logits.weight.grad.clone())
    keeps = list(KEEPS.values())
    others = [a for a in range(GAME.num_distinct_actions) if a not in keeps]
    torch.testing.assert_close(grads[0][others], grads[1][others])
    assert (grads[0][keeps] - grads[1][keeps]).abs().max() > 1e-4


def test_the_policy_can_be_judged_by_another_lambda_than_the_values(tmp_path: Path) -> None:
    """`policy_lambda` changes what the policy learns from, and nothing that the values learn."""
    t = self_play(tmp_path, n_envs=32, horizon=32, ticket_shaping=0.03)
    t.collector.collect(t.net, t.rollout)
    batches = {}
    for lam in (-1.0, 0.0, 0.5):
        t.learner.cfg = replace(t.cfg, policy_lambda=lam)
        batches[lam], _ = t.learner._batch(t.rollout)
    plain = batches[-1.0]
    for lam, batch in batches.items():
        judged = advantages(t.rollout, t.cfg.gae_lambda if lam < 0 else lam)[0][t.rollout.valid]
        a = torch.from_numpy(judged)
        torch.testing.assert_close(batch.adv, (a - a.mean()) / (a.std() + 1e-8))
        torch.testing.assert_close(batch.ret, plain.ret)
        torch.testing.assert_close(batch.mret, plain.mret)
        assert lam < 0 or (batch.adv - plain.adv).abs().max() > 0.1


def test_with_a_ladder_its_rating_is_recorded_and_picks_the_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ladder, "MAP", "mini")
    monkeypatch.setattr(ladder, "load", lambda path, device: ["h1"] * len(ladder.LADDER))
    path = train(tiny(steps=512, ladder="somewhere"), root=tmp_path)
    evals = read_metrics(path, "eval")
    assert all("eval/rating_lo" in row and "eval/elo" in row for row in evals)
    assert evals[-1]["eval/best_elo"] == max(row["eval/rating"] for row in evals)
    monkeypatch.setattr(ladder, "MAP", "usa")
    with pytest.raises(ValueError, match="play usa"):
        train(tiny(steps=512, ladder="somewhere"), root=tmp_path)


# -- the guess at the other side's tickets ---------------------------------------------------


@pytest.mark.parametrize("map_name", ["mini", "usa"])
def test_the_guess_is_taught_the_tickets_really_held(map_name: str) -> None:
    env = ttr_rust.VecEnv(map_name, 2, 32, 5)
    hidden = np.zeros((32, env.hidden_size), np.float32)
    mask = np.zeros((32, env.n_actions), np.uint8)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(150):
        env.observe_hidden(hidden)
        for e, held in enumerate(hidden[:, hidden_tickets(map_name)]):
            state = env.state(e)
            other = state.tickets_of(1 - state.current_player())
            assert np.flatnonzero(held).tolist() == sorted(other)
            seen.add(len(other))
        env.legal_masks(mask)
        env.step((rng.random(mask.shape) * mask).argmax(1).tolist())
        env.auto_reset()
    assert {0, 2, 3} < seen, "before its choice, after it, and with more drawn"


def test_a_trained_network_learns_to_guess_and_plays_on_as_it_did(
    tmp_path: Path, tiny_checkpoint: Path
) -> None:
    """A run can add the guess to a network that never had it. At first nothing else about it
    changes, and what comes of it still loads, plays and trains on without the guess."""
    cfg = tiny(steps=2048, init=tiny_checkpoint, guess_coef=0.25, lr=0.003, eval_every=0)
    run = Run.create("tiny", asdict(cfg), {}, root=tmp_path)
    started = Trainer(cfg, run)
    old = checkpoint.load(tiny_checkpoint)
    obs, mask = torch.rand(5, started.env.obs_size), torch.ones(5, started.env.n_actions).bool()
    for mine, before in zip(started.net(obs, mask), checkpoint.model(old)(obs, mask), strict=True):
        assert torch.equal(mine, before)
    started.train()
    run.close()
    losses = [row["train/guess_loss"] for row in read_metrics(run.path, "update")]
    assert losses[0] == pytest.approx(np.log(2), abs=0.1), "it starts knowing nothing"
    assert losses[-1] < 0.75 * losses[0], "at least how few of the tickets a side holds"

    latest = checkpoint.load(run.path / "checkpoints" / "latest.pt")
    assert latest["arch"] == nets.arch(**old["arch"]["kwargs"], tickets=14)
    plain = {k: v for k, v in latest["model"].items() if not k.startswith("tickets.")}
    assert plain.keys() == old["model"].keys()
    checkpoint.save(tmp_path / "plain.pt", {**latest, "arch": old["arch"], "model": plain})
    agents = [
        LearnedAgent(run.path / "checkpoints" / "latest.pt"),
        LearnedAgent(tmp_path / "plain.pt"),
    ]
    state = GAME.new_initial_state(3)
    while not state.is_terminal():
        action, same = (agent.act(state) for agent in agents)
        assert action == same
        state.step(action)

    without = replace(cfg, init=str(run.path / "checkpoints" / "latest.pt"), guess_coef=0.0)
    dropped = Trainer(without, Run.create("tiny", {}, {}, root=tmp_path))
    assert dropped.arch == old["arch"]
    assert all(torch.equal(v, latest["model"][k]) for k, v in dropped.net.state_dict().items())


def test_a_resumed_run_goes_on_guessing_and_cannot_start_to(tmp_path: Path) -> None:
    cfg = tiny(steps=256, guess_coef=0.25, critic="16", average=0.9, eval_every=0)
    path = train(cfg, root=tmp_path)
    train(replace(cfg, steps=512), resume=str(path))
    assert read_metrics(path, "update")[-1]["step"] >= 512
    with pytest.raises(ValueError, match="architecture"):
        Trainer(replace(cfg, guess_coef=0.0), Run.open(path), resume=True)


def test_networks_from_before_the_guess_keep_their_address(tiny_checkpoint: Path) -> None:
    """What a stored rating or game calls a network is a digest of its description and weights."""
    payload = checkpoint.load(tiny_checkpoint)
    kwargs = payload["arch"]["kwargs"]
    assert nets.arch(**kwargs) == {"class": "mlp", "kwargs": {**kwargs}}
    assert set(kwargs) == {"obs_size", "n_actions", "hidden"}
    assert not any(k.startswith("tickets") for k in nets.build(payload["arch"]).state_dict())


def test_a_run_takes_over_the_critic_of_the_one_it_starts_from(tmp_path: Path) -> None:
    cfg = tiny(steps=256, critic="16", eval_every=0)
    first = checkpoint.load(train(cfg, root=tmp_path) / "checkpoints" / "latest.pt")
    assert first["critic"]["body.2.weight"].any(), "it learned something"
    checkpoint.save(tmp_path / "first.pt", first)
    run = Run.create("tiny", {}, {}, root=tmp_path)
    critic = Trainer(replace(cfg, init=str(tmp_path / "first.pt")), run).critic
    assert critic is not None
    assert all(torch.equal(v, first["critic"][k]) for k, v in critic.state_dict().items())
