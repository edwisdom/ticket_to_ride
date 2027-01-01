"""What judges every route alike: the route scorer (`nets.RouteScorer`), which learns from lessons,
and the route rule (`nets.RouteRule`), which learns from self-play. A trained network can gain
either without playing any differently until it learns."""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import checkpoint, lessons, nets  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.agent import LearnedAgent  # noqa: E402
from ticket_to_ride.rl.encode import (  # noqa: E402
    before_claims,
    contract,
    route_inputs,
    rule_inputs,
    width,
)
from ticket_to_ride.rl.ppo import TrainConfig, Trainer, train  # noqa: E402
from ticket_to_ride.tracking import Run, read_metrics  # noqa: E402

ROWS = slice(before_claims("mini"), contract("mini").obs_size)


def positions(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """What the seats to move in `n` random games see, some way in, and may do."""
    env = ttr_rust.VecEnv("mini", 2, n, 3)
    obs = np.empty((n, env.obs_size), np.float32)
    mask = np.empty((n, env.n_actions), np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(30):
        env.legal_masks(mask)
        env.step((rng.random(mask.shape) * mask).argmax(1).tolist())
        env.auto_reset()
    env.observe_current(obs)
    env.legal_masks(mask)
    return torch.from_numpy(obs), torch.from_numpy(mask).bool()


def scorer(trains: int = 99) -> nets.RouteScorer:
    """One that has learned something, if only noise."""
    torch.manual_seed(5)
    routes = nets.RouteScorer(8, **route_inputs("mini", trains))
    torch.nn.init.normal_(routes.score.weight)
    return routes


def tiny(**overrides: object) -> TrainConfig:
    base = TrainConfig(
        map="mini", device="cpu", n_envs=16, horizon=8, minibatches=2, hidden=(32,), eval_every=0
    )
    return base.with_overrides([f"{k}={v}" for k, v in overrides.items()])


def test_it_is_the_same_network_for_every_route() -> None:
    routes, (obs, _) = scorer(), positions(6)
    before = routes(obs)
    assert before.shape == (6, routes.count, 2) and before.any()
    order = torch.randperm(routes.count)
    moved = obs.clone()
    moved[:, ROWS] = obs[:, ROWS].unflatten(1, (routes.count, -1))[:, order].flatten(1)
    torch.testing.assert_close(routes(moved), before[:, order])


def test_it_speaks_of_routes_that_can_still_be_claimed_only() -> None:
    (obs, mask), routes = positions(32), scorer()
    says = routes(obs)
    claims = mask[:, : routes.count * routes.payments]
    can_claim = claims.unflatten(1, (routes.count, routes.payments)).any(-1)
    open_to_me = routes.rows(obs)[..., 0] == 1
    assert (can_claim <= open_to_me).all() and (can_claim < open_to_me).any()
    assert (says[open_to_me] != 0).all() and (says[~open_to_me] == 0).all()
    assert (~open_to_me).any()


@pytest.mark.parametrize("players", [2, 4])
def test_it_speaks_once_any_side_is_down_to_the_trains_it_learned_from(players: int) -> None:
    game, rng = ttr_rust.Game("mini", players), np.random.default_rng(0)
    first, seen = scorer(trains=12), []
    for seed in range(8):
        state = game.new_initial_state(seed)
        while not state.is_terminal():
            says = first(torch.tensor(state.observation(state.current_player()))[None])
            late = min(state.trains) <= 12
            assert says.any() == late or not any(a < 30 * 7 for a in state.legal_actions())
            seen.append(late)
            state.step(int(rng.choice(state.legal_actions())))
    assert 0 < sum(seen) < len(seen)


def test_all_ways_to_pay_for_a_route_gain_what_it_says_and_no_other_move_does() -> None:
    (obs, mask), routes = positions(64), scorer()
    torch.manual_seed(1)
    plain = nets.MLPPolicy(before_claims("mini"), mask.shape[1], [16])
    with torch.no_grad():
        plain.logits.weight *= 200  # So that some routes lie deeper than what still counts.
    net = nets.MLPPolicy(
        before_claims("mini"), mask.shape[1], [16], routes={"hidden": 8, **route_inputs("mini", 99)}
    )
    nets.start_from(net, plain.state_dict())
    net.routes = routes
    with torch.inference_mode():
        before, after, says = plain(obs, mask)[0], net(obs, mask)[0], routes(obs)
    assert ((before == nets.MASKED) == ~mask).all() and ((after == nets.MASKED) == ~mask).all()

    game, deep, several = ttr_rust.Game("mini", 2), 0, 0
    route = [game.decode_action(action).segment for action in range(mask.shape[1])]
    for seat, action in mask.nonzero().tolist():
        gained = float(after[seat, action] - before[seat, action])
        if route[action] is None:
            assert gained == 0
            continue
        payments = [a for a in range(len(route)) if route[a] == route[action] and mask[seat, a]]
        liked = float(before[seat, payments].max() - before[seat].max())
        add, trust = says[seat, route[action]].tolist()
        assert gained == pytest.approx(add + trust * max(liked, -nets.DEEPEST) / 10, abs=1e-3)
        deep, several = deep + (liked < -nets.DEEPEST), several + (len(payments) > 1)
    assert deep and several


def test_what_claims_would_change_is_worked_out_for_those_who_read_it() -> None:
    short, whole = ROWS.start, ROWS.stop
    asked = [width("mini", reads) for reads in (1, short, short + 1, whole)]
    assert asked == [short, short, whole, whole]
    env = ttr_rust.VecEnv("mini", 2, 4, 0)
    some, every = np.empty((4, short), np.float32), np.empty((4, whole), np.float32)
    env.observe_current(some)
    env.observe_current(every)
    assert (some == every[:, :short]).all() and every[:, short:].any()
    with pytest.raises(ValueError, match="without the claims"):
        env.observe_current(np.empty((4, short - 1), np.float32))


def test_a_network_without_one_reads_nothing_of_what_it_reads(tmp_path: Path) -> None:
    path = train(tiny(steps=128), root=tmp_path)
    latest = checkpoint.load(path / "checkpoints" / "latest.pt")
    assert checkpoint.model(latest).reads == before_claims("mini")
    assert latest["contract"]["obs_size"] == before_claims("mini") < contract("mini").obs_size


def test_a_trained_network_gains_one_and_plays_on_as_it_did(
    tmp_path: Path, tiny_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lessons, "ENOUGH", 8)
    cfg = tiny(steps=1024, init=tiny_checkpoint, route_scorer=8, lr=0.003, lessons=8,
               lesson_rows=16)  # fmt: skip
    run = Run.create("tiny", asdict(cfg), {}, root=tmp_path)
    started = Trainer(cfg, run)
    old = checkpoint.load(tiny_checkpoint)
    obs, mask = positions(5)
    for mine, before in zip(started.net(obs, mask), checkpoint.model(old)(obs, mask), strict=True):
        assert torch.equal(mine, before)
    started.train()
    run.close()

    path = run.path / "checkpoints" / "latest.pt"
    latest = checkpoint.load(path)
    assert latest["contract"] == contract("mini").to_dict()
    assert latest["arch"]["kwargs"]["obs_size"] == old["arch"]["kwargs"]["obs_size"]
    assert latest["model"]["routes.score.weight"].any(), "it learned something"
    # It plays from a checkpoint, one position at a time as in a batch.
    agent, state = LearnedAgent(path), ttr_rust.Game("mini", 2).new_initial_state(3)
    while not state.is_terminal():
        seen = torch.tensor(state.observation(state.current_player()))[None]
        legal = torch.frombuffer(bytearray(state.legal_action_mask()), dtype=torch.uint8).bool()
        action = agent.act(state)
        assert action == int(checkpoint.model(latest)(seen, legal[None])[0].argmax())
        state.step(action)

    # And trains on: in a new run, which need not ask for the scorer, and resumed.
    for scorer_width in (8, 0):
        following = replace(cfg, init=str(path), route_scorer=scorer_width, lessons=0)
        then = Trainer(following, Run.create("tiny", {}, {}, root=tmp_path))
        assert (then.arch, then.contract.to_dict()) == (latest["arch"], latest["contract"])
        for name, w in then.net.state_dict().items():
            assert torch.equal(w, latest["model"][name])
    train(replace(cfg, steps=1200), resume=str(run.path))
    assert read_metrics(run.path, "update")[-1]["step"] >= 1200


def test_it_can_sit_opposite_a_learner_that_has_none(tmp_path: Path, tiny_checkpoint: Path) -> None:
    made = train(tiny(steps=128, init=tiny_checkpoint, route_scorer=8), root=tmp_path)
    opponent = made / "checkpoints" / "latest.pt"
    for path, seen in ((opponent, ROWS.stop), (tiny_checkpoint, ROWS.start)):
        cfg = tiny(steps=128, opponents=f"frozen:{path}")
        trainer = Trainer(cfg, Run.create("tiny", {}, {}, root=tmp_path))
        assert trainer.rollout.obs.shape[-1] == seen, "as much as either of them reads"
    path = train(tiny(steps=512, opponents=f"frozen:{opponent}"), root=tmp_path)
    assert any("games/vs_target/score" in row for row in read_metrics(path, "games"))
    league = tiny(steps=128, opponents="league", population=opponent)
    trainer = Trainer(league, Run.create("tiny", {}, {}, root=tmp_path))
    assert trainer.rollout.obs.shape[-1] == ROWS.stop, "a population too"


# -- The route rule ------------------------------------------------------------


def ruled(seen: int, actions: int, routes: dict[str, Any] | None = None) -> nets.MLPPolicy:
    """A network whose rule has learned something, if only noise."""
    torch.manual_seed(5)
    net = nets.MLPPolicy(seen, actions, [16], rule=rule_inputs("mini"), routes=routes)
    assert net.rule is not None
    torch.nn.init.normal_(net.rule.counts.weight)
    return net


def test_a_fact_counts_the_same_on_every_route() -> None:
    (obs, _), rule = positions(6), ruled(before_claims("mini"), 1).rule
    assert rule is not None
    h = torch.rand(3, 6, 16)  # Three things that the trunk could make of each position.
    before = rule(h, obs)
    assert before.shape == (3, 6, rule.count) and before.any()
    order = torch.randperm(rule.count)
    moved = obs.clone()
    moved[:, ROWS] = obs[:, ROWS].unflatten(1, (rule.count, -1))[:, order].flatten(1)
    torch.testing.assert_close(rule(h, moved), before[..., order])


def test_the_rule_adds_as_much_to_all_ways_to_pay_for_a_route_and_to_no_other_move() -> None:
    obs, mask = positions(32)
    net = ruled(before_claims("mini"), mask.shape[1])
    plain = nets.MLPPolicy(before_claims("mini"), mask.shape[1], [16])
    nets.start_from(plain, net.state_dict())
    assert net.reads == ROWS.stop and plain.reads == ROWS.start and net.rule is not None
    with torch.inference_mode():
        h = net.features(obs)
        before, after, counts = plain(obs, mask)[0], net(obs, mask)[0], net.rule.counts(h)
    assert ((after == nets.MASKED) == ~mask).all()
    facts, game = obs[:, ROWS].unflatten(1, (net.rule.count, -1)), ttr_rust.Game("mini", 2)
    claims = 0
    for seat, action in mask.nonzero().tolist():
        route = game.decode_action(action).segment
        adds = 0.0 if route is None else float(facts[seat, route] @ counts[seat])
        assert float(after[seat, action] - before[seat, action]) == pytest.approx(adds, abs=1e-4)
        claims += route is not None
    assert claims > 32
    # A few of the moves by themselves, as the guess at the other side's tickets asks for them.
    some = mask.any(0).nonzero()[::3, 0]
    with torch.inference_mode():
        torch.testing.assert_close(net.liking(h, obs, some), net.liking(h, obs)[:, some])


def test_the_trunk_learns_what_the_rule_needs_of_it() -> None:
    obs, mask = positions(6)
    net = ruled(before_claims("mini"), mask.shape[1])
    assert net.rule is not None
    net.rule(net.features(obs), obs).sum().backward()
    assert all(w.grad is not None and w.grad.any() for w in net.trunk.parameters())


def test_the_scorer_weighs_what_the_network_thinks_with_its_rule() -> None:
    obs, mask = positions(32)
    routes = {"hidden": 8, **route_inputs("mini", 99)}
    net = ruled(before_claims("mini"), mask.shape[1], routes=routes)
    net.routes = scorer()
    with torch.inference_mode():
        before = net.liking(net.features(obs), obs).masked_fill(~mask, nets.MASKED)
        after = net(obs, mask)[0]
        says = net.added(obs, mask)  # What its lessons teach it by.
    torch.testing.assert_close((after - before)[mask], says[mask])
    assert says[mask].any()


def test_a_trained_network_gains_the_rule_and_self_play_teaches_it(
    tmp_path: Path, tiny_checkpoint: Path
) -> None:
    cfg = tiny(steps=1024, init=tiny_checkpoint, route_rule=True, lr=0.003, average=0.5)
    run = Run.create("tiny", asdict(cfg), {}, root=tmp_path)
    started, old = Trainer(cfg, run), checkpoint.load(tiny_checkpoint)
    obs, mask = positions(5)
    for mine, before in zip(started.net(obs, mask), checkpoint.model(old)(obs, mask), strict=True):
        assert torch.equal(mine, before)
    started.train()
    run.close()

    path = run.path / "checkpoints" / "latest.pt"
    latest = checkpoint.load(path)
    assert latest["contract"] == contract("mini").to_dict()
    assert latest["arch"]["kwargs"]["obs_size"] == old["arch"]["kwargs"]["obs_size"]
    plays, learns = (latest[of]["rule.counts.weight"] for of in ("model", "learner"))
    assert learns.any(), "it learned something"
    assert plays.any() and not torch.equal(plays, learns), "what plays is an average, of it too"
    # It plays from a checkpoint, one position at a time as in a batch.
    agent, state = LearnedAgent(path), ttr_rust.Game("mini", 2).new_initial_state(3)
    while not state.is_terminal():
        seen = torch.tensor(state.observation(state.current_player()))[None]
        legal = torch.frombuffer(bytearray(state.legal_action_mask()), dtype=torch.uint8).bool()
        action = agent.act(state)
        assert action == int(checkpoint.model(latest)(seen, legal[None])[0].argmax())
        state.step(action)

    # And trains on: in a new run, which need not ask for the rule, and resumed.
    following = Trainer(
        replace(cfg, init=str(path), route_rule=False), Run.create("tiny", {}, {}, root=tmp_path)
    )
    assert (following.arch, following.contract.to_dict()) == (latest["arch"], latest["contract"])
    for name, w in following.net.state_dict().items():
        assert torch.equal(w, latest["model"][name])
    again = Run.open(run.path)
    resumed = Trainer(replace(cfg, steps=1200), again, resume=True)
    for net, of in ((resumed.net, "learner"), (resumed.playing, "model")):
        for name, w in net.state_dict().items():
            assert torch.equal(w, latest[of][name])
    resumed.train()
    again.close()
    assert read_metrics(run.path, "update")[-1]["step"] >= 1200
