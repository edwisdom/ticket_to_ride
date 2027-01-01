"""Lessons: every move tried counts with what it led to, and the route scorer moves towards the
better ones, also towards one that the rest of the network had all but ruled out."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import lessons, nets  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.encode import before_claims, route_inputs  # noqa: E402
from ticket_to_ride.rl.playouts import Ends  # noqa: E402
from ticket_to_ride.rl.ppo import TrainConfig, Trainer, train  # noqa: E402
from ticket_to_ride.tracking import Run, read_metrics  # noqa: E402

GAME = ttr_rust.Game("mini", 2)


@pytest.fixture
def few_are_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lessons, "ENOUGH", 8)


@pytest.fixture
def net() -> nets.MLPPolicy:
    torch.manual_seed(3)
    routes = {"hidden": 8, **route_inputs("mini", lessons.TRAINS)}
    return nets.MLPPolicy(before_claims("mini"), GAME.num_distinct_actions, [32], routes=routes)


def maker(**changes: Any) -> lessons.Lessons:
    given: dict[str, Any] = {"seed": 1, "tries": (3, 2)} | changes
    return lessons.Lessons("mini", "cpu", **given)


def positions(n: int, seed: int = 0) -> list[ttr_rust.State]:
    """`n` positions out of random games, every one with more than one legal move."""
    rng = np.random.default_rng(seed)
    out: list[ttr_rust.State] = []
    while len(out) < n:
        state = GAME.new_initial_state(int(rng.integers(1 << 40)))
        for _ in range(int(rng.integers(40))):
            if not state.is_terminal():
                state.step(int(rng.choice(state.legal_actions())))
        if not state.is_terminal() and len(state.legal_actions()) > 1:
            out.append(state)
    return out


def tried(worth: list[float], moves: list[int] | None = None) -> lessons.Tried:
    moves = list(range(len(worth))) if moves is None else moves
    empty = torch.zeros(1, 1)
    return lessons.Tried(empty, empty.bool(), torch.tensor([moves]), torch.tensor([worth]))


def push(added: list[float], lesson: lessons.Tried, scale: float = 0.01) -> np.ndarray:
    """Which way a step against the loss moves what is added to each logit, and how far."""
    z = torch.tensor([added], requires_grad=True)
    lessons.loss(z, lesson, scale).backward()
    assert z.grad is not None
    return -z.grad[0].numpy()


# -- the loss ---------------------------------------------------------------


def test_the_better_move_gains_and_the_worse_ones_lose() -> None:
    moved = push([0.0, 0.0, 0.0], tried([0.2, 0.9, 0.4]))
    assert moved[1] > 0 > moved[2] > moved[0]
    assert moved.sum() == pytest.approx(0, abs=1e-6)


def test_it_ends_where_each_step_of_a_logit_is_worth_the_scale() -> None:
    worth = [0.5, 0.53, 0.1]
    assert np.allclose(push([7 + w / 0.01 for w in worth], tried(worth)), 0, atol=1e-5)
    z = torch.tensor([[7 + w / 0.01 for w in worth]])
    assert float(lessons.loss(z, tried(worth), 0.01)) == pytest.approx(0, abs=1e-6)
    assert float(lessons.loss(z + torch.tensor([[0.0, 0.0, 1.0]]), tried(worth), 0.01)) > 1e-4


def test_a_move_far_down_is_pushed_as_hard_as_any_other() -> None:
    """Its chance is 1e-10. The policy gradient of self-play would be as small."""
    buried = push([0.0, -23.0], tried([0.0, 1.0]))
    assert buried[1] > push([0.0, 0.0], tried([0.0, 1.0]))[1] > 0.4


def test_moves_not_tried_are_left_alone() -> None:
    moved = push([0.0, 5.0, 0.0, 1.0], tried([0.1, 0.6, 7.0], moves=[0, 2, -1]))
    assert moved[1] == moved[3] == 0
    assert moved[2] == pytest.approx(-moved[0]) != 0


def test_two_lessons_teach_what_their_average_does() -> None:
    """The results of one position under two hidden hands: what is learned is what the move is
    worth on average, not that some other move was best in each."""
    added = [1.0, 0.0, -2.0]
    one, other = [0.0, 1.0, 0.3], [0.0, -1.0, 0.3]
    average = [0.0, 0.0, 0.3]
    both = push(added, tried(one)) + push(added, tried(other))
    assert np.allclose(both, 2 * push(added, tried(average)), atol=1e-6)


# -- making them ------------------------------------------------------------


def test_the_moves_tried_are_the_favourites_and_some_others() -> None:
    few, many = maker(tries=(3, 2)), maker(tries=(1000, 0))
    route = many.playouts.route
    for state in positions(40):
        logits = np.random.default_rng(state.turn).normal(size=GAME.num_distinct_actions)
        legal = state.legal_actions()
        every = many._tries(state, logits)
        # All of them: every legal move is there, or the same route with a better liked payment.
        assert set(every) <= set(legal)
        routes = [route[a] for a in every if route[a] is not None]
        assert len(set(routes)) == len(routes)
        for action in set(legal) - set(every):
            twin = next(a for a in every if route[a] == route[action] is not None)
            assert logits[twin] >= logits[action]
        assert every == sorted(every, key=lambda a: -logits[a])
        assert every[0] == max(legal, key=lambda a: logits[a])
        some = few._tries(state, logits)
        assert some[:4] == every[:4]
        assert len(some) == len(set(some)) == min(6, len(every))
        assert set(some) <= set(every)


class Dealt:
    """A position that remembers the lucks it was dealt."""

    def __init__(self, state: ttr_rust.State) -> None:
        self.state = state
        self.deals: list[ttr_rust.State] = []

    def current_player(self) -> int:
        return self.state.current_player()

    def redeal_future(self, luck: ttr_rust.Rng) -> ttr_rust.State:
        self.deals.append(self.state.redeal_future(luck))
        return self.deals[-1]


def test_every_move_of_a_position_gets_the_same_luck(
    net: nets.MLPPolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = maker()
    states = [Dealt(state) for state in positions(20)]
    tries = [dealt.state.legal_actions()[:4] for dealt in states]
    played: list[ttr_rust.State] = []

    def over(_: object, games: list[ttr_rust.State]) -> Ends:
        """Notes what there was to play on, and plays nothing."""
        played.extend(games)
        return Ends(np.zeros(len(games)), np.zeros(len(games)), 0)

    monkeypatch.setattr(source.playouts, "finish", over)
    source._play_on(net, cast("list[ttr_rust.State]", states), tries)
    games = iter(played)
    for dealt, moves in zip(states, tries, strict=True):
        (deal,) = dealt.deals
        for move in moves:
            game = deal.clone()
            game.step(move)
            assert next(games).serialize() == game.serialize()
    assert next(games, None) is None


def test_worth_is_to_the_side_that_moves(net: nets.MLPPolicy) -> None:
    """A game's last move: what it is worth is the mover's own result, whichever seat it has."""
    source, rng, movers = maker(), np.random.default_rng(5), set()
    for seed in range(12):
        after = GAME.new_initial_state(seed)
        while not after.is_terminal():
            before, action = after.clone(), int(rng.choice(after.legal_actions()))
            after.step(action)
        seat, scores = before.current_player(), after.final_scores()
        result = (after.returns()[seat] + 1) / 2 + 0.005 * (scores[seat] - scores[1 - seat])
        assert source._play_on(net, [before], [[action]])[0] == pytest.approx([result])
        movers.add(seat)
    assert movers == {0, 1}


def test_lessons_come_from_late_positions_and_the_newest_are_kept(net: nets.MLPPolicy) -> None:
    source = maker(trains=12, store=50, tries=(2, 1))
    env = ttr_rust.VecEnv.from_states(GAME, positions(400))
    source.make(net, env, 40)
    assert len(source) == source.made == 40
    assert all(min(state.trains) <= 12 for state in source.states)
    first = list(source.states)
    source.make(net, env, 40)
    assert (len(source), source.made) == (50, 80)
    assert source.states[30:40] == first[30:40]
    assert not set(map(id, source.states[:30])) & set(map(id, first[:30]))
    for state, moves in zip(source.states, source.moves, strict=True):
        assert set(moves[moves >= 0]) <= set(state.legal_actions())
        assert (moves >= 0).sum() >= 2


@pytest.mark.usefixtures("few_are_enough")
def test_nobody_learns_from_a_few(net: nets.MLPPolicy) -> None:
    source = maker()
    env = ttr_rust.VecEnv.from_states(GAME, positions(8))
    source.make(net, env, 7)
    assert source.draw(net, 20) is None
    source.make(net, env, 1)
    drawn = source.draw(net, 20)
    assert drawn is not None and len(drawn.obs) == len(drawn.worth) == 20
    noted = torch.cat([torch.from_numpy(source.moves[:8]), torch.from_numpy(source.worth[:8])], 1)
    for row in torch.cat([drawn.moves, drawn.worth], 1):
        assert (noted == row).all(1).any(), "a lesson as it was noted down"
    work = source.metrics()
    assert work["lessons/positions"] == 8 < work["lessons/decisions"]
    assert source.metrics()["lessons/positions"] == 0, "counted since it was last asked"


# -- in training ------------------------------------------------------------


def config(**changes: Any) -> TrainConfig:
    return TrainConfig(
        name="lessons",
        map="mini",
        device="cpu",
        n_envs=16,
        horizon=8,
        minibatches=2,
        hidden=(32,),
        opponents="league",
        league_self=1.0,
        league_past=0.0,
        average=0.9,
        steps=256,
        eval_every=0,
        lessons=8,
        lesson_rows=16,
        route_scorer=8,
        **changes,
    )


@pytest.mark.usefixtures("few_are_enough")
def test_training_with_lessons(tmp_path: Path) -> None:
    cfg = config()
    path = train(cfg, root=tmp_path)
    updates = read_metrics(path, "update")
    assert all(0 < row["lessons/positions"] <= 8 for row in updates)
    assert all(row["lessons/decisions"] > 0 for row in updates)
    assert any(row["train/lesson_loss"] != 0 for row in updates)
    assert all("time/us_lessons" in row for row in updates)
    # And on from there, in steps of the size that it is given now.
    resumed = Trainer(replace(cfg, steps=384, lesson_lr=0.01), Run.open(path), resume=True)
    resumed.train()
    resumed.run.close()
    assert read_metrics(path, "update")[-1]["step"] >= 384
    assert resumed.learner.lesson_optim is not None
    assert resumed.learner.lesson_optim.param_groups[0]["lr"] == 0.01


@pytest.mark.usefixtures("few_are_enough")
def test_lessons_teach_the_scorer_alone_and_nothing_else_does(tmp_path: Path) -> None:
    """A step on lessons once went through the whole network, and 200 of them wrecked it."""
    cfg = config()
    trainer = Trainer(cfg, Run.create("lessons", {}, {}, root=tmp_path))
    source = trainer.lessons
    assert source is not None

    def weights() -> dict[str, torch.Tensor]:
        return {name: w.clone() for name, w in trainer.net.state_dict().items()}

    def moved(before: dict[str, torch.Tensor]) -> set[bool]:
        """Whether the scorer's weights are among those that changed, and whether others are."""
        now = trainer.net.state_dict()
        return {name.startswith("routes.") for name, w in before.items() if (now[name] != w).any()}

    source.make(trainer.net, ttr_rust.VecEnv.from_states(GAME, positions(64)), 64)
    for _ in range(3):  # The first only moves its last layer, which starts at zero.
        before = weights()
        trainer.learner._teach_scorer(source)
        assert moved(before) == {True}
    assert trainer.net.routes is not None
    for w in trainer.net.routes.parameters():
        w.grad = torch.full_like(w, 1e9)
    before = weights()
    trainer.collector.collect(trainer.net, trainer.rollout, None)
    stats = trainer.learner.update(trainer.rollout, 0, trainer.rng)
    assert moved(before) == {False}
    # Nor does what a lesson leaves behind count when the others' steps are clipped.
    assert 0 < stats["train/grad_norm"] < 1e6


@pytest.mark.parametrize("without", ["route_scorer=0", "kl_coef=0.1"])
def test_lessons_need_a_scorer_to_teach_and_nobody_who_undoes_it(
    tmp_path: Path, without: str
) -> None:
    cfg = config().with_overrides([without])
    with pytest.raises(ValueError, match=without.partition("=")[0]):
        Trainer(cfg, Run.create("lessons", {}, {}, root=tmp_path))
