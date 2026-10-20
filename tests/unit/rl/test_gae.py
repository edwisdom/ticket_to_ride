"""Per-seat GAE (`ppo.advantages`) against a reference written the slow, obvious way.

Two environments over six steps. Env 0 is self-play: both seats are learner seats, they
alternate, a game ends after step 3 and the next one is cut by the rollout's end. Env 1 has
one learner seat against a frozen opponent whose turns are not the learner's decisions;
its game ends after step 4.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl.ppo import advantages  # noqa: E402 -- after the torch skip

if TYPE_CHECKING:
    from ticket_to_ride.rl.ppo import Rollout

LAM = 0.9


def scenario() -> SimpleNamespace:
    t, n = 6, 2
    rng = np.random.default_rng(3)
    valid = np.array(
        [[1, 1], [1, 0], [1, 1], [1, 1], [1, 0], [1, 1]], dtype=bool
    )  # env 1's opponent moves at steps 1 and 4
    seat = np.array([[0, 0], [1, 1], [0, 0], [1, 0], [1, 1], [0, 0]])
    done = np.zeros((t, n), dtype=bool)
    done[3, 0] = done[4, 1] = True
    ret = np.zeros((t, n, 2), dtype=np.float32)
    marg = np.zeros((t, n, 2), dtype=np.float32)
    ret[3, 0] = [1.0, -1.0]
    marg[3, 0] = [0.4, -0.4]
    ret[4, 1] = [-1.0, 1.0]
    marg[4, 1] = [-0.2, 0.2]
    return SimpleNamespace(
        value=torch.tensor(rng.uniform(-1, 1, (t, n)), dtype=torch.float32),
        vmargin=torch.tensor(rng.uniform(-1, 1, (t, n)), dtype=torch.float32),
        valid=valid,
        seat=seat,
        done=done,
        ret=ret,
        marg=marg,
        boot=np.array([[0.3, -0.3], [0.1, -0.1]], dtype=np.float32),
        boot_margin=np.array([[0.05, -0.05], [0.2, -0.2]], dtype=np.float32),
        phi=None,
        boot_phi=np.zeros((n, 2), dtype=np.float32),
        phi_end=np.zeros((t, n, 2), dtype=np.float32),
    )


def reference(
    r: SimpleNamespace, values: np.ndarray, rewards: np.ndarray, boot: np.ndarray
) -> np.ndarray:
    """Each (env, seat) trajectory on its own: its decisions in order, reward on the last
    decision of a finished game, bootstrapped where the rollout cut it."""
    t_max, n = values.shape
    adv = np.zeros_like(values)
    for e in range(n):
        for s in (0, 1):
            game: list[int] = []
            for t in range(t_max):
                if r.valid[t, e] and r.seat[t, e] == s:
                    game.append(t)
                if r.done[t, e]:
                    _settle(adv, values, game, e, reward=rewards[t, e, s], tail=0.0)
                    game = []
            _settle(adv, values, game, e, reward=0.0, tail=boot[e, s])
    return adv


def _settle(
    adv: np.ndarray, values: np.ndarray, game: list[int], e: int, *, reward: float, tail: float
) -> None:
    following, running = tail, 0.0
    for i, t in enumerate(reversed(game)):
        r = reward if i == 0 else 0.0
        delta = r + following - values[t, e]
        running = delta + LAM * running
        adv[t, e] = running
        following = values[t, e]


def test_per_seat_gae_matches_the_reference() -> None:
    r = scenario()
    adv, ret, madv, mret = advantages(cast("Rollout", r), LAM)
    values, vmargins = r.value.numpy(), r.vmargin.numpy()
    want = reference(r, values, r.ret, r.boot)
    want_m = reference(r, vmargins, r.marg, r.boot_margin)
    mask = r.valid
    np.testing.assert_allclose(adv[mask], want[mask], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(madv[mask], want_m[mask], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ret, adv + values, rtol=1e-6)
    np.testing.assert_allclose(mret, madv + vmargins, rtol=1e-6)
    assert not adv[~mask].any(), "an opponent's move got an advantage"


def test_the_terminal_reward_lands_on_each_seats_last_decision() -> None:
    """With lambda 1 and zero values, an advantage is the seat's own final return."""
    r = scenario()
    r.value = torch.zeros_like(r.value)
    r.boot = np.zeros_like(r.boot)
    adv, _, _, _ = advantages(cast("Rollout", r), 1.0)
    assert adv[0, 0] == adv[2, 0] == 1.0  # env 0, seat 0 won its first game
    assert adv[1, 0] == adv[3, 0] == -1.0  # seat 1 lost it
    assert adv[4, 0] == adv[5, 0] == 0.0  # the next game is unfinished, bootstrapped at 0
    assert adv[0, 1] == adv[2, 1] == adv[3, 1] == -1.0  # env 1's learner lost


def test_ticket_shaping_adds_the_change_in_potential_and_telescopes() -> None:
    """With lambda 1 and zero values the shaped advantage of a decision is its return plus
    the potential still to change: `R - Φ(here)` in a finished game (the terminal potential
    is 0), `Φ(cut) - Φ(here)` where the rollout cut the game."""
    r = scenario()
    r.value = torch.zeros_like(r.value)
    r.boot = np.zeros_like(r.boot)
    r.phi = torch.tensor(np.random.default_rng(8).uniform(-0.5, 0.5, (6, 2)), dtype=torch.float32)
    r.boot_phi = np.array([[0.2, -0.1], [0.05, 0.3]], dtype=np.float32)
    adv, _, madv, _ = advantages(cast("Rollout", r), 1.0)
    phi = r.phi.numpy()
    assert adv[0, 0] == pytest.approx(1.0 - phi[0, 0])  # seat 0 of env 0 won
    assert adv[1, 0] == pytest.approx(-1.0 - phi[1, 0])  # seat 1 lost
    assert adv[4, 0] == pytest.approx(r.boot_phi[0, 1] - phi[4, 0])  # cut, seat 1
    assert adv[5, 0] == pytest.approx(r.boot_phi[0, 0] - phi[5, 0])  # cut, seat 0
    assert adv[3, 1] == pytest.approx(-1.0 - phi[3, 1])
    unshaped = scenario()
    unshaped.value = r.value
    unshaped.boot = r.boot
    np.testing.assert_allclose(madv, advantages(cast("Rollout", unshaped), 1.0)[2])


def test_a_ticket_bonus_keeps_the_final_potential_in_the_return() -> None:
    """With `ticket_bonus` the potential ends at the scaled ticket points, so a finished
    game's advantage (lambda 1, zero values) is `R + Φ_end - Φ(here)`."""
    r = scenario()
    r.value = torch.zeros_like(r.value)
    r.boot = np.zeros_like(r.boot)
    r.phi = torch.zeros((6, 2), dtype=torch.float32)
    r.phi_end[3, 0] = [0.3, -0.2]
    r.phi_end[4, 1] = [-0.1, 0.4]
    adv, _, _, _ = advantages(cast("Rollout", r), 1.0)
    assert adv[0, 0] == pytest.approx(1.0 + 0.3)
    assert adv[1, 0] == pytest.approx(-1.0 - 0.2)
    assert adv[3, 1] == pytest.approx(-1.0 - 0.1)
