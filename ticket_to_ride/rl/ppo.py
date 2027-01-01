"""PPO on Ticket to Ride (Phase 6.0): masked categorical policy, per-seat GAE, one process.

`ttr train` runs it (`cli/cmd_train.py`).

The loop (PLAN.md §7.1, §9): every step, Rust observes every environment and Python runs
the learner's network once over the batch; scripted opponents move inside Rust between
steps, frozen opponents are run by their own networks on their rows, and self-play games
put the learner in both seats. A rollout is `horizon` steps of `n_envs` environments; only
the learner's decisions are kept.

**Per-seat GAE.** A seat's trajectory is its own decisions, in order: the moves made in
between (by a heuristic, a frozen network, or the learner in the other seat) are part of
the environment as that seat sees it. Rewards are terminal -- the seat's return, and for
the `V_margin` head `tanh(margin / margin_scale)` -- and land on the seat's last decision
of the game. A trajectory cut by the end of the rollout is bootstrapped from the value of
the current position, negated when the other seat is to move (two seats, zero-sum).
`gamma` is 1 (PLAN.md §6.3).

**A value that sees both hands.** With `critic`, the values behind those advantages also read
the opponent's cards and tickets (`nets.Critic`), in training only. The policy network's own
value heads go on learning from what its seat sees; they are what a finished agent reports.

**Hands it would not pick.** With `random_opening_keeps` and `forced_ticket_draws` the
environment now and then chooses a learner's tickets for it, so that it learns to play hands it
would never choose, and then that they can be worth choosing. Those choices are not trained on
as the learner's own; how it plays them is.

**A guess at the other side's tickets.** With `guess_coef` the network also says which tickets
the other side holds (`MLPPolicy.guess`), and learns it from the ones really held. Nothing that
plays reads it.

**Lessons.** With `lessons`, a small part of the network that rates every route by the same rule
(`nets.RouteScorer`) learns from what many different moves led to in some of the positions
reached, most of which self-play would never have made (`rl/lessons.py`). It learns from nothing
else, and nothing else learns from them.

**What plays is an average.** With `average`, the weights that are evaluated, saved as `model`
and later played are a running average of the learner's, which itself never stops moving.

Everything written goes through `tracking.Run`: `metrics.jsonl` is the record and
TensorBoard a view of it.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import ttr_rust

from ticket_to_ride.config.device import resolve_device
from ticket_to_ride.eval import ladder, panel
from ticket_to_ride.eval.lockstep import Player
from ticket_to_ride.rl import checkpoint, nets
from ticket_to_ride.rl.agent import GreedyPolicy
from ticket_to_ride.rl.encode import (
    KINDS,
    OPENING_HANDS,
    PHASES,
    Contract,
    action_kinds,
    before_claims,
    contract,
    field_offset,
    hidden_tickets,
    opening_keeps,
    phase_slice,
    reading,
    route_inputs,
    ticket_fields,
    width,
)
from ticket_to_ride.rl.league import LEARNER, SCRIPTED, League
from ticket_to_ride.rl.lessons import TRAINS, Lessons
from ticket_to_ride.rl.lessons import loss as lesson_loss
from ticket_to_ride.rl.shaping import TicketPotential
from ticket_to_ride.tracking import Run

#: The phase index of a turn's main choice, where the action-type mix is read.
MAIN = PHASES.index("main")

#: The phases in which a seat chooses which tickets to keep: of the opening deal, and of a draw.
OPENING, KEEP = PHASES.index("initial_keep"), PHASES.index("keep")

#: Training game seeds start at a multiple of this, clear of the evaluation decks.
TRAIN_SEEDS = 10_000_000_000


@dataclass
class TrainConfig:
    name: str = "ppo"
    map: str = "usa"
    seed: int = 0
    device: str = "auto"
    #: Stop after this many learner steps, minutes, or evaluations without a new best
    #: rating (0: no limit). Whichever comes first.
    steps: int = 0
    minutes: float = 0.0
    patience: int = 0
    #: Start from these weights (a checkpoint), the critic's too if it has one; the optimizers
    #: start fresh. The run trains that network, reading the inputs it reads, also when this
    #: build observes more.
    init: str = ""
    # -- environments
    n_envs: int = 512
    horizon: int = 64
    # -- network
    hidden: tuple[int, ...] = (512, 512)
    #: The width of a small network, the same for every route, that reads what claiming a route
    #: would change and corrects how much the policy likes it (`nets.RouteScorer`). A network that
    #: starts from a checkpoint can gain one, and plays as before until it learns. 0: none, or the
    #: checkpoint's if that has one.
    route_scorer: int = 0
    # -- PPO
    lr: float = 3e-4
    lr_final: float = 3e-4
    entropy: float = 0.01
    entropy_final: float = 0.01
    #: Fade `lr` (a cosine) and `entropy` (equal ratios in equal time) to their finals over this
    #: many steps, or this many minutes: whichever is further along. 0: off.
    anneal_steps: int = 0
    anneal_minutes: float = 0.0
    epochs: int = 2
    minibatches: int = 4
    clip: float = 0.2
    value_coef: float = 0.5
    #: Weight of the `V_margin` auxiliary loss (PLAN.md §6.3), relative to the policy loss.
    margin_coef: float = 0.3
    margin_scale: float = 40.0
    #: How far what follows a decision counts in judging it: 0 asks only what the values say
    #: right after it, 1 only how the game ended.
    gae_lambda: float = 0.95
    #: The same for the policy alone; what the values learn stays with `gae_lambda`. Lower means
    #: less luck in the judgement and more trust in the values. It also makes the bonus for
    #: variety count for less, so raise `entropy` with it (docs/WORKLOG.md, 2027-01-01).
    #: -1: as `gae_lambda`.
    policy_lambda: float = -1.0
    max_grad_norm: float = 1.0
    #: Hidden layers of the value that also sees the opponent's cards and tickets
    #: (`nets.Critic`), its own learning rate, and how many steps it learns alone before the
    #: policy moves. Empty: advantages come from the network's own value head.
    critic: tuple[int, ...] = ()
    critic_lr: float = 3e-4
    critic_warmup: int = 0
    #: The share the averaged weights keep at each update: 0.998 averages over about 500
    #: updates. 0: no averaging, the learner's weights are what plays.
    average: float = 0.0
    #: Regularization toward a "magnet" policy, a frozen copy of the learner refreshed
    #: every `magnet_every` steps: `kl_coef * KL(pi || magnet)` joins the loss (magnetic
    #: mirror descent, Sokota et al. 2022; R-NaD's reference policy, Perolat et al. 2022).
    #: It damps self-play's cycling and entropy collapse. 0: off.
    kl_coef: float = 0.0
    magnet_every: int = 20_000_000
    #: An entropy floor: when positive, the entropy coefficient adapts each update (in log
    #: space, `entropy_lr` per nat of shortfall, within `entropy_bounds`) to hold mean
    #: policy entropy near this many nats. 0: the fixed or annealed `entropy`.
    entropy_target: float = 0.0
    entropy_lr: float = 0.5
    entropy_bounds: tuple[float, ...] = (1e-3, 0.1)
    #: Potential-based shaping on ticket progress, return units per point of estimated
    #: ticket settlement (rl/shaping.py; PLAN.md §6.3 scheme B). 0: off.
    ticket_shaping: float = 0.0
    #: Forced exploration of ticket draws (PLAN.md §11's fix for "never draws extra
    #: tickets"): with this probability, a learner's main-turn decision with at most
    #: `forced_draw_trains` trains left becomes a ticket draw the environment makes for it.
    #: The draw is not trained on as the learner's choice; the keep that follows is. 0: off.
    forced_ticket_draws: float = 0.0
    forced_draw_trains: int = 20
    #: Random opening hands: with this probability, drawn for each seat by itself, the
    #: environment picks which opening tickets a learner keeps, every legal choice alike, all
    #: three among them. The pick is not trained on as the learner's choice; how the learner
    #: plays the hand is. 0: off.
    random_opening_keeps: float = 0.0
    #: The entropy bonus where tickets are chosen, at the opening and after a draw, as a multiple
    #: of the bonus everywhere else. Above 1 it keeps the learner trying hands it rates a little
    #: lower, which it would otherwise stop learning about. 1: the same as everywhere.
    ticket_entropy: float = 1.0
    #: Weight of the guess at the other side's tickets, relative to the policy loss: the
    #: cross-entropy of "does it hold this one?", averaged over the tickets of the board. The
    #: network gains an output for it. 0: no guess, and no such output.
    guess_coef: float = 0.0
    #: Lessons (`rl/lessons.py`): after every rollout, up to this many of the positions its games
    #: are in by then are played on to the end with many different moves, and the route scorer
    #: learns from how each of them did. 0: off, and a scorer stays as it was.
    lessons: int = 0
    #: What a step of 1 in a logit says a move is worth, in wins (`lessons.loss`). With half of it
    #: the scorer comes to add twice as much.
    lesson_scale: float = 0.005
    #: After every rollout the scorer takes one step, of its own size, on this many of the newest
    #: lessons. So `lesson_rows / lessons` is how often it learns from each.
    #: Change it only after comparing a gradient with the processor's: at 328 or 700, PyTorch 2.13
    #: gets it wrong on Apple's graphics chips, without a word (docs/WORKLOG.md, 2027-01-01).
    lesson_rows: int = 512
    lesson_lr: float = 1e-3
    #: Count ticket points in the return: the potential ends at `ticket_shaping` x the
    #: final ticket points instead of 0, so the objective becomes win + that bonus. Not
    #: win-optimal by design -- it trains a ticket-playing style specialist for the league.
    #: Scripted opponents only (the bootstrap's zero-sum negation no longer holds).
    ticket_bonus: bool = False
    # -- opponents (rl/league.py)
    opponents: str = "scripted"
    tiers: tuple[str, ...] = ("h1", "h2", "h3", "h4", "h5", "h6")
    tier_floor: float = 0.01
    score_ema: float = 0.005
    league_self: float = 0.5
    league_past: float = 0.35
    pool_size: int = 30
    active_opponents: int = 4
    snapshot_every: int = 10_000_000
    refresh_every: int = 10
    #: Permanent league members (checkpoints): exploiters, style specialists, earlier
    #: champions. Drawn with the past snapshots by PFSP; never evicted.
    population: tuple[str, ...] = ()
    #: How frozen opponents choose: `sample`, or `greedy`. Empty: greedy for the
    #: exploitability probe (the target as it is deployed), sampling for league members.
    frozen_mode: str = ""
    # -- evaluation (eval/panel.py)
    eval_every: int = 5_000_000
    eval_blocks: int = 256
    eval_panel: tuple[str, ...] = ("h3", "h5", "h6")
    eval_seed_root: int = 1_000_000_000
    panel_blocks: int = 2000
    #: Checkpoints every evaluation also plays head to head (both greedy). The probe's
    #: target and the league's `init` are added automatically.
    eval_against: tuple[str, ...] = ()
    #: The folder of the rating ladder's networks (`eval/ladder.py`), USA only. With it every
    #: evaluation also gives `eval/rating`, the main rating, which then picks `best.pt`.
    #: Empty: the panel's rating does, as on other maps.
    ladder: str = ""
    # -- checkpoints
    checkpoint_minutes: float = 15.0

    @property
    def sees_hidden(self) -> bool:
        """Whether training reads the other side's cards and tickets: for the critic, or as
        what the guess at tickets should have been."""
        return bool(self.critic) or self.guess_coef > 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name: f for f in fields(cls)}
        unknown = set(data) - set(known)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        out: dict[str, Any] = {}
        for key, value in data.items():
            default = known[key].default
            out[key] = tuple(value) if isinstance(default, tuple) else value
        return cls(**out)

    def with_overrides(self, pairs: list[str]) -> TrainConfig:
        """`key=value` overrides, parsed by each field's type."""
        data = asdict(self)
        for pair in pairs:
            key, sep, text = pair.partition("=")
            if not sep or key not in data:
                raise ValueError(f"bad override {pair!r}: write key=value for a config key")
            current = data[key]
            if isinstance(current, tuple):
                kind = int if key == "critic" else type(current[0]) if current else str
                data[key] = tuple(kind(v) for v in text.split(",") if v)
            elif isinstance(current, bool):
                data[key] = text.lower() in {"1", "true", "yes"}
            else:
                data[key] = type(current)(text)
        return TrainConfig.from_dict(data)


@dataclass
class Progress:
    """Counters that survive a resume."""

    steps: int = 0
    updates: int = 0
    games: int = 0
    seconds: float = 0.0
    best_elo: float = -math.inf
    evals_since_best: int = 0
    last_eval_step: int = 0
    last_snapshot_step: int = 0
    last_magnet_step: int = 0
    #: The adaptive entropy coefficient, when `entropy_target` is set (0: not yet set).
    entropy_coef: float = 0.0
    rating: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------


class Games:
    """Finished games' statistics, accumulated between updates, per opponent label."""

    #: Columns of one row: one learner seat's game.
    COLUMNS = (
        "score",
        "win",
        "margin",
        "tickets_kept",
        "tickets_made",
        "tickets_failed",
        "ticket_draws",
        "ticket_points",
        "points_per_train",
        "longest",
        "trains_left",
        "turns",
    )

    def __init__(self) -> None:
        self.labels: list[str] = []
        self.rows: list[np.ndarray] = []
        #: How many opening tickets the environment picked for the seat; 0 if it chose itself.
        self.picked: list[np.ndarray] = []

    def add(self, labels: list[str], rows: np.ndarray, picked: np.ndarray) -> None:
        self.labels.extend(labels)
        self.rows.append(rows)
        self.picked.append(picked)

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if not self.labels:
            return out
        table = np.concatenate(self.rows)
        labels = np.array(self.labels)
        out["games/count"] = float(len(table))
        for i, name in enumerate(self.COLUMNS):
            out[f"games/{name}"] = float(table[:, i].mean())
        for label in sorted(set(self.labels)):
            part = table[labels == label]
            out[f"games/vs_{label}/count"] = float(len(part))
            out[f"games/vs_{label}/score"] = float(part[:, 0].mean())
            out[f"games/vs_{label}/win"] = float(part[:, 1].mean())
            out[f"games/vs_{label}/margin"] = float(part[:, 2].mean())
        picked = np.concatenate(self.picked)
        for size, name in ((2, "two"), (3, "three")):
            part = table[picked == size]
            if len(part):
                out[f"games/picked_{name}/count"] = float(len(part))
                out[f"games/picked_{name}/score"] = float(part[:, 0].mean())
                out[f"games/picked_{name}/tickets_kept"] = float(part[:, 3].mean())
                out[f"games/picked_{name}/tickets_made"] = float(part[:, 4].mean())
        return out


class Rollout:
    """`horizon` steps of every environment, the learner's decisions marked `valid`, and the
    first `width` numbers of what it saw."""

    def __init__(self, cfg: TrainConfig, env: ttr_rust.VecEnv, width: int, device: str) -> None:
        t, n = cfg.horizon, cfg.n_envs
        n_actions = env.n_actions
        self.obs = torch.zeros((t, n, width), device=device)
        self.mask = torch.zeros((t, n, n_actions), dtype=torch.bool, device=device)
        self.act = torch.zeros((t, n), dtype=torch.long, device=device)
        self.logp = torch.zeros((t, n), device=device)
        self.value = torch.zeros((t, n), device=device)
        self.vmargin = torch.zeros((t, n), device=device)
        #: What the acting seat could not see (`VecEnv.observe_hidden`), for the critic and the
        #: guess at tickets.
        self.hidden: torch.Tensor | None = None
        if cfg.sees_hidden:
            self.hidden = torch.zeros((t, n, env.hidden_size), device=device)
        self.valid = np.zeros((t, n), dtype=bool)
        self.seat = np.zeros((t, n), dtype=np.int64)
        self.done = np.zeros((t, n), dtype=bool)
        #: At a step where a game ended, each seat's return and margin target.
        self.ret = np.zeros((t, n, 2), dtype=np.float32)
        self.marg = np.zeros((t, n, 2), dtype=np.float32)
        #: Bootstrap values per (env, seat) for trajectories the rollout cut.
        self.boot = np.zeros((n, 2), dtype=np.float32)
        self.boot_margin = np.zeros((n, 2), dtype=np.float32)
        #: With ticket shaping: the acting seat's potential at each decision, and each
        #: seat's where the rollout cut it. `None` without.
        self.phi: torch.Tensor | None = None
        self.boot_phi = np.zeros((n, 2), dtype=np.float32)
        #: The potential each seat ends a game at: 0, or with `ticket_bonus` its ticket
        #: points scaled.
        self.phi_end = np.zeros((t, n, 2), dtype=np.float32)
        if cfg.ticket_shaping:
            self.phi = torch.zeros((t, n), device=device)


class Collector:
    """Steps the environments and fills rollouts."""

    def __init__(
        self,
        cfg: TrainConfig,
        env: ttr_rust.VecEnv,
        league: League,
        width: int,
        device: str,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.league = league
        self.device = device
        n = cfg.n_envs
        self.rows = np.arange(n)
        self.obs = np.zeros((n, width), dtype=np.float32)
        self.mask = np.zeros((n, env.n_actions), dtype=np.uint8)
        self.seat_obs = np.zeros((n, width), dtype=np.float32)
        self.hidden = np.zeros((n, env.hidden_size), dtype=np.float32)
        self.observed = False
        #: Per env, per seat: `LEARNER`, `SCRIPTED`, or a frozen pool id.
        self.roles = np.zeros((n, 2), dtype=np.int64)
        self.labels = [""] * n
        self.ticket_draws = np.zeros((n, 2), dtype=np.int64)
        self.kinds = action_kinds(cfg.map)
        self.draw_tickets = KINDS.index("draw_tickets")
        self.draw_tickets_action = int(np.flatnonzero(self.kinds == self.draw_tickets)[0])
        self.keep_three = opening_keeps(cfg.map)[2]
        self.my_trains = field_offset(cfg.map, "clock", "my_trains")
        self.at_opening = phase_slice(cfg.map).start + OPENING
        self.forced_draws = 0
        #: How many opening tickets the environment picked for each seat of the games under way.
        self.picked = np.zeros((n, 2), dtype=np.int64)
        self.picks = 0
        self.rng = np.random.default_rng(cfg.seed + 2)
        self.trains = int(ttr_rust.board_summary(cfg.map)["trains_per_player"])
        self.potential = (
            TicketPotential(cfg.map, cfg.ticket_shaping) if cfg.ticket_shaping else None
        )
        self.games = Games()
        self.finished = 0
        self.mask_violations = 0
        self.timing = dict.fromkeys(("env", "network", "bookkeeping"), 0.0)
        for e in range(n):
            self._assign(e)

    def _assign(self, e: int) -> None:
        label, role = self.league.draw()
        seat = int(self.league.rng.integers(2))
        roles = [LEARNER, LEARNER]
        if role != LEARNER:
            roles[1 - seat] = role
        self.roles[e] = roles
        self.labels[e] = label
        names = [label if r == SCRIPTED else "learner" for r in roles]
        self.env.assign(e, names)
        self.observed = False

    def _frozen(self, logits: torch.Tensor) -> torch.Tensor:
        greedy = self.cfg.frozen_mode == "greedy" or (
            not self.cfg.frozen_mode and self.cfg.opponents.startswith("frozen:")
        )
        return logits.argmax(-1) if greedy else nets.sample(logits)

    @torch.no_grad()
    def collect(
        self, net: nets.MLPPolicy, rollout: Rollout, critic: nets.Critic | None = None
    ) -> None:
        rollout.done[:] = False
        for t in range(self.cfg.horizon):
            cur, role = self._observe()
            chosen = self._decide(net, critic, rollout, t, role)
            forced = self._force_ticket_draws(role, chosen) | self._pick_openings(role, cur, chosen)
            self._advance(rollout, t, cur, (role == LEARNER) & ~forced, chosen)
        self._bootstrap(net, critic, rollout)

    def _force_ticket_draws(self, role: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        """Late in the game, now and then, the environment draws tickets for the learner:
        `chosen` is rewritten in place, and the rows returned are not its decisions."""
        cfg = self.cfg
        forced = np.zeros(len(role), dtype=bool)
        if cfg.forced_ticket_draws <= 0:
            return forced
        trains = self.obs[:, self.my_trains] * self.trains
        eligible = (
            (role == LEARNER)
            & (self.mask[:, self.draw_tickets_action] == 1)
            & (trains <= cfg.forced_draw_trains + 1e-3)
        )
        forced = eligible & (self.rng.random(len(role)) < cfg.forced_ticket_draws)
        chosen[forced] = self.draw_tickets_action
        self.forced_draws += int(forced.sum())
        return forced

    def _pick_openings(self, role: np.ndarray, cur: np.ndarray, chosen: np.ndarray) -> np.ndarray:
        """At the opening, now and then, the environment picks which tickets a learner keeps,
        every legal choice alike. As with a forced draw, `chosen` is rewritten in place, and the
        rows returned are not the learner's decisions."""
        share = self.cfg.random_opening_keeps
        if share <= 0:
            return np.zeros(len(role), dtype=bool)
        opening = (role == LEARNER) & (self.obs[:, self.at_opening] == 1)
        forced = opening & (self.rng.random(len(role)) < share)
        rows = np.flatnonzero(forced)
        if len(rows):
            luck = 1.0 - self.rng.random((len(rows), self.mask.shape[1]))  # Never 0.
            chosen[rows] = (luck * self.mask[rows]).argmax(1)
            self.picked[rows, cur[rows]] = np.where(chosen[rows] == self.keep_three, 3, 2)
            self.picks += len(rows)
        return forced

    def _observe(self) -> tuple[np.ndarray, np.ndarray]:
        """Every environment's observation and mask; who is to move, and in what role."""
        tick = time.perf_counter()
        if not self.observed:
            self._read()
        self.observed = False
        cur = np.frombuffer(self.env.current_players(), dtype=np.uint8).astype(np.int64)
        self.timing["env"] += time.perf_counter() - tick
        return cur, self.roles[self.rows, cur]

    def _read(self) -> None:
        """The position every environment is in, for whoever is to move."""
        self.env.observe_current(self.obs)
        self.env.legal_masks(self.mask)
        if self.cfg.sees_hidden:
            self.env.observe_hidden(self.hidden)

    def _evaluate(
        self,
        net: nets.MLPPolicy,
        critic: nets.Critic | None,
        obs: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`(logits, value, margin, hidden)`: the values with what the critic adds to them, and
        what the acting seats cannot see, if training reads it."""
        h = net.features(obs)
        logits, value, vmargin = net.heads(h, obs, mask)
        if not self.cfg.sees_hidden:
            return logits, value, vmargin, None
        hidden = torch.from_numpy(self.hidden).to(self.device)
        if critic is not None:
            more, more_margin = critic(h, hidden)
            value, vmargin = value + more, vmargin + more_margin
        return logits, value, vmargin, hidden

    def _decide(
        self,
        net: nets.MLPPolicy,
        critic: nets.Critic | None,
        rollout: Rollout,
        t: int,
        role: np.ndarray,
    ) -> np.ndarray:
        """The learner's network over the whole batch, frozen opponents over their rows."""
        tick = time.perf_counter()
        device = self.device
        obs = torch.from_numpy(self.obs).to(device)
        mask = torch.from_numpy(self.mask).to(device).bool()
        logits, value, vmargin, hidden = self._evaluate(net, critic, obs, mask)
        action = nets.sample(logits)
        logp = torch.log_softmax(logits, -1).gather(1, action[:, None]).squeeze(1)
        frozen = role > 0
        if frozen.any():
            for uid in np.unique(role[frozen]):
                rows = torch.from_numpy(np.flatnonzero(role == uid)).to(device)
                theirs, _, _ = self.league.net(int(uid))(obs[rows], mask[rows])
                action[rows] = self._frozen(theirs)
        rollout.obs[t] = obs
        rollout.mask[t] = mask
        rollout.act[t] = action
        rollout.logp[t] = logp
        rollout.value[t] = value
        rollout.vmargin[t] = vmargin
        if rollout.hidden is not None and hidden is not None:
            rollout.hidden[t] = hidden
        if self.potential is not None and rollout.phi is not None:
            rollout.phi[t] = self.potential(obs)
        chosen = action.cpu().numpy()
        self.timing["network"] += time.perf_counter() - tick
        return chosen

    def _advance(
        self, rollout: Rollout, t: int, cur: np.ndarray, learner: np.ndarray, chosen: np.ndarray
    ) -> None:
        """Step every environment; settle and replace the games that ended. `learner`
        marks the rows that are the learner's own decisions."""
        tick = time.perf_counter()
        rollout.valid[t] = learner
        rollout.seat[t] = cur
        self.mask_violations += int((self.mask[self.rows, chosen] == 0).sum())
        tickets = learner & (self.kinds[chosen] == self.draw_tickets)
        self.ticket_draws[self.rows[tickets], cur[tickets]] += 1
        self.env.step(chosen.tolist())
        flags = np.frombuffer(self.env.terminal_flags(), dtype=np.uint8).astype(bool)
        tock = time.perf_counter()
        self.timing["env"] += tock - tick
        if flags.any():
            rollout.done[t] = flags
            self._finish(t, rollout)
            tick = time.perf_counter()
            self.timing["bookkeeping"] += tick - tock
            self.env.auto_reset()
            self.timing["env"] += time.perf_counter() - tick

    def _bootstrap(self, net: nets.MLPPolicy, critic: nets.Critic | None, rollout: Rollout) -> None:
        """The value of where every trajectory was cut: the acting seat's value, and its
        negation for the other seat (two seats, zero-sum)."""
        tick = time.perf_counter()
        self._read()
        self.observed = True
        cur = np.frombuffer(self.env.current_players(), dtype=np.uint8).astype(np.int64)
        tock = time.perf_counter()
        self.timing["env"] += tock - tick
        _, value, vmargin, _ = self._evaluate(
            net,
            critic,
            torch.from_numpy(self.obs).to(self.device),
            torch.from_numpy(self.mask).to(self.device).bool(),
        )
        v, vm = value.cpu().numpy(), vmargin.cpu().numpy()
        rollout.boot[self.rows, cur] = v
        rollout.boot[self.rows, 1 - cur] = -v
        rollout.boot_margin[self.rows, cur] = vm
        rollout.boot_margin[self.rows, 1 - cur] = -vm
        if self.potential is not None:
            # The value head learns `V - Φ`, so the other seat's shaped value is
            # `-(V'_cur + Φ_cur) - Φ_other`.
            for seat in (0, 1):
                self.env.observe_seat(seat, self.seat_obs)
                rollout.boot_phi[:, seat] = (
                    self.potential(torch.from_numpy(self.seat_obs).to(self.device)).cpu().numpy()
                )
            phi_cur = rollout.boot_phi[self.rows, cur]
            rollout.boot[self.rows, 1 - cur] = -(v + phi_cur) - rollout.boot_phi[self.rows, 1 - cur]
        self.timing["network"] += time.perf_counter() - tock

    def _finish(self, t: int, rollout: Rollout) -> None:
        """Rewards, statistics and fresh opponents for the games that just ended."""
        envs, games, seats = self.env.outcomes()
        if not envs:
            return
        e = np.asarray(envs, dtype=np.int64)
        n = len(e)

        def column(values: bytes | list[int] | list[float]) -> np.ndarray:
            data = list(values) if isinstance(values, bytes) else values
            return np.asarray(data, dtype=np.float64).reshape(n, 2)

        points = column(seats.score)
        rank = column(seats.rank)
        kept, made = column(seats.tickets_kept), column(seats.tickets_made)
        ticket_points, bonus = column(seats.ticket_points), column(seats.longest_bonus)
        trains_left = column(seats.trains_left)
        margin = points - points[:, ::-1]
        rollout.ret[t, e] = column(seats.ret)
        rollout.marg[t, e] = np.tanh(margin / self.cfg.margin_scale)
        if self.cfg.ticket_bonus:
            rollout.phi_end[t, e] = self.cfg.ticket_shaping * ticket_points
        score = np.where(rank < rank[:, ::-1], 1.0, np.where(rank > rank[:, ::-1], 0.0, 0.5))

        roles = self.roles[e]
        g, s = np.nonzero(roles == LEARNER)
        routes = points - ticket_points - bonus
        used = np.maximum(self.trains - trains_left, 1.0)
        rows = np.stack(
            [
                score[g, s],
                (score[g, s] == 1.0).astype(np.float64),
                margin[g, s],
                kept[g, s],
                made[g, s],
                kept[g, s] - made[g, s],
                self.ticket_draws[e[g], s].astype(np.float64),
                ticket_points[g, s],
                routes[g, s] / used[g, s],
                (bonus[g, s] > 0).astype(np.float64),
                trains_left[g, s],
                np.asarray(list(games.turns), dtype=np.float64)[g],
            ],
            axis=1,
        )
        self.games.add([self.labels[i] for i in e[g]], rows, self.picked[e[g], s])
        # The opponent's score estimate, from games with one learner seat (not self-play).
        for i in np.flatnonzero((roles == LEARNER).sum(axis=1) == 1):
            mine = int(np.flatnonzero(roles[i] == LEARNER)[0])
            label = self.labels[e[i]]
            self.league.record(label, int(roles[i, 1 - mine]), float(score[i, mine]))
        self.ticket_draws[e] = 0
        self.picked[e] = 0
        for env_index in e:
            self._assign(int(env_index))
        self.finished += n


# ---------------------------------------------------------------------------
# Advantages and the update
# ---------------------------------------------------------------------------


def advantages(
    rollout: Rollout, lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-seat GAE (gamma 1) for both heads: `(adv, returns, margin_adv, margin_returns)`.

    Walks the rollout backwards keeping, per (env, seat), the value and advantage of that
    seat's *next* decision; a game's end resets them and leaves each seat's reward pending
    until its last decision is reached. With ticket shaping, each decision's reward also
    gains `Φ(next decision) - Φ(this one)`, the next potential being 0 at a game's end
    (rl/shaping.py); the margin head is never shaped.
    """
    values = rollout.value.cpu().numpy()
    vmargins = rollout.vmargin.cpu().numpy()
    phi = None if rollout.phi is None else rollout.phi.cpu().numpy()
    next_phi = rollout.boot_phi.copy()
    t_max, n = values.shape
    adv = np.zeros_like(values)
    madv = np.zeros_like(values)
    next_v = rollout.boot.copy()
    next_m = rollout.boot_margin.copy()
    next_a = np.zeros((n, 2), dtype=np.float32)
    next_ma = np.zeros((n, 2), dtype=np.float32)
    pending = np.zeros((n, 2), dtype=np.float32)
    pending_m = np.zeros((n, 2), dtype=np.float32)
    for t in reversed(range(t_max)):
        ended = rollout.done[t]
        if ended.any():
            next_v[ended] = 0.0
            next_phi[ended] = rollout.phi_end[t, ended]
            next_m[ended] = 0.0
            next_a[ended] = 0.0
            next_ma[ended] = 0.0
            pending[ended] = rollout.ret[t, ended]
            pending_m[ended] = rollout.marg[t, ended]
        e = np.flatnonzero(rollout.valid[t])
        s = rollout.seat[t, e]
        reward, pending[e, s] = pending[e, s], 0.0
        reward_m, pending_m[e, s] = pending_m[e, s], 0.0
        if phi is not None:
            reward = reward + next_phi[e, s] - phi[t, e]
            next_phi[e, s] = phi[t, e]
        delta = reward + next_v[e, s] - values[t, e]
        a = delta + lam * next_a[e, s]
        adv[t, e] = a
        next_v[e, s] = values[t, e]
        next_a[e, s] = a
        delta_m = reward_m + next_m[e, s] - vmargins[t, e]
        am = delta_m + lam * next_ma[e, s]
        madv[t, e] = am
        next_m[e, s] = vmargins[t, e]
        next_ma[e, s] = am
    return adv, adv + values, madv, madv + vmargins


def explained_variance(predicted: np.ndarray, target: np.ndarray) -> float:
    var = float(np.var(target))
    return float("nan") if var == 0 else 1.0 - float(np.var(target - predicted)) / var


class Learner:
    """The network, its optimizer, and one PPO update per rollout. The critic, when there is
    one, has an optimizer of its own: its gradients never mix with the policy network's."""

    def __init__(
        self,
        cfg: TrainConfig,
        net: nets.MLPPolicy,
        device: str,
        critic: nets.Critic | None = None,
    ) -> None:
        fades = cfg.anneal_steps > 0 or cfg.anneal_minutes > 0
        if fades and cfg.entropy != cfg.entropy_final and min(cfg.entropy, cfg.entropy_final) <= 0:
            raise ValueError("entropy fades by equal ratios, so neither end of it can be 0")
        self.cfg = cfg
        self.net = net
        self.device = device
        routes = [] if net.routes is None else list(net.routes.parameters())
        own = {id(p) for p in routes}
        rest = [p for p in net.parameters() if id(p) not in own]
        self.optim = torch.optim.Adam(rest, lr=cfg.lr, eps=1e-5)
        #: For the route scorer, which learns from lessons alone.
        self.lesson_optim = torch.optim.Adam(routes, lr=cfg.lesson_lr, eps=1e-5) if routes else None
        self.critic = critic
        self.critic_optim = (
            None
            if critic is None
            else torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr, eps=1e-5)
        )
        kinds = torch.from_numpy(action_kinds(cfg.map)).to(device)
        self.kind_onehot = torch.nn.functional.one_hot(kinds, len(KINDS)).float()
        self.phases = phase_slice(cfg.map)
        self.held = hidden_tickets(cfg.map)
        pairs, worth, three = opening_keeps(cfg.map)
        self.pairs, self.pair_worth = (torch.tensor(x, device=device) for x in (pairs, worth))
        self.three = three
        self.entropy_coef = cfg.entropy
        self.magnet: nets.MLPPolicy | None = None
        if cfg.kl_coef > 0:
            self.refresh_magnet()

    def refresh_magnet(self) -> None:
        """The learner as it is now becomes the policy the KL term pulls toward."""
        self.magnet = copy.deepcopy(self.net).eval()
        for p in self.magnet.parameters():
            p.requires_grad_(False)

    def schedule(self, steps: int, minutes: float = 0.0) -> tuple[float, float]:
        """`(lr, entropy coefficient)` after `steps` and `minutes`. The learning rate falls by a
        cosine. The entropy coefficient falls by equal ratios in equal time, so it spends as
        long going from 0.2 to 0.1 as from 0.02 to 0.01: a cosine rushes through the small
        values, where the play gets strong (docs/WORKLOG.md, 2026-12-30)."""
        cfg = self.cfg
        frac = min(
            max(
                steps / cfg.anneal_steps if cfg.anneal_steps > 0 else 0.0,
                minutes / cfg.anneal_minutes if cfg.anneal_minutes > 0 else 0.0,
            ),
            1.0,
        )
        w = 0.5 * (1.0 + math.cos(math.pi * frac))
        entropy = cfg.entropy
        if frac > 0 and entropy != cfg.entropy_final:
            entropy *= (cfg.entropy_final / cfg.entropy) ** frac
        return cfg.lr_final + (cfg.lr - cfg.lr_final) * w, entropy

    def update(
        self,
        rollout: Rollout,
        steps: int,
        rng: np.random.Generator,
        minutes: float = 0.0,
        lessons: Lessons | None = None,
    ) -> dict[str, float]:
        """`epochs` passes of `minibatches` shuffled slices of the learner's decisions, and then
        one step on some `lessons`. During the critic's warm-up only the critic learns."""
        cfg = self.cfg
        lr, ent_coef = self.schedule(steps, minutes)
        warming = self.critic is not None and steps < cfg.critic_warmup
        if cfg.entropy_target > 0:
            ent_coef = self.entropy_coef
        for optim, rate in (
            (self.optim, lr),
            # These don't change, but a resume restores the old ones with the optimizers.
            (self.critic_optim, cfg.critic_lr),
            (self.lesson_optim, cfg.lesson_lr),
        ):
            for group in optim.param_groups if optim is not None else ():
                group["lr"] = rate
        batch, stats = self._batch(rollout)
        stats |= {"train/lr": lr, "train/entropy_coef": ent_coef}
        m = len(batch.rows)
        size = max(1, m // cfg.minibatches)
        diag = Diagnostics(self.device)
        for epoch in range(cfg.epochs):
            order = torch.from_numpy(rng.permutation(m)).to(self.device)
            for start in range(0, size * cfg.minibatches, size):
                sel = order[start : start + size]
                self._minibatch(batch, sel, ent_coef, diag, epoch == 0, warming=warming)
        stats |= diag.summary()
        if lessons is not None and not warming:
            stats["train/lesson_loss"] = self._teach_scorer(lessons)
        if cfg.entropy_target > 0:
            low, high = cfg.entropy_bounds
            shortfall = cfg.entropy_target - stats["train/entropy"]
            self.entropy_coef = float(
                np.clip(ent_coef * math.exp(cfg.entropy_lr * shortfall), low, high)
            )
        taken = np.bincount(batch.kinds_taken, minlength=len(KINDS))
        for i, kind in enumerate(KINDS):
            stats[f"actions/{kind}"] = float(taken[i] / max(m, 1))
        return stats

    def _batch(self, rollout: Rollout) -> tuple[Batch, dict[str, float]]:
        """The learner's decisions with their advantages and targets, on the device."""
        adv, ret, _, mret = advantages(rollout, self.cfg.gae_lambda)
        if self.cfg.policy_lambda >= 0:
            adv = advantages(rollout, self.cfg.policy_lambda)[0]
        valid = np.flatnonzero(rollout.valid.reshape(-1))
        values = rollout.value.cpu().numpy().reshape(-1)[valid]
        vmargins = rollout.vmargin.cpu().numpy().reshape(-1)[valid]
        acts = rollout.act.view(-1).cpu().numpy()[valid]
        stats = {
            "train/explained_variance": explained_variance(values, ret.reshape(-1)[valid]),
            "train/explained_variance_margin": explained_variance(
                vmargins, mret.reshape(-1)[valid]
            ),
            "train/value_mean": float(values.mean()),
            "train/samples": float(len(valid)),
        }
        device = self.device
        idx = torch.from_numpy(valid).to(device)
        a = torch.from_numpy(adv.reshape(-1)[valid]).to(device)
        batch = Batch(
            rows=idx,
            obs=rollout.obs.view(-1, rollout.obs.shape[-1]),
            mask=rollout.mask.view(-1, rollout.mask.shape[-1]),
            hidden=(
                None
                if rollout.hidden is None
                else rollout.hidden.view(-1, rollout.hidden.shape[-1])
            ),
            act=rollout.act.view(-1)[idx],
            old_logp=rollout.logp.view(-1)[idx],
            adv=(a - a.mean()) / (a.std() + 1e-8),
            ret=torch.from_numpy(ret.reshape(-1)[valid]).to(device),
            mret=torch.from_numpy(mret.reshape(-1)[valid]).to(device),
            kinds_taken=action_kinds(self.cfg.map)[acts],
        )
        return batch, stats

    def _minibatch(
        self,
        batch: Batch,
        sel: torch.Tensor,
        ent_coef: float,
        diag: Diagnostics,
        first: bool,
        *,
        warming: bool,
    ) -> None:
        cfg, net = self.cfg, self.net
        rows = batch.rows[sel]
        obs = batch.obs[rows]
        h = net.features(obs)
        logits, value, vmargin = net.heads(h, obs, batch.mask[rows])
        c_loss = self._teach_critic(batch, sel, h, value, vmargin)
        logp_all = torch.log_softmax(logits, -1)
        log_ratio = logp_all.gather(1, batch.act[sel][:, None]).squeeze(1) - batch.old_logp[sel]
        ratio = log_ratio.exp()
        a = batch.adv[sel]
        pg = -torch.min(ratio * a, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a).mean()
        v_loss = (value - batch.ret[sel]).pow(2).mean()
        m_loss = (vmargin - batch.mret[sel]).pow(2).mean()
        probs = logp_all.exp()
        entropy = -(probs * logp_all).sum(-1)
        phase = obs[:, self.phases].argmax(-1)
        bonus = entropy
        if cfg.ticket_entropy != 1:
            choosing = (phase == OPENING) | (phase == KEEP)
            bonus = torch.where(choosing, cfg.ticket_entropy * entropy, entropy)
        loss = pg + cfg.value_coef * v_loss + cfg.margin_coef * m_loss - ent_coef * bonus.mean()
        guess = torch.zeros((), device=obs.device)
        if cfg.guess_coef > 0:
            assert batch.hidden is not None
            held = batch.hidden[rows][:, self.held]
            guess = torch.nn.functional.binary_cross_entropy_with_logits(net.guess(h), held)
            loss = loss + cfg.guess_coef * guess
        kl = torch.zeros((), device=obs.device)
        if self.magnet is not None:
            with torch.no_grad():
                anchor, _, _ = self.magnet(obs, batch.mask[rows])
            # Masked actions have zero probability, so they contribute nothing.
            kl = (probs * (logp_all - torch.log_softmax(anchor, -1))).sum(-1).mean()
            loss = loss + cfg.kl_coef * kl
        norm = torch.zeros((), device=obs.device)
        if not warming:
            norm = self._descend(self.optim, loss)
        with torch.no_grad():
            diag.add(
                torch.stack(
                    [
                        pg,
                        v_loss,
                        m_loss,
                        entropy.mean(),
                        ((ratio - 1) - log_ratio).mean(),
                        ((ratio - 1).abs() > cfg.clip).float().mean(),
                        norm,
                        kl,
                        c_loss,
                        guess,
                    ]
                )
            )
            if first:
                diag.by_phase(phase, entropy, probs @ self.kind_onehot)
                diag.opening(phase, self._opening_hands(obs, probs))

    def _opening_hands(self, obs: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        """The policy's mass on each of `OPENING_HANDS`. Only an opening row's means anything."""
        by_worth = obs[:, self.pair_worth].argsort(1)
        pairs = probs[:, self.pairs].gather(1, by_worth)
        return torch.cat([pairs, probs[:, self.three, None]], 1)

    def _teach_critic(
        self,
        batch: Batch,
        sel: torch.Tensor,
        h: torch.Tensor,
        value: torch.Tensor,
        vmargin: torch.Tensor,
    ) -> torch.Tensor:
        """One step of the critic towards the same returns, on top of the network's own values
        as they stand. Returns its value loss (0 without one)."""
        if self.critic is None or self.critic_optim is None or batch.hidden is None:
            return torch.zeros((), device=h.device)
        more, more_margin = self.critic(h, batch.hidden[batch.rows[sel]])
        v_loss = (value.detach() + more - batch.ret[sel]).pow(2).mean()
        m_loss = (vmargin.detach() + more_margin - batch.mret[sel]).pow(2).mean()
        self._descend(self.critic_optim, v_loss + m_loss)
        return v_loss.detach()

    def _teach_scorer(self, lessons: Lessons) -> float:
        """One step of the route scorer towards what the moves in some lessons were worth. Returns
        the loss."""
        cfg, net = self.cfg, self.net
        assert self.lesson_optim is not None
        some = lessons.draw(net, cfg.lesson_rows)
        if some is None:
            return 0.0
        loss = lesson_loss(net.added(some.obs, some.mask), some, cfg.lesson_scale)
        self._descend(self.lesson_optim, loss)
        return float(loss.detach())

    def _descend(self, optim: torch.optim.Optimizer, loss: torch.Tensor) -> torch.Tensor:
        """One step of what `optim` trains, clipped by the size of that gradient and no other;
        returns the size before."""
        limit = self.cfg.max_grad_norm
        own = [p for group in optim.param_groups for p in group["params"]]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(own, limit if limit > 0 else math.inf)
        optim.step()
        return norm


@dataclass
class Batch:
    """One update's learner decisions: `rows` index the flattened rollout buffers."""

    rows: torch.Tensor
    obs: torch.Tensor
    mask: torch.Tensor
    hidden: torch.Tensor | None
    act: torch.Tensor
    old_logp: torch.Tensor
    adv: torch.Tensor
    ret: torch.Tensor
    mret: torch.Tensor
    kinds_taken: np.ndarray


class Diagnostics:
    """Per-update training statistics, accumulated on the device and read once: every
    `.item()` in the loop would be a full device sync (PLAN.md §9)."""

    NAMES = (
        "policy_loss",
        "value_loss",
        "margin_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "grad_norm",
        "kl_magnet",
        "critic_loss",
        "guess_loss",
    )

    def __init__(self, device: str) -> None:
        self.sums = torch.zeros(len(self.NAMES), device=device)
        self.batches = 0
        self.entropy = torch.zeros(len(PHASES) + 1, device=device)
        self.count = torch.zeros(len(PHASES) + 1, device=device)
        self.kind_mass = torch.zeros(len(KINDS), device=device)
        self.hand_mass = torch.zeros(len(OPENING_HANDS), device=device)

    def add(self, values: torch.Tensor) -> None:
        self.sums += values
        self.batches += 1

    def by_phase(self, phase: torch.Tensor, entropy: torch.Tensor, mass: torch.Tensor) -> None:
        """Entropy per decision phase, and the policy's mass per action type at the main
        choice (where 'never draws tickets' would show first)."""
        self.entropy.index_add_(0, phase, entropy)
        self.count.index_add_(0, phase, torch.ones_like(entropy))
        self.kind_mass += mass[phase == MAIN].sum(0)

    def opening(self, phase: torch.Tensor, mass: torch.Tensor) -> None:
        """How often the policy itself would keep each kind of opening hand. Forced to play big
        hands, it can get good at them and still never choose one, and that would show here."""
        self.hand_mass += (mass * (phase == OPENING)[:, None]).sum(0)

    def summary(self) -> dict[str, float]:
        totals = (self.sums / max(self.batches, 1)).cpu().numpy()
        stats = {f"train/{n}": float(v) for n, v in zip(self.NAMES, totals, strict=True)}
        entropy, count = self.entropy.cpu().numpy(), self.count.cpu().numpy()
        for i, name in enumerate(PHASES):
            if count[i] > 0:
                stats[f"entropy/{name}"] = float(entropy[i] / count[i])
                stats[f"phase/{name}"] = float(count[i] / max(count.sum(), 1))
        mass = self.kind_mass.cpu().numpy()
        if mass.sum() > 0:
            for i, kind in enumerate(KINDS):
                stats[f"policy/main_p_{kind}"] = float(mass[i] / mass.sum())
        if count[OPENING] > 0:
            hands = self.hand_mass.cpu().numpy() / count[OPENING]
            stats |= {
                f"policy/opening_p_{k}": float(v) for k, v in zip(OPENING_HANDS, hands, strict=True)
            }
        return stats


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def describe(cfg: TrainConfig, payload: dict[str, Any] | None) -> tuple[dict[str, Any], Contract]:
    """The network that `cfg` trains from the checkpoint `payload`, and what it reads and writes.

    One from before the observation grew goes on reading what it learned from. Only a route scorer
    reads the claims, so without one a new network reads all that comes before them."""
    saved: dict[str, Any] = payload["arch"]["kwargs"] if payload else {}
    inputs, routes = saved.get("obs_size", before_claims(cfg.map)), saved.get("routes")
    tickets = ticket_fields(cfg.map).count if cfg.guess_coef > 0 else 0
    if cfg.route_scorer:
        routes = {"hidden": cfg.route_scorer, **route_inputs(cfg.map, TRAINS)}
    board = contract(cfg.map, 2)
    arch = nets.arch(inputs, board.n_actions, list(cfg.hidden), tickets, routes)
    size = board.obs_size if routes else inputs
    if payload and payload["contract"]["obs_size"] == size:
        return arch, Contract(**payload["contract"])
    return arch, reading(cfg.map, size)


class Trainer:
    def __init__(self, cfg: TrainConfig, run: Run, *, resume: bool = False) -> None:
        self.cfg = cfg
        self.run = run
        self.device = resolve_device(cfg.device)
        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        start = run.checkpoints / "latest.pt" if resume else cfg.init
        payload = checkpoint.load(start) if start else None
        self.arch, self.contract = describe(cfg, payload)
        net = self._network(payload, resume)
        self.net = net.to(self.device)
        #: What plays: evaluated, saved as a checkpoint's `model`. The learner's own weights
        #: without averaging.
        self.playing = copy.deepcopy(self.net) if cfg.average > 0 else self.net
        self.progress = Progress() if payload is None or not resume else _progress(payload)
        # Training decks start far above the evaluation decks (`eval_seed_root`), and a
        # resumed run continues past every game played so far rather than replaying them.
        base = TRAIN_SEEDS * (cfg.seed + 1) + self.progress.updates * cfg.n_envs * cfg.horizon
        self.env = ttr_rust.VecEnv(cfg.map, 2, cfg.n_envs, base)
        self.critic = self._critic(payload)
        self.learner = Learner(cfg, self.net, self.device, self.critic)
        frozen_mode = cfg.frozen_mode or (
            "greedy" if cfg.opponents.startswith("frozen:") else "sample"
        )
        self.league = League(
            mode=cfg.opponents,
            tiers=tuple(cfg.tiers),
            floor=cfg.tier_floor,
            ema=cfg.score_ema,
            p_self=cfg.league_self,
            p_past=cfg.league_past,
            pool_size=cfg.pool_size,
            active=cfg.active_opponents,
            frozen_mode=frozen_mode,
            device=self.device,
            rng=np.random.default_rng(cfg.seed + 1),
        )
        if resume and payload is not None:
            self._restore(payload)
        elif cfg.opponents.startswith("frozen:"):
            target = cfg.opponents.partition(":")[2]
            self.league.add(target, step=0)
        elif cfg.opponents == "league":
            first = run.checkpoints / "pool" / "step_000000000000.pt"
            self._save(first, optimizer=False)
            self.league.add(first, step=0)
        elif cfg.opponents != "scripted":
            raise ValueError("opponents must be scripted, league or frozen:<checkpoint>")
        if cfg.population and cfg.opponents != "league":
            raise ValueError("a population needs opponents=league")
        # New permanent members join on a resume too, which is how a league loop grows it.
        for path in cfg.population:
            if path not in self.league.permanent_paths():
                self.league.add(path, 0, label=Path(path).stem, permanent=True)
        if cfg.ticket_bonus and (cfg.opponents != "scripted" or not cfg.ticket_shaping):
            raise ValueError("ticket_bonus needs ticket_shaping > 0 and scripted opponents")
        self.league.refresh()
        # As long an observation as any player reads. The trainer itself looks at nothing from the
        # claims on. The run's own snapshots read what it reads, and may be gone by now.
        others = [m for m in self.league.pool if m.permanent or cfg.opponents != "league"]
        theirs = [checkpoint.load(m.path)["contract"]["obs_size"] for m in others]
        size = width(cfg.map, max([self.net.reads, *theirs]))
        self.collector = Collector(cfg, self.env, self.league, size, self.device)
        self.rollout = Rollout(cfg, self.env, size, self.device)
        self.lessons = self._lessons()
        self.started = time.perf_counter()
        self.last_checkpoint = time.perf_counter()
        self._reference_policies: list[tuple[str, GreedyPolicy]] | None = None
        self._ladder: list[Player] | None = None

    def _network(self, payload: dict[str, Any] | None, resume: bool) -> nets.MLPPolicy:
        """The network this run trains, with the weights of the checkpoint it starts from."""
        net = nets.build(self.arch)
        if payload is not None:
            # A new run may add to a network what it never had, or take it away. A resumed one may
            # not: its optimizer knows the network as it was.
            same = (lambda description: description) if resume else nets.without_additions
            if same(payload["arch"]) != same(self.arch):
                raise ValueError(f"the checkpoint's architecture {payload['arch']} != {self.arch}")
            nets.start_from(net, payload["model"])
        return net

    def _critic(self, payload: dict[str, Any] | None) -> nets.Critic | None:
        """The value that sees both hands, as the checkpoint had it if it had one."""
        cfg = self.cfg
        if not cfg.critic:
            return None
        critic = nets.Critic(cfg.hidden[-1], self.env.hidden_size, list(cfg.critic))
        if payload is not None and "critic" in payload:
            critic.load_state_dict(payload["critic"])
        return critic.to(self.device)

    def _lessons(self) -> Lessons | None:
        """What `cfg` asks for. A resumed run starts collecting them anew."""
        cfg = self.cfg
        if not cfg.lessons:
            return None
        if self.net.routes is None:
            raise ValueError("lessons teach the route scorer: they need route_scorer > 0")
        if cfg.kl_coef > 0:
            # The pull reaches the rest of the network alone, which would learn to undo whatever
            # the scorer has learned since the magnet was last refreshed.
            raise ValueError("lessons need kl_coef=0")
        return Lessons(cfg.map, self.device, seed=cfg.seed + self.progress.updates)

    # -- checkpoints -----------------------------------------------------

    def _payload(self, optimizer: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "arch": self.arch,
            "contract": self.contract.to_dict(),
            "model": _on_cpu(self.playing),
            "config": asdict(self.cfg),
            "step": self.progress.steps,
            "run": self.run.path.name,
            "rating": dict(self.progress.rating),
        }
        if optimizer:
            payload |= {
                # The learner's own weights, where the run carries on from; `model` is what plays.
                "learner": _on_cpu(self.net),
                "optimizer": self.learner.optim.state_dict(),
                "progress": asdict(self.progress),
                "league": self.league.state_dict(),
                "rng": {"numpy": self.rng.bit_generator.state},
            }
            if self.critic is not None and self.learner.critic_optim is not None:
                payload["critic"] = _on_cpu(self.critic)
                payload["critic_optimizer"] = self.learner.critic_optim.state_dict()
            if self.learner.lesson_optim is not None:
                payload["lesson_optimizer"] = self.learner.lesson_optim.state_dict()
        return payload

    def _save(self, path: Path, optimizer: bool = True) -> None:
        checkpoint.save(path, self._payload(optimizer))

    def _restore(self, payload: dict[str, Any]) -> None:
        """Carry on from a run's `latest.pt`. A run from before averaging has one set of
        weights, `model`, which `__init__` has loaded."""
        self.net.load_state_dict(payload.get("learner", payload["model"]))
        self.learner.optim.load_state_dict(payload["optimizer"])
        if self.critic is not None and self.learner.critic_optim is not None:
            if "critic" not in payload:
                raise ValueError("this run has no critic: start a new one from it with `--init`")
            self.critic.load_state_dict(payload["critic"])
            self.learner.critic_optim.load_state_dict(payload["critic_optimizer"])
        if self.learner.lesson_optim is not None:
            self.learner.lesson_optim.load_state_dict(payload["lesson_optimizer"])
        if self.progress.entropy_coef > 0:
            self.learner.entropy_coef = self.progress.entropy_coef
        if self.learner.magnet is not None:
            # The magnet is not saved; the restored learner is the nearest reference.
            self.learner.refresh_magnet()
        self.league.load_state_dict(payload["league"])
        self.rng.bit_generator.state = payload["rng"]["numpy"]
        # Seeds every device's generator; MPS's state is not saved, and L2 (statistical)
        # reproducibility is all an accelerator run promises (docs/reproducibility.md).
        torch.manual_seed(self.cfg.seed + self.progress.updates)

    # -- the loop --------------------------------------------------------

    def elapsed(self) -> float:
        return self.progress.seconds + time.perf_counter() - self.started

    def done(self) -> str | None:
        cfg, p = self.cfg, self.progress
        if (self.run.path / "STOP").exists():
            # `touch <run>/STOP` ends a run cleanly: a last evaluation and checkpoint.
            return "stop file"
        if cfg.steps and p.steps >= cfg.steps:
            return "steps"
        if cfg.minutes and self.elapsed() >= cfg.minutes * 60:
            return "minutes"
        if cfg.patience and p.evals_since_best >= cfg.patience:
            return "patience"
        return None

    def evaluate(self) -> dict[str, float]:
        result = panel.evaluate(
            GreedyPolicy(self.playing, self.device),
            self.cfg.map,
            panel=self.cfg.eval_panel,
            seed_root=self.cfg.eval_seed_root,
            blocks=self.cfg.eval_blocks,
            panel_blocks=self.cfg.panel_blocks,
        )
        metrics = result.metrics() | {"time/minutes": self.elapsed() / 60}
        # Fixed references, head to head on the panel's decks: the exploitability probe's
        # target (its number), and the league's starting point (the pool-overfit alarm
        # compares this against the panel rating).
        for label, reference in self._references():
            v = panel.head_to_head(
                GreedyPolicy(self.playing, self.device),
                reference,
                label,
                self.cfg.map,
                seed_root=self.cfg.eval_seed_root,
                blocks=self.cfg.eval_blocks,
            )
            metrics |= {
                f"eval/vs_{label}/score": v.score,
                f"eval/vs_{label}/score_lo": v.lo,
                f"eval/vs_{label}/score_hi": v.hi,
                f"eval/vs_{label}/win": v.win_rate,
                f"eval/vs_{label}/margin": v.margin,
            }
        elo, lo, hi = result.elo, result.lo, result.hi
        if self.cfg.ladder:
            if self.cfg.map != ladder.MAP:
                raise ValueError(f"the ladder's networks play {ladder.MAP}, not {self.cfg.map}")
            if self._ladder is None:
                self._ladder = ladder.load(self.cfg.ladder, self.device)
            rated = ladder.rate(
                GreedyPolicy(self.playing, self.device),
                self._ladder,
                seed_root=self.cfg.eval_seed_root,
                blocks=self.cfg.eval_blocks,
            )
            elo, lo, hi = rated.rating, rated.lo, rated.hi
            metrics |= rated.metrics()
        p = self.progress
        p.rating = {"elo": elo, "lo": lo, "hi": hi, "step": p.steps}
        p.last_eval_step = p.steps
        if elo > p.best_elo:
            p.best_elo = elo
            p.evals_since_best = 0
            self._save(self.run.checkpoints / "best.pt")
        else:
            p.evals_since_best += 1
        metrics["eval/best_elo"] = p.best_elo
        self.run.log("eval", p.steps, metrics)
        return metrics

    def _references(self) -> list[tuple[str, GreedyPolicy]]:
        if self._reference_policies is None:
            cfg = self.cfg
            paths: list[tuple[str, str]] = []
            if cfg.opponents.startswith("frozen:"):
                paths.append(("target", cfg.opponents.partition(":")[2]))
            if cfg.opponents == "league" and cfg.init:
                paths.append(("init", cfg.init))
            paths += [(Path(path).stem, path) for path in cfg.eval_against]
            self._reference_policies = [
                (
                    label,
                    GreedyPolicy(checkpoint.model(checkpoint.load(path), self.device), self.device),
                )
                for label, path in paths
            ]
        return self._reference_policies

    def snapshot(self) -> None:
        """League mode: the current weights join the pool of past opponents."""
        p = self.progress
        path = self.run.checkpoints / "pool" / f"step_{p.steps:012d}.pt"
        self._save(path, optimizer=False)
        self.league.add(path, p.steps)
        self.league.evict()
        p.last_snapshot_step = p.steps

    def train(self) -> str:
        cfg, p = self.cfg, self.progress
        print(f"run {self.run.path}  device {self.device}  params {nets.parameters(self.net):,}")
        if p.steps == 0 and cfg.eval_every:
            self.evaluate()
        while (reason := self.done()) is None:
            tick = time.perf_counter()
            self.collector.collect(self.net, self.rollout, self.critic)
            collected = time.perf_counter()
            if self.lessons is not None:
                self.lessons.make(self.playing, self.env, cfg.lessons)
            learning = time.perf_counter()
            stats = self.learner.update(
                self.rollout, p.steps, self.rng, self.elapsed() / 60, self.lessons
            )
            self._average()
            updated = time.perf_counter()
            samples = int(self.rollout.valid.sum())
            p.steps += samples
            p.updates += 1
            p.games += self.collector.finished
            self.collector.finished = 0

            timing = self.collector.timing
            seconds = updated - tick
            stats |= {
                "time/steps_per_second": samples / seconds,
                "time/us_env": 1e6 * timing["env"] / samples,
                "time/us_network": 1e6 * timing["network"] / samples,
                "time/us_bookkeeping": 1e6 * timing["bookkeeping"] / samples,
                "time/us_update": 1e6 * (updated - learning) / samples,
                "time/minutes": self.elapsed() / 60,
                "policy/mask_violations": float(self.collector.mask_violations),
                "explore/forced_ticket_draws": float(self.collector.forced_draws),
                "explore/random_opening_keeps": float(self.collector.picks),
                "progress/games": float(p.games),
                "progress/updates": float(p.updates),
            }
            for key in timing:
                timing[key] = 0.0
            self.collector.forced_draws = self.collector.picks = 0
            stats |= self.league.metrics()
            if self.lessons is not None:
                stats["time/us_lessons"] = 1e6 * (learning - collected) / samples
                stats |= self.lessons.metrics()
            self.run.log("update", p.steps, stats)
            games = self.collector.games.metrics()
            if games:
                self.run.log("games", p.steps, games)
            self.collector.games = Games()
            if self.collector.mask_violations:
                raise RuntimeError(
                    f"{self.collector.mask_violations} masked actions were chosen: the policy "
                    "leaked past its legal mask"
                )

            self._housekeeping(stats)

        if cfg.eval_every and p.last_eval_step != p.steps:
            self.evaluate()
        self._finalize_progress()
        self._save(self.run.checkpoints / "latest.pt")
        self._save(self.run.checkpoints / f"step_{p.steps:012d}.pt")
        self.run.log("end", p.steps, {"reason": reason, "time/minutes": self.elapsed() / 60})
        return reason

    @torch.no_grad()
    def _average(self) -> None:
        """Move what plays a small step towards the learner."""
        if self.playing is self.net:
            return
        for mean, now in zip(self.playing.parameters(), self.net.parameters(), strict=True):
            mean.lerp_(now, 1.0 - self.cfg.average)

    def _housekeeping(self, stats: dict[str, float]) -> None:
        """After each update: the magnet, the league's pool, evaluation, checkpoints."""
        cfg, p = self.cfg, self.progress
        p.entropy_coef = self.learner.entropy_coef
        if self.learner.magnet is not None and p.steps - p.last_magnet_step >= cfg.magnet_every:
            self.learner.refresh_magnet()
            p.last_magnet_step = p.steps
        if cfg.opponents == "league":
            if p.steps - p.last_snapshot_step >= cfg.snapshot_every:
                self.snapshot()
            if p.updates % cfg.refresh_every == 0:
                self.league.refresh()
            self.league.release({int(r) for r in self.collector.roles.ravel() if r > 0})
        if cfg.eval_every and p.steps - p.last_eval_step >= cfg.eval_every:
            metrics = self.evaluate()
            print(
                f"{p.steps:>12,} steps  {self.elapsed() / 60:6.1f} min  "
                f"rating {p.rating['elo']:.0f} [{p.rating['lo']:.0f}, {p.rating['hi']:.0f}]  "
                + "  ".join(
                    f"{key.split('/')[1][3:]} {value:.3f}"
                    for key, value in metrics.items()
                    if key.startswith("eval/vs_") and key.endswith("/score")
                )
                + f"  {stats['time/steps_per_second']:,.0f} steps/s",
                flush=True,
            )
        if time.perf_counter() - self.last_checkpoint >= cfg.checkpoint_minutes * 60:
            self._save(self.run.checkpoints / f"step_{p.steps:012d}.pt")
            self.last_checkpoint = time.perf_counter()
        if p.updates % 20 == 0:
            self._finalize_progress()
            self._save(self.run.checkpoints / "latest.pt")

    def _finalize_progress(self) -> None:
        now = time.perf_counter()
        self.progress.seconds += now - self.started
        self.started = now


def _on_cpu(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def _progress(payload: dict[str, Any]) -> Progress:
    return Progress(**payload["progress"])


def train(cfg: TrainConfig, *, resume: str | None = None, root: Path | None = None) -> Path:
    """Run training to a stopping condition; returns the run directory."""
    if resume:
        run = Run.open(resume)
        (run.path / "STOP").unlink(missing_ok=True)
        run.note_resume({"overrides": asdict(cfg)})
    else:
        device = resolve_device(cfg.device)
        _, reads = describe(cfg, checkpoint.load(cfg.init) if cfg.init else None)
        manifest = {
            "device": device,
            "torch": torch.__version__,
            "obs_version": ttr_rust.obs_version(),
            "contract": reads.to_dict(),
            "kind": "ppo",
        }
        run = Run.create(cfg.name, asdict(cfg), manifest, **({"root": root} if root else {}))
    trainer = Trainer(cfg, run, resume=bool(resume))
    try:
        reason = trainer.train()
    finally:
        run.close()
    print(f"stopped ({reason}) after {trainer.progress.steps:,} steps: {run.path}")
    return run.path
