"""The policy-value networks, built from a self-describing `arch` dict.

A checkpoint stores `{"class": ..., "kwargs": ...}` and `build` turns it back into the
module, so any checkpoint can be loaded months later without the training config that made
it (PLAN.md §10).

Phase 6.0 runs a plain MLP: the observation is already engineered (`remaining_cost`,
the plan, fragility; §6.1), and the 3.4 spike's 2x512 reached H6's level in 23M steps.
§6.2's entity encoder waits until the MLP stalls. What it lacks most, one judgement shared by
every route, can be added to it: `RouteRule` learns from self-play, `RouteScorer` from lessons.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional

#: Masked logits. Finite, so `log_softmax` and the entropy stay NaN-free; small enough that
#: `exp` underflows to exactly zero.
MASKED = -1e9

#: To the route scorer, a route that the rest of the network puts further below its favourite than
#: this counts as this far below. Self-play buries a move it never makes ever deeper, and how deep
#: says less and less about it.
DEEPEST = 25.0


class RouteScorer(nn.Module):
    """What to add to a network's liking for each route, from what claiming it would change.

    The rest of the network has weights of its own for every route, and has to meet a situation on
    each of them to learn what to do there. This is one small network that is the same for all: it
    reads a route's row of the observation's `claims` block, and what the table can see of both
    sides' state of play (`encode.route_inputs`). What it learns on one route it knows on every
    other, so some tens of thousands of lessons (`lessons.py`) are enough to teach it. They are all
    that does: self-play trains the rest of the network around it (`MLPPolicy.heads`).

    The rest of the network knows things about a route that these facts don't tell. So a route gets
    two numbers from its facts: what to add outright, and how much more the rest's own opinion of
    the route is to count (`weigh`). With the first alone it won half as much or nothing
    (docs/WORKLOG.md, 2027-01-01).

    It speaks only once a side is down to the trains from which on there are lessons. The last layer
    starts at zero, so a network that gains a scorer plays on as it did until it has had some.
    """

    def __init__(
        self,
        hidden: int,
        rows: list[int],
        table: list[list[int]],
        payments: int,
        trains: dict[str, Any],
    ) -> None:
        super().__init__()
        #: Where the routes' rows begin, how many there are, and how long each is.
        self.start, self.count, self.width = rows
        #: The stretches of the observation that every route's score reads alike.
        self.table = [slice(start, stop) for start, stop in table]
        #: How many actions claim the same route: one for each card type it can be paid in.
        self.payments = payments
        #: Where it reads how many trains each side has left, and how few it takes to speak.
        self.trains = trains
        self.route = nn.Linear(self.width, hidden)
        self.common = nn.Linear(sum(stop - start for start, stop in table), hidden, bias=False)
        self.deep = nn.Linear(hidden, hidden)
        self.score = nn.Linear(hidden, 2)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    @property
    def reads(self) -> int:
        """Up to where it reads the observation."""
        return self.start + self.count * self.width

    def rows(self, obs: torch.Tensor) -> torch.Tensor:
        """Every route's row: `[batch, routes, facts]`."""
        return obs[:, self.start : self.reads].unflatten(1, (self.count, self.width))

    def late(self, obs: torch.Tensor) -> torch.Tensor:
        """1 where it speaks, 0 where it is too early for it."""
        theirs, there = obs[:, self.trains["theirs"]], obs[:, self.trains["there"]]
        fewest = torch.minimum(obs[:, self.trains["mine"]], (theirs + 1 - there).amin(1))
        return (fewest < self.trains["last"] + 1e-4).float()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Every route's two numbers, `[batch, routes, 2]`. Both are 0 for a route that can't be
        claimed any more, and early in the game."""
        table = torch.cat([obs[:, part] for part in self.table], 1)
        return self.says(self.rows(obs), table) * self.late(obs)[:, None, None]

    def says(self, rows: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """`forward` for some `rows` of each position, which sees `table`."""
        x = torch.relu(self.route(rows) + self.common(table)[:, None])
        return self.score(torch.relu(self.deep(x))) * rows[..., :1]

    @staticmethod
    def weigh(says: torch.Tensor, liked: torch.Tensor) -> torch.Tensor:
        """What to add to the logits of routes that got `says`, when the rest of the network puts
        them at `liked`, their best payment's logit less that of its favourite move."""
        return says[..., 0] + says[..., 1] * liked.clamp_min(-DEEPEST) / 10.0


class RouteRule(nn.Module):
    """What to add to a network's liking for each route, by the same rule for all of them.

    The rest of the network has weights of its own for every route. So it learns route by route
    what a claim is worth, and hardly learns what matters on all of them but seldom on the same
    one twice: that it joins two pieces of the other side's track, or that the other side's likely
    tickets would have to go a long way round. Here the trunk says how much each fact in a route's
    row of the observation's `claims` counts in this position, and that holds for every route.
    Self-play teaches it along with the rest (docs/WORKLOG.md, 2027-01-01).

    It starts at zero, so a network that gains one plays on as it did until it learns.
    """

    def __init__(self, features: int, rows: list[int], payments: int) -> None:
        super().__init__()
        #: Where the routes' rows begin, how many there are, and how long each is.
        self.start, self.count, self.width = rows
        #: How many actions claim the same route: one for each card type it can be paid in.
        self.payments = payments
        self.counts = nn.Linear(features, self.width)
        nn.init.zeros_(self.counts.weight)
        nn.init.zeros_(self.counts.bias)

    @property
    def reads(self) -> int:
        """Up to where it reads the observation."""
        return self.start + self.count * self.width

    def forward(self, h: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """What it adds to each route, `[..., batch, routes]`: nothing to one that can't be
        claimed any more, whose facts are all zero."""
        rows = obs[:, self.start : self.reads].unflatten(1, (self.count, self.width))
        return (rows @ self.counts(h)[..., None]).squeeze(-1)


class MLPPolicy(nn.Module):
    """Observation -> ReLU MLP trunk -> masked policy logits, `V_win` and `V_margin`.

    The trunk reads the first `obs_size` features and ignores any after them, which is how a
    checkpoint from before the observation grew still plays (`encode.leading`).

    `V_win` predicts the acting seat's return (+1 win, 0 draw, -1 loss) and drives GAE.
    `V_margin` predicts `tanh(margin / scale)` of the final score margin: an auxiliary head
    (PLAN.md §6.3), trained alongside, never part of the policy's objective.

    With `tickets`, the number on the board, it also guesses the other side's hand
    (`guess`): another auxiliary head. Nothing that plays reads it.

    With `routes`, `RouteScorer`'s arguments, that has its say on every route, which goes to the
    logits of all ways to pay for it. With `rule`, `RouteRule`'s, so does that.
    """

    def __init__(
        self,
        obs_size: int,
        n_actions: int,
        hidden: list[int],
        *,
        tickets: int = 0,
        routes: dict[str, Any] | None = None,
        rule: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.obs_size = obs_size
        layers: list[nn.Module] = []
        width = obs_size
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.trunk = nn.Sequential(*layers)
        self.logits = nn.Linear(width, n_actions)
        self.value = nn.Linear(width, 1)
        self.margin = nn.Linear(width, 1)
        self.tickets = nn.Linear(width, tickets) if tickets else None
        if self.tickets is not None:
            # From zero, so at first it doesn't move the trunk that a trained network brings.
            nn.init.zeros_(self.tickets.weight)
            nn.init.zeros_(self.tickets.bias)
        self.routes = RouteScorer(**routes) if routes else None
        self.rule = RouteRule(width, **rule) if rule else None

    @property
    def reads(self) -> int:
        """How much of the observation it needs, from the start."""
        added = [part.reads for part in (self.routes, self.rule) if part is not None]
        return max([self.obs_size, *added])

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        """The trunk's last layer: what every head reads."""
        return self.trunk(obs[:, : self.obs_size])

    def liking(
        self, h: torch.Tensor, obs: torch.Tensor, moves: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The logits before the route scorer has had its say, with nothing masked: `[..., batch,
        actions]`, or if there are only some `moves`, ascending, for those."""
        head, rule = self.logits, self.rule
        if moves is None:
            logits = head(h)
        else:
            logits = functional.linear(h, head.weight[moves], head.bias[moves])
        if rule is None:
            return logits
        added = rule(h, obs)
        if moves is None:
            added = added.repeat_interleave(rule.payments, -1)
        else:
            added = added[..., moves[moves < rule.count * rule.payments] // rule.payments]
        return logits + functional.pad(added, (0, logits.shape[-1] - added.shape[-1]))

    def claims(
        self, obs: torch.Tensor, logits: torch.Tensor, moves: torch.Tensor | None = None
    ) -> torch.Tensor:
        """What the route scorer adds to `logits`, the rest of the network's with what is illegal
        masked: `[..., batch, actions]`, or if there are only some `moves`, ascending, for those."""
        routes = self.routes
        assert routes is not None, "this network has no route scorer"
        logits = logits.detach()
        n, shape = routes.count * routes.payments, (*logits.shape[:-1], routes.count)
        if moves is None:
            route = torch.arange(n, device=logits.device) // routes.payments
            best = logits[..., :n].unflatten(-1, (routes.count, routes.payments)).amax(-1)
        else:
            route = moves[moves < n] // routes.payments
            claims = logits[..., : len(route)]
            best = logits.new_full(shape, MASKED)
            best = best.scatter_reduce(-1, route.expand_as(claims), claims, "amax")
        added = routes.weigh(routes(obs), best - logits.amax(-1, keepdim=True))[..., route]
        return functional.pad(added, (0, logits.shape[-1] - len(route)))

    def heads(
        self, h: torch.Tensor, obs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.liking(h, obs).masked_fill(~mask, MASKED)
        if self.routes is not None:
            # The scorer learns from lessons alone. And the rest learns as if its opinion counted
            # once, though the scorer's second number makes it count for more: what that changes
            # is how far a step goes, hardly where to.
            added = self.claims(obs, logits).detach()
            logits = (logits + added).masked_fill(~mask, MASKED)
        return logits, self.value(h).squeeze(-1), self.margin(h).squeeze(-1)

    def added(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """What the route scorer adds to each move's logit, for it to learn from. The rest of the
        network, whose opinion it weighs, learns nothing by this."""
        with torch.no_grad():
            logits = self.liking(self.features(obs), obs).masked_fill(~mask, MASKED)
        return self.claims(obs, logits)

    def guess(self, h: torch.Tensor) -> torch.Tensor:
        """For each ticket, how likely the other side is to hold it, as a logit."""
        assert self.tickets is not None, "this network was not trained to guess tickets"
        return self.tickets(h)

    def forward(
        self, obs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.heads(self.features(obs), obs, mask)


class Critic(nn.Module):
    """What the other seat holds, in points of value: a correction to the policy network's own
    value heads from the opponent's cards and tickets. **In training only.**

    A player cannot know how good its position is without knowing what it plays against, so
    much of a game's result looks like luck to its own value head. A value that sees the
    hidden half explains more of the result, and the advantages computed from it (`ppo.py`)
    carry less noise. The policy still reads nothing hidden, and this module is never part of
    what plays.

    Reads the trunk's features, which it does not train, and `VecEnv.observe_hidden`. The last
    layer starts at zero, so training starts from the value the policy network already has.
    """

    def __init__(self, features: int, hidden_size: int, widths: list[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = features + hidden_size
        for w in widths:
            layers += [nn.Linear(width, w), nn.ReLU()]
            width = w
        last = nn.Linear(width, 2)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.body = nn.Sequential(*layers, last)

    def forward(self, h: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(value, margin)` to add to the network's own."""
        out = self.body(torch.cat([h.detach(), hidden], dim=1))
        return out[:, 0], out[:, 1]


CLASSES: dict[str, type[MLPPolicy]] = {"mlp": MLPPolicy}


def arch(
    obs_size: int,
    n_actions: int,
    hidden: list[int],
    *,
    tickets: int = 0,
    routes: dict[str, Any] | None = None,
    rule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The self-description of an MLP, as checkpoints store it. A network without the additions
    is described as it was before there were any, so its content address stays the same."""
    kwargs: dict[str, Any] = {"obs_size": obs_size, "n_actions": n_actions, "hidden": list(hidden)}
    additions = {"tickets": tickets, "routes": routes, "rule": rule}
    return {"class": "mlp", "kwargs": kwargs | {k: v for k, v in additions.items() if v}}


def build(description: dict[str, Any]) -> MLPPolicy:
    """A fresh module from an `arch` dict."""
    cls = CLASSES.get(description["class"])
    if cls is None:
        raise ValueError(f"unknown network class {description['class']!r}; known: {list(CLASSES)}")
    return cls(**description["kwargs"])


def without_additions(description: dict[str, Any]) -> dict[str, Any]:
    """An `arch` dict less the guess at tickets, the route scorer and the route rule: what two
    networks share when one can start from the other."""
    additions = ("tickets", "routes", "rule")
    kwargs = {k: v for k, v in description["kwargs"].items() if k not in additions}
    return {**description, "kwargs": kwargs}


def start_from(net: MLPPolicy, weights: dict[str, torch.Tensor]) -> None:
    """Take over the weights of a network that is the same but perhaps for its additions: those
    then start anew, or are left behind."""
    net.load_state_dict({k: weights.get(k, new) for k, new in net.state_dict().items()})


def parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def sample(logits: torch.Tensor) -> torch.Tensor:
    """Gumbel-max over masked logits.

    `Categorical.sample` on MPS returned masked actions (an illegal move, measured in Phase
    3.4; GOTCHAS); an argmax can never pick a `MASKED` logit, on any device.
    """
    noise = torch.rand_like(logits).clamp_(1e-12, 1.0 - 1e-7)
    return (logits - torch.log(-torch.log(noise))).argmax(-1)
