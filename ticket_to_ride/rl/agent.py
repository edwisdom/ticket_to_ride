"""A trained network as a player: batched for matches, one decision at a time for the server.

Both play **greedily** -- the argmax of the masked policy -- so a learned agent is
deterministic: the web server can rebuild a game by replaying it and assert the bot makes
the same moves (PLAN.md §14.2), and its behaviour hash means something.

`agents/registry.py` builds these for a `ppo:<checkpoint>` spec, on the CPU (PLAN.md §9:
evaluation workers run inference on the CPU; for one position at a time it is faster than
an accelerator's dispatch anyway).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import ttr_rust

from ticket_to_ride.eval.lockstep import play_lineup
from ticket_to_ride.rl import checkpoint, nets
from ticket_to_ride.rl.encode import Contract, contract, width
from ticket_to_ride.rl.shaping import TicketPotential

#: The behaviour probe: this many seed blocks against H3, both seatings, from this root.
#: Fixed forever -- changing either re-addresses every learned agent in every store.
PROBE_BLOCKS = 4
PROBE_SEED_ROOT = 7_000_000


class GreedyPolicy:
    """A network as a `BatchPolicy` (`eval/lockstep.py`): numpy in, numpy out."""

    def __init__(self, net: nets.MLPPolicy, device: str = "cpu") -> None:
        self.net = net
        self.device = device

    def width(self, map_name: str) -> int:
        return width(map_name, self.net.reads)

    @torch.inference_mode()
    def act_batch(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        logits, _, _ = self.net(
            torch.from_numpy(obs).to(self.device),
            torch.from_numpy(mask).to(self.device).bool(),
        )
        return logits.argmax(-1).cpu().numpy()


def load_policy(path: str | Path, device: str = "cpu") -> tuple[GreedyPolicy, dict[str, Any]]:
    """A checkpoint's greedy policy, and the checkpoint itself."""
    payload = checkpoint.load(path)
    return GreedyPolicy(checkpoint.model(payload, device), device), payload


def fingerprint(path: str | Path) -> tuple[str, str, str]:
    """`(params_hash, behaviour_hash, map)` for a checkpoint: its content address.

    `params_hash` is blake2b-128 over the architecture and the weights. `behaviour_hash`
    is over what it plays -- the final state of each probe game against H3 -- which also
    moves if the encoder or the inference code changes under unchanged weights, exactly
    as a heuristic's behaviour hash moves with its code (`ttr_rust.behaviour_hash`).
    """
    policy, payload = load_policy(path)
    params = hashlib.blake2b(digest_size=16)
    params.update(json.dumps(payload["arch"], sort_keys=True).encode())
    for name in sorted(payload["model"]):
        params.update(name.encode())
        params.update(payload["model"][name].float().numpy().tobytes())
    map_name = payload["contract"]["map_name"]
    played = play_lineup(
        map_name, 2, [policy, "h3"], seed_root=PROBE_SEED_ROOT, blocks=PROBE_BLOCKS
    )
    games = sorted(
        zip(played.block_seed.tolist(), played.rotation.tolist(), played.final_hash, strict=True)
    )
    behaviour = hashlib.blake2b(json.dumps(games).encode(), digest_size=8).hexdigest()
    return params.hexdigest(), behaviour, map_name


@dataclass(frozen=True)
class Candidate:
    """`ttr_rust.Candidate`'s shape: a learned agent's view of one action."""

    action: int
    total: float
    rule: str | None
    terms: list[tuple[str, float]]
    facts: list[tuple[str, float]]


@dataclass(frozen=True)
class Explanation:
    """`ttr_rust.Explanation`'s shape. A candidate's total is its policy probability, and
    the context carries the value heads' reading of the position."""

    tier: str
    seat: int
    phase: str
    chosen: int
    rule: str | None
    context: list[tuple[str, float]]
    candidates: list[Candidate] = field(default_factory=list)


class LearnedAgent:
    """A checkpoint behind the interface the web server seats (`registry.Bot`)."""

    #: What its explanations call it.
    TIER = "ppo"

    def __init__(self, path: str | Path) -> None:
        payload = checkpoint.load(path)
        self.net = checkpoint.model(payload, "cpu")
        self.contract = Contract(**payload["contract"])
        config = payload.get("config", {})
        self.margin_scale = float(config.get("margin_scale", 40.0))
        # Trained with ticket shaping, the value head reads `V - Φ` (rl/shaping.py).
        shaping = float(config.get("ticket_shaping", 0.0))
        self.potential = TicketPotential(self.contract.map_name, shaping) if shaping else None
        self.seat = 0

    def begin_game(self, seat: int, game_id: int) -> None:  # noqa: ARG002 -- the protocol's
        self.seat = seat

    @torch.inference_mode()
    def _forward(self, state: ttr_rust.State) -> tuple[torch.Tensor, float, float]:
        # The board's size in this build, which an older checkpoint reads only the start of.
        board = contract(self.contract.map_name, self.contract.n_players)
        if state.observation_size != board.obs_size:
            raise ValueError(
                f"this agent plays {board.map_name} ({board.obs_size} observation "
                f"features), not a {state.observation_size}-feature board"
            )
        obs = torch.tensor(state.observation(state.current_player()), dtype=torch.float32)
        mask = torch.frombuffer(bytearray(state.legal_action_mask()), dtype=torch.uint8).bool()
        logits, value, margin = self.net(obs[None], mask[None])
        if self.potential is not None:
            value = value + self.potential(obs[None])
        return logits[0], float(value[0]), float(margin[0])

    def act(self, state: ttr_rust.State) -> int:
        logits, _, _ = self._forward(state)
        return int(logits.argmax())

    def explain(self, state: ttr_rust.State, top_k: int = 8) -> Explanation:
        logits, value, margin = self._forward(state)
        probs = torch.softmax(logits, -1)
        legal = int((logits > nets.MASKED / 2).sum())
        # By logit: the probability of a legal move far down is 0, like that of an illegal one.
        top = torch.topk(logits, min(top_k, legal)).indices.tolist()
        candidates = [
            Candidate(
                action=a,
                total=float(probs[a]),
                rule=None,
                terms=[("policy", float(probs[a]))],
                facts=[("logit", float(logits[a]))],
            )
            for a in top
        ]
        clipped = min(max(margin, -0.999999), 0.999999)
        return Explanation(
            tier=self.TIER,
            seat=state.current_player(),
            phase=state.phase_name,
            chosen=candidates[0].action,
            rule=None,
            context=[
                ("win_probability", (min(max(value, -1.0), 1.0) + 1.0) / 2.0),
                ("expected_margin", self.margin_scale * math.atanh(clipped)),
            ],
            candidates=candidates,
        )
