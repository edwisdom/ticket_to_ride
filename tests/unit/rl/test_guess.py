"""The guess at the other side's tickets (`rl/guess.py`).

On the mini board with an untrained network: what is tested is that a guess adds up, not that it
is any good. That it reads nothing its seat cannot see is `Record`'s promise, and `record.rs`
tests it.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
import ttr_rust

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from ticket_to_ride.rl import nets, ticket_net  # noqa: E402 -- after the torch skip
from ticket_to_ride.rl.encode import contract, route_inputs, rule_inputs  # noqa: E402
from ticket_to_ride.rl.guess import Guess, Ours, Settings  # noqa: E402

GAME = ttr_rust.Game("mini", 2)
MOVES = [GAME.decode_action(action) for action in range(GAME.num_distinct_actions)]
OBS_SIZE = contract("mini").obs_size
#: Where the observation ended before its last two blocks.
OLDER_SIZE = next(block[3] for block in ttr_rust.obs_spec("mini") if block[0] == "public")
QUICK = Settings(histories=8)


KINDS = [
    "plain",
    "with a route scorer",
    "with a route rule",
    "with a route scorer and a route rule",
]


@pytest.fixture(scope="module", params=KINDS)
def net(request: pytest.FixtureRequest) -> nets.MLPPolicy:
    """Of a size of its own, and from before the observation grew: it reads the start of one. Its
    route scorer or route rule, if it has one, reads to the end."""
    torch.manual_seed(7)
    routes = {"hidden": 8, **route_inputs("mini", 99)} if "scorer" in request.param else None
    rule = rule_inputs("mini") if "rule" in request.param else None
    net = nets.MLPPolicy(OLDER_SIZE, GAME.num_distinct_actions, [24, 16], routes=routes, rule=rule)
    if net.routes is not None:
        torch.nn.init.normal_(net.routes.score.weight)
    if net.rule is not None:
        torch.nn.init.normal_(net.rule.counts.weight)
    return net.eval()


def _game(seed: int) -> list[tuple[ttr_rust.State, int]]:
    """Every decision of a game between random players, and then the end of it."""
    rng = random.Random(seed)
    state = GAME.new_initial_state(seed)
    played = []
    while not state.is_terminal():
        action = rng.choice(state.legal_actions())
        played.append((state.clone(), action))
        state.step(action)
    return [*played, (state, -1)]


def _late(seed: int) -> list[tuple[ttr_rust.State, ttr_rust.Record]]:
    """Positions once both sides hold tickets, and what the seat to move has seen."""
    states = [state for state, _ in _game(seed)[2:-1]]
    return [(state, GAME.record(state, state.current_player())) for state in states]


def _undrawn(seed: int) -> ttr_rust.Record:
    """The last of those in which the other side has drawn no tickets since the opening."""
    return [record for _, record in _late(seed) if record.held == record.kept][-1]


def _mask(tickets: bytes | tuple[int, ...]) -> int:
    return sum(1 << ticket for ticket in tickets)


def _tickets(mask: int) -> list[int]:
    return [ticket for ticket in range(32) if mask >> ticket & 1]


def _stream(seed: int) -> ttr_rust.Rng:
    return ttr_rust.Rng.stream(seed, "guess")


def _cards(record: ttr_rust.Record, n: int, seed: int) -> np.ndarray:
    """The card histories that a guess with this stream is made on."""
    cards = np.frombuffer(record.card_histories(n, _stream(seed)), np.uint8)
    return cards.reshape(n, 1 + len(record.actions()), -1)


def _policy(net: nets.MLPPolicy, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """What the whole network makes of one position."""
    with torch.inference_mode():
        logits, _, _ = net(
            torch.tensor(np.stack([obs, obs])), torch.tensor(np.stack([mask, mask])).bool()
        )
    return torch.softmax(logits[0].double(), -1).numpy()


# -- The two together ----------------------------------------------------------


def test_a_guess_gives_every_hand_the_other_side_may_hold_a_chance(net: nets.MLPPolicy) -> None:
    ask, anyone = Guess(net, "mini", QUICK), ticket_net.load()
    sizes, drew = Counter[int](), 0
    for seed in range(8):
        for state, record in _late(seed)[::4]:
            real = state.tickets_of(1 - state.current_player())
            sizes[len(real)] += 1
            guessed = ask(record, _stream(seed))
            if len(real) > ttr_rust.LISTED:
                assert guessed is None
                continue
            assert guessed is not None
            hands, p = guessed
            listed = combinations(_tickets(record.possible), len(real))
            assert hands.tolist() == sorted(map(_mask, listed)) and _mask(real) in hands
            assert p.sum() == pytest.approx(1.0) and p.min() >= 0.99 * QUICK.even / len(p)
            # The same question, the same answer, to the last bit.
            again = ask(record, _stream(seed))
            assert again is not None and again[1].tobytes() == p.tobytes()
            if record.held != record.kept:  # Our network never draws, so it is not asked.
                drew += 1
                says = 0.95 * anyone.guess(record)[1] + 0.05 / len(p)
                assert p == pytest.approx(says, rel=1e-12)
    # Guard the guard: hands of every size that is treated in its own way came up.
    assert all(sizes[size] > 5 for size in (2, 3, 4)) and max(sizes) > ttr_rust.LISTED and drew > 5


def test_our_network_counts_for_as_much_as_it_explains_the_play(net: nets.MLPPolicy) -> None:
    record = _undrawn(1)
    claims = sum(a is not None and MOVES[a].kind == "claim" for a in record.actions())
    assert claims > 3
    hands, anyone = ticket_net.load().guess(record)
    alone, trust = Ours(net, "mini", QUICK)(record, hands, _stream(1))
    assert 0.0 < trust < 1.0 and alone.sum() == pytest.approx(1.0)
    guessed = Guess(net, "mini", QUICK)(record, _stream(1))
    assert guessed is not None
    blend = trust * alone + (1.0 - trust) * anyone
    assert guessed[1] == pytest.approx(0.95 * blend + 0.05 / len(hands), rel=1e-12)
    # A stranger who finds each claim a hundred times less likely is believed that much less.
    steady = replace(QUICK, stranger=QUICK.stranger - np.log(100.0))
    same, more = Ours(net, "mini", steady)(record, hands, _stream(1))
    assert same.tobytes() == alone.tobytes()
    assert np.log(more / (1 - more)) - np.log(trust / (1 - trust)) == pytest.approx(
        claims * np.log(100.0)
    )


def test_before_the_other_side_has_chosen_there_is_nothing_to_guess(net: nets.MLPPolicy) -> None:
    record = GAME.record(GAME.new_initial_state(1), 0)
    assert Guess(net, "mini", QUICK)(record, _stream(1)) is None


# -- Our own network -----------------------------------------------------------


def test_it_multiplies_what_the_network_says_of_the_opening_and_of_every_claim(
    net: nets.MLPPolicy,
) -> None:
    """A hand at a time and a claim at a time, by the whole network."""
    ours = Ours(net, "mini", QUICK)
    sizes, most, n = Counter[int](), 0, QUICK.histories
    for seed in range(8):
        record = _undrawn(seed)
        sizes[record.held] += 1
        hands, _ = ticket_net.load().guess(record)
        cards = _cards(record, n, seed)

        obs, legal = np.empty((1, OBS_SIZE), np.float32), np.empty(len(MOVES), np.uint8)
        chose, offers = Counter[int](), list(combinations(_tickets(record.offered), 3))
        for j, offer in enumerate(offers):
            record.encode_opening(np.array(offer, np.uint8), cards[j % n, 0], obs, legal)
            for action, chance in enumerate(_policy(net, obs[0], legal)):
                hand = _mask(tuple(offer[slot] for slot in MOVES[action].offer_indices))
                chose[hand] += chance / len(offers)
        kept = ours.kept(record, hands, cards[:, 0])
        assert kept == pytest.approx([chose[hand] for hand in hands.tolist()])

        moves = [(i, a) for i, a in enumerate(record.actions()) if a is not None]
        claims = [(i, a) for i, a in moves if MOVES[a].kind == "claim"]
        most = max(most, len(claims))
        played = ours.played(record, hands, cards)
        assert played.shape == (n, len(hands))
        last = len(hands) - 1
        for m, h in ((0, 0), (n - 1, 0), (0, last), (n - 1, last // 2)):
            total = 0.0
            for i, action in claims:
                rows = np.empty((2, OBS_SIZE), np.float32)
                record.encode_decision(i, hands[h : h + 1], cards[m, 1 + i], rows, legal)
                assert legal[action], "a history that could not pay for the claim"
                chance = _policy(net, rows[0], legal)[action]
                total += np.log((1 - QUICK.claim) * chance + QUICK.claim / 20)
            assert played[m, h] == pytest.approx(total, abs=1e-4)

        # A hand's chance is that of its opening times the mean over whole histories, and what
        # they add up to is held against a stranger's.
        whole = (0.95 * kept + 0.05 / len(hands)) * np.exp(played).mean(0)
        p, trust = ours(record, hands, _stream(seed))
        assert p == pytest.approx(whole / whole.sum())
        stranger = np.exp(QUICK.stranger * len(claims))
        assert trust == pytest.approx(whole.sum() / (whole.sum() + stranger))
    assert sizes[2] and sizes[3] and most > 5


def test_only_the_likeliest_hands_are_tried_on_every_history(net: nets.MLPPolicy) -> None:
    """They get what trying every hand would give them. The others count as if every history had
    gone like the first ones, so that being tried less does not make them less likely."""
    record, screen = _undrawn(6), QUICK.screen
    hands, _ = ticket_net.load().guess(record)
    cards = _cards(record, QUICK.histories, 6)
    every = Ours(net, "mini", QUICK).played(record, hands, cards)
    assert 10 < len(hands) <= QUICK.finalists, "every hand is tried, on so small a board"
    some = Ours(net, "mini", replace(QUICK, finalists=10)).played(record, hands, cards)

    likeliest = np.zeros(len(hands), bool)
    likeliest[np.argsort(-np.exp(every[:screen]).sum(0))[:10]] = True
    assert some[:, likeliest] == pytest.approx(every[:, likeliest], abs=1e-4)
    for history in range(len(some)):
        first = every[history % screen]
        assert np.array_equal(some[history, ~likeliest], first[~likeliest])
