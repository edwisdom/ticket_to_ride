"""The main rating: a fixed ladder of networks (`eval/ladder.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ticket_to_ride.eval import ladder

RATINGS = np.array([rung.rating for rung in ladder.LADDER])


def test_a_rating_is_recovered_from_the_scores_it_predicts() -> None:
    true = np.array([1500.0, 2155.0, 2400.0])
    scores = 1 / (1 + 10 ** ((RATINGS - true[:, None]) / 400))
    np.testing.assert_allclose(ladder.fit(scores, RATINGS), true, atol=1e-3)
    ends = ladder.fit(np.stack([np.zeros(len(RATINGS)), np.ones(len(RATINGS))]), RATINGS)
    np.testing.assert_allclose(ends, [0, 4000], atol=1e-3)


def test_an_agent_is_rated_from_its_own_games(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tiers stand in for the networks: rated against six H2s, H3 comes out above and H1 below."""
    same = tuple(ladder.Rung(f"r{i}", 1500.0, "") for i in range(6))
    monkeypatch.setattr(ladder, "LADDER", same)
    strong, weak = (ladder.rate(a, ["h2"] * 6, blocks=10, resamples=50) for a in ("h3", "h1"))
    assert weak.hi < 1500 < strong.lo <= strong.rating <= strong.hi
    assert [v.games for v in strong.versus] == [20] * 6
    assert {"eval/rating", "eval/rating_lo", "eval/ladder/r5"} <= set(strong.metrics())


def test_a_changed_network_is_refused(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    (tmp_path / f"{ladder.LADDER[0].name}.pt").write_bytes(b"another network")
    with pytest.raises(ValueError, match="not the network"):
        ladder.load(tmp_path)
