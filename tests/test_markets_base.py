"""New in v0.9.0: tests for the market-agnostic `markets.base` machinery
itself, exercised against a tiny, fully-synthetic `MarketFamily` -- the
actual point of splitting the interface out of `edge_survey.py` was to
make this machinery testable in isolation from any real WTI-specific
logic (which keeps its own, separately-tested coverage in
`tests/test_edge_survey.py`, now patched at `commodity_forecast.markets.wti`).
"""

from __future__ import annotations

import pytest

from commodity_forecast.kalshi_client import KalshiMarketQuote
from commodity_forecast.markets.base import (
    MarketFamily,
    MarketNotScorable,
    ProbabilityEstimate,
    SurveyedEdge,
    run_family_survey,
)


def _quote(
    ticker: str = "TOY-1",
    volume: float = 0.0,
    floor_strike: float | None = 100.0,
    yes_bid: float = 0.4,
    yes_ask: float = 0.6,
) -> KalshiMarketQuote:
    return KalshiMarketQuote(
        ticker=ticker,
        event_ticker="TOY",
        title="toy market",
        status="active",
        strike_type="greater",
        floor_strike=floor_strike,
        close_time="2026-11-01T00:00:00Z",
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=round(1.0 - yes_ask, 4),
        no_ask=round(1.0 - yes_bid, 4),
        volume=volume,
        open_interest=volume,
        result="",
    )


def test_market_family_is_abstract_and_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        MarketFamily()  # type: ignore[abstract]


class _ToyFamily(MarketFamily):
    """A tiny, fully-synthetic family used only to exercise
    `run_family_survey` in isolation -- no real forecaster, no real basis
    correction, no network calls of any kind."""

    series_ticker = "TOY"

    def __init__(
        self,
        quotes,
        unscorable_tickers=(),
        reference_price: float | None = 95.0,
        spot_data_age_days: float | None = None,
    ):
        self._quotes = quotes
        self._unscorable = set(unscorable_tickers)
        self._reference_price = reference_price
        self._spot_data_age_days = spot_data_age_days

    def list_open_markets(self):
        return self._quotes

    def estimate_probability(self, market: KalshiMarketQuote) -> ProbabilityEstimate:
        if market.ticker in self._unscorable:
            raise MarketNotScorable("synthetic: cannot score this one")
        return ProbabilityEstimate(
            our_probability=0.7,
            adjusted_strike=market.floor_strike,
            settlement_benchmark_matches_forecast=True,
            forecast_horizon_days=3,
            days_to_close=2.0,
            reference_price=self._reference_price,
            spot_data_age_days=self._spot_data_age_days,
        )


def test_run_family_survey_scores_every_real_market_the_family_can_handle():
    quotes = [_quote("TOY-1", volume=50.0), _quote("TOY-2", volume=0.0, floor_strike=120.0)]
    surveyed, skipped = run_family_survey(_ToyFamily(quotes))

    assert skipped == []
    assert len(surveyed) == 2
    assert all(isinstance(s, SurveyedEdge) for s in surveyed)

    first = surveyed[0]
    assert first.estimate.our_probability == pytest.approx(0.7)
    assert first.estimate.market_probability == pytest.approx(0.5)  # (0.4 + 0.6) / 2
    assert first.estimate.edge == pytest.approx(0.2)  # 0.7 - 0.5
    assert first.strike_distance_usd == pytest.approx(100.0 - 95.0)
    assert first.horizon_used == 3
    assert first.days_to_close == pytest.approx(2.0)

    second = surveyed[1]
    assert second.strike_distance_usd == pytest.approx(120.0 - 95.0)


def test_run_family_survey_threads_spot_data_age_into_the_stale_data_caveat():
    # Found 2026-12-11 (run 180, Known issue #114): a family's own
    # staleness signal must reach `compute_edge` through `run_family_survey`
    # for the honest caveat to actually fire on a real survey, not just in
    # a unit test of `compute_edge` alone.
    quotes = [_quote("TOY-1", volume=50.0)]
    surveyed, _ = run_family_survey(_ToyFamily(quotes, spot_data_age_days=5.0))
    assert any("stale spot data" in c for c in surveyed[0].estimate.caveats)
    assert surveyed[0].estimate.trustworthy is False


def test_run_family_survey_no_stale_data_caveat_when_family_reports_none():
    quotes = [_quote("TOY-1", volume=50.0)]
    surveyed, _ = run_family_survey(_ToyFamily(quotes, spot_data_age_days=None))
    assert not any("stale spot data" in c for c in surveyed[0].estimate.caveats)


def test_run_family_survey_records_a_plain_english_skip_reason_never_raises():
    quotes = [_quote("TOY-OK"), _quote("TOY-BAD")]
    surveyed, skipped = run_family_survey(_ToyFamily(quotes, unscorable_tickers=["TOY-BAD"]))

    assert len(surveyed) == 1
    assert surveyed[0].estimate.kalshi_ticker == "TOY-OK"
    assert len(skipped) == 1
    assert "TOY-BAD" in skipped[0]
    assert "synthetic: cannot score this one" in skipped[0]


def test_run_family_survey_marks_illiquid_market_untrustworthy_via_min_volume_for_trust():
    quotes = [_quote("TOY-ILLIQUID", volume=0.0)]
    surveyed, skipped = run_family_survey(_ToyFamily(quotes), min_volume_for_trust=1.0)

    assert skipped == []
    assert surveyed[0].estimate.trustworthy is False
    assert any("liquidity" in c for c in surveyed[0].estimate.caveats)


def test_run_family_survey_an_unexpected_exception_is_not_swallowed_as_a_skip():
    """`run_family_survey` only catches `MarketNotScorable` -- a real bug
    in a family's own `estimate_probability` (here, a bare `ValueError`)
    must still propagate as a real error, not get silently folded into
    `skipped` as if it were an honestly-declined market."""

    class _BuggyFamily(MarketFamily):
        series_ticker = "TOY"

        def list_open_markets(self):
            return [_quote("TOY-BUGGY")]

        def estimate_probability(self, market):
            raise ValueError("not a MarketNotScorable -- a real bug")

    with pytest.raises(ValueError, match="real bug"):
        run_family_survey(_BuggyFamily())


def test_strike_distance_is_nan_not_silently_zero_when_no_reference_price():
    """A family with no meaningful reference price (`reference_price=None`)
    must not have `run_family_survey` quietly treat that as a reference of
    0.0 -- "no reference" and "the market sits right at the money" are
    different, real facts, and the strike_distance_usd field must not
    conflate them."""
    quotes = [_quote("TOY-NO-REF")]
    surveyed, _ = run_family_survey(_ToyFamily(quotes, reference_price=None))

    assert len(surveyed) == 1
    assert surveyed[0].strike_distance_usd != surveyed[0].strike_distance_usd  # NaN != NaN


def test_settle_default_implementation_delegates_to_the_real_kalshi_client(monkeypatch):
    """`MarketFamily.settle`'s default implementation is generic across
    every family -- a ticker's settlement lookup doesn't depend on which
    family scored it -- so confirm it really calls through to
    `kalshi_client.fetch_market` rather than, say, silently returning the
    same (possibly stale) quote it was given."""
    seen_tickers = []

    def _fake_fetch_market(ticker):
        seen_tickers.append(ticker)
        return _quote(ticker, volume=999.0)

    monkeypatch.setattr("commodity_forecast.kalshi_client.fetch_market", _fake_fetch_market)

    family = _ToyFamily([])
    result = family.settle(_quote("TOY-TO-SETTLE"))

    assert seen_tickers == ["TOY-TO-SETTLE"]
    assert result.volume == 999.0


class _FlakyEmptyFamily(MarketFamily):
    """A synthetic family whose `list_open_markets()` returns a scripted
    sequence of results across successive calls -- used only to exercise
    `run_family_survey`'s 2026-10-27 empty-result retry safety net
    (real motivation: a same-session read-only re-check found 135 real
    open WTI-transformer markets and 12 real open Miami-temperature
    markets moments after a live scheduled run's own survey had recorded
    zero for both -- a real, transient empty-response blip, not a true
    "no markets open" state)."""

    series_ticker = "TOY"

    def __init__(self, results):
        self._results = list(results)
        self.call_count = 0

    def list_open_markets(self):
        self.call_count += 1
        if self.call_count <= len(self._results):
            return self._results[self.call_count - 1]
        return self._results[-1] if self._results else []

    def estimate_probability(self, market):
        return ProbabilityEstimate(
            our_probability=0.7,
            adjusted_strike=market.floor_strike,
            settlement_benchmark_matches_forecast=True,
            forecast_horizon_days=3,
            days_to_close=2.0,
            reference_price=95.0,
        )


def test_run_family_survey_retries_once_on_a_transient_empty_result_and_recovers(monkeypatch):
    """A first fetch that comes back empty should not be trusted outright
    -- exactly one retry should run, and a real result on that retry
    should be used rather than the spurious empty one."""
    monkeypatch.setattr("commodity_forecast.markets.base.time.sleep", lambda _seconds: None)

    real_quotes = [_quote("TOY-REAL-1"), _quote("TOY-REAL-2", floor_strike=120.0)]
    family = _FlakyEmptyFamily([[], real_quotes])

    surveyed, skipped = run_family_survey(family, empty_retry_delay=0.0)

    assert family.call_count == 2
    assert skipped == []
    assert [s.estimate.kalshi_ticker for s in surveyed] == ["TOY-REAL-1", "TOY-REAL-2"]


def test_run_family_survey_accepts_a_persistently_empty_result_after_one_retry():
    """When the series genuinely has no open markets, the retry should
    also come back empty, and `run_family_survey` should accept that as
    the real answer rather than retrying forever."""
    family = _FlakyEmptyFamily([[], []])

    surveyed, skipped = run_family_survey(family, empty_retry_delay=0.0)

    assert family.call_count == 2  # the initial call plus exactly one retry, no more
    assert surveyed == []
    assert skipped == []


def test_run_family_survey_retry_if_empty_false_disables_the_safety_net():
    """The default is on, but a caller who explicitly wants the old,
    no-retry behavior (e.g. a fast unit test, or a context where a retry
    delay is unwelcome) can still get it."""
    family = _FlakyEmptyFamily([[], [_quote("TOY-WOULD-HAVE-BEEN-FOUND")]])

    surveyed, skipped = run_family_survey(family, retry_if_empty=False)

    assert family.call_count == 1  # no retry attempted
    assert surveyed == []
    assert skipped == []


def test_run_family_survey_does_not_retry_when_the_first_result_is_already_non_empty():
    """The retry path must only fire on a genuinely empty first result --
    a family that already returned real markets should never see a second
    `list_open_markets()` call."""
    family = _FlakyEmptyFamily([[_quote("TOY-ALREADY-REAL")]])

    surveyed, skipped = run_family_survey(family, empty_retry_delay=0.0)

    assert family.call_count == 1
    assert len(surveyed) == 1
    assert skipped == []
