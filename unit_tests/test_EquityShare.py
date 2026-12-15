import datetime
import numpy as np
import pandas as pd
import pytest

import numpy.typing as npt
from dataclasses import replace

from osem.CurvesClass import Curves
from osem.EquityClasses import EquityShare
import osem.FrequencyClass as FrequencyClass
from osem.SectorClass import Sector


@pytest.fixture
def equity_share() -> EquityShare:
    asset_id = "XXEQ00000014"
    nace = "A.1.2"
    issuer = "Open Source Modelling"
    issue_date = datetime.date(2015, 12, 1)
    dividend_yield = 0.03
    frequency = FrequencyClass.Frequency.QUARTERLY
    units= 1
    market_price = 12.6
    growth_rate = 0.01

    equity_share = EquityShare(asset_id=asset_id, nace=nace,
                               sector=Sector.CONSUMER_GOODS,
                               issuer=issuer
                               , issue_date=issue_date
                               , dividend_yield=dividend_yield
                               , frequency=frequency
                               , units =units
                               , market_price=market_price
                               , growth_rate=growth_rate
                               , spread_country=0.0
                               , spread_sector=0.0
                               , spread_stress=0.0
                               )
    return equity_share


def test_construct():
    asset_id = "XXEQ00000014"
    nace = "A.1.2"
    issuer = "Open Source Modelling"
    issue_date = datetime.date(2015, 12, 1)
    dividend_yield = 0.03
    frequency = FrequencyClass.Frequency.QUARTERLY
    units = 1
    market_price = 12.6
    growth_rate = 0.02

    test_share_1 = EquityShare(asset_id=asset_id
                               , nace=nace
                               , sector=Sector.CONSUMER_GOODS
                               , issuer=issuer
                               , issue_date=issue_date
                               , dividend_yield=dividend_yield
                               , frequency=frequency
                               , units = units
                               , market_price=market_price
                               , growth_rate=growth_rate
                               , spread_country=0.0
                               , spread_sector=0.0
                               , spread_stress=0.0
                               )

    assert test_share_1.asset_id == asset_id
    assert test_share_1.nace == nace
    assert test_share_1.sector == Sector.CONSUMER_GOODS
    assert test_share_1.issuer == issuer
    assert test_share_1.issue_date == issue_date
    assert test_share_1.dividend_yield == dividend_yield
    assert test_share_1.frequency == frequency
    assert test_share_1.units == units
    assert test_share_1.market_price == market_price
    assert test_share_1.growth_rate == growth_rate


def test_dividend_dates(equity_share: EquityShare):
    modelling_date = datetime.date(2023, 7, 24)
    end_date = datetime.date(2023 + 49, 12, 31)
    dividend_dates = list(equity_share.generate_dividend_dates(modelling_date, end_date))
    assert dividend_dates[0] == datetime.date(2023, 9, 1)
    assert dividend_dates[1] == datetime.date(2023, 12, 1)
    assert dividend_dates[-1] <= end_date


def test_dividend_dates_keep_issue_day_after_february(equity_share: EquityShare):
    issue = datetime.date(2023, 1, 30)
    end = datetime.date(2023, 3, 30)
    share = replace(equity_share, issue_date=issue, frequency=FrequencyClass.Frequency.MONTHLY)
    assert list(share.generate_dividend_dates(issue, end)) == [issue, datetime.date(2023, 2, 28), end]


def test_dividend_amount(equity_share: EquityShare):
    # dividend_yield is the yield per payment, not annualised, so no division by the frequency
    market_price = 100.0
    dividend = equity_share.dividend_amount(market_price=market_price)
    manual_calculation_dividend = market_price * 0.03
    assert dividend == manual_calculation_dividend


def test_terminal_amount_calculation(equity_share: EquityShare):
    """
    Capitalised market value is equal to the market value of a stock
    """
    market_value = 100
    function_calc = equity_share.terminal_amount(market_value)
    assert function_calc == market_value


def _make_equity_share(frequency: FrequencyClass.Frequency) -> EquityShare:
    return EquityShare(
        asset_id="XXEQ00000014",
        nace="A.1.2",
        sector=Sector.CONSUMER_GOODS,
        issuer="Open Source Modelling",
        issue_date=datetime.date(2015, 12, 1),
        dividend_yield=0.03,
        frequency=frequency,
        units=1,
        market_price=12.6,
        growth_rate=0.01,
        spread_country=0.0,
        spread_sector=0.0,
        spread_stress=0.0,
    )


@pytest.mark.parametrize(
    "frequency",
    [
        FrequencyClass.Frequency.ANNUAL,
        FrequencyClass.Frequency.BIANNUAL,
        FrequencyClass.Frequency.TRIANNUAL,
        FrequencyClass.Frequency.QUARTERLY,
        FrequencyClass.Frequency.MONTHLY,
        1,
        2,
        3,
        4,
        12,
    ],
)
def test_valid_frequency_accepted(frequency: FrequencyClass.Frequency):
    equity_share = _make_equity_share(frequency)
    assert equity_share.frequency == frequency


@pytest.mark.parametrize("frequency", [0, -1, 5, 13, 24, 365])
def test_invalid_frequency_rejected_at_construction(frequency: FrequencyClass.Frequency):
    """
    Regression test: generate_dividend_dates() computes
    relativedelta(months=(12 // self.frequency)). Any frequency > 12 makes
    12 // frequency evaluate to 0, producing a zero-length step that never
    advances the date and hangs generate_dividend_dates() (and everything
    downstream of it, such as create_single_cash_flows) in an infinite loop.
    A bad Frequency value from a data-entry error must be rejected immediately
    at construction time instead of causing a hang later on.
    """
    with pytest.raises(ValueError):
        _make_equity_share(frequency)


@pytest.mark.parametrize("asset_id", ["", "   ", 1])  # Asset ids were integers before they became text
def test_invalid_asset_id_rejected_at_construction(asset_id: object):
    with pytest.raises(ValueError, match="Asset ID must be a non-empty string"):
        replace(_make_equity_share(FrequencyClass.Frequency.ANNUAL), asset_id=asset_id)


@pytest.mark.parametrize(
    "sector, message",
    [
        ("Consumer Goods", "Sector of asset XXEQ00000014 must be a Sector"),  # The text, not the Sector member
        (None, "Sector of asset XXEQ00000014 must be a Sector"),
        (Sector.GOVERNMENT, "Sector of asset XXEQ00000014 is Government"),
    ],
)
def test_invalid_sector_rejected_at_construction(sector: object, message: str):
    with pytest.raises(ValueError, match=message):
        replace(_make_equity_share(FrequencyClass.Frequency.ANNUAL), sector=sector)


class FlatCurve(Curves):
    """Stand-in for Curves with a flat annually compounded rate."""

    def __init__(self, rate: float, ufr: float = 0.035):
        # Curves.__init__ is not called on purpose: the stand-in needs only these two fields.
        self.rate = rate
        self.ufr = ufr  # bisection_growth reads curves.ufr as the terminal rate

    def retrieve_rates(self, proj_step: int, target_mat: npt.NDArray[np.float64], type: str, spread: float) -> pd.DataFrame:
        return pd.DataFrame(data=(1 + self.rate + spread) ** (-target_mat), columns=["Discount"])

def test_price_share_returns_a_plain_float(equity_share: EquityShare):
    """
    price_share used to sum a 2-D frame with the builtin sum(), which adds the rows
    and returns one total per column. That gave a 1-element array rather than a
    number: it could not be formatted, it made callers subscript the result with
    [0], and it would have silently returned a vector had the frame ever gained a
    second column.
    """
    modelling_date = datetime.date(2023, 4, 29)
    end_date = datetime.date(2033, 4, 29)
    curve = FlatCurve(0.03)

    dividends = equity_share.create_single_cash_flows(modelling_date, end_date, equity_share.growth_rate)
    terminal = equity_share.create_single_terminal(modelling_date, end_date, equity_share.growth_rate)

    price = equity_share.price_share(dividends, terminal, modelling_date, 0, curve)

    assert type(price) is float
    assert price > 0
    _ = f"{price:.2f}"          # must not raise: a 1-element array raises TypeError here
    assert isinstance(price > 0, bool)


def test_bisection_growth_recovers_the_market_price(equity_share: EquityShare):
    modelling_date = datetime.date(2023, 4, 29)
    end_date = datetime.date(2033, 4, 29)
    curve = FlatCurve(0.03)

    growth = equity_share.bisection_growth(-1, 1, modelling_date, end_date, 0, curve, 1e-8, 100000)

    dividends = equity_share.create_single_cash_flows(modelling_date, end_date, growth)
    terminal = equity_share.create_single_terminal(modelling_date, end_date, growth)
    price = equity_share.price_share(dividends, terminal, modelling_date, 0, curve)

    assert price == pytest.approx(equity_share.market_price, abs=1e-5)


@pytest.mark.parametrize("x_start, x_end", [(0.5, 0.6), (-0.9, -0.8)])
def test_bisection_growth_raises_when_no_solution_in_bracket(equity_share: EquityShare, x_start: float, x_end: float):
    """
    The share prices above its market price across the first bracket and below it across the
    second. Without the bracket check, both cases returned a value next to x_end as if it were
    a calibrated growth rate.
    """
    modelling_date = datetime.date(2023, 4, 29)
    end_date = datetime.date(2033, 4, 29)
    curve = FlatCurve(0.03)

    with pytest.raises(ValueError, match="no solution"):
        equity_share.bisection_growth(x_start, x_end, modelling_date, end_date, 0, curve, 1e-8, 100000)
