from dataclasses import FrozenInstanceError
from datetime import date

import numpy as np
import pandas as pd
import pytest

from osem.CurvesClass import Curves
from osem.MainLoop import (
    Holdings,
    discounted_liability_payments,
    holdings_market_value,
    portfolio_market_value,
    remaining_liability_payments,
)


T0 = date(2023, 4, 29)
T1 = date(2024, 4, 29)


@pytest.fixture
def equity_frames():
    price = pd.DataFrame({T0: [10.0, 20.0]}, index=[1, 2])
    units = pd.DataFrame({T0: [3.0, 4.0]}, index=[1, 2])
    return price, units


@pytest.fixture
def bond_frames():
    price = pd.DataFrame({T0: [95.0]}, index=[7])
    units = pd.DataFrame({T0: [2.0]}, index=[7])
    return price, units


def test_holdings_market_value(equity_frames):
    price, units = equity_frames
    assert holdings_market_value(price, units, T0) == pytest.approx(110.0)


def test_portfolio_market_value_adds_equities_and_bonds(
    equity_frames: tuple[pd.DataFrame, pd.DataFrame], bond_frames: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    eq_price, eq_units = equity_frames
    bd_price, bd_units = bond_frames
    asset_classes = [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)]
    assert portfolio_market_value(asset_classes, T0) == pytest.approx(300.0)


def test_portfolio_market_value_is_exactly_equities_plus_bonds() -> None:
    # The old two-class version returned equity MV + bond MV. Results.csv stays the same only if
    # the list version returns that number to the last digit, so this compares with ==, not approx.
    eq_price = pd.DataFrame({T0: [0.1, 0.7]}, index=["XXEQ00000014", "XXEQ00000022"])
    eq_units = pd.DataFrame({T0: [3.0, 0.3]}, index=["XXEQ00000014", "XXEQ00000022"])
    bd_price = pd.DataFrame({T0: [101.37]}, index=["XS0000000007"])
    bd_units = pd.DataFrame({T0: [0.1]}, index=["XS0000000007"])
    two_class_total = holdings_market_value(eq_price, eq_units, T0) + holdings_market_value(bd_price, bd_units, T0)
    assert portfolio_market_value([Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)], T0) == two_class_total


def test_portfolio_market_value_adds_any_number_of_asset_classes(
    equity_frames: tuple[pd.DataFrame, pd.DataFrame], bond_frames: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    # A third asset class, as the total return indices will be, needs no change to the function
    eq_price, eq_units = equity_frames
    bd_price, bd_units = bond_frames
    ix_price = pd.DataFrame({T0: [250.0]}, index=["XXIX00000011"])
    ix_units = pd.DataFrame({T0: [4.0]}, index=["XXIX00000011"])
    asset_classes = [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units), Holdings(ix_price, ix_units)]
    assert portfolio_market_value(asset_classes, T0) == pytest.approx(1300.0)


def test_portfolio_market_value_of_no_asset_classes_is_zero() -> None:
    assert portfolio_market_value([], T0) == 0.0


def test_holdings_cannot_be_pointed_at_other_tables(equity_frames: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    price, units = equity_frames
    equities = Holdings(price, units)
    with pytest.raises(FrozenInstanceError):
        setattr(equities, "units", pd.DataFrame())


def test_holdings_market_value_keeps_missing_price_visible(equity_frames):
    price, units = equity_frames
    price.loc[2, T0] = float("nan")
    assert pd.isna(holdings_market_value(price, units, T0))


def test_remaining_liability_payments_adds_all_dates():
    cash_flows = pd.DataFrame({T0: [5.0], T1: [7.0]}, index=[1])
    assert remaining_liability_payments(cash_flows) == pytest.approx(12.0)


def test_remaining_liability_payments_is_zero_when_all_expired():
    cash_flows = pd.DataFrame({T0: [5.0]}, index=[1]).drop(columns=[T0])
    assert remaining_liability_payments(cash_flows) == 0.0


@pytest.fixture
def curves() -> Curves:
    """Curves for years 0 and 1 of a term structure that rises from 1% to 4% over 20 years."""
    maturities = np.arange(1.0, 21.0)
    curves = Curves(ufr=0.04, precision=1e-10, tau=0.0001, initial_date=T0, country="Slovenia")
    curves.set_observed_term_structure(maturities, np.linspace(0.01, 0.04, 20))
    curves.calc_fwd_rates()
    curves.project_forward_rate(2)
    curves.calibrate_projected(2, 0.05, 0.5, 1000)
    return curves


@pytest.mark.parametrize("proj_period, current_date", [(0, T0), (1, T1)])
def test_discounted_liability_payments_uses_the_curve_of_the_date(
    curves: Curves, proj_period: int, current_date: date
) -> None:
    dates = [date(current_date.year + 2, 4, 29), date(current_date.year + 9, 10, 29)]
    cash_flows = pd.DataFrame({dates[0]: [5.0], dates[1]: [7.0]}, index=[1])
    expected = 0.0
    for payment_date, payment in zip(dates, (5.0, 7.0)):
        years = (payment_date - current_date).days / 365.25
        rate = curves.retrieve_rates(proj_period, np.array([years]), "Yield", 0.0)
        assert rate is not None
        expected += payment / (1 + rate["Yield"].iloc[0]) ** years
    value = discounted_liability_payments(cash_flows, current_date, proj_period, curves)
    assert value == pytest.approx(expected)
    assert value < remaining_liability_payments(cash_flows)


def test_discounted_liability_payments_is_zero_when_all_expired(curves: Curves) -> None:
    cash_flows = pd.DataFrame({T0: [5.0]}, index=[1]).drop(columns=[T0])
    assert discounted_liability_payments(cash_flows, T0, 0, curves) == 0.0
