from datetime import date
import numpy as np
import pandas as pd
import pytest

import numpy.typing as npt

from osem.BondClasses import CorpBond, BondPortfolio
from osem.FrequencyClass import Frequency
from osem.SectorClass import Sector
from osem.MainLoop import (
    Holdings,
    assets_exhausted,
    create_cashflow_dataframe,
    find_terminated_positions,
    liquidate_positions,
    portfolio_market_value,
    portfolio_total_return,
    process_expired_cf,
    trade,
)
FloatArray = npt.NDArray[np.float64]

class FlatCurve:
    """Stand-in for Curves: flat annually compounded rate, same retrieve_rates signature."""

    def __init__(self, rate: float):
        self.rate = rate

    def retrieve_rates(self, proj_step: int, target_mat: FloatArray, type: str, spread: float) -> pd.DataFrame:
        target_mat = np.asarray(target_mat, dtype=float)
        return pd.DataFrame(data=(1 + self.rate + spread) ** (-target_mat), columns=["Discount"])


@pytest.fixture
def maturing_bond() -> CorpBond:
    # Annual 3% bond at par that pays its last coupon and notional on 1/3/2024,
    # inside the first projection year (29/4/2023 -> 29/4/2024).
    return CorpBond(
        asset_id="XS0000000007",
        nace="A1.4.5",
        sector=Sector.CONSUMER_GOODS,
        issuer="Test Issuer",
        issue_date=date(2020, 3, 1),
        maturity_date=date(2024, 3, 1),
        coupon_rate=0.03,
        notional_amount=100,
        spread_country=0.0,
        spread_sector=0.0,
        zspread=0.0,
        spread_stress=0.0,
        frequency=Frequency.ANNUAL,
        recovery_rate=0.4,
        default_probability=0.0,
        units=10,
        market_price=100,
    )


def test_portfolio_total_return_adds_back_asset_income():
    assert portfolio_total_return(start_market_value=1000.0, end_market_value=980.0, asset_income=50.0) == pytest.approx(0.03)


def test_portfolio_total_return_without_income_is_price_return():
    assert portfolio_total_return(start_market_value=1000.0, end_market_value=1050.0, asset_income=0.0) == pytest.approx(0.05)


def test_portfolio_total_return_rejects_a_portfolio_with_no_assets():
    # Used to fail with a bare ZeroDivisionError
    with pytest.raises(ValueError, match="held no assets"):
        portfolio_total_return(start_market_value=0.0, end_market_value=0.0, asset_income=0.0)


@pytest.mark.parametrize(
    "market_value, cash, expected",
    [
        (0.0, -500.0, True),  # Everything sold and still short
        (0.0, 30000.0, False),  # Everything sold or matured, with cash to spare
        (0.0, -5.8e-11, False),  # Rounding noise left by trade()
        (1000.0, -500.0, False),  # Assets left to sell
    ],
)
def test_assets_exhausted(market_value: float, cash: float, expected: bool):
    assert assets_exhausted(market_value, cash) is expected


def test_outflow_larger_than_the_portfolio_exhausts_the_assets():
    t0 = date(2023, 4, 29)
    eq_price = pd.DataFrame({t0: [100.0]}, index=["XXEQ00000014"])
    eq_units = pd.DataFrame({t0: [10.0]}, index=["XXEQ00000014"])
    bd_price = pd.DataFrame(columns=[t0], dtype=float)
    bd_units = pd.DataFrame(columns=[t0], dtype=float)
    bank_account = pd.DataFrame({t0: [-1500.0]})  # Owes more than the 1000 the portfolio is worth

    (eq_units, bd_units), bank_account = trade(t0, bank_account, [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)])

    market_value = portfolio_market_value([Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)], t0)
    cash = float(bank_account[t0].iloc[0])
    assert market_value == pytest.approx(0.0)
    assert cash == pytest.approx(-500.0)
    assert assets_exhausted(market_value, cash)


def _one_equity_portfolio(t0: date, cash: float):
    eq_price = pd.DataFrame({t0: [100.0]}, index=["XXEQ00000014"])
    eq_units = pd.DataFrame({t0: [10.0]}, index=["XXEQ00000014"])
    bd_price = pd.DataFrame(columns=[t0], dtype=float)
    bd_units = pd.DataFrame(columns=[t0], dtype=float)
    bank_account = pd.DataFrame({t0: [cash]})
    return eq_units, eq_price, bd_units, bd_price, bank_account


def test_trade_invests_a_surplus_by_default():
    t0 = date(2023, 4, 29)
    eq_units, eq_price, bd_units, bd_price, bank_account = _one_equity_portfolio(t0, 500.0)

    (eq_units, bd_units), bank_account = trade(t0, bank_account, [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)])

    assert float(eq_units.loc["XXEQ00000014", t0]) == pytest.approx(15.0)
    assert float(bank_account[t0].iloc[0]) == pytest.approx(0.0)


def test_trade_keeps_a_surplus_as_cash_when_told_not_to_invest_it():
    # What main does on the last date: the run ends with the cash left as cash
    t0 = date(2023, 4, 29)
    eq_units, eq_price, bd_units, bd_price, bank_account = _one_equity_portfolio(t0, 500.0)

    (eq_units, bd_units), bank_account = trade(
        t0, bank_account, [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)], invest_surplus=False
    )

    assert float(eq_units.loc["XXEQ00000014", t0]) == pytest.approx(10.0)
    assert float(bank_account[t0].iloc[0]) == pytest.approx(500.0)


def test_trade_still_covers_a_shortfall_when_told_not_to_invest_a_surplus():
    t0 = date(2023, 4, 29)
    eq_units, eq_price, bd_units, bd_price, bank_account = _one_equity_portfolio(t0, -300.0)

    (eq_units, bd_units), bank_account = trade(
        t0, bank_account, [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)], invest_surplus=False
    )

    assert float(eq_units.loc["XXEQ00000014", t0]) == pytest.approx(7.0)
    assert float(bank_account[t0].iloc[0]) == pytest.approx(0.0)


def _three_asset_classes(t0: date) -> list[Holdings]:
    # Equities worth 1000, bonds worth 1900 and a third asset class, as the total return
    # indices will be, worth 2100: 5000 in all
    equities = Holdings(
        price=pd.DataFrame({t0: [100.0]}, index=["XXEQ00000014"]),
        units=pd.DataFrame({t0: [10.0]}, index=["XXEQ00000014"]),
    )
    bonds = Holdings(
        price=pd.DataFrame({t0: [95.0]}, index=["XS0000000007"]),
        units=pd.DataFrame({t0: [20.0]}, index=["XS0000000007"]),
    )
    indices = Holdings(
        price=pd.DataFrame({t0: [50.0, 20.0]}, index=["XXIX00000011", "XXIX00000029"]),
        units=pd.DataFrame({t0: [30.0, 30.0]}, index=["XXIX00000011", "XXIX00000029"]),
    )
    return [equities, bonds, indices]


@pytest.mark.parametrize(
    "cash, factor",
    [
        (500.0, 1.1),  # A surplus of 10% of the portfolio buys 10% more of every position
        (-1000.0, 0.8),  # A shortfall of 20% of the portfolio sells 20% of every position
    ],
)
def test_trade_scales_every_asset_class_by_the_same_percentage(cash: float, factor: float) -> None:
    t0 = date(2023, 4, 29)
    asset_classes = _three_asset_classes(t0)
    units_before = [np.array(asset_class.units[t0], dtype=np.float64) for asset_class in asset_classes]
    bank_account = pd.DataFrame({t0: [cash]})

    units_after, bank_account = trade(t0, bank_account, asset_classes)

    # The units come back in the order the asset classes were given, as the same tables
    assert len(units_after) == 3
    for asset_class, before, after in zip(asset_classes, units_before, units_after):
        assert after is asset_class.units
        np.testing.assert_allclose(np.asarray(after[t0], dtype=np.float64), before * factor)
    assert float(bank_account[t0].iloc[0]) == pytest.approx(0.0)
    assert portfolio_market_value(asset_classes, t0) == pytest.approx(5000.0 + cash)


def test_bond_maturity_is_not_reported_as_loss(maturing_bond: CorpBond):
    """
    Regression test: a bond that matures during the period drops out of the cash-flow
    matrices, reprices to zero and has its coupon and notional credited to the bank account.
    The period return must count that cash; the old price-only return reported -100%.
    """
    t0 = date(2023, 4, 29)
    t1 = date(2024, 4, 29)

    bd_ptf = BondPortfolio({maturing_bond.asset_id: maturing_bond})
    cpn_flows = bd_ptf.create_coupon_flows(modelling_date=t0)
    not_flows = bd_ptf.create_maturity_flows()
    unique_cpn_dates = bd_ptf.unique_dates_profile(cpn_flows)
    unique_not_dates = bd_ptf.unique_dates_profile(not_flows)
    cpn_df = create_cashflow_dataframe(cf_dict=cpn_flows, unique_dates=unique_cpn_dates)
    not_df = create_cashflow_dataframe(cf_dict=not_flows, unique_dates=unique_not_dates)
    bd_price_df, bd_zspread_df, bd_units_df = bd_ptf.init_bond_portfolio_to_dataframe(modelling_date=t0)

    eq_price_df = pd.DataFrame(columns=[t0, t1], dtype=float)
    eq_units_df = pd.DataFrame(columns=[t0, t1], dtype=float)
    start_market_value = portfolio_market_value([Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df)], t0)

    # Same order of steps as the main loop in main.py
    bd_units_df[t1] = bd_units_df[t0]
    asset_income = 0.0
    cash, cpn_df, unique_cpn_dates = process_expired_cf(unique_dates=unique_cpn_dates, expiration_date=t1, cash_flows=cpn_df, units=bd_units_df)
    asset_income += cash
    matured_bd_ids = find_terminated_positions(unique_dates=unique_not_dates, expiration_date=t1, cash_flows=not_df)
    cash, not_df, unique_not_dates = process_expired_cf(unique_dates=unique_not_dates, expiration_date=t1, cash_flows=not_df, units=bd_units_df)
    asset_income += cash

    bd_price_df[t1] = bd_price_df[t0]
    bd_price_df = bd_ptf.price_bond_portfolio(
        coupon_df=cpn_df,
        notional_df=not_df,
        proj_period=1,
        curves=FlatCurve(0.03),
        bond_zspread_df=bd_zspread_df,
        bond_price_df=bd_price_df,
        date_of_interest=t1,
    )
    end_market_value = portfolio_market_value([Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df)], t1)

    # The mechanism behind the bug: no flows left, so the bond reprices to zero
    assert bd_price_df.loc["XS0000000007", t1] == pytest.approx(0.0)
    assert end_market_value == pytest.approx(0.0)
    assert end_market_value / start_market_value - 1 == pytest.approx(-1.0)

    # The coupon and notional were received as cash: 10 units x (3 + 100)
    assert asset_income == pytest.approx(1030.0)
    assert portfolio_total_return(start_market_value, end_market_value, asset_income) == pytest.approx(0.03)

    # The matured position is closed rather than left with units at a zero price
    assert matured_bd_ids == ["XS0000000007"]
    bd_units_df = liquidate_positions(units=bd_units_df, asset_ids=matured_bd_ids, current_date=t1)
    assert bd_units_df.loc["XS0000000007", t1] == 0.0
    assert bd_units_df.loc["XS0000000007", t0] == 10
