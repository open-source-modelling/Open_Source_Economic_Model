"""Tests for TotalReturnIndexPortfolio."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from osem.IndexClasses import TotalReturnIndex, TotalReturnIndexPortfolio, indices_by_asset_id
from osem.MainLoop import Holdings, portfolio_market_value
from osem.SectorClass import Sector

T0 = date(2023, 4, 29)


@pytest.fixture
def financials() -> TotalReturnIndex:
    return TotalReturnIndex(
        asset_id="XXIX00000029", nace="K", sector=Sector.FINANCIALS, units=10, market_price=145, total_return_rate=0.06, index_fee=0.0025
    )


@pytest.fixture
def utilities() -> TotalReturnIndex:
    return TotalReturnIndex(
        asset_id="XXIX00000045", nace="D", sector=Sector.UTILITIES, units=20, market_price=180, total_return_rate=0.045, index_fee=0.003
    )


def test_is_empty() -> None:
    assert TotalReturnIndexPortfolio().is_empty()
    assert TotalReturnIndexPortfolio(None).is_empty()


def test_not_is_empty(financials: TotalReturnIndex) -> None:
    assert not TotalReturnIndexPortfolio({financials.asset_id: financials}).is_empty()


def test_add_keys_each_index_by_its_asset_id(financials: TotalReturnIndex, utilities: TotalReturnIndex) -> None:
    portfolio = TotalReturnIndexPortfolio()

    portfolio.add(financials)
    portfolio.add(utilities)

    assert portfolio.indices == {"XXIX00000029": financials, "XXIX00000045": utilities}


def test_sectors_lists_every_index_in_dataframe_order(financials: TotalReturnIndex, utilities: TotalReturnIndex) -> None:
    portfolio = TotalReturnIndexPortfolio(indices_by_asset_id([financials, utilities]))

    sectors = portfolio.sectors()

    assert list(sectors.items()) == [("XXIX00000029", Sector.FINANCIALS), ("XXIX00000045", Sector.UTILITIES)]
    # The same ids, in the same order, as the rows of the portfolio's DataFrames
    _, _, units = portfolio.init_index_portfolio_to_dataframe(T0)
    assert list(sectors) == list(units.index)


def test_sectors_of_an_empty_portfolio() -> None:
    assert TotalReturnIndexPortfolio().sectors() == {}


def test_init_index_portfolio_to_dataframe(financials: TotalReturnIndex, utilities: TotalReturnIndex) -> None:
    portfolio = TotalReturnIndexPortfolio(indices_by_asset_id([financials, utilities]))

    price, growth_rate, units = portfolio.init_index_portfolio_to_dataframe(T0)

    for frame in (price, growth_rate, units):
        assert list(frame.index) == ["XXIX00000029", "XXIX00000045"]
        assert list(frame.columns) == [T0]
        # Floats even though these inputs are whole numbers: the loop writes floats into them
        assert frame[T0].dtype == np.float64
    # The fee only changes the growth: prices and units are the inputs
    assert list(price[T0]) == [145.0, 180.0]
    assert list(units[T0]) == [10.0, 20.0]


def test_growth_rate_is_net_of_each_index_own_fee(financials: TotalReturnIndex, utilities: TotalReturnIndex) -> None:
    portfolio = TotalReturnIndexPortfolio(indices_by_asset_id([financials, utilities]))

    _, growth_rate, _ = portfolio.init_index_portfolio_to_dataframe(T0)

    assert list(growth_rate[T0]) == pytest.approx([1.06 * (1 - 0.0025) - 1, 1.045 * (1 - 0.003) - 1])


def test_indices_with_the_same_return_grow_apart_by_their_fees(financials: TotalReturnIndex) -> None:
    costlier = replace(financials, asset_id="XXIX00000037", index_fee=0.006)
    portfolio = TotalReturnIndexPortfolio(indices_by_asset_id([financials, costlier]))

    _, growth_rate, _ = portfolio.init_index_portfolio_to_dataframe(T0)

    # Both return 6% a year before fees; each keeps what its own fee leaves
    assert growth_rate[T0].loc["XXIX00000029"] == pytest.approx(1.06 * (1 - 0.0025) - 1)
    assert growth_rate[T0].loc["XXIX00000037"] == pytest.approx(1.06 * (1 - 0.006) - 1)


def test_market_value_of_the_dataframes(financials: TotalReturnIndex, utilities: TotalReturnIndex) -> None:
    portfolio = TotalReturnIndexPortfolio(indices_by_asset_id([financials, utilities]))

    price, _, units = portfolio.init_index_portfolio_to_dataframe(T0)

    # 10 x 145 + 20 x 180, valued the way the main loop values every asset class
    assert portfolio_market_value([Holdings(price, units)], T0) == pytest.approx(5050.0)


def test_empty_portfolio_gives_empty_dataframes_worth_zero() -> None:
    price, growth_rate, units = TotalReturnIndexPortfolio().init_index_portfolio_to_dataframe(T0)

    for frame in (price, growth_rate, units):
        assert isinstance(frame, pd.DataFrame)
        assert frame.empty
        assert list(frame.columns) == [T0]
    # So a run whose index file holds no indices can still pass the index tables to portfolio_market_value
    assert portfolio_market_value([Holdings(price, units)], T0) == 0.0
