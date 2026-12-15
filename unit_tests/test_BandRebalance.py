"""Tests for nearest_banded_values, rebalance_to_bands, asset_class_market_values and allocation_band_breaches."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from osem.AllocationClasses import AllocationBand, AllocationBands, AssetClass
from osem.MainLoop import (
    BandedPartition,
    Holdings,
    allocation_band_breaches,
    asset_class_market_values,
    nearest_banded_values,
    portfolio_market_value,
    rebalance_to_bands,
    sector_market_values,
)
from osem.SectorClass import Sector

T0 = date(2024, 4, 29)


def _holdings(values: dict[str, float]) -> Holdings:
    # Price 2 for every position, so the units are half the values
    ids = list(values)
    price = pd.DataFrame({T0: [2.0] * len(ids)}, index=ids)
    units = pd.DataFrame({T0: [value / 2.0 for value in values.values()]}, index=ids)
    return Holdings(price, units)


@pytest.fixture
def portfolio() -> tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]:
    equities = _holdings({"EQ_FIN": 300.0, "EQ_TECH": 300.0, "EQ_IND": 100.0})
    bonds = _holdings({"GOV": 200.0, "CORP_IND": 50.0, "CORP_FIN": 50.0})
    classes = {
        "EQ_FIN": AssetClass.EQUITY, "EQ_TECH": AssetClass.EQUITY, "EQ_IND": AssetClass.EQUITY,
        "GOV": AssetClass.GOVERNMENT_BOND, "CORP_IND": AssetClass.CORPORATE_BOND, "CORP_FIN": AssetClass.CORPORATE_BOND,
    }
    sectors = {
        "EQ_FIN": Sector.FINANCIALS, "EQ_TECH": Sector.TECHNOLOGY, "EQ_IND": Sector.INDUSTRIALS,
        "GOV": Sector.GOVERNMENT, "CORP_IND": Sector.INDUSTRIALS, "CORP_FIN": Sector.FINANCIALS,
    }
    return [equities, bonds], classes, sectors


def _bank() -> pd.DataFrame:
    return pd.DataFrame({T0: [5.0]})


def _value(holdings: Holdings, asset_id: str) -> float:
    return float(holdings.units[T0].loc[asset_id] * holdings.price[T0].loc[asset_id])


def test_asset_class_market_values(portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]) -> None:
    holdings, classes, _ = portfolio
    assert asset_class_market_values(holdings, classes, T0) == {
        AssetClass.EQUITY: 700.0,
        AssetClass.CORPORATE_BOND: 100.0,
        AssetClass.GOVERNMENT_BOND: 200.0,
        AssetClass.TOTAL_RETURN_INDEX: 0.0,
    }


def test_breaches_are_found_on_weights(portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]) -> None:
    holdings, classes, sectors = portfolio
    equity_band = AllocationBand(AssetClass.EQUITY, 0.0, 0.6)  # holds 70%
    financials_band = AllocationBand(Sector.FINANCIALS, 0.35, 0.4)  # holds 35%, on the edge
    bands = AllocationBands([equity_band, financials_band])
    assert allocation_band_breaches(holdings, classes, sectors, bands, T0) == [equity_band]


def test_no_bands_trades_nothing(portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]) -> None:
    holdings, classes, sectors = portfolio
    before: list[pd.DataFrame] = [h.units.copy() for h in holdings]
    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, AllocationBands())
    assert result.sales == 0.0 and result.breaches == []
    for units, old in zip(result.units, before):
        pd.testing.assert_frame_equal(units, old)


def test_weights_inside_their_bands_trade_nothing(portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]) -> None:
    holdings, classes, sectors = portfolio
    before: list[pd.DataFrame] = [h.units.copy() for h in holdings]
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.5, 0.8)])
    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands)
    assert result.sales == 0.0
    for units, old in zip(result.units, before):
        pd.testing.assert_frame_equal(units, old)


def test_one_breached_band_goes_back_to_its_edge_and_the_rest_scale_together(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.0, 0.6)])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands)

    equities, bonds = holdings
    # Equities from 700 to the 60% edge, 600, each share by the same percentage
    assert _value(equities, "EQ_FIN") == pytest.approx(300.0 * 600 / 700)
    assert _value(equities, "EQ_IND") == pytest.approx(100.0 * 600 / 700)
    # The 100 sold buys the bonds, all scaled by 400 / 300
    assert _value(bonds, "GOV") == pytest.approx(200.0 * 4 / 3)
    assert _value(bonds, "CORP_IND") == pytest.approx(50.0 * 4 / 3)
    assert result.sales == pytest.approx(100.0)
    assert result.breaches == []
    # Cash-neutral
    assert portfolio_market_value(holdings, T0) == pytest.approx(1000.0)
    assert float(result.bank_account[T0].iloc[0]) == pytest.approx(5.0)


def test_asset_class_and_sector_bands_on_the_same_cells(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    # Corporate bonds must reach 15%, but Industrials may hold only 10%. The corporate bonds are
    # half in Industrials, so Industrials equities must be sold to make room
    holdings, classes, sectors = portfolio
    bands = AllocationBands([
        AllocationBand(AssetClass.CORPORATE_BOND, 0.15, 1.0),
        AllocationBand(Sector.INDUSTRIALS, 0.0, 0.10),
    ])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands)

    assert result.breaches == []
    values = asset_class_market_values(holdings, classes, T0)
    sector_values = sector_market_values(holdings, sectors, T0)
    assert values[AssetClass.CORPORATE_BOND] == pytest.approx(150.0)
    assert sector_values[Sector.INDUSTRIALS] == pytest.approx(100.0)
    assert portfolio_market_value(holdings, T0) == pytest.approx(1000.0)


def test_shared_cell_that_must_be_emptied() -> None:
    # Corporate bonds are all in Industrials, and need 10% while Industrials may hold only 10%:
    # the only answer is to sell every Industrials equity. Plain alternating projection stalled here
    sizes = np.array([5.0, 5.0, 90.0])  # Corporate Industrials, Equity Industrials, Equity Technology
    by_class = BandedPartition(np.array([0, 1, 1]), np.array([10.0, 0.0]), np.array([100.0, 100.0]))
    by_sector = BandedPartition(np.array([0, 0, 1]), np.array([0.0, 0.0]), np.array([10.0, 100.0]))

    values = nearest_banded_values(sizes, [by_class, by_sector])

    np.testing.assert_allclose(values, [10.0, 0.0, 90.0], atol=1e-9)


def test_nearest_banded_values_matches_least_squares_by_hand() -> None:
    # One partition, group 0 above its 50% max. The 10 sold is spread over groups 1 and 2 in
    # proportion to their size, and the cells of group 0 shrink in proportion too
    sizes = np.array([40.0, 20.0, 30.0, 10.0])
    partition = BandedPartition(np.array([0, 0, 1, 2]), np.array([0.0, 0.0, 0.0]), np.array([50.0, 100.0, 100.0]))

    values = nearest_banded_values(sizes, [partition])

    np.testing.assert_allclose(values, [40 * 50 / 60, 20 * 50 / 60, 30 + 10 * 0.75, 10 + 10 * 0.25])


def test_a_group_with_nothing_to_buy_stays_breached(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    index_band = AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.05, 0.5)
    bands = AllocationBands([index_band, AllocationBand(AssetClass.EQUITY, 0.0, 0.6)])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands)

    assert result.breaches == [index_band]
    # The equity band is still met
    assert asset_class_market_values(holdings, classes, T0)[AssetClass.EQUITY] == pytest.approx(600.0)


def test_rebalance_rejects_a_position_without_an_asset_class(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    del classes["GOV"]
    with pytest.raises(ValueError, match="GOV"):
        rebalance_to_bands(T0, _bank(), holdings, classes, sectors, AllocationBands([AllocationBand(AssetClass.EQUITY, 0.0, 0.6)]))
