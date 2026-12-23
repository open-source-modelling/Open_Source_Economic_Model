"""
Tests for nearest_banded_values, rebalance_to_bands, rebalance_to_mix, asset_class_market_values,
cell_market_values, tradable_cells and allocation_band_breaches.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationCell, AssetClass
from osem.MainLoop import (
    BandRebalance,
    BandedPartition,
    Holdings,
    allocation_band_breaches,
    asset_class_market_values,
    cell_market_values,
    nearest_banded_values,
    portfolio_market_value,
    rebalance_to_bands,
    rebalance_to_mix,
    sector_market_values,
    tradable_cells,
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


def test_cells_are_tradable_if_they_are_held_or_new_bonds_can_be_issued(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    holdings[1].units.loc["CORP_IND", T0] = 0.0  # Matured
    sectors["EQ_TECH"] = Sector.FINANCIALS  # Two equities in one cell

    assert cell_market_values(holdings, classes, sectors, T0) == {
        (AssetClass.EQUITY, Sector.FINANCIALS): 600.0,
        (AssetClass.EQUITY, Sector.INDUSTRIALS): 100.0,
        (AssetClass.GOVERNMENT_BOND, Sector.GOVERNMENT): 200.0,
        (AssetClass.CORPORATE_BOND, Sector.INDUSTRIALS): 0.0,
        (AssetClass.CORPORATE_BOND, Sector.FINANCIALS): 50.0,
    }
    new_bonds = (AssetClass.CORPORATE_BOND, Sector.ENERGY)
    assert tradable_cells(holdings, classes, sectors, {new_bonds: 1.0}, T0) == {
        (AssetClass.EQUITY, Sector.FINANCIALS),
        (AssetClass.EQUITY, Sector.INDUSTRIALS),
        (AssetClass.GOVERNMENT_BOND, Sector.GOVERNMENT),
        (AssetClass.CORPORATE_BOND, Sector.FINANCIALS),
        new_bonds,
    }


def test_breaches_are_found_on_weights(portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]) -> None:
    holdings, classes, sectors = portfolio
    equity_band = AllocationBand(AssetClass.EQUITY, 0.0, 0.6)  # holds 70%
    financials_band = AllocationBand(Sector.FINANCIALS, 0.35, 0.4)  # holds 35%, on the edge
    bands = AllocationBands([equity_band, financials_band])
    assert allocation_band_breaches(holdings, classes, sectors, bands, T0) == [equity_band]


def test_breaches_count_purchases_as_made(portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]) -> None:
    holdings, classes, sectors = portfolio
    corporate_band = AllocationBand(AssetClass.CORPORATE_BOND, 0.2, 1.0)  # holds 10%
    energy_band = AllocationBand(Sector.ENERGY, 0.0, 0.1)  # holds nothing
    bands = AllocationBands([corporate_band, energy_band])

    purchases = {(AssetClass.CORPORATE_BOND, Sector.ENERGY): 250.0}  # 350 and 250 of 1250

    assert allocation_band_breaches(holdings, classes, sectors, bands, T0) == [corporate_band]
    assert allocation_band_breaches(holdings, classes, sectors, bands, T0, purchases) == [energy_band]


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


def test_a_band_is_met_although_the_solver_stands_still_on_the_way() -> None:
    # The equities are all in Technology and may hold 25%, and Financials may hold 30%, so the
    # indices must take the other 45%. The solver first stands still for nine rounds with 30% in
    # equities, the maximum of Technology
    holdings = [_holdings({"EQ_TECH": 600.0}), _holdings({"CORP_FIN": 300.0}), _holdings({"INDEX_IND": 100.0})]
    classes = {
        "EQ_TECH": AssetClass.EQUITY, "CORP_FIN": AssetClass.CORPORATE_BOND, "INDEX_IND": AssetClass.TOTAL_RETURN_INDEX,
    }
    sectors = {"EQ_TECH": Sector.TECHNOLOGY, "CORP_FIN": Sector.FINANCIALS, "INDEX_IND": Sector.INDUSTRIALS}
    bands = AllocationBands([
        AllocationBand(AssetClass.EQUITY, 0.0, 0.25),
        AllocationBand(Sector.TECHNOLOGY, 0.0, 0.3),
        AllocationBand(Sector.FINANCIALS, 0.0, 0.3),
        AllocationBand(Sector.INDUSTRIALS, 0.0, 0.6),
    ])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands)

    equities, bonds, indices = holdings
    assert result.breaches == []
    assert _value(equities, "EQ_TECH") == pytest.approx(250.0)
    assert _value(bonds, "CORP_FIN") == pytest.approx(300.0)
    assert _value(indices, "INDEX_IND") == pytest.approx(450.0)


def test_nearest_banded_values_matches_least_squares_by_hand() -> None:
    # One partition, group 0 above its 50% max. The 10 sold is spread over groups 1 and 2 in
    # proportion to their size, and the cells of group 0 shrink in proportion too
    sizes = np.array([40.0, 20.0, 30.0, 10.0])
    partition = BandedPartition(np.array([0, 0, 1, 2]), np.array([0.0, 0.0, 0.0]), np.array([50.0, 100.0, 100.0]))

    values = nearest_banded_values(sizes, [partition])

    np.testing.assert_allclose(values, [40 * 50 / 60, 20 * 50 / 60, 30 + 10 * 0.75, 10 + 10 * 0.25])


def test_empty_groups_with_a_trading_weight_can_be_bought() -> None:
    # Equities are over their 25 maximum, and corporate bonds need 10 but there are none. The two
    # empty corporate sectors share the 10 by their trading weights, 6 to 4
    sizes = np.array([30.0, 70.0, 0.0, 0.0])  # Equities, government bonds, two corporate sectors
    partition = BandedPartition(np.array([0, 1, 2, 2]), np.array([0.0, 0.0, 10.0]), np.array([25.0, 100.0, 100.0]))

    values = nearest_banded_values(sizes, [partition], trading_weights=np.array([30.0, 70.0, 6.0, 4.0]))

    np.testing.assert_allclose(values, [25.0, 65.0, 6.0, 4.0])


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


# -------- Newly issued bonds --------

GOVERNMENT_BONDS: AllocationCell = (AssetClass.GOVERNMENT_BOND, Sector.GOVERNMENT)
CORPORATE_FINANCIALS: AllocationCell = (AssetClass.CORPORATE_BOND, Sector.FINANCIALS)
CORPORATE_ENERGY: AllocationCell = (AssetClass.CORPORATE_BOND, Sector.ENERGY)
CORPORATE_INDUSTRIALS: AllocationCell = (AssetClass.CORPORATE_BOND, Sector.INDUSTRIALS)
CORPORATE_SHARES: dict[AllocationCell, float] = {
    CORPORATE_FINANCIALS: 0.6, CORPORATE_ENERGY: 0.3, CORPORATE_INDUSTRIALS: 0.1,
}


@pytest.fixture
def matured_portfolio() -> tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]:
    """Equities and government bonds, and one corporate bond that has matured: 0 units, price 0."""
    equities = _holdings({"EQ_TECH": 300.0})
    bonds = Holdings(
        pd.DataFrame({T0: [2.0, 0.0]}, index=["GOV", "MATURED"]),
        pd.DataFrame({T0: [350.0, 0.0]}, index=["GOV", "MATURED"]),
    )
    classes = {
        "EQ_TECH": AssetClass.EQUITY, "GOV": AssetClass.GOVERNMENT_BOND, "MATURED": AssetClass.CORPORATE_BOND,
    }
    sectors = {"EQ_TECH": Sector.TECHNOLOGY, "GOV": Sector.GOVERNMENT, "MATURED": Sector.FINANCIALS}
    return [equities, bonds], classes, sectors


def test_new_bonds_meet_a_minimum_after_every_bond_has_matured(
    matured_portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = matured_portfolio
    bands = AllocationBands([
        AllocationBand(AssetClass.EQUITY, 0.0, 0.25), AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 1.0),
    ])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    # The 100 that corporate bonds need is split as the shares are
    assert result.purchases == pytest.approx(
        {CORPORATE_FINANCIALS: 60.0, CORPORATE_ENERGY: 30.0, CORPORATE_INDUSTRIALS: 10.0}
    )
    # It is paid for by the equities over their maximum, 50, and the government bonds, 50
    equities, bonds = holdings
    assert _value(equities, "EQ_TECH") == pytest.approx(250.0)
    assert _value(bonds, "GOV") == pytest.approx(650.0)
    assert result.sales == pytest.approx(100.0)
    assert result.breaches == []
    # The units do not hold the purchases yet: the money waits in the bank account
    assert float(bonds.units[T0].loc["MATURED"]) == 0.0
    assert float(result.bank_account[T0].iloc[0]) == pytest.approx(105.0)


def test_a_purchase_is_split_by_value_or_by_share_of_the_minimum(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    # Corporate bonds need 200, which is 120, 60 and 20 by the shares. Financials holds 50 and Energy
    # nothing, so they count for their share. Industrials holds 50, more than its share, and counts for that
    holdings, classes, sectors = portfolio
    bands = AllocationBands([AllocationBand(AssetClass.CORPORATE_BOND, 0.20, 1.0)])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    # The 100 that is missing is split 120 to 60 to 50
    assert result.purchases == pytest.approx({
        CORPORATE_FINANCIALS: 100 * 120 / 230, CORPORATE_ENERGY: 100 * 60 / 230, CORPORATE_INDUSTRIALS: 100 * 50 / 230,
    })
    assert result.breaches == []


def test_a_sector_at_its_maximum_leaves_the_rest_to_the_other_sectors(
    matured_portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = matured_portfolio
    bands = AllocationBands([
        AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 1.0), AllocationBand(Sector.FINANCIALS, 0.0, 0.05),
    ])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    # Financials stops at 50. The 10 it cannot take goes to the others, 3 to 1 as their shares
    assert result.purchases == pytest.approx(
        {CORPORATE_FINANCIALS: 50.0, CORPORATE_ENERGY: 37.5, CORPORATE_INDUSTRIALS: 12.5}
    )
    assert result.breaches == []


def test_bonds_already_held_keep_their_units_when_new_bonds_are_bought(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.0, 0.6)])
    issuable_shares = {GOVERNMENT_BONDS: 1.0, CORPORATE_FINANCIALS: 1.0}

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, issuable_shares)

    equities, bonds = holdings
    # The 100 from the equities is split 200 to 50 to 50, as it is when the bonds are scaled up
    assert result.purchases == pytest.approx({GOVERNMENT_BONDS: 200 / 3, CORPORATE_FINANCIALS: 50 / 3})
    assert float(bonds.units[T0].loc["GOV"]) == 100.0
    assert float(bonds.units[T0].loc["CORP_FIN"]) == 25.0
    # No new bonds in Industrials, so the one held is scaled up. The equities are scaled down
    assert _value(bonds, "CORP_IND") == pytest.approx(50.0 * 4 / 3)
    assert _value(equities, "EQ_FIN") == pytest.approx(300.0 * 600 / 700)
    assert result.breaches == []


def test_cash_and_assets_together_keep_their_value_when_new_bonds_are_bought(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    bands = AllocationBands([
        AllocationBand(AssetClass.CORPORATE_BOND, 0.25, 1.0), AllocationBand(Sector.INDUSTRIALS, 0.0, 0.12),
    ])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    invested = portfolio_market_value(holdings, T0)
    assert result.breaches == []
    assert result.sales == pytest.approx(1000.0 - invested)
    assert sum(result.purchases.values()) == pytest.approx(1000.0 - invested)
    assert float(result.bank_account[T0].iloc[0]) + invested == pytest.approx(1005.0)


def test_nothing_is_bought_when_every_weight_is_inside_its_band(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    bands = AllocationBands([AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 1.0)])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    assert result.purchases == {}
    assert float(result.bank_account[T0].iloc[0]) == 5.0


def test_an_empty_sector_is_not_bought_when_corporate_bonds_are_sold(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    # Corporate bonds are over their maximum, so Energy, where the only bond has matured, is left empty
    (equities, _), classes, sectors = portfolio
    bonds = _holdings({"GOV": 200.0, "CORP_IND": 50.0, "CORP_FIN": 50.0, "MATURED": 0.0})
    classes["MATURED"], sectors["MATURED"] = AssetClass.CORPORATE_BOND, Sector.ENERGY
    bands = AllocationBands([AllocationBand(AssetClass.CORPORATE_BOND, 0.05, 0.08)])

    result = rebalance_to_bands(T0, _bank(), [equities, bonds], classes, sectors, bands, CORPORATE_SHARES)

    assert result.purchases == {}
    assert result.breaches == []
    assert float(bonds.units[T0].loc["MATURED"]) == 0.0
    assert asset_class_market_values([equities, bonds], classes, T0)[AssetClass.CORPORATE_BOND] == pytest.approx(80.0)


@pytest.mark.parametrize("excess, purchases", [(0.4, {}), (4.0, {CORPORATE_FINANCIALS: 0.05})])
def test_a_purchase_below_a_cent_on_200_million_is_left_out(
    excess: float, purchases: dict[AllocationCell, float]
) -> None:
    # The equities are over their 60% maximum by the excess, of which 1/80 would go to new corporate bonds
    holdings = [_holdings({"EQ_TECH": 120e6 + excess}), _holdings({"GOV": 79e6 - excess, "CORP_FIN": 1e6})]
    classes = {
        "EQ_TECH": AssetClass.EQUITY, "GOV": AssetClass.GOVERNMENT_BOND, "CORP_FIN": AssetClass.CORPORATE_BOND,
    }
    sectors = {"EQ_TECH": Sector.TECHNOLOGY, "GOV": Sector.GOVERNMENT, "CORP_FIN": Sector.FINANCIALS}
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.0, 0.6)])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    assert result.sales == pytest.approx(excess, rel=1e-4)
    assert result.purchases == pytest.approx(purchases, rel=1e-4)
    assert result.breaches == []


def test_new_bonds_do_not_help_an_empty_group_of_another_asset_class(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    index_band = AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.05, 0.5)
    bands = AllocationBands([index_band, AllocationBand(AssetClass.CORPORATE_BOND, 0.20, 1.0)])

    result = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands, CORPORATE_SHARES)

    assert result.breaches == [index_band]
    assert sum(result.purchases.values()) == pytest.approx(100.0)


def test_purchases_of_adds_up_the_sectors_of_one_asset_class() -> None:
    purchases = {CORPORATE_FINANCIALS: 3.0, GOVERNMENT_BONDS: 5.0, CORPORATE_ENERGY: 4.0}
    result = BandRebalance([], _bank(), 12.0, purchases, [])

    assert result.purchases_of(AssetClass.CORPORATE_BOND) == 7.0
    assert result.purchases_of(AssetClass.GOVERNMENT_BOND) == 5.0
    assert result.purchases_of(AssetClass.EQUITY) == 0.0


def _mix(equity: float, corporate_bond: float, government_bond: float) -> dict[AssetClass, float]:
    return dict(zip(AssetClass, (equity, corporate_bond, government_bond, 0.0)))


def test_the_mix_of_a_manager_is_reached_inside_the_sector_bands(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    before: list[pd.DataFrame] = [h.units.copy() for h in holdings]
    bank = _bank()
    bands = AllocationBands([AllocationBand(Sector.FINANCIALS, 0.0, 0.25), AllocationBand(AssetClass.EQUITY, 0.0, 0.6)])

    result, reached = rebalance_to_mix(T0, bank, holdings, classes, sectors, bands, _mix(0.5, 0.2, 0.3))

    assert reached and result.breaches == []
    after = [Holdings(h.price, units) for h, units in zip(holdings, result.units)]
    assert asset_class_market_values(after, classes, T0) == pytest.approx({
        AssetClass.EQUITY: 500.0,
        AssetClass.CORPORATE_BOND: 200.0,
        AssetClass.GOVERNMENT_BOND: 300.0,
        AssetClass.TOTAL_RETURN_INDEX: 0.0,
    })
    assert sector_market_values(after, sectors, T0)[Sector.FINANCIALS] == pytest.approx(250.0)
    assert result.sales == pytest.approx(200.0)
    # The answer is in new tables
    for units, old in zip([h.units for h in holdings], before):
        pd.testing.assert_frame_equal(units, old)
    pd.testing.assert_frame_equal(bank, _bank())


def test_the_bands_come_first_when_a_sector_has_no_room_for_the_mix(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    # Equities and corporate bonds are both only in Industrials, which can be at most 60%. Each of
    # them could have 40%, but not both
    holdings, classes, sectors = portfolio
    sectors.update({asset_id: Sector.INDUSTRIALS for asset_id in classes if asset_id != "GOV"})
    before: list[pd.DataFrame] = [h.units.copy() for h in holdings]
    bands = AllocationBands([AllocationBand(Sector.INDUSTRIALS, 0.0, 0.6)])

    result, reached = rebalance_to_mix(T0, _bank(), holdings, classes, sectors, bands, _mix(0.4, 0.4, 0.2))

    assert not reached and result.breaches == []
    for units, old in zip([h.units for h in holdings], before):
        pd.testing.assert_frame_equal(units, old)
    # The same trades as without a manager
    without_manager = rebalance_to_bands(T0, _bank(), holdings, classes, sectors, bands)
    assert result.sales == without_manager.sales > 0
    for units, expected in zip(result.units, without_manager.units):
        pd.testing.assert_frame_equal(units, expected)


def test_a_mix_is_reached_although_a_band_cannot_be_met(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    # Nothing is held in Energy, with or without a manager
    holdings, classes, sectors = portfolio
    energy_band = AllocationBand(Sector.ENERGY, 0.05, 1.0)

    result, reached = rebalance_to_mix(
        T0, _bank(), holdings, classes, sectors, AllocationBands([energy_band]), _mix(0.5, 0.2, 0.3)
    )

    assert reached and result.breaches == [energy_band]


def test_the_mix_can_need_newly_issued_bonds(
    portfolio: tuple[list[Holdings], dict[str, AssetClass], dict[str, Sector]]
) -> None:
    holdings, classes, sectors = portfolio
    holdings[1].units.loc[["CORP_IND", "CORP_FIN"], T0] = 0.0  # Matured
    cell = (AssetClass.CORPORATE_BOND, Sector.ENERGY)

    result, reached = rebalance_to_mix(
        T0, _bank(), holdings, classes, sectors, AllocationBands(), _mix(0.5, 0.2, 0.3), issuable_shares={cell: 1.0}
    )

    # 20% of the 900 that is left
    assert reached and result.breaches == []
    assert result.purchases == {cell: pytest.approx(180.0)}
