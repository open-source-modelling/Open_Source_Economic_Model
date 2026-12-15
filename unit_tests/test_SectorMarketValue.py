"""Tests for sector_market_values."""
from datetime import date

import pandas as pd
import pytest

from osem.MainLoop import Holdings, holdings_market_value, portfolio_market_value, sector_market_values
from osem.SectorClass import Sector

T0 = date(2023, 4, 29)
T1 = date(2024, 4, 29)


@pytest.fixture
def equities() -> Holdings:
    ids = ["XXEQ1", "XXEQ2", "XXEQ3"]
    price = pd.DataFrame({T0: [10.0, 20.0, 30.0], T1: [11.0, 22.0, 33.0]}, index=ids)
    units = pd.DataFrame({T0: [3.0, 4.0, 5.0], T1: [3.0, 4.0, 5.0]}, index=ids)
    return Holdings(price, units)


@pytest.fixture
def bonds() -> Holdings:
    # The government bonds are not next to each other, as in the bond DataFrames of a run
    ids = ["XXGOV1", "XXCORP1", "XXGOV2"]
    price = pd.DataFrame({T0: [95.0, 101.0, 99.5]}, index=ids)
    units = pd.DataFrame({T0: [2.0, 1.0, 3.0]}, index=ids)
    return Holdings(price, units)


@pytest.fixture
def indices() -> Holdings:
    price = pd.DataFrame({T0: [150.0]}, index=["XXIX1"])
    units = pd.DataFrame({T0: [10.0]}, index=["XXIX1"])
    return Holdings(price, units)


@pytest.fixture
def asset_sectors() -> dict[str, Sector]:
    return {
        "XXEQ1": Sector.FINANCIALS,
        "XXEQ2": Sector.TECHNOLOGY,
        "XXEQ3": Sector.FINANCIALS,
        "XXGOV1": Sector.GOVERNMENT,
        "XXCORP1": Sector.FINANCIALS,
        "XXGOV2": Sector.GOVERNMENT,
        "XXIX1": Sector.UTILITIES,
    }


def test_each_sector_adds_up_its_positions_across_asset_classes(
    equities: Holdings, bonds: Holdings, indices: Holdings, asset_sectors: dict[str, Sector]
) -> None:
    values = sector_market_values([equities, bonds, indices], asset_sectors, T0)

    # Two equities of 30 and 150, and a corporate bond of 101
    assert values[Sector.FINANCIALS] == pytest.approx(281.0)
    assert values[Sector.TECHNOLOGY] == pytest.approx(80.0)
    assert values[Sector.GOVERNMENT] == pytest.approx(190.0 + 298.5)
    assert values[Sector.UTILITIES] == pytest.approx(1500.0)


def test_every_sector_is_listed_in_reporting_order(equities: Holdings, asset_sectors: dict[str, Sector]) -> None:
    # asset_sectors also holds the bonds and the index, which are not in these tables
    values = sector_market_values([equities], asset_sectors, T0)

    assert list(values) == list(Sector)
    # A sector with no position is 0, not left out
    assert values[Sector.ENERGY] == 0.0
    assert values[Sector.GOVERNMENT] == 0.0


def test_sectors_add_up_to_portfolio_market_value(
    equities: Holdings, bonds: Holdings, indices: Holdings, asset_sectors: dict[str, Sector]
) -> None:
    asset_classes = [equities, bonds, indices]

    values = sector_market_values(asset_classes, asset_sectors, T0)

    assert sum(values.values()) == pytest.approx(portfolio_market_value(asset_classes, T0), rel=1e-15)


def test_government_is_exactly_the_value_of_the_government_bonds(bonds: Holdings, asset_sectors: dict[str, Sector]) -> None:
    # main.py values the government bonds by selecting their rows in portfolio order
    gov_ids = ["XXGOV1", "XXGOV2"]

    values = sector_market_values([bonds], asset_sectors, T0)

    assert values[Sector.GOVERNMENT] == holdings_market_value(bonds.price.loc[gov_ids], bonds.units.loc[gov_ids], T0)


def test_values_are_taken_at_the_date_asked_for(equities: Holdings, asset_sectors: dict[str, Sector]) -> None:
    values = sector_market_values([equities], asset_sectors, T1)

    assert values[Sector.FINANCIALS] == pytest.approx(33.0 + 165.0)
    assert values[Sector.TECHNOLOGY] == pytest.approx(88.0)


def test_a_missing_price_shows_as_nan_in_its_sector_only(equities: Holdings, asset_sectors: dict[str, Sector]) -> None:
    equities.price.loc["XXEQ2", T0] = float("nan")

    values = sector_market_values([equities], asset_sectors, T0)

    assert pd.isna(values[Sector.TECHNOLOGY])
    assert values[Sector.FINANCIALS] == pytest.approx(180.0)


def test_a_position_without_a_sector_is_rejected(equities: Holdings, asset_sectors: dict[str, Sector]) -> None:
    del asset_sectors["XXEQ2"]

    with pytest.raises(ValueError, match="No sector for asset ids: XXEQ2"):
        sector_market_values([equities], asset_sectors, T0)


def test_empty_asset_classes_give_zero_for_every_sector() -> None:
    # As for a run whose index file holds no positions
    empty = Holdings(pd.DataFrame({T0: []}, dtype=float), pd.DataFrame({T0: []}, dtype=float))

    assert sector_market_values([empty], {}, T0) == {sector: 0.0 for sector in Sector}
    assert sector_market_values([], {}, T0) == {sector: 0.0 for sector in Sector}
