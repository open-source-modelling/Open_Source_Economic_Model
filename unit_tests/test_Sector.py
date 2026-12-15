"""Tests for the Sector enum and check_sector."""
import pytest

from osem.SectorClass import Sector, check_sector, sector_column


def test_sectors_are_spelled_as_in_the_input_files_in_reporting_order() -> None:
    assert [sector.value for sector in Sector] == [
        "Basic Materials",
        "Consumer Goods",
        "Consumer Services",
        "Energy",
        "Financials",
        "Government",
        "Health Care",
        "Industrials",
        "Real Estate",
        "Retail",
        "Technology",
        "Telecommunications",
        "Transport",
        "Utilities",
    ]


def test_a_sector_is_found_by_its_spelling_in_the_input_files() -> None:
    assert Sector("Health Care") is Sector.HEALTH_CARE


def test_a_sector_prints_as_its_spelling_in_the_input_files() -> None:
    # Same result on every Python version: without __str__, 3.12 and later would print Sector.HEALTH_CARE
    assert str(Sector.HEALTH_CARE) == "Health Care"
    assert f"{Sector.HEALTH_CARE}" == "Health Care"


@pytest.mark.parametrize("sector", [sector for sector in Sector if sector is not Sector.GOVERNMENT])
def test_check_sector_accepts_every_sector_but_government_for_other_assets(sector: Sector) -> None:
    check_sector(sector, "XXEQ00011250", government=False)


def test_check_sector_accepts_government_for_a_government_bond() -> None:
    check_sector(Sector.GOVERNMENT, "AT0000A1VGK0", government=True)


@pytest.mark.parametrize("sector", ["Financials", None, 5])
@pytest.mark.parametrize("government", [False, True])
def test_check_sector_rejects_a_value_that_is_not_a_sector(sector: object, government: bool) -> None:
    with pytest.raises(ValueError, match="Sector of asset XXEQ00011250 must be a Sector"):
        check_sector(sector, "XXEQ00011250", government=government)


def test_check_sector_rejects_government_for_other_assets() -> None:
    with pytest.raises(ValueError, match="Sector of asset XXEQ00011250 is Government"):
        check_sector(Sector.GOVERNMENT, "XXEQ00011250", government=False)


def test_check_sector_rejects_other_sectors_for_a_government_bond() -> None:
    with pytest.raises(ValueError, match="Sector of government bond AT0000A1VGK0 must be Government, not Financials"):
        check_sector(Sector.FINANCIALS, "AT0000A1VGK0", government=True)


def test_sector_column_names_the_results_column_with_the_input_spelling() -> None:
    assert sector_column(Sector.HEALTH_CARE) == "Sector market value: Health Care"
    # A column of its own for every sector
    assert len({sector_column(sector) for sector in Sector}) == len(Sector)
