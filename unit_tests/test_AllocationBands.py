"""Tests for AssetClass, AllocationBand, AllocationBands and get_allocation_bands."""
import math
from pathlib import Path

import pytest

from osem.AllocationClasses import AllocationBand, AllocationBands, AssetClass
from osem.ImportData import get_allocation_bands, get_configuration
from osem.SectorClass import Sector

FIXTURE = Path(__file__).resolve().parent / "fixed_settings"
HEADER = "Group_Type,Group,Min_Weight,Max_Weight\n"


def _bands_file(tmp_path: Path, rows: str) -> str:
    path = tmp_path / "Allocation_Bands.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    return str(path)


def test_asset_class_values_are_the_asset_type_spellings() -> None:
    assert [asset_class.value for asset_class in AssetClass] == [
        "Equity", "Corporate_Bond", "Government_Bond", "Total_Return_Index"
    ]
    assert f"{AssetClass.CORPORATE_BOND}" == "Corporate_Bond"


@pytest.mark.parametrize("min_weight, max_weight", [(-0.1, 0.5), (0.2, 1.1), (0.6, 0.5), (math.nan, 0.5), (0.1, math.nan)])
def test_band_rejects_bad_weights(min_weight: float, max_weight: float) -> None:
    with pytest.raises(ValueError):
        AllocationBand(AssetClass.EQUITY, min_weight, max_weight)


def test_band_rejects_a_group_that_is_not_an_asset_class_or_a_sector() -> None:
    with pytest.raises(ValueError, match="AssetClass or a Sector"):
        AllocationBand("Equity", 0.0, 0.5)  # type: ignore[arg-type]


def test_band_contains_its_edges_and_rounding_noise() -> None:
    band = AllocationBand(Sector.FINANCIALS, 0.1, 0.2)
    assert band.contains(0.1) and band.contains(0.2) and band.contains(0.2 + 1e-12)
    assert not band.contains(0.0999) and not band.contains(0.2001)


def test_bands_default_to_the_full_range() -> None:
    bands = AllocationBands([AllocationBand(Sector.FINANCIALS, 0.1, 0.2)])
    assert bands.band_of(Sector.FINANCIALS) == AllocationBand(Sector.FINANCIALS, 0.1, 0.2)
    assert bands.band_of(AssetClass.EQUITY) == AllocationBand(AssetClass.EQUITY, 0.0, 1.0)
    assert not bands.is_empty()
    assert AllocationBands().is_empty()


def test_bands_are_listed_asset_classes_first_in_reporting_order() -> None:
    bands = AllocationBands([
        AllocationBand(Sector.UTILITIES, 0.0, 0.2),
        AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.0, 0.2),
        AllocationBand(Sector.ENERGY, 0.0, 0.2),
        AllocationBand(AssetClass.EQUITY, 0.0, 0.2),
    ])
    assert [band.group for band in bands.bands()] == [
        AssetClass.EQUITY, AssetClass.TOTAL_RETURN_INDEX, Sector.ENERGY, Sector.UTILITIES
    ]


def test_bands_reject_two_bands_on_one_group() -> None:
    with pytest.raises(ValueError, match="more than one"):
        AllocationBands([AllocationBand(Sector.ENERGY, 0.0, 0.2), AllocationBand(Sector.ENERGY, 0.1, 0.3)])


def test_bands_reject_minimums_above_100_percent() -> None:
    with pytest.raises(ValueError, match="minimum weights of the asset class bands"):
        AllocationBands([AllocationBand(AssetClass.EQUITY, 0.6, 1.0), AllocationBand(AssetClass.CORPORATE_BOND, 0.5, 1.0)])


def test_bands_reject_maximums_below_100_percent_when_every_group_has_one() -> None:
    with pytest.raises(ValueError, match="maximum weights of the asset class bands"):
        AllocationBands([AllocationBand(asset_class, 0.0, 0.2) for asset_class in AssetClass])
    # With one asset class left without a band, it can take the rest
    AllocationBands([AllocationBand(asset_class, 0.0, 0.2) for asset_class in list(AssetClass)[:-1]])


def test_bands_reject_government_bands_that_do_not_overlap() -> None:
    with pytest.raises(ValueError, match="do not overlap"):
        AllocationBands([
            AllocationBand(Sector.GOVERNMENT, 0.0, 0.3),
            AllocationBand(AssetClass.GOVERNMENT_BOND, 0.4, 0.8),
        ])


def test_bands_round_trip_through_the_file(tmp_path: Path) -> None:
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.05, 0.25), AllocationBand(Sector.HEALTH_CARE, 0.0, 0.1)])
    path = tmp_path / "Allocation_Bands.csv"
    bands.to_frame().to_csv(path, index=False)
    assert get_allocation_bands(str(path)).bands() == bands.bands()


def test_get_allocation_bands(tmp_path: Path) -> None:
    filename = _bands_file(tmp_path, "Asset_Class, Corporate_Bond ,0.1,0.3\nSector,Health Care,0,0.15\n")

    bands = get_allocation_bands(filename)

    assert bands.bands() == [
        AllocationBand(AssetClass.CORPORATE_BOND, 0.1, 0.3),
        AllocationBand(Sector.HEALTH_CARE, 0.0, 0.15),
    ]


def test_get_allocation_bands_with_only_a_header_sets_no_band(tmp_path: Path) -> None:
    assert get_allocation_bands(_bands_file(tmp_path, "")).is_empty()


@pytest.mark.parametrize("rows, message", [
    ("Asset_Class,Corporate Bond,0.1,0.3\n", "asset class 'Corporate Bond'"),
    ("Sector,Healthcare,0.1,0.3\n", "sector 'Healthcare'"),
    ("Country,Italy,0.1,0.3\n", "Asset_Class or Sector"),
    ("Sector,Energy,low,0.3\n", "Min_Weight must be a number"),
    ("Sector,Energy,0.4,0.3\n", "above its Max_Weight"),
])
def test_get_allocation_bands_rejects_bad_rows(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        get_allocation_bands(_bands_file(tmp_path, rows))


def test_get_allocation_bands_rejects_a_missing_column(tmp_path: Path) -> None:
    path = tmp_path / "Allocation_Bands.csv"
    path.write_text("Group_Type,Group,Min_Weight\nSector,Energy,0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no Max_Weight column"):
        get_allocation_bands(str(path))


def test_fixture_sets_no_band() -> None:
    conf = get_configuration(str(FIXTURE / "ALM.ini"))
    conf_file = Path(conf.input_allocation_bands)
    assert conf_file.name == "Allocation_Bands.csv"
    assert get_allocation_bands(str(FIXTURE / "Input" / "Allocation_Bands.csv")).is_empty()
