"""Tests for ManagerClass.py and get_manager_decisions. The runs with a manager are in test_Report.py."""
import os
import random
from datetime import date
from pathlib import Path
from typing import Iterable

import pytest

from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationCell, AssetClass
from osem.ImportData import get_configuration, get_manager_decisions
from osem.ManagerClass import (
    MIN_MANAGER_WEIGHT,
    AssetMix,
    ManagerDecision,
    bands_at_mix,
    closest_mix,
    decisions_to_frame,
    manager_limits,
)
from osem.SectorClass import Sector

HEADER = "Date,Equity,Corporate_Bond,Government_Bond,Total_Return_Index,Reason\n"
DATES = [date(2027, 9, 30), date(2028, 9, 30)]
# Every pair of an asset class and a sector that there can be
EVERY_CELL: set[AllocationCell] = {
    (asset_class, sector)
    for asset_class in AssetClass
    for sector in Sector
    if (asset_class is AssetClass.GOVERNMENT_BOND) == (sector is Sector.GOVERNMENT)
}
FINANCIALS_BAND = AllocationBand(Sector.FINANCIALS, 0.0, 0.15)
BANDS = AllocationBands([
    AllocationBand(AssetClass.EQUITY, 0.05, 0.25),
    AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 0.30),
    AllocationBand(AssetClass.GOVERNMENT_BOND, 0.40, 0.75),
    AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.0, 0.10),
    FINANCIALS_BAND,
])


def _mix(equity: float, corporate_bond: float, government_bond: float, index: float) -> AssetMix:
    return dict(zip(AssetClass, (equity, corporate_bond, government_bond, index)))


def _cells(asset_class: AssetClass, sectors: Iterable[Sector]) -> set[AllocationCell]:
    # Every pair, but with one asset class only in the given sectors
    return {cell for cell in EVERY_CELL if cell[0] is not asset_class or cell[1] in sectors}


def _file(tmp_path: Path, rows: str) -> str:
    path = tmp_path / "Manager_Decisions.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    return str(path)


# ---------- the file with the decisions ----------

@pytest.mark.parametrize("ini", ["ALM.ini", "unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_every_configuration_names_the_files_of_the_manager(ini: str) -> None:
    conf = get_configuration(os.path.join(os.getcwd(), ini), os)

    # What the live files hold is not checked, so that they can be changed without touching the tests
    files = [Path(conf.input_manager_settings), Path(conf.input_manager_character), Path(conf.input_manager_decisions)]
    assert [file.name for file in files] == ["Manager.csv", "Manager_Character.txt", "Manager_Decisions.csv"]
    assert all(file.is_file() for file in files)


@pytest.mark.parametrize("ini", ["unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_fixture_and_notebook_files_hold_only_a_header(ini: str) -> None:
    conf = get_configuration(os.path.join(os.getcwd(), ini), os)

    assert get_manager_decisions(conf.input_manager_decisions, []) == {}


def test_get_manager_decisions(tmp_path: Path) -> None:
    rows = '30/09/2028,0.2,0.2,0.55,0.05,\n30/09/2027,0.35,0.15,0.45,0.05,"Delnice rastejo, zato ve\u010d tveganja"\n'

    decisions = get_manager_decisions(_file(tmp_path, rows), DATES)

    # In any order, and with or without a reason
    assert decisions == {
        DATES[0]: ManagerDecision(DATES[0], _mix(0.35, 0.15, 0.45, 0.05), "Delnice rastejo, zato ve\u010d tveganja"),
        DATES[1]: ManagerDecision(DATES[1], _mix(0.2, 0.2, 0.55, 0.05), ""),
    }


@pytest.mark.parametrize("row, message", [
    ("2028-09-30,0.2,0.2,0.55,0.05,", "does not match format"),
    ("30/09/2028,abc,0.2,0.55,0.05,", "abc"),
    ("30/09/2028,,0.2,0.55,0.05,", "could not convert string to float"),
    ("30/09/2028,20,20,55,5,", "Equity weight must be from 0 to 1, not 20"),
    ("30/09/2028,0.2,-0.2,0.55,0.05,", "Corporate_Bond weight must be from 0 to 1"),
    ("30/09/2028,0.2,0.2,nan,0.05,", "Government_Bond weight must be from 0 to 1"),
    ("30/09/2028,0.2", "NoneType"),
    ("30/09/2027,0.2,0.2,0.55,0.05,", "30/09/2027 already has a decision"),
])
def test_bad_row_is_rejected_with_its_number_and_file(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        get_manager_decisions(_file(tmp_path, "30/09/2027,0.2,0.2,0.55,0.05,\n" + row + "\n"), DATES)
    assert "Row 2" in str(error.value) and "Manager_Decisions.csv" in str(error.value)


@pytest.mark.parametrize("column", HEADER.strip().split(","))
def test_missing_column_is_rejected(tmp_path: Path, column: str) -> None:
    path = tmp_path / "Manager_Decisions.csv"
    path.write_text(",".join(name for name in HEADER.strip().split(",") if name != column) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"has no {column} column"):
        get_manager_decisions(str(path), [])


def test_every_date_needs_a_decision(tmp_path: Path) -> None:
    path = _file(tmp_path, "30/09/2027,0.2,0.2,0.55,0.05,\n")

    with pytest.raises(ValueError, match="no decision for 30/09/2028. .* Dates without one: 1 of 2"):
        get_manager_decisions(path, DATES)


def test_a_decision_for_another_date_is_rejected(tmp_path: Path) -> None:
    # Such as the last date of the run, on which the manager does not decide
    path = _file(tmp_path, "".join(f"30/09/{year},0.2,0.2,0.55,0.05,\n" for year in (2027, 2028, 2029, 2030)))

    with pytest.raises(ValueError, match="a decision for 30/09/2029, .* Rows for other dates: 2"):
        get_manager_decisions(path, DATES)


def test_a_decision_needs_every_asset_class() -> None:
    with pytest.raises(ValueError, match="one weight for each of Equity, Corporate_Bond, Government_Bond, Total_Return_Index"):
        ManagerDecision(DATES[0], {AssetClass.EQUITY: 0.5, AssetClass.GOVERNMENT_BOND: 0.5}, "")


def test_saved_decisions_can_be_followed_in_a_replay(tmp_path: Path) -> None:
    weights = [_mix(0.35, 0.15, 0.45, 0.05), _mix(1 / 3, 1 / 3, 1 / 3, 0.0)]
    decisions = [ManagerDecision(a_date, asked, 'Says "more", twice') for a_date, asked in zip(DATES, weights)]
    limits = manager_limits(BANDS, EVERY_CELL)
    used = [closest_mix(asked, limits) for asked in weights]

    frame = decisions_to_frame(list(zip(decisions, used)))
    frame.to_csv(tmp_path / "Manager_Decisions.csv", index=False, encoding="utf-8-sig")

    assert frame.columns.tolist() == [
        "Date", "Equity", "Corporate_Bond", "Government_Bond", "Total_Return_Index",
        "Equity_Used", "Corporate_Bond_Used", "Government_Bond_Used", "Total_Return_Index_Used", "Reason",
    ]
    assert frame["Date"].tolist() == ["30/09/2027", "30/09/2028"]
    assert frame["Equity"].tolist() == [0.35, 1 / 3] and frame["Equity_Used"].tolist() == [0.25, 0.25]
    # The weights asked for come back to the last digit, so the replay finds the same mix again
    assert get_manager_decisions(str(tmp_path / "Manager_Decisions.csv"), DATES) == dict(zip(DATES, decisions))


def test_a_run_without_decisions_saves_only_the_header() -> None:
    frame = decisions_to_frame([])

    assert frame.empty
    assert frame.columns.tolist()[:2] == ["Date", "Equity"] and frame.columns.tolist()[-1] == "Reason"


# ---------- the limits of the manager ----------

def test_limits_are_the_bands_with_a_lowest_weight() -> None:
    limits = manager_limits(BANDS, EVERY_CELL)

    assert limits == {
        **BANDS.asset_class_bands,
        AssetClass.TOTAL_RETURN_INDEX: AllocationBand(AssetClass.TOTAL_RETURN_INDEX, MIN_MANAGER_WEIGHT, 0.10),
    }


def test_limits_without_bands() -> None:
    limits = manager_limits(AllocationBands(), EVERY_CELL)

    assert limits == {asset_class: AllocationBand(asset_class, MIN_MANAGER_WEIGHT, 1.0) for asset_class in AssetClass}


def test_an_asset_class_that_cannot_be_traded_has_a_weight_of_0() -> None:
    limits = manager_limits(BANDS, _cells(AssetClass.CORPORATE_BOND, []))

    # Also when its band has a minimum, as that cannot be met
    assert limits[AssetClass.CORPORATE_BOND] == AllocationBand(AssetClass.CORPORATE_BOND, 0.0, 0.0)
    assert limits[AssetClass.EQUITY] == BANDS.band_of(AssetClass.EQUITY)


def test_the_lowest_weight_gives_way_to_the_bands() -> None:
    no_indices = AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.0, 0.0)
    assert manager_limits(AllocationBands([no_indices]), EVERY_CELL)[AssetClass.TOTAL_RETURN_INDEX] == no_indices

    # These minimums already add up to 1, so they are the only mix
    fixed = _mix(0.2, 0.2, 0.6, 0.0)
    bands = AllocationBands([AllocationBand(asset_class, weight, 1.0) for asset_class, weight in fixed.items()])
    assert closest_mix(_mix(0.5, 0.2, 0.2, 0.1), manager_limits(bands, EVERY_CELL)) == pytest.approx(fixed)


def test_government_bonds_stay_inside_the_band_of_the_government_sector() -> None:
    bands = AllocationBands([
        AllocationBand(AssetClass.GOVERNMENT_BOND, 0.4, 0.75), AllocationBand(Sector.GOVERNMENT, 0.5, 0.8)
    ])

    limits = manager_limits(bands, EVERY_CELL)

    assert limits[AssetClass.GOVERNMENT_BOND] == AllocationBand(AssetClass.GOVERNMENT_BOND, 0.5, 0.75)


def test_an_asset_class_cannot_have_more_than_its_sectors_can() -> None:
    bands = AllocationBands([
        AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 0.30),
        AllocationBand(Sector.INDUSTRIALS, 0.0, 0.15), AllocationBand(Sector.UTILITIES, 0.0, 0.05),
    ])

    def limits_in(*sectors: Sector) -> AllocationBand:
        return manager_limits(bands, _cells(AssetClass.CORPORATE_BOND, sectors))[AssetClass.CORPORATE_BOND]

    assert limits_in(Sector.INDUSTRIALS) == AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 0.15)
    assert limits_in(Sector.INDUSTRIALS, Sector.UTILITIES).max_weight == pytest.approx(0.20)
    # A sector without a band can take all the rest
    assert limits_in(Sector.INDUSTRIALS, Sector.ENERGY).max_weight == 0.30
    # The minimum of the asset class cannot be met any more, so it gives way
    assert limits_in(Sector.UTILITIES) == AllocationBand(AssetClass.CORPORATE_BOND, 0.05, 0.05)


def test_lowest_weights_of_sectors_count_for_the_asset_classes_that_are_in_them() -> None:
    bands = AllocationBands([AllocationBand(Sector.FINANCIALS, 0.70, 1.0), AllocationBand(Sector.UTILITIES, 0.10, 1.0)])
    # Only indices are in Utilities
    tradable = _cells(AssetClass.EQUITY, [Sector.FINANCIALS]) & _cells(AssetClass.CORPORATE_BOND, [Sector.FINANCIALS])

    limits = manager_limits(bands, tradable)

    assert limits[AssetClass.TOTAL_RETURN_INDEX] == AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.10, 1.0)
    assert limits[AssetClass.EQUITY] == AllocationBand(AssetClass.EQUITY, MIN_MANAGER_WEIGHT, 0.90)
    assert limits[AssetClass.GOVERNMENT_BOND].max_weight == pytest.approx(0.20)


def test_an_asset_class_must_hold_what_the_others_cannot() -> None:
    # The 13 other sectors can take 13 x 3% = 39%, so 61% has to be in government bonds
    bands = AllocationBands([AllocationBand(sector, 0.0, 0.03) for sector in Sector if sector is not Sector.GOVERNMENT])

    limits = manager_limits(bands, EVERY_CELL)

    assert limits[AssetClass.GOVERNMENT_BOND].min_weight == pytest.approx(0.61)
    assert limits[AssetClass.EQUITY].max_weight == pytest.approx(0.39)


# ---------- the check of the weights ----------

@pytest.mark.parametrize("weights", [
    (0.1, 0.25, 0.6, 0.05), (0.25, 0.1, 0.55, 0.1), (0.05, 0.199, 0.75, 0.001), (0.17, 0.13, 0.63, 0.07),
])
def test_an_allowed_mix_is_used_as_it_is(weights: tuple[float, float, float, float]) -> None:
    assert closest_mix(_mix(*weights), manager_limits(BANDS, EVERY_CELL)) == _mix(*weights)


@pytest.mark.parametrize("asked, used", [
    # 10 points of equities too many: 5 go to indices until they are full, and the rest is shared equally
    ((0.35, 0.15, 0.45, 0.05), (0.25, 0.55 / 3, 1.45 / 3, 0.25 / 3)),
    # 99% and 104% in total: every weight moves by a quarter of the difference
    ((0.10, 0.25, 0.59, 0.05), (0.1025, 0.2525, 0.5925, 0.0525)),
    ((0.15, 0.25, 0.58, 0.06), (0.14, 0.24, 0.57, 0.05)),
    # No indices at all: they keep the lowest weight, and equities and government bonds pay for it
    ((0.25, 0.10, 0.65, 0.0), (0.2495, 0.10, 0.6495, 0.001)),
    ((1.0, 0.0, 0.0, 0.0), (0.25, 0.25, 0.40, 0.10)),
])
def test_the_closest_allowed_mix_is_used(asked: tuple[float, ...], used: tuple[float, ...]) -> None:
    mix = closest_mix(_mix(*asked), manager_limits(BANDS, EVERY_CELL))

    assert mix == pytest.approx(_mix(*used), abs=1e-12)


def test_no_allowed_mix_is_closer_for_random_weights() -> None:
    draws = random.Random(1)
    for _ in range(300):
        maximums = [draws.uniform(0.25, 1.0) for _ in AssetClass]  # At least 1 in total
        bands = AllocationBands([
            AllocationBand(asset_class, draws.uniform(0.0, 0.25), maximum) for asset_class, maximum in zip(AssetClass, maximums)
        ])
        limits = manager_limits(bands, EVERY_CELL)
        asked = _mix(*(draws.random() for _ in range(4)))

        mix = closest_mix(asked, limits)

        assert sum(mix.values()) == pytest.approx(1.0, abs=1e-12)
        moves: dict[AssetClass, float] = {asset_class: mix[asset_class] - asked[asset_class] for asset_class in AssetClass}
        for asset_class, limit in limits.items():
            assert limit.min_weight <= mix[asset_class] <= limit.max_weight
            # Taking a little from one asset class and giving it to another must not bring the mix
            # closer. So whatever can still grow has not moved up by less than what can still shrink
            for other, other_limit in limits.items():
                if mix[asset_class] < limit.max_weight and mix[other] > other_limit.min_weight:
                    assert moves[asset_class] >= moves[other] - 1e-12


def test_weights_are_scaled_when_no_mix_is_inside_every_limit() -> None:
    bands = AllocationBands([
        AllocationBand(AssetClass.EQUITY, 0.0, 0.25),
        AllocationBand(AssetClass.GOVERNMENT_BOND, 0.4, 0.60),
        AllocationBand(AssetClass.TOTAL_RETURN_INDEX, 0.0, 0.10),
    ])
    limits = manager_limits(bands, _cells(AssetClass.CORPORATE_BOND, []))

    # The highest weights add up to 95%
    assert closest_mix(_mix(0.1, 0.2, 0.6, 0.1), limits) == pytest.approx(_mix(0.25 / 0.95, 0.0, 0.60 / 0.95, 0.10 / 0.95))


# ---------- the bands to trade to ----------

def test_bands_at_mix_fix_the_asset_classes_and_keep_the_sectors() -> None:
    mix = _mix(0.2, 0.2, 0.55, 0.05)

    trading_bands = bands_at_mix(mix, BANDS)

    assert trading_bands.bands() == [
        *(AllocationBand(asset_class, weight, weight) for asset_class, weight in mix.items()), FINANCIALS_BAND
    ]


def test_bands_at_mix_leave_out_the_government_sector() -> None:
    bands = AllocationBands([AllocationBand(Sector.GOVERNMENT, 0.0, 0.5), FINANCIALS_BAND])

    assert bands_at_mix(_mix(0.2, 0.2, 0.5, 0.1), bands).sector_bands == {Sector.FINANCIALS: FINANCIALS_BAND}


def test_nothing_changes_when_nothing_can_be_traded() -> None:
    mix = closest_mix(_mix(0.2, 0.2, 0.55, 0.05), manager_limits(BANDS, set()))

    assert mix == _mix(0.0, 0.0, 0.0, 0.0)
    assert bands_at_mix(mix, BANDS) is BANDS
