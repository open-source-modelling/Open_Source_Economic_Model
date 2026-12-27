import csv
import math
import os
import shutil
from pathlib import Path
from typing import Dict

import pytest

import osem.main
from osem.EquityClasses import EquityShare
from osem.FrequencyClass import Frequency
from osem.ImportData import get_configuration, get_society, get_unit_linked_policies, import_SWEiopa, read_number, read_rows
from osem.SectorClass import Sector
from datetime import date

FIXTURE = Path(__file__).parent / "fixed_settings"
FIXTURE_INPUT = Path("unit_tests") / "fixed_settings" / "Input"


@pytest.fixture
def run_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # The fixture inputs in the layout that the fixture ALM.ini expects
    shutil.copy(FIXTURE / "ALM.ini", tmp_path / "ALM.ini")
    shutil.copytree(FIXTURE / "Input", tmp_path / FIXTURE_INPUT)
    (tmp_path / "Output").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _set_cell(filename: Path, row_number: int, column: str, value: str) -> None:
    with open(filename, encoding="utf-8-sig", newline="") as csv_file:
        rows = list(csv.reader(csv_file))
    rows[row_number][rows[0].index(column)] = value
    with open(filename, "w", encoding="utf-8", newline="") as csv_file:
        csv.writer(csv_file).writerows(rows)


def _set_parameters(run_folder: Path, values: Dict[str, str]) -> None:
    filename = run_folder / FIXTURE_INPUT / "Parameters.csv"
    with open(filename, encoding="utf-8-sig", newline="") as csv_file:
        rows = list(csv.reader(csv_file))
    with open(filename, "w", encoding="utf-8", newline="") as csv_file:
        csv.writer(csv_file).writerows([name, values.get(name, value)] for name, value in rows)


@pytest.mark.parametrize("mode, file_name, row, column, value, message", [
    ("cashflow", "Equity_Portfolio.csv", 2, "Units", "-29", "Units must be 0 or more, not -29.0"),
    ("cashflow", "Equity_Portfolio.csv", 2, "Units", "", "Units is empty"),
    ("cashflow", "Equity_Portfolio.csv", 2, "Units", "1,5", "Units must be a number, such as 0.05, not '1,5'"),
    ("cashflow", "Equity_Portfolio.csv", 2, "Market_Price", "-1", "Market price must be 0 or more"),
    ("cashflow", "Equity_Portfolio.csv", 2, "Growth_Rate", "3", "Growth rate must be above -1 and at most 1"),
    ("cashflow", "Equity_Portfolio.csv", 2, "Issue_Date", "2021-12-03", "Issue_Date must be a date as day/month/year"),
    ("cashflow", "Equity_Portfolio.csv", 2, "Issue_Date", "30/04/2023", "Issue_Date 30/04/2023 is after the modelling date"),
    ("cashflow", "Corporate_Bond_Portfolio.csv", 1, "Units", "-100", "Units must be greater than 0"),
    ("cashflow", "Corporate_Bond_Portfolio.csv", 1, "Market_Price", "0", "Market price must be greater than 0"),
    ("cashflow", "Corporate_Bond_Portfolio.csv", 1, "Recovery_Rate", "nan", "Recovery_Rate must be a number"),
    ("cashflow", "Government_Bond_Portfolio.csv", 4, "Maturity_Date", "29/04/2023", "Maturity_Date 29/04/2023 is not after"),
    ("cashflow", "Government_Bond_Portfolio.csv", 4, "Frequency", "5", "Frequency is '5'"),
    ("cashflow", "Index_Portfolio.csv", 15, "Units", "", "Units is empty"),
    ("cashflow", "Cash_Portfolio.csv", 1, "Bank_Account", "", "Bank_Account is empty"),
    ("cashflow", "Liability_Cashflow.csv", 306, "Liability_Size", "-5", "Liability_Size must be 0 or more"),
    ("cashflow", "Liability_Cashflow.csv", 3, "Liability_Date", "28/04/2023", "is before the modelling date"),
    ("cashflow", "Curves_no_VA.csv", 7, "Slovenia", "", "Slovenia is empty"),
    ("cashflow", "Curves_no_VA.csv", 7, "Slovenia", "3.5", "Slovenia must be above -1 and below 1"),
    ("unit_linked", "Unit_Linked_Policies.csv", 3, "Birth_Date", "01/01/2070", "Birth_Date 01/01/2070 is after the modelling date"),
    ("unit_linked", "Unit_Linked_Policies.csv", 3, "Birth_Date", "01/01/1870", "older than 120"),
    ("unit_linked", "Unit_Linked_Policies.csv", 3, "Is_Female", "2", "Is_Female must be 0 or 1, not '2'"),
    ("unit_linked", "Unit_Linked_Policies.csv", 3, "MV", "-1", "Market value cannot be negative"),
    ("unit_linked", "Unit_Linked_Fund.csv", 1, "Lapse_Rate", "4", "Lapse rate must be between 0 and 1"),
    ("unit_linked", "mortality.csv", 50, "FEMALE", "", "FEMALE is empty"),
    ("unit_linked", "mortality.csv", 50, "MALE", "1.2", "MALE must be from 0 to 1"),
    ("unit_linked", "mortality.csv", 50, "AGE", "50", "AGE must be 49"),
])
def test_main_names_the_file_and_row_of_a_wrong_input(
    run_folder: Path, mode: str, file_name: str, row: int, column: str, value: str, message: str
) -> None:
    _set_parameters(run_folder, {"liability_mode": mode})
    _set_cell(run_folder / FIXTURE_INPUT / file_name, row, column, value)

    with pytest.raises(ValueError) as error:
        osem.main.main()

    assert str(error.value).startswith(f"Row {row} of ")
    assert file_name in str(error.value)
    assert message in str(error.value)
    # Stopped before anything was saved
    assert not list((run_folder / "Output").iterdir())


@pytest.mark.parametrize("values, message", [
    ({"Modelling_Date": "29/05/2023"}, "Modelling_Date is 29/05/2023, but EIOPA_curves_date is 29/04/2023"),
    ({"EIOPA_curves_date": ""}, "EIOPA_curves_date is empty"),
    ({"n_proj_years": "0"}, "n_proj_years must be 1 or more"),
    ({"n_proj_years": "ten"}, "n_proj_years must be a whole number, not 'ten'"),
    ({"random_seed": "-1"}, "random_seed must be 0 or more"),
    ({"country": "Slovenija"}, "Slovenija"),
])
def test_main_rejects_a_wrong_parameter(run_folder: Path, values: Dict[str, str], message: str) -> None:
    _set_parameters(run_folder, values)

    with pytest.raises(ValueError, match=message):
        osem.main.main()


def test_main_names_a_missing_parameter(run_folder: Path) -> None:
    parameters = run_folder / FIXTURE_INPUT / "Parameters.csv"
    lines = parameters.read_text(encoding="utf-8").splitlines()
    parameters.write_text("\n".join(line for line in lines if not line.startswith("EIOPA_curves_date")), encoding="utf-8")

    with pytest.raises(ValueError, match="Parameters.csv: There is no row for EIOPA_curves_date"):
        osem.main.main()


def test_files_of_the_other_liability_mode_are_not_checked(run_folder: Path) -> None:
    _set_cell(run_folder / FIXTURE_INPUT / "Unit_Linked_Policies.csv", 1, "MV", "-1")
    _set_parameters(run_folder, {"liability_mode": "cashflow", "n_proj_years": "1"})

    osem.main.main()

    assert (run_folder / "Output" / "Results.csv").exists()


def test_shares_with_a_price_of_0_are_allowed_with_a_warning(run_folder: Path, caplog: pytest.LogCaptureFixture) -> None:
    _set_cell(run_folder / FIXTURE_INPUT / "Equity_Portfolio.csv", 1, "Market_Price", "0")
    _set_parameters(run_folder, {"n_proj_years": "1"})

    osem.main.main()

    assert "100 units but a Market_Price of 0" in caplog.text


@pytest.mark.parametrize("text, message", [
    ("Asset_ID,Units\nA,1,5\n", "Row 1 of .* has more cells than there are columns"),
    ("Asset_ID;Units\nA;1\n", "has no Asset_ID, Units column"),
    ("Asset_ID,Units\nA,1\n,2\n", "Row 2 of .*: Asset_ID is empty"),
    ("Asset_ID,Units\nA,1\nB,2\n A ,3\n", "Row 3 of .*: Asset_ID A is used more than once"),
    ("", "has no Asset_ID, Units column"),
])
def test_read_rows_rejects_a_broken_file(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "Assets.csv"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        list(read_rows(str(path), ["Asset_ID", "Units"], id_column="Asset_ID"))


def test_read_rows_names_a_file_with_another_encoding(tmp_path: Path) -> None:
    path = tmp_path / "Assets.csv"
    path.write_bytes("Asset_ID,Issuer\nA,Société\n".encode("cp1252"))

    with pytest.raises(ValueError, match="Assets.csv is not saved as UTF-8"):
        list(read_rows(str(path), ["Asset_ID"]))


def test_read_rows_ignores_empty_cells_after_the_last_column(tmp_path: Path) -> None:
    path = tmp_path / "Assets.csv"
    path.write_text("Asset_ID,Units\n A , 1 ,,\nB\n", encoding="utf-8")

    rows = [row for _, row in read_rows(str(path), ["Asset_ID", "Units"], id_column="Asset_ID")]

    assert rows == [{"Asset_ID": "A", "Units": "1"}, {"Asset_ID": "B", "Units": ""}]


@pytest.mark.parametrize("text", ["nan", "inf", "-inf", "abc", "1,5", "3%"])
def test_read_number_rejects_what_is_not_a_number(text: str) -> None:
    with pytest.raises(ValueError, match="Units must be a number"):
        read_number({"Units": text}, "Units")


@pytest.mark.parametrize("field, value", [
    ("units", -1.0), ("units", math.nan), ("market_price", -1.0), ("dividend_yield", 3.0), ("growth_rate", -1.0),
])
def test_equity_share_rejects_a_value_that_is_not_allowed(field: str, value: float) -> None:
    numbers: Dict[str, float] = {"units": 1.0, "market_price": 1.0, "dividend_yield": 0.03, "growth_rate": 0.01, field: value}

    with pytest.raises(ValueError, match=field.replace("_", " ").capitalize()):
        EquityShare(asset_id="A", nace="K", sector=Sector.FINANCIALS, issuer=None, issue_date=date(2021, 12, 3),
                    frequency=Frequency.ANNUAL, spread_country=0.0, spread_sector=0.0, spread_stress=0.0, **numbers)


def test_loaders_without_a_modelling_date_do_not_check_against_it(run_folder: Path) -> None:
    policies = run_folder / FIXTURE_INPUT / "Unit_Linked_Policies.csv"
    _set_cell(policies, 1, "Birth_Date", "01/01/2070")

    assert len(list(get_unit_linked_policies(str(policies)))) == 5


def test_every_input_set_passes_the_checks() -> None:
    # The live files have their own check at the start of every run, and change with it
    root = Path(__file__).parent.parent
    for ini_file in (FIXTURE / "ALM.ini", root / "notebooks" / "data" / "notebooks.ini"):
        conf = get_configuration(str(ini_file), os)
        folder = root / Path(conf.input_path).relative_to(os.getcwd())
        assert len(get_society(str(folder / "mortality.csv")).mortality_male) == 111
        assert len(import_SWEiopa(str(folder / "Param_no_VA.csv"), str(folder / "Curves_no_VA.csv"), "Slovenia")[1]) == 150
