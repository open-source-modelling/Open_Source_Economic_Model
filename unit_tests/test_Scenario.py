"""Tests for ScenarioClass.py, get_scenarios and the functions that apply a scenario. The runs with a
scenario are in test_Report.py."""
import logging
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from osem.ImportData import get_configuration, get_scenarios
from osem.MainLoop import change_spreads, scale_dividends, set_price_change
from osem.NewBondClasses import NewBondAssumptions
from osem.ScenarioClass import Scenario, ScenarioYear, scenario_to_frame
from osem.SectorClass import Sector

HEADER = "Scenario,Date,Equity,Total_Return_Index,Interest_Rate,Corporate_Spread,Lapse_Stress,Mortality_Stress\n"
DATES = [date(2027, 9, 30), date(2028, 9, 30), date(2029, 9, 30)]
EQ1, EQ2 = "XXEQ00000014", "XXEQ00000022"


def _file(tmp_path: Path, rows: str) -> str:
    path = tmp_path / "Scenarios.csv"
    path.write_text(HEADER + rows, encoding="utf-8")
    return str(path)


# ---------- the file with the scenarios ----------

@pytest.mark.parametrize("ini", ["ALM.ini", "unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_every_configuration_names_a_file_with_scenarios(ini: str) -> None:
    repository = Path(__file__).resolve().parents[1]
    conf = get_configuration(str(repository / ini), os)

    # The file can only be read from the folder that the .ini file belongs to
    assert Path(conf.input_scenarios).name == "Scenarios.csv"
    folder = (repository / ini).parent / "Input"
    # Without dates, so that the scenarios in Input/ can be for any year
    scenarios = get_scenarios(str(folder / "Scenarios.csv"), [])
    if ini != "ALM.ini":  # The tests and notebooks run without scenarios
        assert scenarios == {}


def test_get_scenarios(tmp_path: Path) -> None:
    rows = (
        "crash,30/09/2028,-0.3,-0.25,,\n"
        " Slump and recovery ,30/09/2028, -0.4 ,,,\n"
        "Slump and recovery,30/09/2027,,,,\n"
        "Slump and recovery,30/09/2029,1,0,,\n"
        "rates,30/09/2027,,,-0.01,0.2\n"
        "customers,30/09/2027,,,,,0.36,-1\n"
        "customers,30/09/2028,,,,,-0.36,5\n"
    )

    scenarios = get_scenarios(_file(tmp_path, rows), DATES)

    assert list(scenarios) == ["crash", "Slump and recovery", "rates", "customers"]
    assert scenarios["rates"].years == {DATES[0]: ScenarioYear(interest_rate=-0.01, corporate_spread=0.2)}
    assert scenarios["customers"].years == {
        DATES[0]: ScenarioYear(lapse_stress=0.36, mortality_stress=-1.0),
        DATES[1]: ScenarioYear(lapse_stress=-0.36, mortality_stress=5.0),
    }
    assert scenarios["crash"] == Scenario("crash", {DATES[1]: ScenarioYear(equity=-0.3, total_return_index=-0.25)})
    assert scenarios["Slump and recovery"].years == {
        DATES[0]: ScenarioYear(),
        DATES[1]: ScenarioYear(equity=-0.4),
        DATES[2]: ScenarioYear(equity=1.0, total_return_index=0.0),
    }


@pytest.mark.parametrize("row, message", [
    (",30/09/2028,-0.3,,,", "A scenario must have a name"),
    ("None,30/09/2028,-0.3,,,", "cannot be called 'None'"),
    ("ALL,30/09/2028,-0.3,,,", "cannot be called 'ALL'"),
    ("CRASH,30/09/2028,-0.3,,,", "The scenario CRASH is spelled crash in an earlier row"),
    ("1/2,30/09/2028,-0.3,,,", "The name '1/2' cannot be used for a folder"),
    ("con,30/09/2028,-0.3,,,", "The name 'con' cannot be used for a folder"),
    (f"{'x' * 51},30/09/2028,-0.3,,,", "up to 50 letters"),
    ("crash,2028-09-30,-0.3,,,", "2028-09-30"),
    ("crash,,-0.3,,,", "Date is empty"),
    ("crash,29/09/2028,-0.3,,,", "29/09/2028 is not a projection date. The first one is 30/09/2027"),
    ("crash,30/09/2026,-0.3,,,", "30/09/2026 is not a projection date"),
    ("crash,30/09/2027,-0.2,,,", "crash already has a row for 30/09/2027"),
    ("crash,30/09/2028,minus 30%,,,", "minus 30%"),
    ("crash,30/09/2028,-1,,,", "Equity must be above -1 and at most 1, where 0.01 means 1%, not -1.0"),
    ("crash,30/09/2028,,-30,,", "Total_Return_Index must be above -1 and at most 1, where 0.01 means 1%, not -30.0"),
    ("crash,30/09/2028,15,,,", "Equity must be above -1"),
    ("crash,30/09/2028,nan,,,", "Equity must be a number"),
    ("crash,30/09/2028,,,1,", "Interest_Rate must be from -0.2 to 0.2, where 0.01 means one percentage point, not 1.0"),
    ("crash,30/09/2028,,,,-0.25", "Corporate_Spread must be from -0.2 to 0.2"),
    ("crash,30/09/2028,,,nan,", "Interest_Rate must be a number"),
    ("crash,30/09/2028,,,,,36,", "Lapse_Stress must be from -1 to 1, where 0.01 means one percentage point, not 36.0"),
    ("crash,30/09/2028,,,,,-1.01,", "Lapse_Stress must be from -1 to 1"),
    ("crash,30/09/2028,,,,,,15", "Mortality_Stress must be from -1 to 5, where 0.01 means 1%, not 15.0"),
    ("crash,30/09/2028,,,,,,-1.5", "Mortality_Stress must be from -1 to 5"),
])
def test_get_scenarios_names_the_row_with_the_mistake(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        get_scenarios(_file(tmp_path, "crash,30/09/2027,-0.1,,,\n" + row + "\n"), DATES)

    assert str(error.value).startswith("Row 2 of ") and "Scenarios.csv: " in str(error.value)
    assert message in str(error.value)


def test_the_changes_of_a_rate_add_up(tmp_path: Path) -> None:
    # Someone who writes how far the rates are off in every year, and not how much they change in it
    rows = "low rates,30/09/2028,,,-0.1,\nlow rates,30/09/2027,,,-0.1,\nlow rates,30/09/2029,,,-0.1,\n"
    with pytest.raises(ValueError, match=r"Scenarios.csv: The changes of Interest_Rate in the scenario low rates add up to -0.3 on 30/09/2029"):
        get_scenarios(_file(tmp_path, rows), DATES)
    with pytest.raises(ValueError, match="The changes of Corporate_Spread in the scenario wide add up to 0.25 on 30/09/2028"):
        get_scenarios(_file(tmp_path, "wide,30/09/2027,,,,0.2\nwide,30/09/2028,,,,0.05\n"), DATES)

    # Both limits are allowed, and the order of the rows does not matter
    rows = "up and down,30/09/2029,,,-0.1,\nup and down,30/09/2028,,,0.13,\nup and down,30/09/2027,,,0.07,-0.2\n"
    assert len(get_scenarios(_file(tmp_path, rows), DATES)["up and down"].years) == 3


def test_the_stresses_of_the_policies_add_up_too(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="The changes of Lapse_Stress in the scenario run add up to 1.2 on 30/09/2028.*from -1 to 1"):
        get_scenarios(_file(tmp_path, "run,30/09/2027,,,,,0.6,\nrun,30/09/2028,,,,,0.6,\n"), DATES)
    with pytest.raises(ValueError, match="The changes of Mortality_Stress in the scenario plague add up to -1.1 on 30/09/2029"):
        get_scenarios(_file(tmp_path, "plague,30/09/2027,,,,,,-0.5\nplague,30/09/2029,,,,,,-0.6\n"), DATES)


def test_lasting_change_adds_up_until_it_is_changed_back() -> None:
    scenario = Scenario("lapses", {
        DATES[2]: ScenarioYear(lapse_stress=-0.2),
        DATES[0]: ScenarioYear(lapse_stress=0.07, mortality_stress=0.15),
        DATES[1]: ScenarioYear(lapse_stress=0.13),
    })

    assert scenario.lasting_change("Lapse_Stress", date(2026, 9, 30)) == 0.0
    assert [scenario.lasting_change("Lapse_Stress", day) for day in DATES] == [0.07, 0.2, 0.0]
    assert [scenario.lasting_change("Mortality_Stress", day) for day in DATES] == [0.15, 0.15, 0.15]
    assert scenario.lasting_change("Interest_Rate", DATES[2]) == 0.0


def test_get_scenarios_requires_every_column(tmp_path: Path) -> None:
    path = tmp_path / "Scenarios.csv"
    path.write_text("Scenario,Date,Equity\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Total_Return_Index"):
        get_scenarios(str(path), DATES)


def test_get_scenarios_leaves_out_the_years_after_the_run(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    rows = "crash,30/09/2029,-0.3,\ncrash,30/09/2030,-0.2,\nlate,30/09/2030,-0.2,\n"
    logger = logging.getLogger("osem.ImportData")
    logger.addHandler(caplog.handler)

    scenarios = get_scenarios(_file(tmp_path, rows), DATES)

    logger.removeHandler(caplog.handler)
    assert scenarios == {
        "crash": Scenario("crash", {DATES[2]: ScenarioYear(equity=-0.3)}), "late": Scenario("late"),
    }
    assert "Row 2 of" in caplog.text and "Row 3 of" in caplog.text and "Row 1 of" not in caplog.text
    # A run of 0 years has no projection date at all
    assert get_scenarios(_file(tmp_path, rows), []) == {"crash": Scenario("crash"), "late": Scenario("late")}
    # A mistake in a row that is left out is still found
    with pytest.raises(ValueError, match="Row 2 of .*already has a row for 30/09/2030"):
        get_scenarios(_file(tmp_path, "crash,30/09/2030,-0.3,\ncrash,30/09/2030,-0.2,\n"), DATES)


def test_a_scenario_is_the_same_after_saving(tmp_path: Path) -> None:
    scenario = Scenario("crash", {
        DATES[1]: ScenarioYear(equity=-0.3, corporate_spread=0.015),
        DATES[0]: ScenarioYear(total_return_index=0.07, interest_rate=-0.01, lapse_stress=0.36, mortality_stress=0.15),
    })

    scenario_to_frame(scenario).to_csv(tmp_path / "Scenario.csv", index=False, encoding="utf-8-sig")

    assert get_scenarios(str(tmp_path / "Scenario.csv"), DATES) == {"crash": scenario}
    assert scenario_to_frame(None).empty
    assert list(scenario_to_frame(None)) == HEADER.strip().split(",")


def test_description_lists_the_years_in_order() -> None:
    scenario = Scenario("crash", {
        DATES[2]: ScenarioYear(equity=0.07, total_return_index=0.0),
        DATES[1]: ScenarioYear(),
        DATES[0]: ScenarioYear(equity=-0.3, total_return_index=-0.125),
    })

    assert scenario.description() == "2027 equities −30%, indices −12.5%; 2029 equities +7%, indices +0%"
    rates = Scenario("rates", {
        DATES[0]: ScenarioYear(equity=-0.1, interest_rate=0.01, corporate_spread=-0.0025),
        DATES[1]: ScenarioYear(interest_rate=-0.03),
    })
    assert rates.description() == (
        "2027 equities −10%, interest rates +1 point, corporate spreads −0.25 points; 2028 interest rates −3 points"
    )
    customers = Scenario("customers", {
        DATES[0]: ScenarioYear(lapse_stress=0.36, mortality_stress=0.15), DATES[1]: ScenarioYear(lapse_stress=-0.36),
    })
    assert customers.description() == "2027 lapses +36 points, deaths +15%; 2028 lapses −36 points"
    assert Scenario("quiet", {DATES[1]: ScenarioYear()}).description() == "no changes"


# ---------- the prices and the dividends ----------

def test_set_price_change_moves_every_price_by_the_whole_change() -> None:
    price = pd.DataFrame({DATES[0]: [100.0, 50.0]}, index=[EQ1, EQ2])

    price = set_price_change(price, -0.3, DATES[0], DATES[1])

    assert price[DATES[1]].tolist() == pytest.approx([70.0, 35.0])
    assert price[DATES[0]].tolist() == [100.0, 50.0]


def test_scale_dividends_follows_the_price() -> None:
    # Two years of 365 days with a dividend at the end of each and one 73 days, or a fifth, into the first
    start, first, second = date(2025, 1, 1), date(2026, 1, 1), date(2027, 1, 1)
    early = date(2025, 3, 15)
    dividends = pd.DataFrame({early: [1.0, 0.0], first: [2.0, 4.0], second: [3.0, 6.0]}, index=[EQ1, EQ2])
    # The rates are listed in the opposite order to the dividends
    growth_rate = pd.Series([0.0, 0.25], index=[EQ2, EQ1])

    scaled = scale_dividends(dividends, -0.2, growth_rate, start, first, time_frac=1.0)

    # The first share would grow by 25% and falls by 20%, so its price ends at 0.8 / 1.25 = 0.64 of the usual one
    assert scaled.to_numpy() == pytest.approx(np.array([
        [0.64 ** 0.2, 2.0 * 0.64, 3.0 * 0.64],
        [0.0, 4.0 * 0.8, 6.0 * 0.8],
    ]))
    assert dividends[first].tolist() == [2.0, 4.0]  # The table that was passed is not changed


def test_scale_dividends_changes_nothing_when_the_change_is_the_usual_growth() -> None:
    dividends = pd.DataFrame({DATES[1]: [1.0], DATES[2]: [2.0]}, index=[EQ1])

    scaled = scale_dividends(dividends, 0.05, pd.Series([0.05], index=[EQ1]), DATES[0], DATES[1], time_frac=1.0)

    assert scaled.to_numpy() == pytest.approx(dividends.to_numpy())


# ---------- the spreads ----------

def test_change_spreads_moves_only_the_bonds_in_the_list() -> None:
    zspread = pd.DataFrame({DATES[0]: [0.01, 0.005, 0.0]}, index=["CORP1", "GOV1", "CORP2"])

    changed = change_spreads(zspread, ["CORP1", "CORP2"], 0.02)

    assert changed[DATES[0]].tolist() == pytest.approx([0.03, 0.005, 0.02])
    assert zspread[DATES[0]].tolist() == [0.01, 0.005, 0.0]


def test_new_corporate_bonds_get_the_change_of_the_spreads() -> None:
    shares = {Sector.FINANCIALS: 0.25, Sector.ENERGY: 0.75}
    assumptions = NewBondAssumptions({Sector.FINANCIALS: 0.005, Sector.ENERGY: 0.01}, shares, 0.001)

    changed = assumptions.with_corporate_spread_change(0.02)

    assert changed.corporate_spreads == pytest.approx({Sector.FINANCIALS: 0.025, Sector.ENERGY: 0.03})
    assert (changed.corporate_shares, changed.government_spread) == (shares, 0.001)
    assert assumptions.corporate_spreads == {Sector.FINANCIALS: 0.005, Sector.ENERGY: 0.01}
