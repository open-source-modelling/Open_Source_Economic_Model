"""Tests for ComparisonClass.py. The runs of every scenario are in test_Report.py."""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from osem.ComparisonClass import build_comparison_data, comparison_to_frame, create_comparison, run_folder
from osem.RunRecordClass import CodeVersion, RunRecord
from osem.ScenarioClass import Scenario

NO_VALUE = float("nan")
DATES = ["2026-09-30", "2027-09-30", "2028-09-30"]


def _results(cash: list[float], market_value: list[float], **columns: list[float]) -> pd.DataFrame:
    # Only the columns that the comparison reads. Those of the unit-linked mode are empty unless given
    count = len(cash)
    return pd.DataFrame({
        "End cash": cash, "End market value": market_value, "Portfolio return": [NO_VALUE] + [0.05] * (count - 1),
        **{name: columns.get(name.replace(" ", "_"), [NO_VALUE] * count) for name in (
            "Remaining liability payments", "UL reserve", "UL guaranteed value", "UL guarantee shortfall",
            "Company account", "Company account after guarantee shortfall", "UL deaths", "UL lapses",
            "UL mortality guarantee cash flow", "UL lapse guarantee cash flow",
        )},
    }, index=DATES[:count])


def _unit_linked(market_value: list[float], shortfall: list[float], **columns: list[float]) -> pd.DataFrame:
    # Nobody dies or lapses unless given. Nothing happens on the modelling date, so it has no value
    account = [0.0, 10.0, 20.0]
    nothing = [NO_VALUE, 0.0, 0.0]
    return _results([0.0] * 3, market_value, **{
        "UL_reserve": market_value, "UL_guaranteed_value": [90.0, 95.0, 99.0],
        "UL_guarantee_shortfall": shortfall, "Company_account": account,
        "Company_account_after_guarantee_shortfall": [left - short for left, short in zip(account, shortfall)],
        "UL_deaths": nothing, "UL_lapses": nothing,
        "UL_mortality_guarantee_cash_flow": nothing, "UL_lapse_guarantee_cash_flow": nothing, **columns,
    })


def test_run_folder() -> None:
    assert run_folder("Output", "none") == Path("Output")
    assert run_folder("Output", "Equity crash") == Path("Output", "Scenarios", "Equity crash")


def test_comparison_of_cashflow_runs() -> None:
    comparison = comparison_to_frame({
        "none": _results([10.0, 0.0, 5.0], [90.0, 80.0, 85.0]),
        "crash": _results([10.0, -7.0], [90.0, 0.0]),
    })

    assert comparison["Scenario"].tolist() == ["none"] * 3 + ["crash"] * 2
    assert comparison["Date"].tolist() == DATES + DATES[:2]
    assert comparison["Total assets"].tolist() == [100.0, 80.0, 90.0, 100.0, -7.0]
    assert comparison["Assets exhausted"].tolist() == [0, 0, 0, 0, 1]
    assert comparison["UL reserve"].isna().all()

    data = build_comparison_data(comparison, {"crash": "2027 equities −30%"}, {"none": "Report.html"})

    assert (data["mode"], data["years"], data["has_guarantees"]) == ("cashflow", [2026, 2027, 2028], False)
    normal, crash = data["runs"]
    assert normal == {
        "name": "none", "description": None, "report": "Report.html", "total": [100.0, 80.0, 90.0], "company": None,
        "shortfall": None, "guarantees_paid": None, "deaths": None, "lapses": None, "total_guarantees_paid": None,
        "total_deaths": None, "total_lapses": None, "lowest": {"value": 80.0, "year": 2027}, "largest_shortfall": None,
        "closing_company": None, "closing_assets": 90.0, "exhausted_year": None,
    }
    assert (crash["description"], crash["report"]) == ("2027 equities −30%", None)
    assert (crash["exhausted_year"], crash["closing_assets"], crash["lowest"]["value"]) == (2027, None, -7.0)


def test_comparison_of_unit_linked_runs() -> None:
    comparison = comparison_to_frame({
        "none": _unit_linked([100.0, 110.0, 120.0], [0.0, 0.0, 0.0]),
        "crash": _unit_linked([100.0, 70.0, 80.0], [0.0, 25.0, 19.0]),
    })

    data = build_comparison_data(comparison, {}, {})

    normal, crash = data["runs"]
    assert (data["mode"], data["has_guarantees"]) == ("unit_linked", True)
    # The modelling date, on which the account is always 0, does not count as the lowest point
    assert normal["lowest"] == {"value": 10.0, "year": 2027}
    assert normal["largest_shortfall"] == {"value": 0.0, "year": 2027}
    assert crash["lowest"] == {"value": -15.0, "year": 2027}
    assert crash["largest_shortfall"] == {"value": 25.0, "year": 2027}
    assert (crash["shortfall"], crash["company"]) == ([0.0, 25.0, 19.0], [0.0, -15.0, 1.0])
    # Less the shortfall, like the lowest point
    assert (normal["closing_company"], crash["closing_company"]) == (20.0, 1.0)


def test_comparison_of_a_unit_linked_run_that_ends_early() -> None:
    exhausted = _unit_linked([100.0, 110.0, 0.0], [0.0] * 3)
    exhausted.loc[DATES[-1], "End cash"] = -7.0

    run = build_comparison_data(comparison_to_frame({"none": exhausted}), {}, {})["runs"][0]

    # The last year of this run is not the end of the others, so there is nothing to compare
    assert (run["exhausted_year"], run["closing_company"], run["closing_assets"]) == (2028, None, None)


def test_comparison_adds_up_deaths_lapses_and_guarantees_paid() -> None:
    comparison = comparison_to_frame({
        "none": _unit_linked([100.0, 110.0, 120.0], [0.0] * 3, UL_deaths=[NO_VALUE, 3.0, 2.0], UL_lapses=[NO_VALUE, 4.0, 1.0]),
        "crash and lapses": _unit_linked(
            [100.0, 70.0, 80.0], [0.0] * 3, UL_deaths=[NO_VALUE, 3.0, 0.0], UL_lapses=[NO_VALUE, 40.0, 0.0],
            UL_mortality_guarantee_cash_flow=[NO_VALUE, -5.5, 0.0], UL_lapse_guarantee_cash_flow=[NO_VALUE, -20.25, -1.0],
        ),
    })

    # The table keeps the names and the signs of Results.csv
    crash_rows = comparison[comparison["Scenario"] == "crash and lapses"]
    assert crash_rows["UL lapses"].tolist()[1:] == [40.0, 0.0]
    assert crash_rows["UL lapse guarantee cash flow"].tolist()[1:] == [-20.25, -1.0]

    data = build_comparison_data(comparison, {}, {})

    normal, crash = data["runs"]
    assert (normal["deaths"], normal["lapses"]) == ([None, 3.0, 2.0], [None, 4.0, 1.0])
    assert (normal["total_deaths"], normal["total_lapses"]) == (5, 5)
    assert (crash["total_deaths"], crash["total_lapses"]) == (3, 40)
    # A payment in one run is enough to show the guarantees paid of all of them, also without a shortfall
    assert (normal["guarantees_paid"], normal["total_guarantees_paid"]) == ([None, 0.0, 0.0], 0.0)
    assert (crash["guarantees_paid"], crash["total_guarantees_paid"]) == ([None, 25.75, 1.0], 26.75)
    assert crash["shortfall"] is None


def test_comparison_of_runs_of_0_years() -> None:
    comparison = comparison_to_frame({"none": _results([10.0], [90.0]), "crash": _results([10.0], [90.0])})

    data = build_comparison_data(comparison, {}, {})

    assert data["years"] == [2026]
    assert [run["lowest"] for run in data["runs"]] == [{"value": 100.0, "year": 2026}] * 2


def test_comparison_leaves_out_what_is_0_in_every_run() -> None:
    comparison = comparison_to_frame({"none": _unit_linked([100.0, 110.0, 120.0], [0.0, 0.0, 0.0])})

    data = build_comparison_data(comparison, {}, {})

    assert data["has_guarantees"]
    run = data["runs"][0]
    for name in ("shortfall", "largest_shortfall", "guarantees_paid", "total_guarantees_paid"):
        assert run[name] is None
    # Deaths and lapses are always shown
    assert (run["total_deaths"], run["total_lapses"]) == (0, 0)


@pytest.mark.parametrize("scenario_count", [1, 12])
def test_create_comparison_writes_a_page_that_works_offline(tmp_path: Path, scenario_count: int) -> None:
    scenarios = [Scenario(f"Crash {number}") for number in range(1, scenario_count + 1)]
    for name in ["none", *(scenario.name for scenario in scenarios)]:
        folder = run_folder(str(tmp_path), name)
        folder.mkdir(parents=True, exist_ok=True)
        _results([10.0, 0.0, 5.0], [90.0, 80.0, 85.0]).to_csv(folder / "Results.csv")
        (folder / "Report.html").write_text("a report", encoding="utf-8")

    started = datetime(2026, 12, 27, 21, 1, 45, tzinfo=timezone.utc)
    RunRecord(Path("2026-12-27_210145"), started, CodeVersion("0.1.0", "ab" * 32)).save_run_file(tmp_path)

    page = create_comparison(str(tmp_path), scenarios).read_text(encoding="utf-8")

    assert "__REPORT_DATA__" not in page and "__CHART_LIBRARY__" not in page
    assert "<script src" not in page and "<link" not in page
    data: dict[str, Any] = json.loads(page.split("const D = ", 1)[1].split(";\n", 1)[0].replace("<\\/", "</"))
    # Without a commit, the checksum says which code it was
    assert data["run"] == "Run 2026-12-27_210145, OSEM 0.1.0, code checksum abababababab"
    assert [run["name"] for run in data["runs"]] == ["none", *(scenario.name for scenario in scenarios)]
    assert all((tmp_path / run["report"].replace("%20", " ")).exists() for run in data["runs"])
    # A name or a description is free text, and never read as part of the page
    assert "escapeHtml(title(run))" in page and "escapeHtml(run.description" in page
    table = pd.read_csv(tmp_path / "Scenario_Comparison.csv", encoding="utf-8-sig")
    assert len(table) == 3 * (scenario_count + 1)
