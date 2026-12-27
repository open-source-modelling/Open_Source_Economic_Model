from pathlib import Path
from typing import Any, Dict, List, Optional, cast
from urllib.parse import quote

import pandas as pd

from osem.MainLoop import assets_exhausted
from osem.ReportClass import REPORT_FILE, RESULTS_FILE, describe_run, render_report
from osem.ScenarioClass import NORMAL_RUN, Scenario
from osem.logging_utils import get_file_logger

logger = get_file_logger(__name__, "ALM.log")

SCENARIO_FOLDER = "Scenarios"
COMPARISON_FILE = "Scenario_Comparison.csv"
COMPARISON_PAGE = "Scenario_Comparison.html"
COMPARISON_TEMPLATE = "comparison_template.html"

# The columns of Results.csv that Scenario_Comparison.csv repeats for every run. Those that belong
# to the other liability mode stay empty, as in Results.csv
COMPARED_COLUMNS = (
    "Portfolio return",
    "Remaining liability payments",
    "UL reserve",
    "UL guaranteed value",
    "UL guarantee shortfall",
    "Company account",
    "Company account after guarantee shortfall",
    "UL deaths",
    "UL lapses",
    "UL mortality guarantee cash flow",
    "UL lapse guarantee cash flow",
)


def run_folder(output_path: str, scenario_name: str) -> Path:
    """
    Name the folder with the results of one run, when the model runs every scenario.

    Parameters
    ----------
    output_path: str
        The folder with the results of the normal run
    scenario_name: str
        The name of the scenario, or NORMAL_RUN

    Returns
    -------
    Path
        That folder itself for the normal run, and a folder below it for a scenario.
        Ex. Output/Scenarios/crash
    """
    if scenario_name == NORMAL_RUN:
        return Path(output_path)
    return Path(output_path) / SCENARIO_FOLDER / scenario_name


def comparison_to_frame(results_by_run: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Put the main results of every run below each other, for Scenario_Comparison.csv.

    Parameters
    ----------
    results_by_run: Dict[str, pd.DataFrame]
        The contents of Results.csv of each run, by the name of its scenario. The normal run is
        called NORMAL_RUN

    Returns
    -------
    pd.DataFrame
        One row per run and date. Total assets are the invested assets and the cash. Assets
        exhausted is 1 on the date on which the assets of a run ran out, its last one, and 0 on
        every other date
    """
    frames: List[pd.DataFrame] = []
    for name, results in results_by_run.items():
        frame = pd.DataFrame({
            "Scenario": name,
            "Date": results.index,
            "Total assets": (results["End cash"] + results["End market value"]).to_numpy(),
        })
        for column in COMPARED_COLUMNS:
            frame[column] = results[column].to_numpy()
        frame["Assets exhausted"] = [
            int(assets_exhausted(market_value=market_value, cash=cash))
            for market_value, cash in zip(results["End market value"].tolist(), results["End cash"].tolist())
        ]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _amounts(column: pd.Series) -> List[Optional[float]]:
    """
    Convert a column of amounts for the page.

    Parameters
    ----------
    column: pd.Series
        The amounts by date

    Returns
    -------
    List[Optional[float]]
        The amounts rounded to two decimals, and None where there is none
    """
    return [None if pd.isna(value) else round(float(value), 2) for value in column.tolist()]


def _extreme(run: pd.DataFrame, column: str, largest: bool) -> Dict[str, Any]:
    """
    Find the lowest or the largest amount of a run after the modelling date. A run of 0 years only
    has the amount on the modelling date.

    Parameters
    ----------
    run: pd.DataFrame
        The rows of one run in the comparison table
    column: str
        The column of interest
    largest: bool
        True for the largest amount, False for the lowest one

    Returns
    -------
    Dict[str, Any]
        The amount and the year in which it is reached first
    """
    years = run.iloc[1:] if len(run) > 1 else run
    amounts = years[column]
    position = int(amounts.argmax() if largest else amounts.argmin())
    return {"value": round(float(amounts.iloc[position]), 2), "year": int(str(years["Date"].iloc[position])[:4])}


def build_comparison_data(
    comparison: pd.DataFrame, descriptions: Dict[str, str], reports: Dict[str, str]
) -> Dict[str, Any]:
    """
    Arrange the comparison table into the structure that the comparison page draws from.

    Parameters
    ----------
    comparison: pd.DataFrame
        The output of comparison_to_frame
    descriptions: Dict[str, str]
        What happens in each scenario, by name
    reports: Dict[str, str]
        The address of the report of each run, relative to the comparison page. A run whose assets
        ran out has no report

    Returns
    -------
    Dict[str, Any]
        All the values the page needs, ready to be saved as JSON
    """
    unit_linked = bool(comparison["UL reserve"].notna().any())
    has_guarantees = bool((comparison["UL guaranteed value"] > 0).any())
    # What the insurer paid to the customers, which is negative in Results.csv
    guarantees_paid = -(comparison["UL mortality guarantee cash flow"] + comparison["UL lapse guarantee cash flow"])
    # Without a shortfall or a payment in any run, its column and its chart would only be zeros
    has_shortfall = bool((comparison["UL guarantee shortfall"] > 0).any())
    has_payments = bool((guarantees_paid > 0).any())
    # What the insurer has left: its own account next to the unit-linked fund, or all assets
    own_money = "Company account after guarantee shortfall" if unit_linked else "Total assets"

    runs: List[Dict[str, Any]] = []
    for name in cast(List[str], comparison["Scenario"].unique().tolist()):
        run = comparison[comparison["Scenario"] == name]
        paid = guarantees_paid[run.index]
        exhausted = bool(run["Assets exhausted"].iloc[-1])
        runs.append({
            "name": name,
            "description": descriptions.get(name),
            "report": reports.get(name),
            "total": _amounts(run["Total assets"]),
            "company": _amounts(run["Company account after guarantee shortfall"]) if unit_linked else None,
            "shortfall": _amounts(run["UL guarantee shortfall"]) if has_shortfall else None,
            "guarantees_paid": _amounts(paid) if has_payments else None,
            "deaths": _amounts(run["UL deaths"]) if unit_linked else None,
            "lapses": _amounts(run["UL lapses"]) if unit_linked else None,
            "total_guarantees_paid": round(float(paid.sum()), 2) if has_payments else None,
            "total_deaths": int(run["UL deaths"].sum()) if unit_linked else None,
            "total_lapses": int(run["UL lapses"].sum()) if unit_linked else None,
            "lowest": _extreme(run, own_money, largest=False),
            "largest_shortfall": _extreme(run, "UL guarantee shortfall", largest=True) if has_shortfall else None,
            "closing_company": round(float(run[own_money].iloc[-1]), 2) if unit_linked and not exhausted else None,
            "closing_assets": None if exhausted else round(float(run["Total assets"].iloc[-1]), 2),
            "exhausted_year": int(str(run["Date"].iloc[-1])[:4]) if exhausted else None,
        })
    # A run whose assets run out has fewer years than the others
    years = sorted({int(str(day)[:4]) for day in comparison["Date"].tolist()})
    return {
        "mode": "unit_linked" if unit_linked else "cashflow",
        "years": years,
        "has_guarantees": has_guarantees,
        "runs": runs,
    }


def create_comparison(output_path: str, scenarios: List[Scenario]) -> Path:
    """
    Write Scenario_Comparison.csv and Scenario_Comparison.html from the saved results of the normal
    run and of every scenario.

    Parameters
    ----------
    output_path: str
        The folder with the results of the normal run, its Run.csv and the folders of the scenarios
    scenarios: List[Scenario]
        The scenarios that were run

    Returns
    -------
    Path
        The location of the comparison page
    """
    results_by_run: Dict[str, pd.DataFrame] = {}
    reports: Dict[str, str] = {}
    for name in [NORMAL_RUN, *(scenario.name for scenario in scenarios)]:
        folder = run_folder(output_path, name)
        results_by_run[name] = pd.read_csv(folder / RESULTS_FILE, index_col=0)
        if (folder / REPORT_FILE).exists():
            reports[name] = quote((folder / REPORT_FILE).relative_to(output_path).as_posix())

    comparison = comparison_to_frame(results_by_run)
    comparison.to_csv(Path(output_path) / COMPARISON_FILE, index=False, encoding="utf-8-sig")
    descriptions = {scenario.name: scenario.description() for scenario in scenarios}
    data = build_comparison_data(comparison, descriptions, reports)
    data["run"] = describe_run(Path(output_path))
    page = render_report(data, COMPARISON_TEMPLATE)
    page_path = Path(output_path) / COMPARISON_PAGE
    page_path.write_text(page, encoding="utf-8")
    logger.info(f"Comparison of the scenarios saved to {page_path}")
    return page_path
