import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from osem.AllocationClasses import AllocationBand, AllocationBands, AssetClass
from osem.ImportData import get_allocation_bands, get_scenarios
from osem.MainLoop import BAND_TOLERANCE
from osem.ManagerClass import used_weight_column
from osem.ScenarioClass import Scenario
from osem.SectorClass import Sector, sector_column
from osem.logging_utils import get_file_logger

logger = get_file_logger(__name__, "ALM.log")

RESULTS_FILE = "Results.csv"
POLICY_HISTORY_FILE = "UL_Policy_History.csv"
# The same file as it is kept in the folder of a run
POLICY_HISTORY_ZIP = "UL_Policy_History.zip"
NEW_BONDS_FILE = "New_Bonds.csv"
ALLOCATION_BANDS_FILE = "Allocation_Bands.csv"
MANAGER_DECISIONS_FILE = "Manager_Decisions.csv"
SCENARIO_FILE = "Scenario.csv"
RUN_FILE = "Run.csv"
REPORT_FILE = "Report.html"
TEMPLATE_FILE = "report_template.html"
CHART_LIBRARY_FILE = "chart.umd.js"

# Largest error allowed in a reconciliation, relative to the size of the balance being checked.
# Float64 noise over a 50 year run stays around 1e-13.
RECONCILIATION_TOLERANCE = 1e-9

# The Results.csv column that holds the market value of each asset class
ASSET_CLASS_COLUMNS: Dict[AssetClass, str] = {
    AssetClass.EQUITY: "Equity market value",
    AssetClass.CORPORATE_BOND: "Corporate bond market value",
    AssetClass.GOVERNMENT_BOND: "Government bond market value",
    AssetClass.TOTAL_RETURN_INDEX: "Index market value",
}

# The Results.csv column that holds the amount spent on newly issued bonds, by the type of bond
NEW_BOND_COLUMNS: Dict[str, str] = {
    "corporate": "New corporate bond purchases",
    "government": "New government bond purchases",
}

# Most policies the report draws a lane for. A portfolio can hold tens of thousands, and a lane
# for each makes the page unreadable and its year slider unusably slow.
POLICY_LANES = 50


def _values(column: pd.Series) -> List[Optional[float]]:
    """
    Convert a column into a list for the report, with missing values as None so they are valid JSON.

    Parameters
    ----------
    column: pd.Series
        The values to convert

    Returns
    -------
    List[Optional[float]]
        The values rounded to two decimals, which is finer than anything the report displays
    """
    return [None if pd.isna(value) else round(float(value), 2) for value in column.tolist()]


def _total_assets(results: pd.DataFrame) -> pd.Series:
    """
    Calculate cash plus invested assets at the end of each period.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv

    Returns
    -------
    pd.Series
        Total assets per date
    """
    return results["End cash"] + results["End market value"]


def _price_change(results: pd.DataFrame) -> pd.Series:
    """
    Calculate the change in invested assets in each period that did not come from trading. A bond
    notional is added back, because a redemption converts market value into cash without any loss.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv

    Returns
    -------
    pd.Series
        Change in value per date, missing for the opening date
    """
    return results["After growth market value"] + results["Notional cash flow"] - results["Start market value"]


def _is_unit_linked(results: pd.DataFrame) -> bool:
    """
    Tell whether the results come from a unit-linked run, as only those runs record a reserve.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv

    Returns
    -------
    bool
        True for a unit_linked run, False for a cashflow run
    """
    return bool(results["UL reserve"].notna().any())


def _asset_flows(results: pd.DataFrame, unit_linked: bool) -> Dict[str, pd.Series]:
    """
    List everything that moves total assets in a period, excluding trades, which only swap cash
    for assets.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv
    unit_linked: bool
        True for a unit_linked run

    Returns
    -------
    Dict[str, pd.Series]
        The signed flows per date, keyed by the label shown in the report
    """
    flows = {
        "Price change": _price_change(results),
        "Dividends": results["Dividend cash flow"],
        "Coupons": results["Coupon cash flow"],
    }
    if unit_linked:
        flows["Premiums"] = results["UL gross premium cash flow"]
        flows["New business"] = results["UL new business premium cash flow"]
        flows["Fees"] = -(results["UL entry fee cash flow"] + results["UL admin fee cash flow"])
        flows["Deaths"] = results["UL mortality cash flow"]
        flows["Lapses"] = results["UL lapse cash flow"]
    else:
        flows["Liability payments"] = results["Liability cash flow"]
        flows["New premiums"] = results["New business premium cash flow"]
        flows["New payments"] = results["New business payment cash flow"]
    return flows


def _reserve_movements(results: pd.DataFrame) -> Dict[str, pd.Series]:
    """
    List everything that moves the unit-linked reserve in a period.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv from a unit_linked run

    Returns
    -------
    Dict[str, pd.Series]
        The signed movements per date, keyed by the name used in the report data
    """
    return {
        "return_credited": results["UL return credited"],
        # The entry fees are those of the yearly premiums and of the initial premiums of new policies
        "net_premiums": results["UL gross premium cash flow"] + results["UL new business premium cash flow"]
        - results["UL entry fee cash flow"],
        "admin_fees": -results["UL admin fee cash flow"],
        "lapses": results["UL lapse cash flow"],
        "deaths": results["UL mortality cash flow"],
    }


def _annualised_return(results: pd.DataFrame) -> Optional[float]:
    """
    Calculate the compound yearly return of the invested portfolio over the whole run.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv

    Returns
    -------
    Optional[float]
        The annualised return, or None if a period has no return
    """
    returns = results["Portfolio return"].iloc[1:]
    if returns.empty or bool(returns.isna().any()):
        return None
    growth = np.asarray(1.0 + returns, dtype=np.float64)
    return float(np.prod(growth) ** (1.0 / len(growth)) - 1.0)


def _opening_policies(results: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """
    Select the policies in force at the modelling date, each of which has a history row on it.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv, whose index gives the dates
    history: pd.DataFrame
        The contents of UL_Policy_History.csv, with at least one row

    Returns
    -------
    pd.DataFrame
        One history row per policy. Policies sold during the run are left out
    """
    return history[history["Date"].astype(str) == str(results.index[0])]


def _build_policies(results: pd.DataFrame, history: pd.DataFrame, limit: int) -> List[Dict[str, Any]]:
    """
    Arrange the history of the policies with the largest value at the modelling date as one entry
    per policy with a value for every date, largest first. Equal values are ordered by policy id.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv, whose index gives the dates
    history: pd.DataFrame
        The contents of UL_Policy_History.csv
    limit: int
        The most policies to return. Ex. limit = POLICY_LANES

    Returns
    -------
    List[Dict[str, Any]]
        For each policy: id, guaranteed flag, value per date, and its exit if it left
    """
    if history.empty:
        return []
    opening = _opening_policies(results, history)
    largest = opening.sort_values(["Closing_MV", "Policy_ID"], ascending=[False, True])["Policy_ID"].head(limit)
    rank = {int(policy_id): position for position, policy_id in enumerate(largest)}

    positions = {date: position for position, date in enumerate(results.index.tolist())}
    policies: Dict[int, Dict[str, Any]] = {}
    for row in history[history["Policy_ID"].isin(list(rank))].to_dict("records"):
        policy = policies.setdefault(int(row["Policy_ID"]), {
            "id": int(row["Policy_ID"]),
            "guaranteed": bool(row["Is_Guaranteed"]),
            "values": [0.0] * len(positions),
            "exit": None,
        })
        position = positions[str(row["Date"])]
        policy["values"][position] = round(float(row["Closing_MV"]), 2)
        if row["Exit_Type"]:
            policy["exit"] = {
                "index": position,
                "type": str(row["Exit_Type"]),
                "amount": round(float(row["Amount_Paid"]), 2),
            }
    return sorted(policies.values(), key=lambda policy: rank[policy["id"]])


def _weight(value: float, market_value: float) -> Optional[float]:
    """
    Calculate the weight of one sector in the invested portfolio at one date.

    Parameters
    ----------
    value: float
        The market value of the sector
    market_value: float
        The market value of the whole invested portfolio (End market value), excluding cash

    Returns
    -------
    Optional[float]
        The weight rounded to six decimals, finer than the report displays, or None if either
        value is missing or the portfolio is worth nothing
    """
    if pd.isna(value) or pd.isna(market_value) or market_value == 0.0:
        return None
    return round(float(value) / float(market_value), 6)


def _sector_weights(results: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Calculate the weight of each sector in the invested portfolio, cash excluded, at the
    modelling date and at the last date. A sector that holds nothing on both dates is left out.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv

    Returns
    -------
    List[Dict[str, Any]]
        For each sector: its name and its weight at the first and the last date, largest weight
        at the last date first. Sectors with equal weights stay in reporting order, and a sector
        without a weight at the last date comes after the rest.
    """
    market_value = results["End market value"]
    weights: List[Dict[str, Any]] = []
    for sector in Sector:
        values = results[sector_column(sector)]
        start, end = float(values.iloc[0]), float(values.iloc[-1])
        if start == 0.0 and end == 0.0:
            continue
        weights.append({
            "name": sector.value,
            "start": _weight(start, float(market_value.iloc[0])),
            "end": _weight(end, float(market_value.iloc[-1])),
        })
    # sorted keeps the order of equal keys, also with reverse=True
    return sorted(weights, key=lambda weight: -1.0 if weight["end"] is None else weight["end"], reverse=True)


def _rounded(weight: Any) -> Optional[float]:
    """
    Round a weight to six decimals, finer than the report displays.

    Parameters
    ----------
    weight: Any
        The weight, a float or NaN

    Returns
    -------
    Optional[float]
        The rounded weight, or None for NaN
    """
    return None if pd.isna(weight) else round(float(weight), 6)


def _band_weights(results: pd.DataFrame, band: AllocationBand) -> pd.Series:
    """
    Calculate the weight of the group of one band in the invested portfolio, cash excluded, at
    every date.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv
    band: AllocationBand
        The band, on an asset class or a sector

    Returns
    -------
    pd.Series
        The weight at each date; NaN where the portfolio is worth nothing
    """
    if isinstance(band.group, AssetClass):
        column = ASSET_CLASS_COLUMNS[band.group]
    else:
        column = sector_column(band.group)
    market_value = results["End market value"]
    # A portfolio worth nothing has no weights, rather than infinite ones
    return results[column] / market_value.replace(0.0, np.nan)


def _band_breached(results: pd.DataFrame, band: AllocationBand) -> pd.Series:
    """
    Find the dates on which the weight of a band's group is outside the band, with the same
    tolerance for rounding as the model. A date without a weight is not a breach.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv
    band: AllocationBand
        The band

    Returns
    -------
    pd.Series
        True on each date the band is breached
    """
    weights = _band_weights(results, band)
    return (weights < band.min_weight - BAND_TOLERANCE) | (weights > band.max_weight + BAND_TOLERANCE)


def _allocation_bands(results: pd.DataFrame, bands: AllocationBands) -> List[Dict[str, Any]]:
    """
    Describe each allocation band for the report: its limits, the weight of its group at the
    start and the end of the run and its lowest and highest weight after the modelling date,
    and the years it was breached after rebalancing. The modelling date is not counted as a
    breach, as the portfolio is not rebalanced then.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv
    bands: AllocationBands
        The bands of the run, from Allocation_Bands.csv in the output folder

    Returns
    -------
    List[Dict[str, Any]]
        One entry per band, asset classes first and then sectors, each in reporting order
    """
    described: List[Dict[str, Any]] = []
    for band in bands.bands():
        weights = _band_weights(results, band)
        projected = weights.iloc[1:].dropna()
        breached = _band_breached(results, band).iloc[1:]
        described.append({
            "name": str(band.group).replace("_", " "),
            "type": "Asset class" if isinstance(band.group, AssetClass) else "Sector",
            "min": band.min_weight,
            "max": band.max_weight,
            "start": _rounded(weights.iloc[0]),
            "end": _rounded(weights.iloc[-1]),
            "lowest": _rounded(projected.min()) if not projected.empty else None,
            "highest": _rounded(projected.max()) if not projected.empty else None,
            "breach_years": [int(str(date)[:4]) for date in breached.index[breached.to_numpy()]],
        })
    return described


def _manager_decisions(results: pd.DataFrame, decisions: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Describe each decision of the manager for the report: the weights asked for, the weights that
    were used, the reason, and whether the portfolio had the weights that were used after the
    trades of that date.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv
    decisions: pd.DataFrame
        The contents of Manager_Decisions.csv

    Returns
    -------
    List[Dict[str, Any]]
        One entry per decision, in file order. The weights are a list with the name of each asset
        class, in reporting order
    """
    described: List[Dict[str, Any]] = []
    for row in decisions.to_dict("records"):
        decided_on = datetime.strptime(str(row["Date"]), "%d/%m/%Y").date()
        used = {asset_class: float(row[used_weight_column(asset_class)]) for asset_class in AssetClass}
        described.append({
            "year": decided_on.year,
            "weights": [
                {
                    "name": str(asset_class).replace("_", " "),
                    "asked": _rounded(row[asset_class.value]),
                    "used": _rounded(weight),
                }
                for asset_class, weight in used.items()
            ],
            "reason": str(row["Reason"]),
            "reached": not any(
                _band_breached(results, AllocationBand(asset_class, weight, weight)).loc[str(decided_on)]
                for asset_class, weight in used.items()
            ),
        })
    return described


def _new_bond_purchases(results: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Add up what the run spent on newly issued bonds, separately for corporate and government bonds.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv

    Returns
    -------
    List[Dict[str, Any]]
        The type of bond and the amount spent on it, leaving out a type that was not bought
    """
    amounts = {bond_type: float(results[column].sum()) for bond_type, column in NEW_BOND_COLUMNS.items()}
    return [{"type": bond_type, "amount": round(amount, 2)} for bond_type, amount in amounts.items() if amount > 0]


def _check(name: str, errors: pd.Series, scale: pd.Series) -> Dict[str, Any]:
    """
    Turn the errors of one reconciliation into a result. A missing value fails the check, because
    it means a number in the balance could not be calculated.

    Parameters
    ----------
    name: str
        What the check confirms, as shown in the report
    errors: pd.Series
        The amount by which the balance fails to add up, per date
    scale: pd.Series
        The size of the balance per date, which the errors are measured against

    Returns
    -------
    Dict[str, Any]
        The name, whether the check passed, and the largest relative error if there is one
    """
    relative = errors.abs() / scale.abs().clip(lower=1.0)
    complete = not bool(relative.isna().any())
    largest = float(relative.max()) if complete and not relative.empty else None
    passed = complete and (largest is None or largest <= RECONCILIATION_TOLERANCE)
    return {"name": name, "passed": passed, "max_error": largest}


def reconcile_results(results: pd.DataFrame, history: pd.DataFrame, bands: AllocationBands) -> List[Dict[str, Any]]:
    """
    Confirm that the numbers shown in the report add up. Uses the unrounded results.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv
    history: pd.DataFrame
        The contents of UL_Policy_History.csv, empty for a cashflow run
    bands: AllocationBands
        The allocation bands of the run

    Returns
    -------
    List[Dict[str, Any]]
        One result per check
    """
    unit_linked = _is_unit_linked(results)
    total = _total_assets(results)
    closing = total.iloc[1:]
    government = results["Government bond market value"]
    corporate = results["Corporate bond market value"]
    new_bonds = sum(results[column] for column in NEW_BOND_COLUMNS.values())

    flows = sum(flow.iloc[1:] for flow in _asset_flows(results, unit_linked).values())
    checks = [
        _check("Asset movements add up to closing assets", total.shift(1).iloc[1:] + flows - closing, closing),
        _check(
            "Equities, bonds and indices add up to market value",
            results["Equity market value"] + results["Bond market value"] + results["Index market value"]
            - results["End market value"],
            results["End market value"],
        ),
        _check(
            "Corporate and government bonds add up to bond market value",
            corporate + government - results["Bond market value"],
            results["Bond market value"],
        ),
        # With the check above, a government value outside [0, bond market value] means a
        # negative corporate holding, which the chart would draw below zero
        _check(
            "Government bonds are part of bond market value",
            (government - results["Bond market value"]).clip(lower=0.0) + (-government).clip(lower=0.0),
            results["Bond market value"],
        ),
        _check(
            "Sectors add up to market value",
            sum(results[sector_column(sector)] for sector in Sector) - results["End market value"],
            results["End market value"],
        ),
        # Only government bonds have the Government sector, so the two are the same positions
        _check(
            "Government sector equals government bonds",
            results[sector_column(Sector.GOVERNMENT)] - government,
            government,
        ),
        # The report finds the breaches from the weights; the model counted them after rebalancing
        _check(
            "Band breaches match the model's count",
            sum((_band_breached(results, band).astype(float) for band in bands.bands()), pd.Series(0.0, index=results.index))
            - results["Allocation bands breached"],
            pd.Series(1.0, index=results.index),
        ),
        # Purchases and sales agree up to the rounding of the portfolio's value, so that is the scale
        _check(
            "New bonds are paid for by rebalancing sales",
            (new_bonds - results["Band rebalancing sales"]).clip(lower=0.0).iloc[1:],
            results["End market value"].iloc[1:],
        ),
    ]

    if unit_linked:
        reserve = results["UL reserve"]
        movements = sum(movement.iloc[1:] for movement in _reserve_movements(results).values())
        checks.append(_check(
            "Reserve movements add up to closing reserve",
            reserve.shift(1).iloc[1:] + movements - reserve.iloc[1:],
            # The larger of the two, as the reserve can start at 0 with new policies or end at 0
            reserve.shift(1).iloc[1:].clip(lower=reserve.iloc[1:]),
        ))
        in_force = results["UL policies in force"]
        policy_changes = results["UL new policies"] - results["UL deaths"] - results["UL lapses"]
        checks.append(_check(
            "New policies, deaths and lapses add up to policies in force",
            (in_force.shift(1) + policy_changes - in_force).iloc[1:],
            pd.Series(1.0, index=results.index[1:]),
        ))

        company = results["Company account"]
        fees = results["UL entry fee cash flow"] + results["UL admin fee cash flow"]
        guarantees = results["UL mortality guarantee cash flow"] + results["UL lapse guarantee cash flow"]
        checks.append(_check(
            "Fees and guarantees add up to the company account",
            (company.shift(1) + fees + guarantees - company).iloc[1:],
            # The account itself can be close to 0, so the amounts that moved it count too
            (company.shift(1).abs() + fees - guarantees).iloc[1:],
        ))

        shortfall = results["UL guarantee shortfall"]
        checks.append(_check(
            "The shortfall is taken off the company account",
            company - shortfall - results["Company account after guarantee shortfall"],
            company.abs() + shortfall,
        ))

        by_date = history.groupby("Date")
        values = by_date["Closing_MV"].sum().reindex(results.index, fill_value=0.0)
        paid = by_date["Amount_Paid"].sum().reindex(results.index, fill_value=0.0)
        guarantees_paid = by_date["Guarantee_Paid"].sum().reindex(results.index, fill_value=0.0)
        checks.append(_check("Policy values add up to the reserve", values - reserve, reserve))
        outflows = (results["UL mortality cash flow"] + results["UL lapse cash flow"]).iloc[1:]
        checks.append(_check(
            "Policy exits add up to deaths and lapses",
            # The fund pays the exits without the guarantees, which the insurer adds
            (paid - guarantees_paid).iloc[1:] + outflows,
            reserve.shift(1).iloc[1:],
        ))
        checks.append(_check(
            "Policy exits add up to the guarantees paid",
            (guarantees_paid + guarantees).iloc[1:],
            guarantees.iloc[1:],
        ))
    return checks


def build_report_data(
    results: pd.DataFrame,
    history: pd.DataFrame,
    bands: AllocationBands,
    decisions: Optional[pd.DataFrame] = None,
    scenario: Optional[Scenario] = None,
) -> Dict[str, Any]:
    """
    Arrange the saved results into the structure that the report page draws from.

    Parameters
    ----------
    results: pd.DataFrame
        The contents of Results.csv, indexed by date as text (YYYY-MM-DD)
    history: pd.DataFrame
        The contents of UL_Policy_History.csv, empty for a cashflow run
    bands: AllocationBands
        The allocation bands of the run, from Allocation_Bands.csv; empty if none were set
    decisions: Optional[pd.DataFrame]
        The contents of Manager_Decisions.csv. No rows, or None, if no manager decided in the run
    scenario: Optional[Scenario]
        The scenario in Scenario.csv, or None for the normal run

    Returns
    -------
    Dict[str, Any]
        All the values the report needs, ready to be saved as JSON
    """
    unit_linked = _is_unit_linked(results)
    total = _total_assets(results)
    flows = _asset_flows(results, unit_linked)

    if unit_linked:
        # What the customers received: from the fund, and from the insurer for the guarantees
        payouts = sum((results[column].fillna(0.0) for column in (
            "UL mortality cash flow", "UL lapse cash flow",
            "UL mortality guarantee cash flow", "UL lapse guarantee cash flow",
        )), pd.Series(0.0, index=results.index))
    else:
        payouts = results["Liability cash flow"].fillna(0.0) + results["New business payment cash flow"].fillna(0.0)
    paid_positions = [position for position, payout in enumerate(payouts.tolist()) if payout != 0.0]
    last_index = len(results) - 1

    data: Dict[str, Any] = {
        "mode": "unit_linked" if unit_linked else "cashflow",
        "scenario": f"{scenario.name}: {scenario.description()}" if scenario is not None else None,
        "dates": results.index.tolist(),
        "years": [int(str(day)[:4]) for day in results.index.tolist()],
        "opening_assets": round(float(total.iloc[0]), 2),
        "closing_assets": round(float(total.iloc[-1]), 2),
        "paid_out": round(-sum(payouts.tolist()), 2),
        "annualised_return": _annualised_return(results),
        # The report opens on the year with the largest payment, as it shows the most activity
        "largest_payment_index": int(np.argmin(np.asarray(payouts, dtype=np.float64))) if paid_positions else last_index,
        "last_payment_index": paid_positions[-1] if paid_positions else last_index,
        "equity": _values(results["Equity market value"]),
        "corporate_bond": _values(results["Corporate bond market value"]),
        "government_bond": _values(results["Government bond market value"]),
        "index": _values(results["Index market value"]),
        "cash": _values(results["End cash"]),
        "total": _values(total),
        "cash_before_trade": _values(results["Cash before trade"]),
        "obligation": _values(results["UL reserve"] if unit_linked else results["Remaining liability payments"]),
        "flows": [{"label": label, "values": _values(flow)} for label, flow in flows.items()],
        "sectors": _sector_weights(results),
        "bands": _allocation_bands(results, bands),
        "band_sales": _values(results["Band rebalancing sales"]),
        "new_bonds": _new_bond_purchases(results),
        "decisions": _manager_decisions(results, decisions) if decisions is not None else [],
    }

    if unit_linked:
        data["reserve_movements"] = {name: _values(movement) for name, movement in _reserve_movements(results).items()}
        data["company_account"] = _values(results["Company account"])
        data["guaranteed_value"] = _values(results["UL guaranteed value"])
        data["guarantee_shortfall"] = _values(results["UL guarantee shortfall"])
        data["death_guarantees"] = _values(-results["UL mortality guarantee cash flow"])
        data["lapse_guarantees"] = _values(-results["UL lapse guarantee cash flow"])
        data["company_after_shortfall"] = _values(results["Company account after guarantee shortfall"])
        data["has_guarantees"] = bool((results["UL guaranteed value"] > 0).any())
        data["policies_in_force"] = _values(results["UL policies in force"])
        data["policies"] = _build_policies(results, history, POLICY_LANES)
        # The lanes are of the policies at the start of the run, so those sold later are counted apart
        data["policies_total"] = len(_opening_policies(results, history)) if not history.empty else 0
        data["policies_sold"] = int(results["UL new policies"].sum())

    data["checks"] = reconcile_results(results, history, bands)
    return data


def render_report(data: Dict[str, Any], template_file: str = TEMPLATE_FILE) -> str:
    """
    Fill the template of a page with the data and the chart library, so that the page is a single file
    that opens without an internet connection.

    Parameters
    ----------
    data: Dict[str, Any]
        The output of build_report_data, or what another template needs
    template_file: str
        The name of the template in the osem package

    Returns
    -------
    str
        The complete HTML page
    """
    package_folder = Path(__file__).parent
    template = (package_folder / template_file).read_text(encoding="utf-8")
    chart_library = (package_folder / CHART_LIBRARY_FILE).read_text(encoding="utf-8")
    # allow_nan=False rejects a stray NaN, which would otherwise make the page's script invalid.
    # Escaping "</" stops any text in the data from closing the script block early.
    report_data = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return template.replace("__REPORT_DATA__", report_data).replace("__CHART_LIBRARY__", chart_library)


def describe_run(output_path: Path) -> str:
    """
    Say which run and which code gave the results in a folder, for the line below the title.

    Parameters
    ----------
    output_path: Path
        The folder that holds Run.csv

    Returns
    -------
    str
        The run, the version and the commit, or the start of the checksum of the code where Git could
        not name a commit. Ex. "Run 2026-12-27_210145, OSEM 0.1.0, commit b466939"
    """
    run = pd.read_csv(output_path / RUN_FILE, dtype=str, keep_default_na=False).iloc[0]
    if run["Commit"]:
        code = f"commit {run['Commit'][:7]}" + ("" if run["Uncommitted_Changes"] == "0" else " with uncommitted changes")
    else:
        code = f"code checksum {run['Code_Checksum'][:12]}"
    return f"Run {run['Run']}, OSEM {run['OSEM_Version']}, {code}"


def create_report(output_path: str) -> Path:
    """
    Write Report.html from the results saved in the output folder. Only reads those files, so a
    report can also be rebuilt later without running the model again.

    Parameters
    ----------
    output_path: str
        The folder that holds Results.csv, Allocation_Bands.csv, Manager_Decisions.csv, Scenario.csv
        and Run.csv, and for a unit_linked run UL_Policy_History.csv, which can also be zipped

    Returns
    -------
    Path
        The location of the report
    """
    output_folder = Path(output_path)
    results = pd.read_csv(output_folder / RESULTS_FILE, index_col=0)
    results.index = results.index.map(str)

    # Read only for a unit_linked run, as a cashflow run can leave an older history file in the folder
    history = pd.DataFrame()
    if _is_unit_linked(results):
        history_path = output_folder / POLICY_HISTORY_FILE
        if not history_path.exists():
            history_path = output_folder / POLICY_HISTORY_ZIP
        history = pd.read_csv(history_path, keep_default_na=False)

    bands = get_allocation_bands(str(output_folder / ALLOCATION_BANDS_FILE))
    # Without keep_default_na=False, a decision without a reason would have the reason "nan"
    decisions = pd.read_csv(output_folder / MANAGER_DECISIONS_FILE, keep_default_na=False)
    projection_dates = [date.fromisoformat(day) for day in results.index.tolist()[1:]]
    # The file has the one scenario of the run, or no rows for the normal run
    scenarios = list(get_scenarios(str(output_folder / SCENARIO_FILE), projection_dates).values())
    data = build_report_data(results, history, bands, decisions, scenarios[0] if scenarios else None)
    data["run"] = describe_run(output_folder)
    for band in data["bands"]:
        if band["breach_years"]:
            logger.warning("Allocation band on %s breached in %s", band["name"], ", ".join(map(str, band["breach_years"])))
    for check in data["checks"]:
        if not check["passed"]:
            logger.warning("Report check failed: %s (largest relative error %s)", check["name"], check["max_error"])

    report_path = output_folder / REPORT_FILE
    report_path.write_text(render_report(data), encoding="utf-8")
    return report_path
