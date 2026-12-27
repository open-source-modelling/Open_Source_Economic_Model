import json
import math
import re
import shutil
import sys
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from typing import Any, List, Sequence, cast

import osem.main
import osem.ReportClass
from osem.AllocationClasses import AllocationBand, AllocationBands, AssetClass
from osem.BondClasses import CorpBond, GovBond
from osem.CurvesClass import Curves
from osem.MainLoop import BondTables, add_new_bonds
from osem.ImportData import import_SWEiopa
from osem.ManagerClass import AssetMix, ManagerDecision, ManagerSummary, decisions_to_frame
from osem.NewBondClasses import create_new_bonds
from osem.ReportClass import build_report_data, create_report, reconcile_results, render_report
from osem.RunRecordClass import CodeVersion, RunRecord
from osem.ScenarioClass import scenario_to_frame
from osem.SectorClass import Sector, sector_column
 


FIXTURE = Path(__file__).resolve().parent / "fixed_settings"
FIXTURE_INPUT = Path("unit_tests", "fixed_settings", "Input")  # As the fixture ALM.ini names it
DATES = ["2023-04-29", "2024-04-29", "2025-04-29"]
NO_VALUE = float("nan")
NO_BANDS = AllocationBands()


def _common_columns() -> dict[str, list[float]]:
    return {
        "Start market value": [NO_VALUE, 900.0, 1020.0],
        "After growth market value": [NO_VALUE, 920.0, 1000.0],
        "Portfolio return": [NO_VALUE, 0.05, 0.05],
        "Dividend cash flow": [NO_VALUE, 10.0, 20.0],
        "Coupon cash flow": [NO_VALUE, 5.0, 0.0],
        "Notional cash flow": [NO_VALUE, 0.0, 50.0],
        "End cash": [100.0, 0.0, 0.0],
        "UL policies in force": [0.0, 0.0, 0.0],
        "Band rebalancing sales": [NO_VALUE, 0.0, 0.0],
        "Allocation bands breached": [0.0, 0.0, 0.0],
        "New corporate bond purchases": [NO_VALUE, 0.0, 0.0],
        "New government bond purchases": [NO_VALUE, 0.0, 0.0],
    }


def _sector_columns(values: dict[Sector, list[float]]) -> dict[str, list[float]]:
    # One column for every sector, as main.py writes them; a sector not given holds nothing
    return {sector_column(sector): values.get(sector, [0.0, 0.0, 0.0]) for sector in Sector}


@pytest.fixture
def cashflow_results() -> pd.DataFrame:
    return pd.DataFrame({
        **_common_columns(),
        "End market value": [900.0, 1020.0, 1070.0],
        "Equity market value": [350.0, 420.0, 960.0],
        "Bond market value": [500.0, 570.0, 70.0],
        "Government bond market value": [200.0, 300.0, 70.0],
        "Corporate bond market value": [300.0, 270.0, 0.0],
        "Index market value": [50.0, 30.0, 40.0],
        "Cash before trade": [NO_VALUE, 100.0, 70.0],
        "Liability cash flow": [NO_VALUE, -15.0, 0.0],
        "Remaining liability payments": [15.0, 0.0, 0.0],
        "UL reserve": [NO_VALUE] * 3,
        "New business premium cash flow": [NO_VALUE, 0.0, 0.0],
        "New business payment cash flow": [NO_VALUE, 0.0, 0.0],
        # Adding up to End market value, with Government equal to the government bonds
        **_sector_columns({
            Sector.FINANCIALS: [400.0, 420.0, 600.0],
            Sector.GOVERNMENT: [200.0, 300.0, 70.0],
            Sector.HEALTH_CARE: [50.0, 30.0, 0.0],
            Sector.TECHNOLOGY: [250.0, 270.0, 400.0],
        }),
    }, index=DATES)


@pytest.fixture
def unit_linked_results() -> pd.DataFrame:
    columns = _common_columns()
    columns["UL policies in force"] = [2.0, 1.0, 0.0]
    return pd.DataFrame({
        **columns,
        "End market value": [900.0, 991.0, 763.0],
        "Equity market value": [380.0, 396.0, 643.5],
        "Bond market value": [500.0, 565.0, 69.5],
        "Government bond market value": [100.0, 200.0, 0.0],
        "Corporate bond market value": [400.0, 365.0, 69.5],
        "Index market value": [20.0, 30.0, 50.0],
        "Cash before trade": [NO_VALUE, 71.0, -208.0],
        "Liability cash flow": [NO_VALUE] * 3,
        "Remaining liability payments": [NO_VALUE] * 3,
        "UL reserve": [300.0, 268.0, 0.0],
        "UL return credited": [NO_VALUE, 12.0, 10.0],
        "UL gross premium cash flow": [NO_VALUE, 10.0, 5.0],
        "UL entry fee cash flow": [NO_VALUE, 1.0, 0.5],
        "UL admin fee cash flow": [NO_VALUE, 3.0, 2.0],
        "UL mortality cash flow": [NO_VALUE, 0.0, -280.5],
        "UL lapse cash flow": [NO_VALUE, -50.0, 0.0],
        "UL deaths": [NO_VALUE, 0.0, 1.0],
        "UL lapses": [NO_VALUE, 1.0, 0.0],
        "UL new business premium cash flow": [NO_VALUE, 0.0, 0.0],
        "UL new policies": [NO_VALUE, 0.0, 0.0],
        "UL new business reserve": [0.0, 0.0, 0.0],
        "New business premium cash flow": [NO_VALUE] * 3,
        "New business payment cash flow": [NO_VALUE] * 3,
        "Company account": [0.0, 4.0, 6.5],
        "UL guaranteed value": [0.0, 0.0, 0.0],
        "UL guarantee shortfall": [0.0, 0.0, 0.0],
        "UL mortality guarantee cash flow": [NO_VALUE, 0.0, 0.0],
        "UL lapse guarantee cash flow": [NO_VALUE, 0.0, 0.0],
        "Company account after guarantee shortfall": [0.0, 4.0, 6.5],
        **_sector_columns({
            Sector.FINANCIALS: [500.0, 491.0, 463.0],
            Sector.GOVERNMENT: [100.0, 200.0, 0.0],
            Sector.UTILITIES: [300.0, 300.0, 300.0],
        }),
    }, index=DATES)


@pytest.fixture
def policy_history() -> pd.DataFrame:
    return pd.DataFrame([
        {"Date": DATES[0], "Policy_ID": 1, "Is_Guaranteed": False, "Closing_MV": 250.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0},
        {"Date": DATES[0], "Policy_ID": 2, "Is_Guaranteed": True, "Closing_MV": 50.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0},
        {"Date": DATES[1], "Policy_ID": 1, "Is_Guaranteed": False, "Closing_MV": 268.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0},
        {"Date": DATES[1], "Policy_ID": 2, "Is_Guaranteed": True, "Closing_MV": 0.0, "Exit_Type": "Lapse", "Amount_Paid": 50.0, "Guarantee_Paid": 0.0},
        {"Date": DATES[2], "Policy_ID": 1, "Is_Guaranteed": False, "Closing_MV": 0.0, "Exit_Type": "Death", "Amount_Paid": 280.5, "Guarantee_Paid": 0.0},
    ])


def _sell_a_policy_in_the_first_year(results: pd.DataFrame, history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # One new policy with an MV of 98 for an initial premium of 100, held at 98 to the end. The
    # money is invested in equities, so the fund's assets and the reserve rise by the same amount
    results = results.copy()
    results.loc[DATES[1], "UL new business premium cash flow"] = 100.0
    results.loc[DATES[1], "UL new policies"] = 1.0
    results.loc[DATES[1], "UL entry fee cash flow"] += 2.0
    results.loc[DATES[1:], ["Company account", "Company account after guarantee shortfall"]] += 2.0
    results.loc[DATES[1:], "UL policies in force"] += 1.0
    for column in ("UL reserve", "UL new business reserve", "End market value", "Equity market value", sector_column(Sector.FINANCIALS)):
        results.loc[DATES[1:], column] += 98.0
    results.loc[DATES[2], ["Start market value", "After growth market value"]] += 98.0
    sold = pd.DataFrame([
        {"Date": day, "Policy_ID": 3, "Is_Guaranteed": False, "Closing_MV": 98.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0}
        for day in DATES[1:]
    ])
    return results, pd.concat([history, sold], ignore_index=True)


def _save_run(
    folder: Path,
    results: pd.DataFrame,
    bands: AllocationBands = NO_BANDS,
    decisions: Sequence[tuple[ManagerDecision, AssetMix]] = (),
) -> None:
    # The files that main.py saves on every run for the report. The bands, the decisions and the
    # scenario are only a header when there are none
    results.to_csv(folder / "Results.csv")
    bands.to_frame().to_csv(folder / "Allocation_Bands.csv", index=False)
    decisions_to_frame(list(decisions)).to_csv(folder / "Manager_Decisions.csv", index=False, encoding="utf-8-sig")
    scenario_to_frame(None).to_csv(folder / "Scenario.csv", index=False, encoding="utf-8-sig")
    started = datetime(2026, 12, 27, 21, 1, 45, tzinfo=timezone.utc)
    code = CodeVersion("0.1.0", "ab" * 32, "cd" * 20, False)
    RunRecord(Path("2026-12-27_210145"), started, code).save_run_file(folder)


def _report_data(html: str) -> dict[str, Any]:
    return json.loads(html.split("const D = ", 1)[1].split(";\n", 1)[0].replace("<\\/", "</"))


def _checks_by_name(checks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {check["name"]: check for check in checks}


def test_build_report_data_cashflow(cashflow_results: pd.DataFrame)-> None:
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)

    assert data["mode"] == "cashflow"
    assert data["years"] == [2023, 2024, 2025]
    assert data["opening_assets"] == 1000.0
    assert data["closing_assets"] == 1070.0
    assert data["paid_out"] == 15.0
    assert data["obligation"] == [15.0, 0.0, 0.0]
    assert "policies" not in data
    assert [flow["label"] for flow in data["flows"]] == [
        "Price change", "Dividends", "Coupons", "Liability payments", "New premiums", "New payments",
    ]


def test_bonds_are_split_into_corporate_and_government(cashflow_results: pd.DataFrame)-> None:
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    assert data["government_bond"] == [200.0, 300.0, 70.0]
    assert data["corporate_bond"] == [300.0, 270.0, 0.0]


def test_indices_are_a_series_of_their_own(cashflow_results: pd.DataFrame)-> None:
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    assert data["index"] == [50.0, 30.0, 40.0]
    assert data["equity"] == [350.0, 420.0, 960.0]


def test_price_change_adds_back_bond_redemption(cashflow_results: pd.DataFrame)-> None:
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    price_change = next(flow for flow in data["flows"] if flow["label"] == "Price change")
    assert price_change["values"] == [None, 20.0, 30.0]


def test_annualised_return_compounds(cashflow_results: pd.DataFrame)-> None:
    cashflow_results["Portfolio return"] = [NO_VALUE, 0.10, 0.21]
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    assert data["annualised_return"] == pytest.approx((1.10 * 1.21) ** 0.5 - 1.0)


def test_annualised_return_is_none_when_a_return_is_missing(cashflow_results: pd.DataFrame)-> None:
    cashflow_results["Portfolio return"] = [NO_VALUE, NO_VALUE, 0.05]
    assert build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)["annualised_return"] is None


def test_payment_positions_cashflow(cashflow_results: pd.DataFrame)-> None:
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    assert data["largest_payment_index"] == 1
    assert data["last_payment_index"] == 1


def test_payment_positions_default_to_end_of_run_without_payments(cashflow_results: pd.DataFrame)-> None:
    cashflow_results["Liability cash flow"] = [NO_VALUE, 0.0, 0.0]
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    assert data["last_payment_index"] == 2


def test_report_shows_the_cash_flows_of_new_business(cashflow_results: pd.DataFrame) -> None:
    # A premium of 25 and a payment of 10 each year. The difference is invested in equities
    cashflow_results.loc[DATES[1:], "New business premium cash flow"] = 25.0
    cashflow_results.loc[DATES[1:], "New business payment cash flow"] = -10.0
    for column in ("End market value", "Equity market value", sector_column(Sector.FINANCIALS)):
        cashflow_results.loc[DATES[1], column] += 15.0
        cashflow_results.loc[DATES[2], column] += 30.0
    cashflow_results.loc[DATES[2], ["Start market value", "After growth market value"]] += 15.0

    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)

    flows = {flow["label"]: flow["values"] for flow in data["flows"]}
    assert flows["Liability payments"] == [None, -15.0, 0.0]
    assert flows["New premiums"] == [None, 25.0, 25.0]
    assert flows["New payments"] == [None, -10.0, -10.0]
    # The payments of 10 count as paid out, also in the last year, when no liability is left
    assert data["paid_out"] == 35.0
    assert data["last_payment_index"] == 2
    assert data["obligation"] == [15.0, 0.0, 0.0]
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


@pytest.mark.parametrize("column", ["New business premium cash flow", "New business payment cash flow"])
def test_reconciliation_catches_new_business_that_did_not_reach_the_assets(cashflow_results: pd.DataFrame, column: str) -> None:
    cashflow_results.loc[DATES[1], column] = 1.0

    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))

    assert not checks["Asset movements add up to closing assets"]["passed"]


def test_build_report_data_unit_linked(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)-> None:
    data = build_report_data(unit_linked_results, policy_history, NO_BANDS)

    assert data["mode"] == "unit_linked"
    assert data["paid_out"] == 330.5
    assert data["obligation"] == [300.0, 268.0, 0.0]
    assert data["largest_payment_index"] == 2
    assert data["reserve_movements"]["net_premiums"] == [None, 9.0, 4.5]
    assert data["reserve_movements"]["admin_fees"] == [None, -3.0, -2.0]


def test_fees_leave_the_fund(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)-> None:
    flows = {flow["label"]: flow["values"] for flow in build_report_data(unit_linked_results, policy_history, NO_BANDS)["flows"]}

    # The full premium comes in, and the entry and admin fees go out to the company account
    assert flows["Premiums"] == [None, 10.0, 5.0]
    assert flows["Fees"] == [None, -4.0, -2.5]


def test_reconciliation_catches_fees_kept_in_the_fund(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)-> None:
    unit_linked_results["End market value"] += unit_linked_results["Company account"]
    checks = _checks_by_name(reconcile_results(unit_linked_results, policy_history, NO_BANDS))
    assert not checks["Asset movements add up to closing assets"]["passed"]


def test_policies_keep_their_path_after_exit(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)-> None:
    policies = build_report_data(unit_linked_results, policy_history, NO_BANDS)["policies"]

    assert [policy["id"] for policy in policies] == [1, 2]
    assert policies[0]["guaranteed"] is False
    assert policies[0]["values"] == [250.0, 268.0, 0.0]
    assert policies[0]["exit"] == {"index": 2, "type": "Death", "amount": 280.5}
    assert policies[1]["guaranteed"] is True
    assert policies[1]["exit"] == {"index": 1, "type": "Lapse", "amount": 50.0}


def _pay_a_guarantee_on_the_lapse(results: pd.DataFrame, history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Policy 2 lapses with a value of 50 and a guarantee of 60. The insurer pays the 10, so the
    # company account goes from 4 to -6. At the modelling date the guarantee is 5 above the value
    results, history = results.copy(), history.copy()
    results["UL guaranteed value"] = [55.0, 0.0, 0.0]
    results["UL guarantee shortfall"] = [5.0, 0.0, 0.0]
    results.loc[DATES[1], "UL lapse guarantee cash flow"] = -10.0
    results["Company account"] = [0.0, -6.0, -3.5]
    results["Company account after guarantee shortfall"] = [-5.0, -6.0, -3.5]
    lapse = history["Exit_Type"] == "Lapse"
    history.loc[lapse, ["Amount_Paid", "Guarantee_Paid"]] = [60.0, 10.0]
    return results, history


def test_report_includes_the_guarantees_paid(unit_linked_results: pd.DataFrame, policy_history: pd.DataFrame) -> None:
    without = build_report_data(unit_linked_results, policy_history, NO_BANDS)
    data = build_report_data(*_pay_a_guarantee_on_the_lapse(unit_linked_results, policy_history), NO_BANDS)

    assert without["has_guarantees"] is False
    assert data["has_guarantees"] is True
    assert data["paid_out"] == without["paid_out"] + 10.0
    assert data["policies"][1]["exit"] == {"index": 1, "type": "Lapse", "amount": 60.0}
    assert data["company_account"] == [0.0, -6.0, -3.5]
    assert data["company_after_shortfall"] == [-5.0, -6.0, -3.5]
    assert data["guaranteed_value"] == [55.0, 0.0, 0.0]
    assert data["guarantee_shortfall"] == [5.0, 0.0, 0.0]
    # Shown as amounts paid, so without the minus of the cash flow
    assert data["death_guarantees"] == [None, 0.0, 0.0]
    assert data["lapse_guarantees"] == [None, 10.0, 0.0]
    # The insurer pays it, so nothing changes in the fund
    assert data["flows"] == without["flows"]
    assert data["reserve_movements"] == without["reserve_movements"]
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


def test_reconciliation_catches_a_guarantee_missing_from_the_company_account(
    unit_linked_results: pd.DataFrame, policy_history: pd.DataFrame
) -> None:
    results, history = _pay_a_guarantee_on_the_lapse(unit_linked_results, policy_history)
    results["Company account"] = unit_linked_results["Company account"]
    results["Company account after guarantee shortfall"] = results["Company account"] - results["UL guarantee shortfall"]
    checks = reconcile_results(results, history, NO_BANDS)
    assert [check["name"] for check in checks if not check["passed"]] == ["Fees and guarantees add up to the company account"]


def test_reconciliation_catches_a_shortfall_that_was_not_taken_off(
    unit_linked_results: pd.DataFrame, policy_history: pd.DataFrame
) -> None:
    results, history = _pay_a_guarantee_on_the_lapse(unit_linked_results, policy_history)
    results["Company account after guarantee shortfall"] = results["Company account"]
    checks = reconcile_results(results, history, NO_BANDS)
    assert [check["name"] for check in checks if not check["passed"]] == ["The shortfall is taken off the company account"]


def test_reconciliation_catches_a_guarantee_missing_from_the_policies(
    unit_linked_results: pd.DataFrame, policy_history: pd.DataFrame
) -> None:
    results, _ = _pay_a_guarantee_on_the_lapse(unit_linked_results, policy_history)
    checks = reconcile_results(results, policy_history, NO_BANDS)
    assert [check["name"] for check in checks if not check["passed"]] == ["Policy exits add up to the guarantees paid"]


def test_report_draws_only_the_largest_policies(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame, monkeypatch: pytest.MonkeyPatch)-> None:
    monkeypatch.setattr(osem.ReportClass, "POLICY_LANES", 2)
    # A third policy as large as policy 1 at the modelling date: equal values go by policy id
    extra = pd.DataFrame([
        {"Date": DATES[0], "Policy_ID": 3, "Is_Guaranteed": False, "Closing_MV": 250.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0},
        {"Date": DATES[1], "Policy_ID": 3, "Is_Guaranteed": False, "Closing_MV": 260.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0},
        {"Date": DATES[2], "Policy_ID": 3, "Is_Guaranteed": False, "Closing_MV": 270.0, "Exit_Type": "", "Amount_Paid": 0.0, "Guarantee_Paid": 0.0},
    ])
    data = build_report_data(unit_linked_results, pd.concat([policy_history, extra], ignore_index=True), NO_BANDS)

    assert [policy["id"] for policy in data["policies"]] == [1, 3]
    assert data["policies"][1]["values"] == [250.0, 260.0, 270.0]
    assert data["policies_total"] == 3


def test_reconciliation_passes_on_consistent_results(cashflow_results:pd.DataFrame, unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)-> None:
    checks = reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS)
    assert len(checks) == 8
    assert all(check["passed"] for check in checks)
    checks = reconcile_results(unit_linked_results, policy_history, NO_BANDS)
    assert len(checks) == 15
    assert all(check["passed"] for check in checks)


def test_reconciliation_catches_bond_types_not_adding_up(cashflow_results:pd.DataFrame)-> None:
    cashflow_results.loc[DATES[1], "Corporate bond market value"] = 280.0
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    assert not checks["Corporate and government bonds add up to bond market value"]["passed"]
    assert checks["Government bonds are part of bond market value"]["passed"]


@pytest.mark.parametrize("value", [600.0, -1.0])
def test_reconciliation_catches_government_bonds_outside_bond_value(cashflow_results:pd.DataFrame, value:float)-> None:
    # 600 is more than the 570 of bonds held on that date, and a holding cannot be negative
    cashflow_results.loc[DATES[1], "Government bond market value"] = value
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    assert not checks["Government bonds are part of bond market value"]["passed"]
    assert checks["Equities, bonds and indices add up to market value"]["passed"]


def test_reconciliation_catches_a_wrong_closing_balance(cashflow_results:pd.DataFrame)-> None:
    cashflow_results.loc[DATES[2], "End market value"] = 1071.0
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    assert not checks["Asset movements add up to closing assets"]["passed"]
    assert not checks["Equities, bonds and indices add up to market value"]["passed"]


def test_reconciliation_catches_indices_left_out_of_market_value(cashflow_results:pd.DataFrame)-> None:
    # As if main.py valued the indices but did not count them in the end market value
    cashflow_results.loc[DATES[1], "Index market value"] = 31.0
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    assert not checks["Equities, bonds and indices add up to market value"]["passed"]
    assert checks["Asset movements add up to closing assets"]["passed"]


@pytest.mark.parametrize("value", [421.0, NO_VALUE])
def test_reconciliation_catches_sectors_not_adding_up(cashflow_results:pd.DataFrame, value: float)-> None:
    # As if a position were left out of its sector, or its sector could not be valued
    cashflow_results.loc[DATES[1], sector_column(Sector.FINANCIALS)] = value
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    assert not checks["Sectors add up to market value"]["passed"]
    assert checks["Government sector equals government bonds"]["passed"]


def test_reconciliation_catches_government_sector_not_matching_government_bonds(cashflow_results:pd.DataFrame)-> None:
    # As if a government bond were counted in another sector: the sectors still add up
    cashflow_results.loc[DATES[1], sector_column(Sector.GOVERNMENT)] = 290.0
    cashflow_results.loc[DATES[1], sector_column(Sector.FINANCIALS)] = 430.0
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    assert not checks["Government sector equals government bonds"]["passed"]
    assert checks["Sectors add up to market value"]["passed"]


def test_sector_weights_are_shares_of_market_value(cashflow_results:pd.DataFrame)-> None:
    sectors = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)["sectors"]

    # Largest weight at the end first; the ten sectors that hold nothing on both dates are left out
    assert [sector["name"] for sector in sectors] == ["Financials", "Technology", "Government", "Health Care"]
    assert sectors[0] == {"name": "Financials", "start": round(400.0 / 900.0, 6), "end": round(600.0 / 1070.0, 6)}
    # Sold by the end, so still listed, with no weight left
    assert sectors[3] == {"name": "Health Care", "start": round(50.0 / 900.0, 6), "end": 0.0}


def test_sector_weights_are_missing_when_nothing_is_invested(cashflow_results:pd.DataFrame)-> None:
    # As at the end of a run that had to sell every position
    cashflow_results.loc[DATES[2], [sector_column(sector) for sector in Sector] + ["End market value"]] = 0.0
    sectors = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)["sectors"]

    # All without a weight at the end, so they stay in reporting order
    assert [sector["name"] for sector in sectors] == ["Financials", "Government", "Health Care", "Technology"]
    assert all(sector["end"] is None for sector in sectors)
    assert sectors[0]["start"] == round(400.0 / 900.0, 6)


def test_reconciliation_treats_a_missing_value_as_a_failure(cashflow_results:pd.DataFrame)-> None:
    cashflow_results.loc[DATES[1], "After growth market value"] = NO_VALUE
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))
    check = checks["Asset movements add up to closing assets"]
    assert not check["passed"]
    assert check["max_error"] is None


@pytest.mark.parametrize("column, value, failing_check", [
    ("UL reserve", 269.0, "Reserve movements add up to closing reserve"),
    ("UL reserve", 269.0, "Policy values add up to the reserve"),
    ("UL lapse cash flow", -51.0, "Policy exits add up to deaths and lapses"),
    ("UL policies in force", 2.0, "New policies, deaths and lapses add up to policies in force"),
])
def test_reconciliation_catches_unit_linked_breaks(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame, column: str, value: float, failing_check: str)-> None:
    unit_linked_results.loc[DATES[1], column] = value
    checks = _checks_by_name(reconcile_results(unit_linked_results, policy_history, NO_BANDS))
    assert not checks[failing_check]["passed"]


def test_render_report_is_self_contained(unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)-> None:
    html = render_report(build_report_data(unit_linked_results, policy_history, NO_BANDS))

    assert "__REPORT_DATA__" not in html
    assert "__CHART_LIBRARY__" not in html
    assert "Chart.js v4.4.1" in html
    assert not re.search(r"""<(script|link|img)[^>]+(src|href)=["']?https?:""", html)
    assert _report_data(html)["years"] == [2023, 2024, 2025]


def test_report_text_of_the_last_date_matches_what_trade_does(cashflow_results: pd.DataFrame) -> None:
    # On the last date trade() leaves a surplus in cash, and nothing is sold because the run ends
    html = render_report(build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS))

    assert "On the last date of the run <code>trade()</code> does not invest a surplus" in html
    assert "every position is sold" not in html


def test_render_report_rejects_nan()-> None:
    with pytest.raises(ValueError):
        render_report({"bad": float("nan")})


def test_render_report_cannot_be_closed_by_data(cashflow_results:pd.DataFrame)-> None:
    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)
    data["dates"][0] = "</script>"
    html = render_report(data)
    assert '"</script>"' not in html
    assert _report_data(html)["dates"][0] == "</script>"


def test_create_report_rebuilds_from_saved_files(tmp_path: Path, unit_linked_results:pd.DataFrame, policy_history:pd.DataFrame)->None:
    _save_run(tmp_path, unit_linked_results)
    policy_history.to_csv(tmp_path / "UL_Policy_History.csv", index=False)

    report_path = create_report(str(tmp_path))

    assert report_path == tmp_path / "Report.html"
    data = _report_data(report_path.read_text(encoding="utf-8"))
    assert data["policies"][1]["exit"]["type"] == "Lapse"
    assert all(check["passed"] for check in data["checks"])
    assert data["run"] == "Run 2026-12-27_210145, OSEM 0.1.0, commit cdcdcdc"

    # The folder of a run keeps the policy history zipped
    with zipfile.ZipFile(tmp_path / "UL_Policy_History.zip", "w") as archive:
        archive.write(tmp_path / "UL_Policy_History.csv", "UL_Policy_History.csv")
    (tmp_path / "UL_Policy_History.csv").unlink()
    assert _report_data(create_report(str(tmp_path)).read_text(encoding="utf-8")) == data


def test_create_report_ignores_older_history_in_cashflow_run(tmp_path: Path, cashflow_results:pd.DataFrame)-> None:
    _save_run(tmp_path, cashflow_results)
    (tmp_path / "UL_Policy_History.csv").write_text("left over from an earlier run", encoding="utf-8")

    report_path = create_report(str(tmp_path))

    assert _report_data(report_path.read_text(encoding="utf-8"))["mode"] == "cashflow"


def test_create_report_flags_failed_check_in_report(tmp_path: Path, cashflow_results:pd.DataFrame)-> None:
    cashflow_results.loc[DATES[2], "End market value"] = 1071.0
    _save_run(tmp_path, cashflow_results)

    data = _report_data(create_report(str(tmp_path)).read_text(encoding="utf-8"))

    assert not all(check["passed"] for check in data["checks"])


def test_report_shows_the_new_policies(unit_linked_results: pd.DataFrame, policy_history: pd.DataFrame) -> None:
    results, history = _sell_a_policy_in_the_first_year(unit_linked_results, policy_history)

    data = build_report_data(results, history, NO_BANDS)

    flows = {flow["label"]: flow["values"] for flow in data["flows"]}
    assert flows["Premiums"] == [None, 10.0, 5.0]
    assert flows["New business"] == [None, 100.0, 0.0]
    assert flows["Fees"] == [None, -6.0, -2.5]
    # Both premiums of the first year, less both entry fees: 10 + 100 - 3
    assert data["reserve_movements"]["net_premiums"] == [None, 107.0, 4.5]
    # The lanes are of the policies at the start, so the one sold later is counted apart
    assert [policy["id"] for policy in data["policies"]] == [1, 2]
    assert data["policies_total"] == 2
    assert data["policies_sold"] == 1
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


def test_reconciliation_catches_a_new_policy_that_is_not_counted(unit_linked_results: pd.DataFrame, policy_history: pd.DataFrame) -> None:
    results, history = _sell_a_policy_in_the_first_year(unit_linked_results, policy_history)
    results.loc[DATES[1], "UL new policies"] = 0.0

    checks = _checks_by_name(reconcile_results(results, history, NO_BANDS))

    assert not checks["New policies, deaths and lapses add up to policies in force"]["passed"]


def _set_up_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    # The small fixture inputs, not the project's Input folder, so the runs take seconds and do not
    # change when the production inputs are retuned. The fixture ALM.ini names its input folder
    # relative to the working directory, so the run gets the same layout under tmp_path.
    shutil.copy(FIXTURE / "ALM.ini", tmp_path / "ALM.ini")
    shutil.copytree(FIXTURE / "Input", tmp_path / FIXTURE_INPUT)
    (tmp_path / "Output").mkdir()
    # A short horizon keeps the test quick and confirms the report does not assume 50 years
    parameters = tmp_path / FIXTURE_INPUT / "Parameters.csv"
    text = parameters.read_text(encoding="utf-8-sig")
    text = re.sub(r"n_proj_years,\s*\d+", "n_proj_years,10", text)
    text = re.sub(r"liability_mode,[^\r\n]*", f"liability_mode,{mode}", text)
    parameters.write_text(text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_writes_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str)->None:
    _set_up_run(tmp_path, monkeypatch, mode)

    osem.main.main()

    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert data["mode"] == mode
    assert len(data["years"]) == 11
    assert all(check["passed"] for check in data["checks"])
    assert (tmp_path / "Output" / "UL_Policy_History.csv").exists() == (mode == "unit_linked")
    # Written on every run, here with only its header as no bonds are bought without bands
    new_bonds = pd.read_csv(tmp_path / "Output" / "New_Bonds.csv")
    assert new_bonds.empty and new_bonds.columns[0] == "Asset_ID"
    assert data["scenario"] is None
    assert (tmp_path / "Output" / "Scenario.csv").read_text(encoding="utf-8-sig") == SCENARIO_HEADER
    # Also written on every run, with only its header as no manager decides in this one
    decisions = pd.read_csv(tmp_path / "Output" / "Manager_Decisions.csv")
    assert decisions.empty and decisions.columns[0] == "Date"
    assert data["decisions"] == []
    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert results["Equity market value"].notna().all()
    assert results["Bond market value"].notna().all()
    assert results["Index market value"].notna().all()
    # The sector columns come after Index market value, in reporting order, then the band columns,
    # the purchases of new bonds and the new business of the two modes
    sector_columns = [sector_column(sector) for sector in Sector]
    columns: list[str] = results.columns.tolist()
    assert columns[-len(sector_columns) - 15:] == [
        "Index market value", *sector_columns, "Band rebalancing sales", "Allocation bands breached",
        "New corporate bond purchases", "New government bond purchases",
        "UL new business premium cash flow", "UL new policies", "UL new business reserve",
        "New business premium cash flow", "New business payment cash flow",
        "UL guaranteed value", "UL guarantee shortfall",
        "UL mortality guarantee cash flow", "UL lapse guarantee cash flow", "Company account after guarantee shortfall",
    ]
    assert all(results[column].notna().all() for column in sector_columns)
    for column in ("New corporate bond purchases", "New government bond purchases"):
        assert pd.isna(results[column].iloc[0])
        assert (results[column].iloc[1:] == 0).all()
    # The fixture's new business files hold only a header, so the amounts are 0. The columns of the
    # other mode are empty
    unit_linked_columns = ["UL new business premium cash flow", "UL new policies", "UL new business reserve"]
    cashflow_columns = ["New business premium cash flow", "New business payment cash flow"]
    own, other = (unit_linked_columns, cashflow_columns) if mode == "unit_linked" else (cashflow_columns, unit_linked_columns)
    assert (results[own].iloc[1:] == 0).all(axis=None)
    assert results[other].isna().all(axis=None)
    assert data["sectors"]


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_ends_with_the_portfolio_still_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str)->None:
    # Nothing is sold just because the run ends: the equities and the bonds that mature after the
    # last date are still held at market value, and no terminal value is paid out
    _set_up_run(tmp_path, monkeypatch, mode)

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    last = results.iloc[-1]
    assert last["Equity market value"] > 0
    assert last["Bond market value"] > 0
    assert last["Index market value"] > 0
    assert "Terminal cash flow" not in results.columns
    # A surplus on the last date is kept as cash, never invested; a shortfall is still covered
    assert last["End cash"] >= -1e-6
    assert last["End market value"] + last["End cash"] > 0


def test_main_pays_the_unit_linked_fees_out_of_the_fund(tmp_path: Path, monkeypatch: pytest.MonkeyPatch)->None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    fees = (results["UL entry fee cash flow"] + results["UL admin fee cash flow"]).iloc[1:]
    assert (fees > 0).all()
    # Cash that trade() invests or raises: everything the fund receives, less claims and fees
    inflows = results[["Dividend cash flow", "Coupon cash flow", "Notional cash flow", "UL gross premium cash flow"]].sum(axis=1)
    claims = results[["UL mortality cash flow", "UL lapse cash flow"]].sum(axis=1)  # negative
    expected = results["End cash"].shift(1) + inflows + claims - fees
    assert results["Cash before trade"].iloc[1:].tolist() == pytest.approx(expected.iloc[1:].tolist(), abs=1e-6)
    # The company account only collects the fees, so it earns no return
    assert results["Company account"].iloc[1:].tolist() == pytest.approx(fees.cumsum().tolist())


def _grown_value(holdings: pd.DataFrame, rate: pd.Series, years: float) -> float:
    return float((holdings["Units"] * holdings["Market_Price"] * (1 + rate) ** years).sum())


def test_main_values_the_indices_and_grows_them_at_their_net_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch)->None:
    # The fixture holds 10 units of each of its 15 indices, 22,310 in all. trade() scales every
    # holding by the same factor, so index value / equity value at the end of year 1 is the same
    # as with no trading: each grown at its own rate, the indices net of their fee
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    indices = pd.read_csv(tmp_path / FIXTURE_INPUT / "Index_Portfolio.csv")
    equities = pd.read_csv(tmp_path / FIXTURE_INPUT / "Equity_Portfolio.csv")

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert results["Index market value"].iloc[0] == pytest.approx(22310.0)
    assert (results["Index market value"] > 0).all()
    years = (pd.Timestamp(results.index[1]) - pd.Timestamp(results.index[0])).days / 365.25
    # The fee is taken from the year's growth factor: (1 + return) * (1 - fee) - 1
    net_rate = (1 + indices["Total_Return_Rate"]) * (1 - indices["Index_Fee"]) - 1
    grown_indices = _grown_value(indices, net_rate, years)
    grown_equities = _grown_value(equities, equities["Growth_Rate"], years)
    first_year = results.iloc[1]
    assert first_year["Index market value"] / first_year["Equity market value"] == pytest.approx(
        grown_indices / grown_equities
    )


def test_main_rejects_an_index_that_reuses_an_equity_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch)->None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    equity_id = pd.read_csv(tmp_path / FIXTURE_INPUT / "Equity_Portfolio.csv")["Asset_ID"].iloc[0]
    index_file = tmp_path / FIXTURE_INPUT / "Index_Portfolio.csv"
    lines = index_file.read_text(encoding="utf-8-sig").splitlines()
    lines[1] = equity_id + lines[1][lines[1].index(","):]
    index_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=equity_id):
        osem.main.main()


def test_main_rejects_an_equity_that_reuses_a_bond_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch)->None:
    # An asset id names one position across all asset classes, so that its sector is unambiguous
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    bond_id = pd.read_csv(tmp_path / FIXTURE_INPUT / "Corporate_Bond_Portfolio.csv")["Asset_ID"].iloc[0]
    equity_file = tmp_path / FIXTURE_INPUT / "Equity_Portfolio.csv"
    lines = equity_file.read_text(encoding="utf-8-sig").splitlines()
    lines[1] = bond_id + lines[1][lines[1].index(","):]
    equity_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"{bond_id} \\(equity, bond\\)"):
        osem.main.main()


def test_main_runs_without_indices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch)->None:
    # The index file is required but may hold no positions: the column is then zero throughout
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    index_file = tmp_path / FIXTURE_INPUT / "Index_Portfolio.csv"
    header = index_file.read_text(encoding="utf-8-sig").splitlines()[0]
    index_file.write_text(header + "\n", encoding="utf-8")

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert (results["Index market value"] == 0.0).all()
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert all(check["passed"] for check in data["checks"])


def test_main_writes_report_without_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch)->None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    policies = tmp_path / FIXTURE_INPUT / "Unit_Linked_Policies.csv"
    header = policies.read_text(encoding="utf-8-sig").splitlines()[0]
    policies.write_text(header + "\n", encoding="utf-8")

    osem.main.main()

    history = pd.read_csv(tmp_path / "Output" / "UL_Policy_History.csv")
    assert history.empty
    assert list(history.columns) == ["Date", "Policy_ID", "Is_Guaranteed", "Closing_MV", "Exit_Type", "Amount_Paid", "Guarantee_Paid"]
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert data["mode"] == "unit_linked"
    assert data["policies"] == []
    assert data["policies_total"] == 0
    assert data["paid_out"] == 0.0
    assert all(check["passed"] for check in data["checks"])


def test_main_pays_the_guarantees_from_the_company_account_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    guarantee_columns = ["UL guaranteed value", "UL guarantee shortfall"]
    paid_columns = ["UL mortality guarantee cash flow", "UL lapse guarantee cash flow"]
    company_columns = ["Company account", "Company account after guarantee shortfall"]
    runs = {}
    # No policy guaranteed, then every policy guaranteed its value, and then ten times its value
    for multiple in (0, 1, 10):
        folder = tmp_path / str(multiple)
        folder.mkdir()
        _set_up_run(folder, monkeypatch, "unit_linked")
        file = folder / FIXTURE_INPUT / "Unit_Linked_Policies.csv"
        policies = pd.read_csv(file, encoding="utf-8-sig")
        policies["Is_Guaranteed"] = int(multiple > 0)
        policies["GV"] = policies["MV"] * multiple
        policies.to_csv(file, index=False)
        osem.main.main()
        runs[multiple] = pd.read_csv(folder / "Output" / "Results.csv", index_col=0)

    assert (runs[0][guarantee_columns] == 0).all(axis=None)
    # The policies hold 720,000 at the modelling date
    assert runs[1][guarantee_columns].iloc[0].tolist() == [720000.0, 0.0]
    assert runs[10][guarantee_columns].iloc[0].tolist() == [7200000.0, 6480000.0]
    # After a year, the policies still in force have grown at the guaranteed rate of 2%, and each got
    # its premium with 2% growth less the entry fee of 2%
    day = runs[1].index[1]
    history = pd.read_csv(tmp_path / "1" / "Output" / "UL_Policy_History.csv", keep_default_na=False)
    in_force = history[(history["Date"] == day) & (history["Exit_Type"] == "")]["Policy_ID"]
    opening = policies.set_index("Policy_ID").loc[in_force]
    assert not opening.empty
    grown = 1.02 ** ((date.fromisoformat(day) - date.fromisoformat(runs[1].index[0])).days / 365.25)
    assert runs[1].loc[day, "UL guaranteed value"] == pytest.approx(
        (opening["MV"].sum() + opening["Premium"].sum() * 0.98) * grown
    )
    # The insurer pays them, so nothing else changes: not the fund, its investments or who leaves
    guarantees = guarantee_columns + paid_columns + company_columns
    for multiple in (1, 10):
        pd.testing.assert_frame_equal(
            runs[multiple].drop(columns=guarantees), runs[0].drop(columns=guarantees), check_exact=True
        )
    paid = runs[10][paid_columns].fillna(0.0).sum(axis=1)
    assert (runs[0][paid_columns].iloc[1:] == 0).all(axis=None)
    assert paid.sum() < 0
    assert runs[10]["Company account"].tolist() == pytest.approx((runs[0]["Company account"] + paid.cumsum()).tolist())
    assert runs[10]["Company account"].iloc[-1] < 0
    for results in runs.values():
        assert results[company_columns[1]].tolist() == pytest.approx(
            (results["Company account"] - results["UL guarantee shortfall"]).tolist()
        )

    history = pd.read_csv(tmp_path / "10" / "Output" / "UL_Policy_History.csv", keep_default_na=False)
    assert history["Guarantee_Paid"].sum() == pytest.approx(-paid.sum())
    data = _report_data((tmp_path / "10" / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


def _run_with_new_business(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: list[str], opening_policies: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    # Runs the fixture in its own folder, so that a test can compare several runs
    tmp_path.mkdir()
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    file = tmp_path / FIXTURE_INPUT / "Unit_Linked_New_Business.csv"
    file.write_text("\n".join(["Age,Is_Female,Is_Guaranteed,Premium,MV", *rows]) + "\n", encoding="utf-8")
    if not opening_policies:
        policies = tmp_path / FIXTURE_INPUT / "Unit_Linked_Policies.csv"
        policies.write_text(policies.read_text(encoding="utf-8-sig").splitlines()[0] + "\n", encoding="utf-8")

    osem.main.main()

    output = tmp_path / "Output"
    results = pd.read_csv(output / "Results.csv", index_col=0)
    history = pd.read_csv(output / "UL_Policy_History.csv", keep_default_na=False)
    return results, history, _report_data((output / "Report.html").read_text(encoding="utf-8"))


NEW_POLICIES = ["40,0,0,500,9800", "60,1,0,0,4900"]  # 14,700 in all, for an initial premium of 15,000


def test_main_sells_the_new_policies_every_year(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, history, data = _run_with_new_business(tmp_path / "run", monkeypatch, NEW_POLICIES)

    projected = results.iloc[1:]
    assert (projected["UL new policies"] == 2).all()
    assert projected["UL new business premium cash flow"].tolist() == pytest.approx([15000.0] * 10)
    assert results["UL new business reserve"].iloc[0] == 0
    # The new policies open at the end of the first year, with their full MV and no growth
    assert projected["UL new business reserve"].iloc[0] == pytest.approx(14700.0)
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []
    assert data["policies_total"] == 5
    assert data["policies_sold"] == 20
    # Ids follow the highest one of the policy file, 1005, and are never used again
    sold = history[history["Policy_ID"] > 1005]
    first_dates = sold.groupby("Policy_ID")["Date"].min()
    assert first_dates.index.tolist() == list(range(1006, 1026))
    assert first_dates.tolist() == [day for day in projected.index for _ in range(2)]
    opening = sold[sold["Date"] == sold["Policy_ID"].map(first_dates)]
    assert (opening["Exit_Type"] == "").all()
    assert opening["Closing_MV"].tolist() == [9800.0, 4900.0] * 10
    # The part of the reserve that belongs to them is their value in the history
    assert results["UL new business reserve"].iloc[1:].tolist() == pytest.approx(
        sold.groupby("Date")["Closing_MV"].sum().tolist()
    )


def test_main_first_year_of_a_new_policy_comes_after_joining(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, history, _ = _run_with_new_business(tmp_path / "run", monkeypatch, NEW_POLICIES)

    day = results.index[2]
    policy = history[(history["Policy_ID"] == 1006) & (history["Date"] == day)].iloc[0]
    assert policy["Exit_Type"] == ""
    # A return, one yearly premium with a year's growth less the 2% entry fee, and an admin fee
    years = (date.fromisoformat(day) - date.fromisoformat(results.index[1])).days / 365.25
    grown = 9800.0 * (1 + results.loc[day, "Portfolio return"]) + 500.0 * 1.02 ** years * 0.98
    assert policy["Closing_MV"] == pytest.approx(grown * 0.995 ** years)


def test_main_new_policies_do_not_disturb_the_opening_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, history, _ = _run_with_new_business(tmp_path / "without", monkeypatch, [])
    # Many policies, so that some of them die or lapse
    new_results, new_history, _ = _run_with_new_business(tmp_path / "with", monkeypatch, NEW_POLICIES * 10)
    again_results, again_history, _ = _run_with_new_business(tmp_path / "again", monkeypatch, NEW_POLICIES * 10)

    assert (new_history.loc[new_history["Policy_ID"] > 1005, "Exit_Type"] != "").any()
    exits = ["Date", "Policy_ID", "Exit_Type"]
    opening = new_history[new_history["Policy_ID"] <= 1005].reset_index(drop=True)
    pd.testing.assert_frame_equal(opening[exits], history[exits])
    # On the first date the new policies have only just joined: assets and reserve rise by the same
    # amount, and the entry fee is with the company
    first = results.index[1]

    def surplus(run: pd.DataFrame) -> float:
        return float(run.loc[first, "End cash"] + run.loc[first, "End market value"] - run.loc[first, "UL reserve"])

    assert surplus(new_results) == pytest.approx(surplus(results))
    extra_fee = new_results.loc[first, "Company account"] - results.loc[first, "Company account"]
    assert extra_fee == pytest.approx(10 * 300.0)
    # The same seed gives the same run
    pd.testing.assert_frame_equal(again_results, new_results)
    pd.testing.assert_frame_equal(again_history, new_history)


def test_main_guarantees_the_new_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the new policies: the opening ones would add their own guarantee
    rows = ["40,0,{},500,9800", "60,1,{},0,4900"]
    runs = {
        guaranteed: _run_with_new_business(
            tmp_path / str(guaranteed), monkeypatch, [row.format(guaranteed) for row in rows] * 10, opening_policies=False
        )
        for guaranteed in (0, 1)
    }
    (without, _, data_without), (results, history, data) = runs[0], runs[1]

    assert (without["UL guaranteed value"] == 0).all()
    assert data_without["has_guarantees"] is False
    assert data["has_guarantees"] is True
    assert (history["Is_Guaranteed"]).all()
    # Each guarantee opens at the market value, 10 x 14,700 in all, on the date the policies are sold
    first, second = results.index[1:3]
    assert results.loc[first, "UL guaranteed value"] == pytest.approx(147000.0)
    assert results.loc[first, "UL guarantee shortfall"] == 0
    # A year later the ones still in force have grown at 2%, with the premium of 500 with 2% growth
    # less the 2% entry fee, and the next policies have joined
    in_force = history[(history["Date"] == second) & (history["Exit_Type"] == "") & (history["Policy_ID"] <= 20)]
    years = (date.fromisoformat(second) - date.fromisoformat(first)).days / 365.25
    # Odd ids are the first row of the file, even ids the second
    odd = int((in_force["Policy_ID"] % 2 == 1).sum())
    expected = (odd * (9800.0 + 500.0 * 0.98) + (len(in_force) - odd) * 4900.0) * 1.02 ** years + 147000.0
    assert results.loc[second, "UL guaranteed value"] == pytest.approx(expected)
    # The guarantee changes nothing in the fund, nor who dies and lapses
    guarantees = [column for column in results.columns if "guarantee" in column.lower()] + ["Company account"]
    pd.testing.assert_frame_equal(results.drop(columns=guarantees), without.drop(columns=guarantees), check_exact=True)
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


def test_main_sells_new_policies_without_opening_ones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    results, history, data = _run_with_new_business(tmp_path / "run", monkeypatch, NEW_POLICIES, opening_policies=False)

    assert results["UL reserve"].tolist() == results["UL new business reserve"].tolist()
    assert history["Policy_ID"].min() == 1
    assert data["policies"] == []
    assert data["policies_total"] == 0
    assert data["policies_sold"] == 20
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


def _run_with_cash_flows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Runs the fixture in its own folder, so that a test can compare several runs
    tmp_path.mkdir()
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    (tmp_path / FIXTURE_INPUT / "Cashflow_New_Business.csv").write_text("Premium,Payment\n" + rows, encoding="utf-8")

    osem.main.main()

    output = tmp_path / "Output"
    return pd.read_csv(output / "Results.csv", index_col=0), _report_data((output / "Report.html").read_text(encoding="utf-8"))


@pytest.mark.parametrize("premium, payment", [(1000.0, 0.0), (0.0, 400.0), (1000.0, 400.0)])
def test_main_books_the_cash_flows_of_new_business_every_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, premium: float, payment: float
) -> None:
    before, data_before = _run_with_cash_flows(tmp_path / "without", monkeypatch, "")
    results, data = _run_with_cash_flows(tmp_path / "with", monkeypatch, f"{premium},{payment}\n")

    assert pd.isna(results["New business premium cash flow"].iloc[0])
    assert pd.isna(results["New business payment cash flow"].iloc[0])
    assert results["New business premium cash flow"].iloc[1:].tolist() == [premium] * 10
    assert results["New business payment cash flow"].iloc[1:].tolist() == [-payment] * 10
    # On the first date both runs hold the same assets before the two amounts are booked
    first = results.index[1]
    extra_cash = results.loc[first, "Cash before trade"] - before.loc[first, "Cash before trade"]
    assert extra_cash == pytest.approx(premium - payment)
    # The money is traded like any other cash, so it changes the assets but not their return
    assert results["Portfolio return"].iloc[1] == before["Portfolio return"].iloc[1]
    assert (results["End market value"].iloc[-1] > before["End market value"].iloc[-1]) == (premium > payment)
    # The liabilities of the input file are paid as before
    unchanged = ["Liability cash flow", "Remaining liability payments"]
    pd.testing.assert_frame_equal(results[unchanged], before[unchanged])
    assert data["paid_out"] == pytest.approx(data_before["paid_out"] + 10 * payment)
    assert [check["name"] for check in data["checks"] if not check["passed"]] == []


def test_main_equal_premium_and_payment_leave_the_assets_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    new_business = ["New business premium cash flow", "New business payment cash flow"]
    before, _ = _run_with_cash_flows(tmp_path / "without", monkeypatch, "")
    zeros, _ = _run_with_cash_flows(tmp_path / "zeros", monkeypatch, "0,0\n")
    results, _ = _run_with_cash_flows(tmp_path / "equal", monkeypatch, "700,700\n")

    # Two zeros are the same as a file with only the header row
    pd.testing.assert_frame_equal(zeros, before)
    # Both amounts are shown, although together they change nothing
    pd.testing.assert_frame_equal(results.drop(columns=new_business), before.drop(columns=new_business))
    assert results[new_business].iloc[1:].to_numpy().tolist() == [[700.0, -700.0]] * 10


def test_main_reads_only_the_new_business_file_of_its_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for mode, other in (("cashflow", "Unit_Linked_New_Business.csv"), ("unit_linked", "Cashflow_New_Business.csv")):
        (tmp_path / mode).mkdir()
        _set_up_run(tmp_path / mode, monkeypatch, mode)
        (tmp_path / mode / FIXTURE_INPUT / other).unlink()

        osem.main.main()


@pytest.mark.parametrize("manager", [False, True])
def test_main_stops_when_the_assets_run_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manager: bool)->None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    if manager:
        _follow_mixes(tmp_path, [(0.2, 0.3, 0.4, 0.1)] * 9)
    # Policy values twenty times the assets: the payouts sell the whole portfolio within a few years
    policies = tmp_path / FIXTURE_INPUT / "Unit_Linked_Policies.csv"
    policies.write_text(
        "Policy_ID,Birth_Date,Is_Female,Is_Guaranteed,Premium,MV,GV\n"
        "1001,15/03/1970,1,0,5000,2400000,0\n"
        "1002,22/07/1965,0,1,8000,5000000,4000000\n"
        "1003,10/01/1980,1,0,3000,1500000,0\n"
        "1004,05/11/1955,0,0,6000,3600000,0\n"
        "1005,18/09/1975,1,0,4500,1900000,0\n",
        encoding="utf-8",
    )
    new_bonds, decisions = tmp_path / "Output" / "New_Bonds.csv", tmp_path / "Output" / "Manager_Decisions.csv"
    for output_file in (new_bonds, decisions):
        output_file.write_text("left over from an earlier run", encoding="utf-8")

    with pytest.raises(RuntimeError, match="The assets ran out on"):
        osem.main.main()

    assert new_bonds.read_text(encoding="utf-8").startswith("Asset_ID,")

    # The periods up to the shortfall are kept for inspection
    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert 1 < len(results) < 11
    assert results["End market value"].iloc[-1] == pytest.approx(0.0)
    assert results["End cash"].iloc[-1] < 0
    # With the decisions of the manager up to then. On the last of these dates nothing is left to trade
    equity_used = pd.read_csv(decisions)["Equity_Used"].tolist()
    assert equity_used == (pytest.approx([0.2] * (len(results) - 2) + [0.0]) if manager else [])


# Bands the cashflow_results fixture meets on every date but the last, where equities hold
# 960 / 1070 = 89.7% and Technology 400 / 1070 = 37.4%
FIXTURE_BANDS = AllocationBands([
    AllocationBand(AssetClass.EQUITY, 0.30, 0.60),
    AllocationBand(Sector.TECHNOLOGY, 0.0, 0.30),
])


def test_band_table_shows_limits_weights_and_breached_years(cashflow_results: pd.DataFrame) -> None:
    cashflow_results["Allocation bands breached"] = [0.0, 0.0, 2.0]

    data = build_report_data(cashflow_results, pd.DataFrame(), FIXTURE_BANDS)

    equity, technology = data["bands"]
    assert (equity["name"], equity["type"], equity["min"], equity["max"]) == ("Equity", "Asset class", 0.30, 0.60)
    assert equity["start"] == round(350.0 / 900.0, 6)
    assert equity["end"] == round(960.0 / 1070.0, 6)
    assert (equity["lowest"], equity["highest"]) == (round(420.0 / 1020.0, 6), round(960.0 / 1070.0, 6))
    assert equity["breach_years"] == [2025]
    assert (technology["name"], technology["type"], technology["breach_years"]) == ("Technology", "Sector", [2025])
    assert all(check["passed"] for check in data["checks"])


def test_band_breach_at_the_modelling_date_is_not_listed(cashflow_results: pd.DataFrame) -> None:
    # The start is not rebalanced, so a breach there is shown by its weight only
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.40, 1.0)])
    cashflow_results["Allocation bands breached"] = [1.0, 0.0, 0.0]

    data = build_report_data(cashflow_results, pd.DataFrame(), bands)

    assert data["bands"][0]["breach_years"] == []
    assert all(check["passed"] for check in data["checks"])


def test_reconciliation_catches_a_breach_count_that_does_not_match(cashflow_results: pd.DataFrame) -> None:
    # The report finds two breaches on the last date, but Results.csv says none
    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), FIXTURE_BANDS))

    assert not checks["Band breaches match the model's count"]["passed"]


def test_create_report_reads_the_saved_bands(tmp_path: Path, cashflow_results: pd.DataFrame) -> None:
    cashflow_results["Allocation bands breached"] = [0.0, 0.0, 2.0]
    _save_run(tmp_path, cashflow_results, FIXTURE_BANDS)

    data = _report_data(create_report(str(tmp_path)).read_text(encoding="utf-8"))

    assert [band["name"] for band in data["bands"]] == ["Equity", "Technology"]
    assert all(check["passed"] for check in data["checks"])


def test_report_adds_up_the_purchases_of_new_bonds(cashflow_results: pd.DataFrame) -> None:
    cashflow_results["Band rebalancing sales"] = [NO_VALUE, 90.0, 40.0]
    cashflow_results["New corporate bond purchases"] = [NO_VALUE, 30.0, 25.5]
    cashflow_results["New government bond purchases"] = [NO_VALUE, 60.0, 0.0]

    data = build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)

    assert data["new_bonds"] == [{"type": "corporate", "amount": 55.5}, {"type": "government", "amount": 60.0}]
    assert all(check["passed"] for check in data["checks"])


def test_report_leaves_out_new_bonds_that_were_not_bought(cashflow_results: pd.DataFrame) -> None:
    assert build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)["new_bonds"] == []
    cashflow_results["Band rebalancing sales"] = [NO_VALUE, 90.0, 0.0]
    cashflow_results["New government bond purchases"] = [NO_VALUE, 60.0, 0.0]
    assert build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)["new_bonds"] == [
        {"type": "government", "amount": 60.0}
    ]


@pytest.mark.parametrize("corporate, government", [(50.1, 40.0), (50.0, 40.1), (NO_VALUE, 0.0)])
def test_reconciliation_catches_new_bonds_that_were_not_paid_for(
    cashflow_results: pd.DataFrame, corporate: float, government: float
) -> None:
    # As if more was bought than the 90 sold to pay for it, or an amount could not be calculated
    cashflow_results["Band rebalancing sales"] = [NO_VALUE, 90.0, 0.0]
    cashflow_results["New corporate bond purchases"] = [NO_VALUE, corporate, 0.0]
    cashflow_results["New government bond purchases"] = [NO_VALUE, government, 0.0]

    checks = _checks_by_name(reconcile_results(cashflow_results, pd.DataFrame(), NO_BANDS))

    assert not checks["New bonds are paid for by rebalancing sales"]["passed"]


def test_reconciliation_allows_new_bonds_the_rounding_of_a_large_portfolio(cashflow_results: pd.DataFrame) -> None:
    # On a portfolio of 1 billion, a difference of 0.0001 is rounding, however small the sales are
    large_results = cast(pd.DataFrame, cashflow_results * 1e6)
    large_results["Band rebalancing sales"] = [NO_VALUE, 1000.0, 0.0]
    large_results["New corporate bond purchases"] = [NO_VALUE, 1000.0001, 0.0]

    assert all(check["passed"] for check in reconcile_results(large_results, pd.DataFrame(), NO_BANDS))


def test_report_without_bands_has_no_band_rows(cashflow_results: pd.DataFrame) -> None:
    assert build_report_data(cashflow_results, pd.DataFrame(), NO_BANDS)["bands"] == []


def _write_bands(tmp_path: Path, rows: list[str]) -> None:
    (tmp_path / FIXTURE_INPUT / "Allocation_Bands.csv").write_text(
        "Group_Type,Group,Min_Weight,Max_Weight\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_keeps_every_weight_inside_its_band(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _set_up_run(tmp_path, monkeypatch, mode)
    # Bands the fixture portfolio starts far outside of, on asset classes and sectors at once
    _write_bands(tmp_path, [
        "Asset_Class,Equity,0.10,0.20",
        "Asset_Class,Government_Bond,0.30,0.50",
        "Sector,Financials,0.05,0.10",
        "Sector,Technology,0.00,0.05",
    ])

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    projected: pd.DataFrame = results.iloc[1:]

    def weight(column: str) -> pd.Series:
        return projected[column] / projected["End market value"]

    tolerance = 1e-9
    assert weight("Equity market value").between(0.10 - tolerance, 0.20 + tolerance).all()
    assert weight("Government bond market value").between(0.30 - tolerance, 0.50 + tolerance).all()
    assert weight(sector_column(Sector.FINANCIALS)).between(0.05 - tolerance, 0.10 + tolerance).all()
    assert weight(sector_column(Sector.TECHNOLOGY)).between(0.0, 0.05 + tolerance).all()
    assert (projected["Allocation bands breached"] == 0).all()
    assert projected["Band rebalancing sales"].iloc[0] > 0
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert len(data["bands"]) == 4
    assert all(band["breach_years"] == [] for band in data["bands"])
    assert all(check["passed"] for check in data["checks"])


def test_main_flags_a_band_it_cannot_meet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    # Each band can be met alone, so the file loads, but together they need 110% of the portfolio:
    # only government bonds are in Government, and none are in Financials
    _write_bands(tmp_path, ["Asset_Class,Government_Bond,0.60,1.00", "Sector,Financials,0.50,1.00"])

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert (results["Allocation bands breached"].iloc[1:] >= 1).all()
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    breach_years = {year for band in data["bands"] for year in band["breach_years"]}
    assert breach_years == set(data["years"][1:])
    assert all(check["passed"] for check in data["checks"])


def test_main_with_no_bands_trades_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert (results["Band rebalancing sales"].iloc[1:] == 0).all()
    assert (results["Allocation bands breached"] == 0).all()


def _write_new_bonds(tmp_path: Path, corporate_rows: list[str], government_rows: list[str]) -> None:
    for name, column, rows in (
        ("New_Corporate_Bonds.csv", "Sector", corporate_rows),
        ("New_Government_Bonds.csv", "Issuer_Country", government_rows),
    ):
        (tmp_path / FIXTURE_INPUT / name).write_text(
            "\n".join([f"Asset_Type,{column},Term_Years,Frequency", *rows]) + "\n", encoding="utf-8"
        )


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_without_bands_is_not_changed_by_new_bond_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    # New bonds are only bought to bring a band back, and the fixture sets no band
    _set_up_run(tmp_path, monkeypatch, mode)
    results = tmp_path / "Output" / "Results.csv"
    osem.main.main()
    without_terms = results.read_bytes()
    results.unlink()

    _write_new_bonds(
        tmp_path, ["Corporate_Bond,Financials,10,1", "Corporate_Bond,Industrials,5,2"], ["Government_Bond,Generic,15,1"]
    )
    osem.main.main()

    assert results.read_bytes() == without_terms


def test_main_rejects_new_bonds_in_a_sector_without_a_starting_bond(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _write_new_bonds(tmp_path, ["Corporate_Bond,Financials,10,1", "Corporate_Bond,Retail,10,1"], [])

    with pytest.raises(ValueError, match="holds no Retail corporate bond"):
        osem.main.main()


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_buys_new_bonds_to_meet_the_bands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _set_up_run(tmp_path, monkeypatch, mode)
    # Without the bond that matures in 2042, no corporate bond is left on the last date, in 2033
    corporate_bonds = tmp_path / FIXTURE_INPUT / "Corporate_Bond_Portfolio.csv"
    rows = corporate_bonds.read_text(encoding="utf-8-sig").splitlines()
    corporate_bonds.write_text("\n".join(row for row in rows if not row.startswith("FR001400DNF5,")), encoding="utf-8")
    _write_bands(tmp_path, [
        "Asset_Class,Corporate_Bond,0.20,0.40", "Asset_Class,Government_Bond,0.30,0.60", "Sector,Financials,0.00,0.12",
    ])

    # The new bond files of the fixture hold only a header, so the last minimum cannot be met
    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert results["Corporate bond market value"].iloc[-1] == 0
    assert results["Allocation bands breached"].iloc[1:].tolist() == [0.0] * 9 + [1.0]
    assert pd.read_csv(tmp_path / "Output" / "New_Bonds.csv").empty
    assert _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))["new_bonds"] == []

    # The same run with new bonds, which are repaid after 3 years
    sectors = ("Consumer Goods", "Financials", "Health Care", "Telecommunications")
    _write_new_bonds(
        tmp_path, [f"Corporate_Bond,{sector},3,1" for sector in sectors], ["Government_Bond,Generic,3,2"]
    )
    projection_years: dict[str, int] = {}
    tables: list[BondTables] = []

    def keep_projection_year(**arguments: Any) -> list[CorpBond | GovBond]:
        projection_years[str(arguments["issue_date"])] = arguments["proj_period"]
        return create_new_bonds(**arguments)

    def keep_bond_tables(**arguments: Any) -> tuple[BondTables, pd.DataFrame]:
        bond_tables, bank_account = add_new_bonds(**arguments)
        tables.append(bond_tables)
        return bond_tables, bank_account

    monkeypatch.setattr(osem.main, "create_new_bonds", keep_projection_year)
    monkeypatch.setattr(osem.main, "add_new_bonds", keep_bond_tables)
    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert (results["Allocation bands breached"].iloc[1:] == 0).all()
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert all(band["breach_years"] == [] for band in data["bands"])
    assert all(check["passed"] for check in data["checks"])
    # The report shows the total of each type of bond
    corporate, government = results["New corporate bond purchases"], results["New government bond purchases"]
    assert data["new_bonds"] == [
        {"type": "corporate", "amount": pytest.approx(corporate.sum(), abs=0.005)},
        {"type": "government", "amount": pytest.approx(government.sum(), abs=0.005)},
    ]
    # The bonds in New_Bonds.csv add up to these purchases, for every date and type of bond
    new_bonds = pd.read_csv(tmp_path / "Output" / "New_Bonds.csv")
    for asset_type, purchases in (("Corporate_Bond", corporate), ("Government_Bond", government)):
        for a_date, amount in purchases.iloc[1:].items():
            bought = (new_bonds["Asset_Type"] == asset_type) & (new_bonds["Issue_Date"] == a_date)
            assert new_bonds["Amount"][bought].sum() == pytest.approx(amount, rel=1e-12)
    # The bonds issued on a date are priced on the projected curve of that date: year 1 on the first one, and so on
    assert projection_years == {a_date: year for year, a_date in enumerate(results.index) if year > 0}
    # Every new bond has units from the year it was bought until the year it was repaid, and no longer
    units = tables[-1].units
    new_ids = [asset_id for asset_id in cast(list[str], units.index.tolist()) if asset_id.startswith("NEW-")]
    assert new_bonds["Asset_ID"].tolist() == new_ids
    for asset_id in new_ids:
        issue_year = int(asset_id[-4:])
        held_years = [a_date.year for a_date in cast(list[date], units.columns.tolist()) if units[a_date].loc[asset_id] > 0]
        assert held_years == [year for year in range(issue_year, issue_year + 3) if year <= 2033]
    assert {asset_id[:-5] for asset_id in new_ids} == {
        "NEW-Government_Bond-Generic", *(f"NEW-Corporate_Bond-{sector.replace(' ', '_')}" for sector in sectors)
    }


# ---------- a manager decides on the mix of asset classes ----------

def _decision(day: str, asked: Sequence[float], used: Sequence[float], reason: str = "") -> tuple[ManagerDecision, AssetMix]:
    return ManagerDecision(date.fromisoformat(day), dict(zip(AssetClass, asked)), reason), dict(zip(AssetClass, used))


def test_report_shows_the_decisions_of_the_manager(tmp_path: Path, cashflow_results: pd.DataFrame) -> None:
    # What the portfolio holds on the first projection date. On the last date it holds other weights
    held = [value / 1020.0 for value in (420.0, 270.0, 300.0, 30.0)]
    reason = "Prices <fell>, so I buy \"cheap\" shares"
    _save_run(tmp_path, cashflow_results, decisions=[
        _decision(DATES[1], [0.5, 0.2, 0.3, 0.0], held, reason), _decision(DATES[2], held, held),
    ])

    html = create_report(str(tmp_path)).read_text(encoding="utf-8")

    first, last = _report_data(html)["decisions"]
    assert (first["year"], last["year"]) == (2024, 2025)
    assert [weight["name"] for weight in first["weights"]] == [
        "Equity", "Corporate Bond", "Government Bond", "Total Return Index"
    ]
    assert [weight["asked"] for weight in first["weights"]] == [0.5, 0.2, 0.3, 0.0]
    assert [weight["used"] for weight in first["weights"]] == [round(weight, 6) for weight in held]
    assert (first["reached"], last["reached"]) == (True, False)
    # The reason is free text: it can be empty, and it is never read as part of the page
    assert (first["reason"], last["reason"]) == (reason, "")
    assert "escapeHtml(d.reason)" in html


def _set_manager_mode(tmp_path: Path, manager_mode: str) -> None:
    parameters = tmp_path / FIXTURE_INPUT / "Parameters.csv"
    text = re.sub(r"manager_mode,[^\r\n]*", f"manager_mode,{manager_mode}", parameters.read_text(encoding="utf-8"))
    parameters.write_text(text, encoding="utf-8")


def _follow_mixes(tmp_path: Path, mixes: Sequence[Sequence[float]]) -> None:
    # The manager asks for these mixes, one a year from the first projection date on
    _set_manager_mode(tmp_path, "replay")
    rows = [f"29/04/{2024 + year},{','.join(map(str, mix))},Year {year + 1}" for year, mix in enumerate(mixes)]
    (tmp_path / FIXTURE_INPUT / "Manager_Decisions.csv").write_text(
        "\n".join(["Date,Equity,Corporate_Bond,Government_Bond,Total_Return_Index,Reason", *rows]) + "\n", encoding="utf-8"
    )


def _asset_class_weights(results: pd.DataFrame) -> pd.DataFrame:
    columns = ["Equity", "Corporate bond", "Government bond", "Index"]
    return pd.DataFrame({
        asset_class.value: results[f"{column} market value"] / results["End market value"]
        for asset_class, column in zip(AssetClass, columns)
    })


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_trades_to_the_mix_of_the_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _set_up_run(tmp_path, monkeypatch, mode)
    _write_bands(tmp_path, [
        "Asset_Class,Equity,0.10,0.20", "Asset_Class,Government_Bond,0.30,0.50", "Sector,Technology,0.00,0.05",
    ])
    # The second mix has more equities than the band allows, so 10 points move to each other asset class
    asked = [(0.15, 0.30, 0.40, 0.15), (0.50, 0.05, 0.30, 0.15), (0.10, 0.45, 0.35, 0.10)] * 3
    used = [(0.15, 0.30, 0.40, 0.15), (0.20, 0.15, 0.40, 0.25), (0.10, 0.45, 0.35, 0.10)] * 3
    _follow_mixes(tmp_path, asked)
    names = [asset_class.value for asset_class in AssetClass]

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    weights = _asset_class_weights(results)
    assert weights.iloc[1:10].to_numpy() == pytest.approx(np.array(used), abs=1e-9)
    decisions = pd.read_csv(tmp_path / "Output" / "Manager_Decisions.csv")
    assert decisions["Date"].tolist() == [f"29/04/{year}" for year in range(2024, 2033)]
    assert decisions[names].to_numpy().tolist() == [list(mix) for mix in asked]
    assert decisions[[f"{name}_Used" for name in names]].to_numpy() == pytest.approx(np.array(used), abs=1e-12)
    # There is no decision on the last date, so then only the bands count
    assert (results["Allocation bands breached"].iloc[1:] == 0).all()
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert [decision["reason"] for decision in data["decisions"]] == [f"Year {year}" for year in range(1, 10)]
    assert all(decision["reached"] for decision in data["decisions"])
    assert all(check["passed"] for check in data["checks"])

    # The saved decisions give the same run again
    saved = {name: (tmp_path / "Output" / name).read_bytes() for name in ("Results.csv", "Manager_Decisions.csv")}
    shutil.copy(tmp_path / "Output" / "Manager_Decisions.csv", tmp_path / FIXTURE_INPUT)
    osem.main.main()
    assert {name: (tmp_path / "Output" / name).read_bytes() for name in saved} == saved


def _take_away_the_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # As if its input files were not there and the anthropic package was not installed
    for name in ("Manager.csv", "Manager_Character.txt"):
        (tmp_path / FIXTURE_INPUT / name).unlink()
    monkeypatch.setitem(sys.modules, "anthropic", None)
    monkeypatch.delitem(sys.modules, "osem.LLMManagerClass", raising=False)


def test_main_needs_nothing_of_the_manager_without_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    (tmp_path / FIXTURE_INPUT / "Manager_Decisions.csv").unlink()
    _take_away_the_llm(tmp_path, monkeypatch)

    osem.main.main()


def test_main_replay_needs_a_decision_for_every_date_but_the_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _follow_mixes(tmp_path, [(0.2, 0.3, 0.4, 0.1)] * 8)

    with pytest.raises(ValueError, match="no decision for 29/04/2032. .* Dates without one: 1 of 9"):
        osem.main.main()


def _keep_rows(tmp_path: Path, file_name: str, *asset_ids: str) -> None:
    portfolio = tmp_path / FIXTURE_INPUT / file_name
    header, *rows = portfolio.read_text(encoding="utf-8-sig").splitlines()
    kept = [row for row in rows if row.split(",")[0] in asset_ids]
    portfolio.write_text("\n".join([header, *kept]) + "\n", encoding="utf-8")


def test_main_limits_an_asset_class_to_what_its_sector_can_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _keep_rows(tmp_path, "Corporate_Bond_Portfolio.csv", "FR001400DNF5")  # In Industrials
    _write_bands(tmp_path, ["Sector,Industrials,0.00,0.15"])
    _follow_mixes(tmp_path, [(0.2, 0.3, 0.4, 0.1)] * 9)

    osem.main.main()

    # The other 15 points of corporate bonds move to the other three asset classes, 5 points each
    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    weights = _asset_class_weights(results)
    assert weights.iloc[1:10].to_numpy() == pytest.approx(np.array([(0.25, 0.15, 0.45, 0.15)] * 9), abs=1e-9)
    assert (results["Allocation bands breached"].iloc[1:] == 0).all()


def test_main_keeps_the_bands_when_the_mix_cannot_be_reached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    # Corporate bonds and indices are only in Industrials, which has room for one of them but not for both
    _keep_rows(tmp_path, "Corporate_Bond_Portfolio.csv", "FR001400DNF5")
    _keep_rows(tmp_path, "Index_Portfolio.csv", "XXIX00000011")
    _write_bands(tmp_path, ["Sector,Industrials,0.00,0.15"])
    osem.main.main()
    without_manager = (tmp_path / "Output" / "Results.csv").read_bytes()

    _follow_mixes(tmp_path, [(0.3, 0.1, 0.5, 0.1)] * 9)
    osem.main.main()

    assert (tmp_path / "Output" / "Results.csv").read_bytes() == without_manager
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert not any(decision["reached"] for decision in data["decisions"])
    assert data["bands"][0]["breach_years"] == []
    assert all(check["passed"] for check in data["checks"])


def test_main_leaves_out_an_asset_class_that_cannot_be_bought(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _keep_rows(tmp_path, "Index_Portfolio.csv")  # None of them
    _follow_mixes(tmp_path, [(0.2, 0.3, 0.38, 0.12)] * 9)

    osem.main.main()

    # The 12% in indices moves to the other three asset classes, 4 points each
    weights = _asset_class_weights(pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0))
    assert weights.iloc[1:10].to_numpy() == pytest.approx(np.array([(0.24, 0.34, 0.42, 0.0)] * 9), abs=1e-9)


# ---------- an LLM is the manager ----------

def _let_an_llm_decide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixes: Sequence[Sequence[float]]) -> List[ManagerSummary]:
    """
    Set up a run with an LLM as the manager. A stand-in for the server of Anthropic answers with
    these mixes in percent, one a year, and rejects every call after them. Gives the list that
    collects the summaries that the manager is asked with.
    """
    pytest.importorskip("anthropic", minversion="2.25")  # Comes with the extras "llm" and "dev" of pyproject.toml
    import anthropic
    import httpx2

    import osem.LLMManagerClass

    summaries: List[ManagerSummary] = []
    decide = osem.LLMManagerClass.LLMManager.decide

    def recorded(manager: osem.LLMManagerClass.LLMManager, summary: ManagerSummary) -> ManagerDecision:
        summaries.append(summary)
        return decide(manager, summary)

    def server(request: httpx2.Request) -> httpx2.Response:
        if len(summaries) > len(mixes):
            error = {"type": "authentication_error", "message": "invalid x-api-key"}
            return httpx2.Response(401, json={"type": "error", "error": error})
        names = ("equities", "corporate_bonds", "government_bonds", "indices")
        answer = {**dict(zip(names, mixes[len(summaries) - 1])), "reason": f"Reason {len(summaries)}: ve\u010d tveganja"}
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-6",
            "content": [{"type": "text", "text": json.dumps(answer)}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 500},
        })

    http_client = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server))
    client = anthropic.Anthropic(api_key="stand-in", http_client=http_client)
    monkeypatch.setattr(osem.LLMManagerClass.LLMManager, "decide", recorded)
    monkeypatch.setattr(osem.LLMManagerClass, "sign_in", lambda: client)
    _set_manager_mode(tmp_path, "llm")
    return summaries


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_asks_the_llm_on_every_date_but_the_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _set_up_run(tmp_path, monkeypatch, mode)
    _write_bands(tmp_path, ["Asset_Class,Equity,0.10,0.20", "Asset_Class,Government_Bond,0.30,0.50"])
    # As in test_main_trades_to_the_mix_of_the_manager, in percent
    asked = [(15, 30, 40, 15), (50, 5, 30, 15), (10, 45, 35, 10)] * 3
    used = np.array([(0.15, 0.30, 0.40, 0.15), (0.20, 0.15, 0.40, 0.25), (0.10, 0.45, 0.35, 0.10)] * 3)
    summaries = _let_an_llm_decide(tmp_path, monkeypatch, asked)

    osem.main.main()

    assert [summary.summary_date for summary in summaries] == [date(year, 4, 29) for year in range(2024, 2033)]
    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    weights = _asset_class_weights(results)
    assert weights.iloc[1:10].to_numpy() == pytest.approx(used, abs=1e-9)
    decisions = pd.read_csv(tmp_path / "Output" / "Manager_Decisions.csv", encoding="utf-8-sig")
    assert decisions[[asset_class.value for asset_class in AssetClass]].to_numpy() == pytest.approx(np.array(asked) / 100)
    assert decisions["Reason"].tolist() == [f"Reason {year}: ve\u010d tveganja" for year in range(1, 10)]
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert [decision["reason"] for decision in data["decisions"]] == decisions["Reason"].tolist()
    assert all(check["passed"] for check in data["checks"])

    # The manager is told what the results show for that date
    curve = import_SWEiopa(str(FIXTURE / "Input" / "Param_no_VA.csv"), str(FIXTURE / "Input" / "Curves_no_VA.csv"), "Slovenia")[1]
    rates = [0.0, *curve.tolist()]  # By maturity in years, so that rates[1] is the 1-year rate
    log_discount = [-maturity * math.log(1 + rate) for maturity, rate in enumerate(rates)]
    payments = pd.read_csv(FIXTURE / "Input" / "Liability_Cashflow.csv", encoding="utf-8-sig")
    payment_dates = pd.to_datetime(payments["Liability_Date"], format="%d/%m/%Y").dt.date
    for year, summary in enumerate(summaries, start=1):
        row = results.iloc[year]
        assert summary.assets == pytest.approx(row["End market value"] + row["End cash"])
        assert summary.cash_invested == pytest.approx(row["Cash before trade"])
        if mode == "unit_linked":
            assert summary.liability_value == pytest.approx(row["UL reserve"])
        else:
            # The present value of the payments still due, from the same forward rates as the
            # model's curve of that year. Between whole years the two curves differ slightly
            due = payment_dates > summary.summary_date
            assert payments["Liability_Size"][due].sum() == pytest.approx(row["Remaining liability payments"])
            years = np.array([(payment_date - summary.summary_date).days / 365.25 for payment_date in payment_dates[due]])
            factors = np.exp(np.interp(year + years, range(len(rates)), log_discount) - log_discount[year])
            assert summary.liability_value == pytest.approx(payments["Liability_Size"][due] @ factors, rel=2e-3)
        # The 10-year yield in this year that follows from the curve at the start
        growth = (1 + rates[year + 10]) ** (year + 10) / (1 + rates[year]) ** year
        assert summary.risk_free_yield == pytest.approx(growth ** 0.1 - 1, abs=1e-9)
        assert summary.new_bond_spread is None  # The new bond files of the fixture hold only a header
        # The returns of the asset classes, weighted as at the start of the year, give the return of all assets
        returns = [summary.returns[summary.summary_date][asset_class] or 0.0 for asset_class in AssetClass]
        assert float(weights.iloc[year - 1].to_numpy() @ returns) == pytest.approx(row["Portfolio return"])
        # The past years and the decisions so far, but none of what comes later
        assert len(summary.returns) == year
        assert [decision.decision_date for decision, _ in summary.decisions] == list(summary.returns)[:-1]
        assert math.fsum(summary.weights.values()) == pytest.approx(1.0)

    # The saved decisions give the same run again, without the LLM
    saved = {name: (tmp_path / "Output" / name).read_bytes() for name in ("Results.csv", "Manager_Decisions.csv")}
    shutil.copy(tmp_path / "Output" / "Manager_Decisions.csv", tmp_path / FIXTURE_INPUT)
    _set_manager_mode(tmp_path, "replay")
    _take_away_the_llm(tmp_path, monkeypatch)
    osem.main.main()
    assert {name: (tmp_path / "Output" / name).read_bytes() for name in saved} == saved


def test_main_keeps_the_earlier_years_when_the_llm_cannot_be_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    summaries = _let_an_llm_decide(tmp_path, monkeypatch, [(20, 30, 40, 10)] * 2)  # Not enough for the third call
    names = ("Results.csv", "New_Bonds.csv", "Manager_Decisions.csv", "Scenario.csv")
    for name in names:
        (tmp_path / "Output" / name).write_text("left over from an earlier run", encoding="utf-8")

    with pytest.raises(RuntimeError, match="no decision on 2026-04-29. .*invalid x-api-key.* the periods up to 2025-04-29"):
        osem.main.main()

    assert len(summaries) == 3
    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert results.index.tolist() == ["2023-04-29", "2024-04-29", "2025-04-29"]
    assert results["End market value"].notna().all()
    decisions = pd.read_csv(tmp_path / "Output" / "Manager_Decisions.csv", encoding="utf-8-sig")
    assert decisions["Date"].tolist() == ["29/04/2024", "29/04/2025"]
    assert pd.read_csv(tmp_path / "Output" / "New_Bonds.csv").columns[0] == "Asset_ID"
    assert sorted(_files(tmp_path / "Output")) == sorted([*names, "Run.csv"])


def test_main_says_how_to_install_the_package_of_the_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_manager_mode(tmp_path, "llm")
    _take_away_the_llm(tmp_path, monkeypatch)

    with pytest.raises(ImportError, match=r"needs the anthropic package. .*pip install -e \"\.\[llm\]\""):
        osem.main.main()


@pytest.mark.parametrize("version", ["0.102.0", "2.24.9"])
def test_main_says_how_to_upgrade_an_old_package_of_the_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    anthropic = pytest.importorskip("anthropic")
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_manager_mode(tmp_path, "llm")
    monkeypatch.setattr(anthropic, "__version__", version)
    monkeypatch.delitem(sys.modules, "osem.LLMManagerClass", raising=False)

    with pytest.raises(ImportError, match=rf"needs version 2.25 or later .* {version} is installed. .*pip install -e \"\.\[llm\]\""):
        osem.main.main()


def test_main_rejects_an_unknown_manager_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_manager_mode(tmp_path, "human")

    with pytest.raises(ValueError, match="manager_mode must be 'rule', 'llm' or 'replay'"):
        osem.main.main()


# ---------- runs with a scenario ----------

SCENARIO_HEADER = "Scenario,Date,Equity,Total_Return_Index,Interest_Rate,Corporate_Spread,Lapse_Stress,Mortality_Stress\n"


def _set_scenario(tmp_path: Path, scenario: str, rows: str) -> None:
    (tmp_path / FIXTURE_INPUT / "Scenarios.csv").write_text(SCENARIO_HEADER + rows, encoding="utf-8")
    parameters = tmp_path / FIXTURE_INPUT / "Parameters.csv"
    text = re.sub(r"scenario,[^\r\n]*", f"scenario,{scenario}", parameters.read_text(encoding="utf-8"))
    parameters.write_text(text, encoding="utf-8")


def _hold_one_share_and_one_index(tmp_path: Path) -> None:
    # The share grows by 2% a year and pays 5% of its price every 3 December; the index grows by 6.2%
    for name, asset_id in (("Equity_Portfolio.csv", "XXEQ20000028"), ("Index_Portfolio.csv", "XXIX00000011")):
        path = tmp_path / FIXTURE_INPUT / name
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        path.write_text("\n".join([lines[0], *(line for line in lines if line.startswith(asset_id))]) + "\n", encoding="utf-8")


def _returns(summaries: list[ManagerSummary], asset_class: AssetClass) -> list[float]:
    # The last summary has the return of every year that the manager was asked in, 2024 to 2032
    return [year[asset_class] or 0.0 for year in summaries[-1].returns.values()]


def test_main_moves_the_prices_and_dividends_of_a_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _hold_one_share_and_one_index(tmp_path)
    mixes = [(20, 20, 40, 20)] * 9
    normal = _let_an_llm_decide(tmp_path, monkeypatch, mixes)
    osem.main.main()
    # Takes away the first stand-in, which would also be asked in the next run
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    _set_scenario(tmp_path, "crash", "crash,29/04/2026,-0.3,-0.4,,\ncrash,29/04/2027,0.15,,,\n")
    bad = _let_an_llm_decide(tmp_path, monkeypatch, mixes)

    osem.main.main()

    # The indices pay nothing, so their return is the change itself
    indices, usual_indices = _returns(bad, AssetClass.TOTAL_RETURN_INDEX), _returns(normal, AssetClass.TOTAL_RETURN_INDEX)
    assert indices[2] == pytest.approx(-0.4)
    assert indices[:2] + indices[3:] == pytest.approx(usual_indices[:2] + usual_indices[3:])
    # From 29 April to 3 December are 218 of the 365 days. The price moves evenly over the year, and
    # the dividend is 5% of the price on that day
    equities, usual_equities = _returns(bad, AssetClass.EQUITY), _returns(normal, AssetClass.EQUITY)
    assert equities[2] == pytest.approx(-0.3 + 0.05 * 0.7 ** (218 / 365))
    assert equities[3] == pytest.approx(0.15 + 0.05 * 1.15 ** (218 / 365))
    assert usual_equities[2] == pytest.approx(1.02 ** (365 / 365.25) - 1 + 0.05 * 1.02 ** (218 / 365.25))
    # Every other year is a normal one, also after the bad one: the dividends follow the new price
    assert equities[:2] + equities[4:] == pytest.approx(usual_equities[:2] + usual_equities[4:])

    # The manager sees the bad year when it is over, and is never told about a later one
    for summary, usual in zip(bad[:2], normal[:2]):
        assert summary == usual
    assert [len(summary.returns) for summary in bad] == list(range(1, 10))

    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert data["scenario"] == "crash: 2026 equities \u221230%, indices \u221240%; 2027 equities +15%"
    assert all(check["passed"] for check in data["checks"])


@pytest.mark.parametrize("mode", ["cashflow", "unit_linked"])
def test_main_follows_the_mix_of_the_manager_in_a_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    _set_up_run(tmp_path, monkeypatch, mode)
    _set_scenario(tmp_path, "crash", "crash,29/04/2026,-0.3,-0.3,,\nother,29/04/2025,-0.5,,,\n")
    mixes = [(0.2, 0.3, 0.4, 0.1)] * 9
    _follow_mixes(tmp_path, mixes)

    osem.main.main()

    results = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
    assert _asset_class_weights(results).iloc[1:10].to_numpy() == pytest.approx(np.array(mixes), abs=1e-9)
    assert results["Portfolio return"].iloc[1:].idxmin() == "2026-04-29"
    saved = (tmp_path / "Output" / "Scenario.csv").read_text(encoding="utf-8-sig")
    assert saved == SCENARIO_HEADER + "crash,29/04/2026,-0.3,-0.3,,,,\n"
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert all(check["passed"] for check in data["checks"])


def test_main_rejects_a_scenario_that_is_not_in_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_scenario(tmp_path, "Crash", "crash,29/04/2026,-0.3,-0.3,,\nslump,29/04/2025,-0.5,,,\n")

    with pytest.raises(ValueError, match=r"must be 'none', 'all' or a scenario in .*Scenarios.csv \(crash, slump\), not 'Crash'"):
        osem.main.main()


def test_main_rejects_a_mistake_in_the_scenarios_also_in_a_normal_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_scenario(tmp_path, "none", "crash,30/04/2026,-0.3,-0.3,,\n")

    with pytest.raises(ValueError, match="Row 1 of .*Scenarios.csv: 30/04/2026 is not a projection date"):
        osem.main.main()


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


def _results_only(files: dict[str, bytes]) -> dict[str, bytes]:
    # Without the name and the time of the run, which are different every time
    report = re.sub(rb'"run":"[^"]*"', b"", files["Report.html"])
    return {**{name: content for name, content in files.items() if name != "Run.csv"}, "Report.html": report}


@pytest.mark.parametrize("mode, manager", [("cashflow", False), ("cashflow", True), ("unit_linked", False)])
def test_main_runs_every_scenario_as_if_it_were_the_only_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, manager: bool
) -> None:
    _set_up_run(tmp_path, monkeypatch, mode)
    if manager:
        _follow_mixes(tmp_path, [(0.2, 0.3, 0.4, 0.1)] * 9)
    rows = "Equity crash,29/04/2026,-0.3,-0.3,,\nslump,29/04/2025,-0.5,,,\n"
    if mode == "unit_linked":
        rows = rows.replace("slump,29/04/2025,-0.5,,,", "slump,29/04/2025,-0.5,,,,0.4,4")
    single_runs: dict[str, dict[str, bytes]] = {}
    for scenario in ("none", "Equity crash", "slump"):
        _set_scenario(tmp_path, scenario, rows)
        osem.main.main()
        single_runs[scenario] = _results_only(_files(tmp_path / "Output"))
        shutil.rmtree(tmp_path / "Output")
        (tmp_path / "Output").mkdir()
    _set_scenario(tmp_path, "all", rows)

    osem.main.main()

    normal = _files(tmp_path / "Output")
    comparison = pd.read_csv(tmp_path / "Output" / "Scenario_Comparison.csv", encoding="utf-8-sig")
    page = (tmp_path / "Output" / "Scenario_Comparison.html").read_text(encoding="utf-8")
    del normal["Scenario_Comparison.html"], normal["Scenario_Comparison.csv"]
    assert _results_only(normal) == single_runs["none"]
    assert _results_only(_files(tmp_path / "Output" / "Scenarios" / "Equity crash")) == single_runs["Equity crash"]
    assert _results_only(_files(tmp_path / "Output" / "Scenarios" / "slump")) == single_runs["slump"]
    assert comparison["Scenario"].value_counts().to_dict() == {"none": 11, "Equity crash": 11, "slump": 11}
    links = [run["report"] for run in _report_data(page)["runs"]]
    assert links == ["Report.html", "Scenarios/Equity%20crash/Report.html", "Scenarios/slump/Report.html"]


def test_main_compares_the_deaths_lapses_and_guarantees_paid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    # Every policy is promised more than it is worth, so the insurer pays for everybody who dies or leaves
    file = tmp_path / FIXTURE_INPUT / "Unit_Linked_Policies.csv"
    policies = pd.read_csv(file, encoding="utf-8-sig")
    policies["Is_Guaranteed"] = 1
    policies["GV"] = policies["MV"] * 10
    policies.to_csv(file, index=False)
    # With the 3% of the fund file, everybody leaves in 2025
    _set_scenario(tmp_path, "all", "all leave,29/04/2025,,,,,0.97,\n")

    osem.main.main()

    data = _report_data((tmp_path / "Output" / "Scenario_Comparison.html").read_text(encoding="utf-8"))
    normal, all_leave = data["runs"]
    for run, folder in ((normal, "Output"), (all_leave, "Output/Scenarios/all leave")):
        history = pd.read_csv(tmp_path / folder / "UL_Policy_History.csv", keep_default_na=False)
        exits = history["Exit_Type"].tolist()
        assert (run["total_deaths"], run["total_lapses"]) == (exits.count("Death"), exits.count("Lapse"))
        assert run["total_guarantees_paid"] == pytest.approx(history["Guarantee_Paid"].sum(), abs=0.01)
        results = pd.read_csv(tmp_path / folder / "Results.csv", index_col=0)
        account = results["Company account"] - results["UL guarantee shortfall"]
        assert run["closing_company"] == pytest.approx(account.iloc[-1], abs=0.01)
    assert normal["total_deaths"] > 0 and normal["total_lapses"] > 0
    assert (all_leave["deaths"], all_leave["lapses"]) == ([None] + [0.0] * 10, [None, 0.0, 5.0] + [0.0] * 8)
    assert [year for year, paid in zip(data["years"], all_leave["guarantees_paid"]) if paid] == [2025]


def test_main_goes_on_when_the_assets_of_a_scenario_run_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    # Less than the 816,000 of assets, but more than what is left of them after the crash
    (tmp_path / FIXTURE_INPUT / "Liability_Cashflow.csv").write_text(
        "Liability_Date,Liability_Size\n29/04/2026,600000\n", encoding="utf-8"
    )
    _set_scenario(tmp_path, "all", "crash,29/04/2025,-0.95,-0.95,,\nboom,29/04/2025,0.5,0.5,,\n")
    crash_folder = tmp_path / "Output" / "Scenarios" / "crash"
    crash_folder.mkdir(parents=True)
    for name in ("Report.html", "Allocation_Bands.csv", "UL_Policy_History.csv", "My_Notes.txt"):
        (crash_folder / name).write_text("left over from an earlier run", encoding="utf-8")

    osem.main.main()

    # The report and the bands of the earlier run are gone; a file of the user stays
    assert sorted(_files(crash_folder)) == [
        "Manager_Decisions.csv", "My_Notes.txt", "New_Bonds.csv", "Results.csv", "Run.csv", "Scenario.csv",
    ]
    data = _report_data((tmp_path / "Output" / "Scenario_Comparison.html").read_text(encoding="utf-8"))
    normal, crash, boom = data["runs"]
    assert (crash["name"], crash["report"], crash["exhausted_year"]) == ("crash", None, 2026)
    assert crash["closing_assets"] is None and crash["lowest"]["value"] < 0 and crash["lowest"]["year"] == 2026
    assert len(crash["total"]) == 4
    assert len(data["years"]) == len(normal["total"]) == len(boom["total"]) == 11
    assert normal["exhausted_year"] is None and boom["closing_assets"] > normal["closing_assets"] > 0


def test_main_needs_a_scenario_to_run_all_of_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_scenario(tmp_path, "all", "")

    with pytest.raises(ValueError, match="scenario is 'all', but .*Scenarios.csv has no scenarios"):
        osem.main.main()


def test_main_does_not_ask_an_llm_in_every_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _set_scenario(tmp_path, "all", "crash,29/04/2026,-0.3,-0.3,,\n")
    _set_manager_mode(tmp_path, "llm")

    with pytest.raises(ValueError, match="scenario 'all' needs manager_mode 'rule' or 'replay'"):
        osem.main.main()


def _fixture_curves() -> Curves:
    # The yield curves of a fixture run, without any scenario
    _, curve, parameters, _ = import_SWEiopa(
        str(FIXTURE / "Input" / "Param_no_VA.csv"), str(FIXTURE / "Input" / "Curves_no_VA.csv"), "Slovenia"
    )
    curves = Curves(parameters["UFR"] / 100, 1e-10, 0.0001, date(2023, 4, 29), "Slovenia")
    curves.set_observed_term_structure(
        maturity_vec=np.asarray(curve.index, dtype=np.float64), yield_vec=np.asarray(curve, dtype=np.float64)
    )
    curves.calc_fwd_rates()
    curves.project_forward_rate(11)
    curves.calibrate_projected(11, 0.05, 0.5, 1000)
    return curves


def test_main_reprices_the_bonds_of_a_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    # One corporate bond that pays 8.125 every 28 January and 100 on 28/01/2033
    path = tmp_path / FIXTURE_INPUT / "Corporate_Bond_Portfolio.csv"
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    path.write_text("\n".join([lines[0], *(line for line in lines if line.startswith("FR0000471930"))]) + "\n", encoding="utf-8")
    mixes = [(20, 20, 40, 20)] * 9
    normal = _let_an_llm_decide(tmp_path, monkeypatch, mixes)
    osem.main.main()
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    _set_scenario(tmp_path, "rates", "rates,29/04/2026,,,0.01,0.02\nrates,29/04/2028,,,-0.03,-0.005\n")
    bad = _let_an_llm_decide(tmp_path, monkeypatch, mixes)

    osem.main.main()

    # The changes add up and stay until the end of the run
    yield_changes = [0.0, 0.0, 0.0, 0.01, 0.01, -0.02, -0.02, -0.02, -0.02, -0.02]  # From 2023 to 2032
    spread_changes = [0.0, 0.0, 0.0, 0.02, 0.02, 0.015, 0.015, 0.015, 0.015, 0.015]
    yields = [summary.risk_free_yield for summary in bad]
    usual_yields = [summary.risk_free_yield for summary in normal]
    assert np.subtract(yields, usual_yields) == pytest.approx(yield_changes[1:])

    # The price of the bond by hand, from the yields of the normal run
    curves = _fixture_curves()

    def price(year: int, spread: float) -> float:
        today = date(2023 + year, 4, 29)
        times = np.array([(date(paid, 1, 28) - today).days / 365.25 for paid in range(2024 + year, 2034)])
        flows = np.array([8.125] * (len(times) - 1) + [108.125])
        base = np.asarray(curves.retrieve_rates(year, times, "Yield", 0.0), dtype=np.float64)[:, 0]
        return float(np.sum(flows * (1 + base + yield_changes[year] + spread) ** -times))

    low, high = 0.0, 0.1  # The z-spread of the bond at the start, at which it costs 132.6311
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if price(0, middle) > 132.6311 else (low, middle)
    prices = [price(year, low + spread_changes[year]) for year in range(10)]
    returns = [(prices[year] + 8.125) / prices[year - 1] - 1 for year in range(1, 10)]
    assert _returns(bad, AssetClass.CORPORATE_BOND) == pytest.approx(returns, abs=1e-7)
    assert returns[2] < 0 < _returns(normal, AssetClass.CORPORATE_BOND)[2]
    # Government bonds have the change of the yields only, and equities and indices none of the two
    government, usual_government = (_returns(run, AssetClass.GOVERNMENT_BOND) for run in (bad, normal))
    assert government[:2] == pytest.approx(usual_government[:2])
    assert government[2] < usual_government[2] and government[4] > usual_government[4]
    for asset_class in (AssetClass.EQUITY, AssetClass.TOTAL_RETURN_INDEX):
        assert _returns(bad, asset_class) == pytest.approx(_returns(normal, asset_class))
    data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))
    assert data["scenario"] == (
        "rates: 2026 interest rates +1 point, corporate spreads +2 points; "
        "2028 interest rates \u22123 points, corporate spreads \u22120.5 points"
    )
    assert all(check["passed"] for check in data["checks"])


def test_main_issues_new_bonds_at_the_rates_of_a_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    _write_bands(tmp_path, ["Asset_Class,Corporate_Bond,0.20,0.40", "Asset_Class,Government_Bond,0.30,0.60"])
    sectors = ("Consumer Goods", "Financials", "Health Care", "Telecommunications")
    _write_new_bonds(
        tmp_path, [f"Corporate_Bond,{sector},3,1" for sector in sectors], ["Government_Bond,Generic,3,1"]
    )
    new_bonds: dict[str, pd.DataFrame] = {}
    for scenario in ("none", "rates"):
        _set_scenario(tmp_path, scenario, "rates,29/04/2026,,,0.01,0.02\n")
        osem.main.main()
        new_bonds[scenario] = pd.read_csv(tmp_path / "Output" / "New_Bonds.csv", index_col="Asset_ID")
    usual, changed = new_bonds["none"], new_bonds["rates"]
    starting_spreads = dict(zip(usual["Sector"].tolist(), usual["Z_Spread"].tolist()))

    curves = _fixture_curves()
    issue_dates = pd.to_datetime(changed["Issue_Date"]).dt.date.tolist()
    years = [issue_date.year - 2023 for issue_date in issue_dates]
    assert min(years) < 3 < max(years)
    for year, asset_type, sector, spread, coupon in zip(
        years, changed["Asset_Type"], changed["Sector"], changed["Z_Spread"], changed["Coupon_Rate"]
    ):
        in_scenario = year >= 3
        corporate = asset_type == "Corporate_Bond"
        assert spread == pytest.approx(starting_spreads[sector] + (0.02 if in_scenario and corporate else 0.0))
        # The coupon at which three yearly payments and the notional are worth 100
        issue_date = date(2023 + year, 4, 29)
        times = np.array([(date(issue_date.year + paid, 4, 29) - issue_date).days / 365.25 for paid in (1, 2, 3)])
        base = np.asarray(curves.retrieve_rates(year, times, "Yield", 0.0), dtype=np.float64)[:, 0]
        discount = (1 + base + (0.01 if in_scenario else 0.0) + spread) ** -times
        assert coupon == pytest.approx((1 - discount[-1]) / discount.sum())


# The rows of a policy history that say who left, when and how
EXIT_COLUMNS = ["Date", "Policy_ID", "Exit_Type"]


def _exits(tmp_path: Path) -> pd.DataFrame:
    history = pd.read_csv(tmp_path / "Output" / "UL_Policy_History.csv", keep_default_na=False)
    return history.loc[history["Exit_Type"] != "", EXIT_COLUMNS].reset_index(drop=True)


def test_main_lets_more_customers_leave_or_die_in_a_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    # 200 policies are sold every year, enough to see how many leave
    new_business = tmp_path / FIXTURE_INPUT / "Unit_Linked_New_Business.csv"
    new_business.write_text(new_business.read_text(encoding="utf-8-sig") + "40,0,0,0,10\n" * 200, encoding="utf-8")
    rows = (
        "run,29/04/2028,,,,,0.47,\nrun,29/04/2029,,,,,-0.47,\n"
        "nobody dies,29/04/2024,,,,,,-1\n"
        "nobody dies or leaves,29/04/2024,,,,,-0.03,-1\n"
        "back at once,29/04/2028,-0.1,,,,0,0\n"
    )
    exits: dict[str, pd.DataFrame] = {}
    results: dict[str, pd.DataFrame] = {}
    for scenario in ("none", "run", "nobody dies", "nobody dies or leaves", "back at once"):
        _set_scenario(tmp_path, scenario, rows)
        osem.main.main()
        exits[scenario] = _exits(tmp_path)
        results[scenario] = pd.read_csv(tmp_path / "Output" / "Results.csv", index_col=0)
        if scenario == "run":
            data = _report_data((tmp_path / "Output" / "Report.html").read_text(encoding="utf-8"))

    # Half of about 1,000 policies, sold early and late, leave in the year of the run
    usual, stressed = results["none"], results["run"]
    in_force = stressed.loc["2027-04-29", "UL policies in force"]
    assert stressed.loc["2028-04-29", "UL lapses"] == pytest.approx(0.5 * in_force, rel=0.15)
    assert usual.loc["2028-04-29", "UL lapses"] < 0.06 * in_force
    assert data["scenario"] == "run: 2028 lapses +47 points; 2029 lapses \u221247 points"
    assert all(check["passed"] for check in data["checks"])
    # Before that year nothing is different
    pd.testing.assert_frame_equal(stressed.loc[:"2027-04-29"], usual.loc[:"2027-04-29"])
    # Everybody who left in another year than usual left in the year of the run, or did not leave later any more
    merged = exits["none"].merge(exits["run"], on="Policy_ID", how="outer", suffixes=("", "_run")).fillna("")
    changed = merged[(merged["Date"] != merged["Date_run"]) | (merged["Exit_Type"] != merged["Exit_Type_run"])]
    assert set(changed["Date_run"]) == {"2028-04-29"} and set(changed["Exit_Type_run"]) == {"Lapse"}

    assert results["nobody dies"]["UL deaths"].sum() == 0 < results["nobody dies"]["UL lapses"].sum()
    assert exits["nobody dies or leaves"].empty
    # Only the prices of this scenario change something
    pd.testing.assert_frame_equal(exits["back at once"], exits["none"])


def test_main_checks_the_lapse_rate_of_every_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "unit_linked")
    _set_scenario(tmp_path, "none", "run,29/04/2026,,,,,0.9,\nrun,29/04/2028,,,,,0.08,\n")

    with pytest.raises(ValueError, match=r"The scenario run in .*Scenarios.csv brings the lapse rate to 1.01 on 29/04/2028: the Lapse_Rate of 0.03"):
        osem.main.main()
    assert not list((tmp_path / "Output").iterdir())

    _set_scenario(tmp_path, "none", "loyal,29/04/2026,,,,,-0.05,\n")
    with pytest.raises(ValueError, match="brings the lapse rate to -0.02 on 29/04/2026"):
        osem.main.main()


def test_main_needs_policies_for_a_scenario_with_lapses_or_deaths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_up_run(tmp_path, monkeypatch, "cashflow")
    rows = "crash,29/04/2026,-0.1,-0.1,,,0,\nrun,29/04/2026,,,,,0.3,0.1\n"
    for scenario in ("run", "all"):
        _set_scenario(tmp_path, scenario, rows)
        with pytest.raises(ValueError, match="The scenario run in .* has a Lapse_Stress and a Mortality_Stress, but with liability_mode 'cashflow'"):
            osem.main.main()
    assert not list((tmp_path / "Output").iterdir())

    # Another scenario of the same file can still be run
    _set_scenario(tmp_path, "crash", rows)
    osem.main.main()
    assert (tmp_path / "Output" / "Results.csv").exists()
