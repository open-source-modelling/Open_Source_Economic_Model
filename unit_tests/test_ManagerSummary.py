"""
Tests for what the investment manager that an LLM plays is told: its settings and character, the
summary of the fund, and the returns in it. The call to the LLM is in test_LLMManager.py.
"""
import os
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest

from osem.AllocationClasses import AllocationBand, AssetClass
from osem.ImportData import get_configuration, get_manager_settings
from osem.MainLoop import Holdings, asset_class_returns, portfolio_total_return
from osem.ManagerClass import AssetMix, AssetReturns, ManagerDecision, ManagerSettings, ManagerSummary

SETTINGS_HEADER = "Model,Past_Years,Past_Decisions\n"


# ---------- the settings and the character ----------

def _settings(tmp_path: Path, rows: str, character: str = "You are careful.", header: str = SETTINGS_HEADER) -> ManagerSettings:
    settings_file, character_file = tmp_path / "Manager.csv", tmp_path / "Manager_Character.txt"
    settings_file.write_text(header + rows, encoding="utf-8")
    character_file.write_text(character, encoding="utf-8-sig")  # As Notepad can save it
    return get_manager_settings(str(settings_file), str(character_file))


def test_get_manager_settings(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "claude-opus-5-6,5,0\n", "\nYou are careful.\nYou like \u010dokolada.\n\n")

    assert settings == ManagerSettings("claude-opus-5-6", 5, 0, "You are careful.\nYou like \u010dokolada.")


@pytest.mark.parametrize("ini", ["unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_fixture_and_notebook_files_can_be_read(ini: str) -> None:
    conf = get_configuration(os.path.join(os.getcwd(), ini), os)

    assert get_manager_settings(conf.input_manager_settings, conf.input_manager_character).model.startswith("claude-")


@pytest.mark.parametrize("rows, message", [
    ("", "exactly one row, not 0"),
    ("claude-opus-5-6,5,3\nclaude-opus-5-6,5,3\n", "exactly one row, not 2"),
    (" ,5,3\n", "model cannot be empty"),
    ("claude-opus-5-6,-1,3\n", "past years .* cannot be negative: -1"),
    ("claude-opus-5-6,5,-1\n", "past decisions .* cannot be negative: -1"),
    ("claude-opus-5-6,five,3\n", "five"),
    ("claude-opus-5-6,5\n", "Past_Decisions is empty"),
])
def test_bad_settings_are_rejected_with_the_name_of_the_file(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        _settings(tmp_path, rows)
    assert "Manager.csv" in str(error.value)


@pytest.mark.parametrize("column", SETTINGS_HEADER.strip().split(","))
def test_missing_column_is_rejected(tmp_path: Path, column: str) -> None:
    header = ",".join(name for name in SETTINGS_HEADER.strip().split(",") if name != column) + "\n"

    with pytest.raises(ValueError, match=f"has no {column} column"):
        _settings(tmp_path, "", header=header)


def test_an_empty_character_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Manager_Character.txt is empty"):
        _settings(tmp_path, "claude-opus-5-6,5,3\n", " \n")


# ---------- the summary ----------

def _mix(*weights: float) -> AssetMix:
    return dict(zip(AssetClass, weights))


def _returns(*returns: Optional[float]) -> AssetReturns:
    return dict(zip(AssetClass, returns))


ALLOWED, NOT_ALLOWED = _mix(0.2, 0.15, 0.58, 0.07), _mix(0.35, 0.15, 0.45, 0.05)
SUMMARY = ManagerSummary(
    summary_date=date(2031, 9, 30),
    assets=182.34e6,
    liability_name="Value of the policies",
    liability_value=816000.4,
    cash_invested=7.7e6,
    risk_free_yield=0.0372,
    new_bond_spread=0.0048,
    weights=_mix(0.274, 0.088, 0.527, 0.111),
    limits={
        asset_class: AllocationBand(asset_class, lowest, highest)
        for asset_class, lowest, highest in zip(AssetClass, (0.05, 0.1, 0.4, 0.001), (0.25, 0.3, 0.75, 0.1))
    },
    returns={
        date(2029, 9, 30): _returns(0.086, 0.037, 0.033, 0.05),
        date(2030, 9, 30): _returns(-0.186, 0.02, 0.041, None),
        date(2031, 9, 30): _returns(0.086, 0.037, 0.033, 0.061),
    },
    decisions=[
        (ManagerDecision(date(2029, 9, 30), ALLOWED, "I wait."), ALLOWED),
        (ManagerDecision(date(2030, 9, 30), NOT_ALLOWED, "I buy."), _mix(0.25, 0.1833, 0.4833, 0.0834)),
    ],
)


def test_the_manager_reads_the_summary_as_text() -> None:
    assert SUMMARY.to_text(past_years=5, past_decisions=3) == """\
Date: 30 September 2031
Assets: 182.3 million
Value of the policies: 816,000
Cash invested this year: 7.7 million
10-year risk-free yield: 3.72%
Spread of new corporate bonds: 0.48%

                  Weight now     Lowest    Highest  Return this year
Equities               27.4%       5.0%      25.0%              8.6%
Corporate bonds         8.8%      10.0%      30.0%              3.7%
Government bonds       52.7%      40.0%      75.0%              3.3%
Indices                11.1%       0.1%      10.0%              6.1%

Returns of earlier years, by the date on which the year ended
                    Equities  Corporate bonds  Government bonds    Indices
30 September 2029       8.6%             3.7%              3.3%       5.0%
30 September 2030     -18.6%             2.0%              4.1%  none held

Your last decisions
30 September 2029: equities 20.0%, corporate bonds 15.0%, government bonds 58.0%, indices 7.0%. Reason: I wait.
30 September 2030: equities 35.0%, corporate bonds 15.0%, government bonds 45.0%, indices 5.0%. Reason: I buy.
These weights were not allowed. The fund used equities 25.0%, corporate bonds 18.3%, government bonds 48.3%, indices 8.3%."""


def test_the_summary_shows_the_last_years_and_decisions_that_were_asked_for() -> None:
    text = SUMMARY.to_text(past_years=1, past_decisions=1)

    assert "30 September 2030  " in text and "30 September 2030: " in text
    assert "30 September 2029" not in text

    # Nothing of the past but the year that just ended
    text = SUMMARY.to_text(past_years=0, past_decisions=0)

    assert text.endswith("Indices                11.1%       0.1%      10.0%              6.1%")


def test_the_summary_of_the_first_year_has_no_past() -> None:
    this_year = SUMMARY.summary_date
    first = replace(SUMMARY, returns={this_year: SUMMARY.returns[this_year]}, decisions=[])

    assert first.to_text(past_years=5, past_decisions=3) == SUMMARY.to_text(past_years=0, past_decisions=0)


def test_the_summary_says_when_assets_were_sold_and_when_no_bonds_are_issued() -> None:
    text = replace(SUMMARY, cash_invested=-2.3e6, new_bond_spread=None).to_text(5, 3)

    assert "Assets sold to make payments this year: 2.3 million" in text
    assert "Cash invested" not in text and "Spread" not in text


# ---------- the return of every asset class ----------

START, END = date(2026, 9, 30), date(2027, 9, 30)


def _holdings(units: dict[str, float], start_prices: list[float], end_prices: list[float]) -> Holdings:
    held = pd.Series(units, dtype=float)
    return Holdings(
        price=pd.DataFrame({START: start_prices, END: end_prices}, index=held.index, dtype=float),
        units=pd.DataFrame({START: held, END: held}),
    )


def test_return_of_every_asset_class_counts_prices_and_income() -> None:
    equities = _holdings({"SHARE": 10.0, "OTHER SHARE": 5.0}, [100.0, 40.0], [108.0, 36.0])
    bonds = _holdings({"CORPORATE": 20.0, "GOVERNMENT": 30.0, "MATURED": 10.0}, [95.0, 90.0, 99.0], [96.0, 91.0, 0.0])
    indices = _holdings({"INDEX": 0.0}, [50.0], [60.0])  # Not held
    bond_ids = ["CORPORATE", "GOVERNMENT", "MATURED"]
    # The flows of one unit. Those after the end of the year have not been paid yet
    dividends = pd.DataFrame({date(2027, 5, 1): [2.0, 0.0], date(2028, 5, 1): [2.0, 0.0]}, index=["SHARE", "OTHER SHARE"])
    coupons = pd.DataFrame({date(2027, 3, 1): [3.0, 1.0, 2.0], END: [0.0, 1.0, 0.0], date(2028, 3, 1): [3.0, 1.0, 0.0]}, index=bond_ids)
    notionals = pd.DataFrame({date(2027, 3, 1): [0.0, 0.0, 100.0], date(2030, 3, 1): [100.0, 100.0, 0.0]}, index=bond_ids)
    asset_classes = [equities, bonds, indices]
    position_asset_classes = {
        "SHARE": AssetClass.EQUITY, "OTHER SHARE": AssetClass.EQUITY, "CORPORATE": AssetClass.CORPORATE_BOND,
        "GOVERNMENT": AssetClass.GOVERNMENT_BOND, "MATURED": AssetClass.GOVERNMENT_BOND, "INDEX": AssetClass.TOTAL_RETURN_INDEX,
    }

    returns = asset_class_returns(asset_classes, [[dividends], [coupons, notionals], []], position_asset_classes, START, END)

    assert returns == {
        AssetClass.EQUITY: pytest.approx((10 * 108 + 5 * 36 + 10 * 2) / 1200 - 1),
        AssetClass.CORPORATE_BOND: pytest.approx((20 * 96 + 20 * 3) / 1900 - 1),
        # Two coupons, and the bond that was repaid is not a loss
        AssetClass.GOVERNMENT_BOND: pytest.approx((30 * 91 + 30 * 2 + 10 * 102) / 3690 - 1),
        AssetClass.TOTAL_RETURN_INDEX: None,
    }
    # Weighted by the values at the start, they give the return of the whole portfolio
    income = 10 * 2 + 20 * 3 + 30 * 2 + 10 * 102
    total = portfolio_total_return(1200 + 1900 + 3690, 10 * 108 + 5 * 36 + 20 * 96 + 30 * 91, income)
    values = {AssetClass.EQUITY: 1200, AssetClass.CORPORATE_BOND: 1900, AssetClass.GOVERNMENT_BOND: 3690}
    assert sum(value * (returns[asset_class] or 0.0) for asset_class, value in values.items()) / 6790 == pytest.approx(total)
