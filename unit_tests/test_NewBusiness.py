import os
import random
from datetime import date
from pathlib import Path

import pytest
from dateutil.relativedelta import relativedelta

from osem.ImportData import get_cashflow_new_business, get_configuration, get_unit_linked_new_business
from osem.LiabilityClasses import NewBusinessCashFlow
from osem.MainLoop import PolicyTables, add_new_policies, new_business_rng
from osem.UnitLinkedClasses import (
    NewBusinessPolicy,
    UnitLinkedFund,
    UnitLinkedPolicy,
    UnitLinkedPortfolio,
    create_new_policies,
    new_business_premium,
)

HEADER = "Age,Is_Female,Is_Guaranteed,Premium,MV\n"
CASHFLOW_HEADER = "Premium,Payment\n"
JOINING_DATE = date(2027, 9, 30)
PROFILE = [
    NewBusinessPolicy(age=40, is_female=False, is_guaranteed=False, premium=50.0, mv=5000.0),
    NewBusinessPolicy(age=60, is_female=True, is_guaranteed=True, premium=0.0, mv=2500.0),
]


def _file(tmp_path: Path, text: str, name: str = "Unit_Linked_New_Business.csv") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _cashflow_file(tmp_path: Path, text: str) -> str:
    return _file(tmp_path, text, "Cashflow_New_Business.csv")


def _fund(entry_fee: float) -> UnitLinkedFund:
    return UnitLinkedFund(
        fund_id=1, lapse_rate=0.04, admin_fee=0.01, entry_fee=entry_fee, premium_growth=0.02,
        guaranteed_rate=0.0, guarantee_on_death=True, guarantee_on_lapse=True,
    )


@pytest.mark.parametrize("ini", ["ALM.ini", "unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_every_configuration_names_both_new_business_files(ini: str) -> None:
    conf = get_configuration(os.path.join(os.getcwd(), ini), os)

    assert Path(conf.input_unit_linked_new_business).name == "Unit_Linked_New_Business.csv"
    assert Path(conf.input_cashflow_new_business).name == "Cashflow_New_Business.csv"
    # Loading raises if a file is missing or not valid. What the live files hold is not checked,
    # so that they can be changed without touching the tests
    get_unit_linked_new_business(conf.input_unit_linked_new_business)
    get_cashflow_new_business(conf.input_cashflow_new_business)


@pytest.mark.parametrize("ini", ["unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_fixture_and_notebook_files_hold_only_a_header(ini: str) -> None:
    # So the test and notebook runs have no new business, unless a test writes its own rows
    conf = get_configuration(os.path.join(os.getcwd(), ini), os)

    assert get_unit_linked_new_business(conf.input_unit_linked_new_business) == []
    assert Path(conf.input_cashflow_new_business).read_text(encoding="utf-8") == CASHFLOW_HEADER


def test_get_unit_linked_new_business(tmp_path: Path) -> None:
    assert get_unit_linked_new_business(_file(tmp_path, HEADER + "40,0,0,50,5000\n60,1,1,0,2500\n")) == PROFILE


@pytest.mark.parametrize("row, message", [
    ("40.5,0,0,50,5000", "40.5"),
    (",0,0,50,5000", "invalid literal"),
    ("-1,0,0,50,5000", "Age must be between 0 and 120"),
    ("121,0,0,50,5000", "Age must be between 0 and 120"),
    ("40,2,0,50,5000", "Is_Female must be 0 or 1"),
    ("40,,0,50,5000", "Is_Female must be 0 or 1"),
    ("40,0,0,-1,5000", "Premium must be 0 or more"),
    ("40,0,0,nan,5000", "Premium must be 0 or more"),
    ("40,0,0,50,-1", "MV must be 0 or more"),
    ("40,0,0,50,inf", "MV must be 0 or more"),
    ("40,0,0,50,abc", "abc"),
    ("40,0,0,50", "NoneType"),
    ("40,0,0,0,0", "cannot both be 0"),
    ("40,0,2,50,5000", "Is_Guaranteed must be 0 or 1, not '2'"),
    ("40,0,,50,5000", "Is_Guaranteed must be 0 or 1, not ''"),
])
def test_bad_row_is_rejected_with_its_number_and_file(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        get_unit_linked_new_business(_file(tmp_path, HEADER + "40,0,0,50,5000\n" + row + "\n"))
    assert "Row 2" in str(error.value) and "Unit_Linked_New_Business.csv" in str(error.value)


@pytest.mark.parametrize("column", ["Age", "Is_Female", "Is_Guaranteed", "Premium", "MV"])
def test_missing_column_is_rejected(tmp_path: Path, column: str) -> None:
    header = ",".join(name for name in HEADER.strip().split(",") if name != column)

    with pytest.raises(ValueError, match=f"has no {column} column"):
        get_unit_linked_new_business(_file(tmp_path, header + "\n"))


def test_get_cashflow_new_business(tmp_path: Path) -> None:
    new_business = get_cashflow_new_business(_cashflow_file(tmp_path, CASHFLOW_HEADER + "1000000,400000.5\n"))

    assert new_business == NewBusinessCashFlow(premium=1000000.0, payment=400000.5)


@pytest.mark.parametrize("row", ["", "0,0\n"])
def test_cashflow_new_business_is_off_without_a_row_or_with_two_zeros(tmp_path: Path, row: str) -> None:
    new_business = get_cashflow_new_business(_cashflow_file(tmp_path, CASHFLOW_HEADER + row))

    assert new_business == NewBusinessCashFlow(premium=0.0, payment=0.0)


@pytest.mark.parametrize("rows, message", [
    ("-1,0", "Premium must be 0 or more"),
    ("nan,0", "Premium must be 0 or more"),
    ("0,-1", "Payment must be 0 or more"),
    ("0,inf", "Payment must be 0 or more"),
    ("abc,0", "abc"),
    (",0", "could not convert string to float"),
    ("0", "NoneType"),
    ("5,0\n5,0", "more than one row"),
])
def test_bad_cashflow_new_business_is_rejected_with_its_file(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        get_cashflow_new_business(_cashflow_file(tmp_path, CASHFLOW_HEADER + rows + "\n"))
    assert "Cashflow_New_Business.csv" in str(error.value)


@pytest.mark.parametrize("header, column", [("Payment", "Premium"), ("Premium", "Payment")])
def test_missing_cashflow_column_is_rejected(tmp_path: Path, header: str, column: str) -> None:
    with pytest.raises(ValueError, match=f"has no {column} column"):
        get_cashflow_new_business(_cashflow_file(tmp_path, header + "\n0\n"))


def test_create_new_policies() -> None:
    policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=501)

    assert policies == [
        UnitLinkedPolicy(501, date(1987, 3, 30), False, False, 50.0, 5000.0, 0.0),
        # Its guarantee opens at the market value
        UnitLinkedPolicy(502, date(1967, 3, 30), True, True, 0.0, 2500.0, 2500.0),
    ]


def test_empty_profile_creates_no_policies() -> None:
    assert create_new_policies([], JOINING_DATE, first_policy_id=1) == []
    assert new_business_premium([], _fund(0.03)) == (0.0, 0.0)


def test_age_is_right_on_joining_and_on_every_anniversary() -> None:
    for joining_year in range(2027, 2057):
        joining_date = date(joining_year, 9, 30)
        profile = [NewBusinessPolicy(age, False, False, 50.0, 5000.0) for age in range(0, 121)]
        for row, policy in zip(profile, create_new_policies(profile, joining_date, first_policy_id=1)):
            for years in (0, 1, 2, 3, 4, 30):
                assert policy.age_at(joining_date + relativedelta(years=years)) == row.age + years


def test_initial_premium_covers_the_opening_value_and_the_entry_fee() -> None:
    policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=1)

    initial_premium, entry_fee = new_business_premium(policies, _fund(0.03))

    assert entry_fee == pytest.approx(0.03 * initial_premium)
    assert initial_premium - entry_fee == pytest.approx(7500.0)


def test_policies_without_an_opening_value_pay_no_initial_premium() -> None:
    policies = create_new_policies([NewBusinessPolicy(40, False, False, 50.0, 0.0)], JOINING_DATE, first_policy_id=1)

    assert new_business_premium(policies, _fund(1.0)) == (0.0, 0.0)


def test_opening_value_needs_an_entry_fee_below_100_percent() -> None:
    policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=1)

    with pytest.raises(ValueError, match="entry fee is 100%"):
        new_business_premium(policies, _fund(1.0))


def _tables(policies: list[UnitLinkedPolicy], as_of: date) -> PolicyTables:
    mv, gv, premium = UnitLinkedPortfolio({p.policy_id: p for p in policies}).init_policy_state_to_dataframe(as_of)
    return PolicyTables(mv=mv, gv=gv, premium=premium)


def test_add_new_policies_puts_them_below_the_policies_in_force() -> None:
    before = date(2026, 9, 30)
    old = UnitLinkedPolicy(7, date(1970, 1, 1), True, True, 100.0, 1000.0, 900.0)
    tables = _tables([old], before)
    for table in (tables.mv, tables.gv, tables.premium):
        table[JOINING_DATE] = table[before]
    new_policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=8)

    added, policies = add_new_policies(JOINING_DATE, tables, {7: old}, new_policies)

    assert list(policies) == [7, 8, 9]
    for table in (added.mv, added.gv, added.premium):
        assert table.index.tolist() == [7, 8, 9]
        assert table.columns.tolist() == [before, JOINING_DATE]
    # Worth nothing before they joined
    assert added.mv[before].tolist() == [1000.0, 0.0, 0.0]
    assert added.mv[JOINING_DATE].tolist() == [1000.0, 5000.0, 2500.0]
    assert added.gv[JOINING_DATE].tolist() == [900.0, 0.0, 2500.0]
    assert added.premium[JOINING_DATE].tolist() == [100.0, 50.0, 0.0]
    # The caller's own tables are left as they were
    assert tables.mv.index.tolist() == [7]


def test_add_new_policies_without_new_policies_changes_nothing() -> None:
    tables = _tables([], JOINING_DATE)
    policies: dict[int, UnitLinkedPolicy] = {}

    added, all_policies = add_new_policies(JOINING_DATE, tables, policies, [])

    assert added is tables
    assert all_policies is policies


def test_add_new_policies_rejects_an_id_that_was_used_before() -> None:
    first, second = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=1)

    # Policy 1 has left the tables, but its id still belongs to it in the policy history
    with pytest.raises(ValueError, match="already in use: 1"):
        add_new_policies(JOINING_DATE, _tables([], JOINING_DATE), {1: first}, [first])
    with pytest.raises(ValueError, match="already in use: 2"):
        add_new_policies(JOINING_DATE, _tables([], JOINING_DATE), {}, [second, second])


def test_new_business_draws_are_their_own_and_repeatable() -> None:
    draw = new_business_rng(42, 3).random()

    assert new_business_rng(42, 3).random() == draw
    assert new_business_rng(42, 4).random() != draw
    assert new_business_rng(43, 3).random() != draw
    # The opening policies draw from random_seed + proj_period
    assert random.Random(42 + 3).random() != draw
