import os
from datetime import date
from pathlib import Path

import pytest
from dateutil.relativedelta import relativedelta

from osem.ImportData import get_configuration, get_unit_linked_new_business
from osem.UnitLinkedClasses import (
    NewBusinessPolicy,
    UnitLinkedFund,
    UnitLinkedPolicy,
    create_new_policies,
    new_business_premium,
)

HEADER = "Age,Is_Female,Premium,MV\n"
JOINING_DATE = date(2027, 9, 30)
PROFILE = [
    NewBusinessPolicy(age=40, is_female=False, premium=50.0, mv=5000.0),
    NewBusinessPolicy(age=60, is_female=True, premium=0.0, mv=2500.0),
]


def _file(tmp_path: Path, text: str) -> str:
    path = tmp_path / "Unit_Linked_New_Business.csv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _fund(entry_fee: float) -> UnitLinkedFund:
    return UnitLinkedFund(fund_id=1, lapse_rate=0.04, admin_fee=0.01, entry_fee=entry_fee, premium_growth=0.02)


def test_every_configuration_names_the_new_business_file() -> None:
    for ini in ("ALM.ini", "unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"):
        conf = get_configuration(os.path.join(os.getcwd(), ini), os)
        assert Path(conf.input_unit_linked_new_business).name == "Unit_Linked_New_Business.csv"
        assert Path(conf.input_unit_linked_new_business).exists()


def test_live_file_sells_100_policies_a_year() -> None:
    conf = get_configuration(os.path.join(os.getcwd(), "ALM.ini"), os)

    assert len(get_unit_linked_new_business(conf.input_unit_linked_new_business)) == 100


@pytest.mark.parametrize("ini", ["unit_tests/fixed_settings/ALM.ini", "notebooks/data/notebooks.ini"])
def test_fixture_and_notebook_files_hold_only_a_header(ini: str) -> None:
    # So the test and notebook runs sell no new policies, unless a test writes its own rows
    conf = get_configuration(os.path.join(os.getcwd(), ini), os)

    assert get_unit_linked_new_business(conf.input_unit_linked_new_business) == []


def test_get_unit_linked_new_business(tmp_path: Path) -> None:
    assert get_unit_linked_new_business(_file(tmp_path, HEADER + "40,0,50,5000\n60,1,0,2500\n")) == PROFILE


@pytest.mark.parametrize("row, message", [
    ("40.5,0,50,5000", "40.5"),
    (",0,50,5000", "invalid literal"),
    ("-1,0,50,5000", "Age must be between 0 and 120"),
    ("121,0,50,5000", "Age must be between 0 and 120"),
    ("40,2,50,5000", "Is_Female must be 0 or 1"),
    ("40,,50,5000", "Is_Female must be 0 or 1"),
    ("40,0,-1,5000", "Premium must be 0 or more"),
    ("40,0,nan,5000", "Premium must be 0 or more"),
    ("40,0,50,-1", "MV must be 0 or more"),
    ("40,0,50,inf", "MV must be 0 or more"),
    ("40,0,50,abc", "abc"),
    ("40,0,50", "NoneType"),
    ("40,0,0,0", "cannot both be 0"),
])
def test_bad_row_is_rejected_with_its_number_and_file(tmp_path: Path, row: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        get_unit_linked_new_business(_file(tmp_path, HEADER + "40,0,50,5000\n" + row + "\n"))
    assert "Row 2" in str(error.value) and "Unit_Linked_New_Business.csv" in str(error.value)


@pytest.mark.parametrize("column", ["Age", "Is_Female", "Premium", "MV"])
def test_missing_column_is_rejected(tmp_path: Path, column: str) -> None:
    header = ",".join(name for name in HEADER.strip().split(",") if name != column)

    with pytest.raises(ValueError, match=f"has no {column} column"):
        get_unit_linked_new_business(_file(tmp_path, header + "\n"))


def test_create_new_policies() -> None:
    policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=501)

    assert policies == [
        UnitLinkedPolicy(501, date(1987, 3, 30), False, False, 50.0, 5000.0, 0.0),
        UnitLinkedPolicy(502, date(1967, 3, 30), True, False, 0.0, 2500.0, 0.0),
    ]


def test_empty_profile_creates_no_policies() -> None:
    assert create_new_policies([], JOINING_DATE, first_policy_id=1) == []
    assert new_business_premium([], _fund(0.03)) == (0.0, 0.0)


def test_age_is_right_on_joining_and_on_every_anniversary() -> None:
    for joining_year in range(2027, 2057):
        joining_date = date(joining_year, 9, 30)
        profile = [NewBusinessPolicy(age, False, 50.0, 5000.0) for age in range(0, 121)]
        for row, policy in zip(profile, create_new_policies(profile, joining_date, first_policy_id=1)):
            for years in (0, 1, 2, 3, 4, 30):
                assert policy.age_at(joining_date + relativedelta(years=years)) == row.age + years


def test_initial_premium_covers_the_opening_value_and_the_entry_fee() -> None:
    policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=1)

    initial_premium, entry_fee = new_business_premium(policies, _fund(0.03))

    assert entry_fee == pytest.approx(0.03 * initial_premium)
    assert initial_premium - entry_fee == pytest.approx(7500.0)


def test_policies_without_an_opening_value_pay_no_initial_premium() -> None:
    policies = create_new_policies([NewBusinessPolicy(40, False, 50.0, 0.0)], JOINING_DATE, first_policy_id=1)

    assert new_business_premium(policies, _fund(1.0)) == (0.0, 0.0)


def test_opening_value_needs_an_entry_fee_below_100_percent() -> None:
    policies = create_new_policies(PROFILE, JOINING_DATE, first_policy_id=1)

    with pytest.raises(ValueError, match="entry fee is 100%"):
        new_business_premium(policies, _fund(1.0))
