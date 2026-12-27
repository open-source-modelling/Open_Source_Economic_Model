import os

from pathlib import Path

import pytest

from osem.ImportData import (
    get_configuration,
    get_settings,
    get_unit_linked_policies,
    get_unit_linked_fund,
    get_society,
)


def test_get_unit_linked_policies() -> None:
    base = os.getcwd()
    conf = get_configuration(os.path.join(base, "unit_tests", "fixed_settings", "ALM.ini"), os)
    policies = list(get_unit_linked_policies(conf.input_unit_linked_policies))
    assert len(policies) == 5
    assert policies[0].policy_id == 1001
    assert policies[1].is_guaranteed is True


def test_repeated_policy_id_raises(tmp_path: Path) -> None:
    path = tmp_path / "policies.csv"
    path.write_text(
        "Policy_ID,Birth_Date,Is_Female,Is_Guaranteed,Premium,MV,GV\n"
        "1001,01/01/1980,1,0,10,100,0\n"
        "01001,02/02/1975,0,1,20,200,150\n"
    )
    with pytest.raises(ValueError, match="1001"):
        list(get_unit_linked_policies(str(path)))


def test_get_unit_linked_fund() -> None:
    base = os.getcwd()
    conf = get_configuration(os.path.join(base, "unit_tests", "fixed_settings", "ALM.ini"), os)
    fund = get_unit_linked_fund(conf.input_unit_linked_fund)
    assert fund.fund_id == 1
    assert fund.lapse_rate == 0.03
    assert fund.entry_fee == 0.02
    assert fund.guaranteed_rate == 0.02


FUND_HEADER = "Fund_ID,Lapse_Rate,Admin_Fee,Entry_Fee,Premium_Growth,Guaranteed_Rate,Guarantee_On_Death,Guarantee_On_Lapse"


@pytest.mark.parametrize("header, row, message", [
    (
        "Fund_ID,Lapse_Rate,Admin_Fee,Entry_Fee,Premium_Growth", "1,0.04,0.01,0.03,0.02",
        "has no Guaranteed_Rate, Guarantee_On_Death, Guarantee_On_Lapse column",
    ),
    (FUND_HEADER, "1,0.04,0.01,0.03,0.02,,1,1", "Guaranteed_Rate is empty"),
    (FUND_HEADER, "1,0.04,0.01,0.03,0.02,2%,1,1", "Guaranteed_Rate must be a number"),
    (FUND_HEADER, "1,0.04,0.01,0.03,0.02,-0.01,1,1", "Guaranteed rate"),
    (FUND_HEADER, "1,0.04,0.01,0.03,0.02,0.02", "Guarantee_On_Death must be 0 or 1, not ''"),
    (FUND_HEADER, "1,0.04,0.01,0.03,0.02,0.02,yes,1", "Guarantee_On_Death must be 0 or 1, not 'yes'"),
    (FUND_HEADER, "1,0.04,0.01,0.03,0.02,0.02,1,", "Guarantee_On_Lapse must be 0 or 1, not ''"),
])
def test_fund_with_a_wrong_guarantee_raises(tmp_path: Path, header: str, row: str, message: str) -> None:
    path = tmp_path / "Fund.csv"
    path.write_text(f"{header}\n{row}\n")
    with pytest.raises(ValueError, match=f"Fund.csv.*{message}"):
        get_unit_linked_fund(str(path))


def test_fund_reads_which_events_the_guarantee_covers(tmp_path: Path) -> None:
    path = tmp_path / "Fund.csv"
    path.write_text(f"{FUND_HEADER}\n1,0.04,0.01,0.03,0.02,0.02,1,0\n")
    fund = get_unit_linked_fund(str(path))
    assert fund.guarantee_on_death is True
    assert fund.guarantee_on_lapse is False


def test_guaranteed_value_without_a_guarantee_raises(tmp_path: Path) -> None:
    path = tmp_path / "policies.csv"
    path.write_text(
        "Policy_ID,Birth_Date,Is_Female,Is_Guaranteed,Premium,MV,GV\n"
        "1001,01/01/1980,1,1,10,100,90\n"
        "1002,02/02/1975,0,0,20,200,150\n"
    )
    with pytest.raises(ValueError, match="Policy 1002 has a guaranteed value"):
        list(get_unit_linked_policies(str(path)))


def test_get_society() -> None:
    base = os.getcwd()
    conf = get_configuration(os.path.join(base, "unit_tests", "fixed_settings", "ALM.ini"), os)
    society = get_society(conf.input_mortality)
    assert society.mortality_rate(0, is_female=False) > 0
    assert society.mortality_rate(50, is_female=True) > 0


def test_get_settings_liability_mode_present(tmp_path: Path) -> None:

    params_file = tmp_path / "Parameters.csv"
    params_file.write_text(
        "Parameter,Value\n"
        "EIOPA_param_file,Input/Param_no_VA.csv\n"
        "EIOPA_curves_file,Input/Curves_no_VA.csv\n"
        "EIOPA_curves_date,29/04/2023\n"
        "country,Slovenia\n"
        "n_proj_years,50\n"
        "Precision,1E-10\n"
        "Tau,0.0001\n"
        "Modelling_Date,29/04/2023\n"
        "liability_mode,unit_linked\n"
        "random_seed,7\n"
        "manager_mode,replay\n"
        "scenario, Equity crash \n"
    )
    settings = get_settings(str(params_file))
    assert settings.liability_mode == "unit_linked"
    assert settings.random_seed == 7
    assert settings.manager_mode == "replay"
    assert settings.scenario == "Equity crash"

