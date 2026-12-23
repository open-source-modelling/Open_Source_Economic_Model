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
        "country,Slovenia\n"
        "n_proj_years,50\n"
        "Precision,1E-10\n"
        "Tau,0.0001\n"
        "Modelling_Date,29/04/2023\n"
        "liability_mode,unit_linked\n"
        "random_seed,7\n"
        "manager_mode,replay\n"
    )
    settings = get_settings(str(params_file))
    assert settings.liability_mode == "unit_linked"
    assert settings.random_seed == 7
    assert settings.manager_mode == "replay"

