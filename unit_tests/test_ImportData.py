import os
from datetime import date
from unittest.mock import Mock

import pytest

from osem.BondClasses import CorpBond, GovBond
from osem.FrequencyClass import Frequency
from osem.ImportData import (
    get_cash,
    get_configuration,
    get_corporate_bonds,
    get_equity_share,
    get_government_bonds,
    get_new_corporate_bonds,
    get_new_government_bonds,
    get_total_return_indices,
    read_sector,
)
from osem.IndexClasses import TotalReturnIndex, indices_by_asset_id
from osem.SectorClass import Sector
from pathlib import Path

CORP_HEADER = (
    "Asset_ID,Asset_Type,NACE,Sector,Issue_Date,Maturity_Date,Notional_Amount,Coupon_Rate,Spread_Country,"
    "Spread_Sector,Z_Spread,Spread_Stress,Frequency,Recovery_Rate,Default_Probability,Units,Market_Price\n"
)
GOV_HEADER = (
    "Asset_ID,Asset_Type,Issuer_Country,Sector,Issue_Date,Maturity_Date,Notional_Amount,Coupon_Rate,Z_Spread,"
    "Frequency,Units,Market_Price\n"
)
CORP_ROW = "XS0000001234,{asset_type},A1.4.5,Consumer Goods,3/12/2021,12/12/2026,100,0.03,0,0,0.01,0,1,0.4,0.03,100,94\n"
GOV_ROW = "5004,{asset_type},Italy,Government,01/09/2020,01/09/2030,100,0.0075,0,2,120,83.78\n"
INDEX_HEADER = "Asset_ID,Asset_Type,NACE,Sector,Index_Name,Units,Market_Price,Total_Return_Rate,Index_Fee\n"
INDEX_ROW = "XXIX00000011,{asset_type},C,Industrials,Illustrative euro manufacturing TR,10,220,0.065,0.003\n"

# Every [INPUT] key; get_configuration requires each of them
INPUT_SECTION = (
    "[BASE]\nbase_folder = base\n"
    "[INPUT]\nfile_path = Input\ncorporate_bonds = Corporate_Bond_Portfolio.csv\n"
    "government_bonds = Government_Bond_Portfolio.csv\nindices = Index_Portfolio.csv\nallocation_bands = Allocation_Bands.csv\n"
    "new_corporate_bonds = New_Corporate_Bonds.csv\nnew_government_bonds = New_Government_Bonds.csv\n"
    "manager_settings = Manager.csv\nmanager_character = Manager_Character.txt\n"
    "manager_decisions = Manager_Decisions.csv\nscenarios = Scenarios.csv\ncash = Cash_Portfolio.csv\n"
    "equities = Equity_Portfolio.csv\nparam_no_VA = Param_no_VA.csv\n"
    "sector_spread = Sector_Spread.csv\nparameters = Parameters.csv\nliability = Liability_Cashflow.csv\n"
    "cashflow_new_business = Cashflow_New_Business.csv\n"
    "mortality = mortality.csv\nunit_linked_policies = Unit_Linked_Policies.csv\n"
    "unit_linked_new_business = Unit_Linked_New_Business.csv\n"
    "unit_linked_fund = Unit_Linked_Fund.csv\noutput_path = Output\nruns_path = Output/Runs\n"
)


def test_get_configuration_falls_back_to_op_sys_getcwd(tmp_path: Path) -> None:
    """
    When the .ini file has no [BASE] section, get_configuration() must fall
    back to op_sys.getcwd() for the base folder (see ImportData.py's
    get_configuration: `else: configuration.base_folder = op_sys.getcwd()`).
    This exercises that fallback with a mock in place of the real os module.
    """
    ini_file = tmp_path / "ALM.ini"
    ini_file.write_text("[TRACE]\nenabled = False\n")  # no [BASE] section

    op_sys = Mock()
    op_sys.getcwd.return_value = "C:/fake/cwd"

    configuration = get_configuration(str(ini_file), op_sys)

    op_sys.getcwd.assert_called_once()
    assert configuration.base_folder == "C:/fake/cwd"


def test_get_configuration_reads_the_government_bond_file(tmp_path: Path) -> None:
    ini_file = tmp_path / "ALM.ini"
    ini_file.write_text(INPUT_SECTION)

    configuration = get_configuration(str(ini_file), os)

    assert configuration.input_government_bond_portfolio == os.path.join("base", "Input", "Government_Bond_Portfolio.csv")


def test_get_configuration_reads_the_new_bond_files(tmp_path: Path) -> None:
    ini_file = tmp_path / "ALM.ini"
    ini_file.write_text(INPUT_SECTION)

    configuration = get_configuration(str(ini_file), os)

    assert configuration.input_new_corporate_bonds == os.path.join("base", "Input", "New_Corporate_Bonds.csv")
    assert configuration.input_new_government_bonds == os.path.join("base", "Input", "New_Government_Bonds.csv")


@pytest.mark.parametrize("key", [
    "new_corporate_bonds", "new_government_bonds", "manager_settings", "manager_character", "manager_decisions", "scenarios",
])
def test_get_configuration_requires_the_new_bond_manager_and_scenario_files(tmp_path: Path, key: str) -> None:
    ini_file = tmp_path / "ALM.ini"
    ini_file.write_text("\n".join(line for line in INPUT_SECTION.splitlines() if not line.startswith(key)))

    with pytest.raises(KeyError, match=key):
        get_configuration(str(ini_file), os)


def test_get_corporate_bonds(tmp_path: Path) -> None:
    bond_file = tmp_path / "Corporate_Bond_Portfolio.csv"
    bond_file.write_text(CORP_HEADER + CORP_ROW.format(asset_type="Corporate_Bond"))

    bonds = list(get_corporate_bonds(str(bond_file)))

    assert len(bonds) == 1
    assert isinstance(bonds[0], CorpBond)
    assert bonds[0].asset_id == "XS0000001234"
    assert bonds[0].sector == Sector.CONSUMER_GOODS
    assert bonds[0].maturity_date == date(2026, 12, 12)


def test_get_government_bonds(tmp_path: Path) -> None:
    bond_file = tmp_path / "Government_Bond_Portfolio.csv"
    bond_file.write_text(GOV_HEADER + GOV_ROW.format(asset_type="Government_Bond"))

    bonds = list(get_government_bonds(str(bond_file)))

    assert len(bonds) == 1
    bond = bonds[0]
    assert isinstance(bond, GovBond)
    assert bond.asset_id == "5004"
    assert bond.issuer_country == "Italy"
    assert bond.sector == Sector.GOVERNMENT
    assert bond.issue_date == date(2020, 9, 1)
    assert bond.maturity_date == date(2030, 9, 1)
    assert bond.notional_amount == 100
    assert bond.coupon_rate == 0.0075
    assert bond.zspread == 0
    assert bond.frequency == Frequency.BIANNUAL
    assert bond.units == 120
    assert bond.market_price == 83.78


def test_get_government_bonds_rejects_a_corporate_row(tmp_path: Path)-> None:
    bond_file = tmp_path / "Government_Bond_Portfolio.csv"
    bond_file.write_text(GOV_HEADER + GOV_ROW.format(asset_type="Corporate_Bond"))

    with pytest.raises(ValueError, match="Row 1 of .*Asset_ID 5004.*Asset_Type is 'Corporate_Bond'"):
        list(get_government_bonds(str(bond_file)))


def test_get_corporate_bonds_rejects_a_government_row(tmp_path: Path)-> None:
    bond_file = tmp_path / "Corporate_Bond_Portfolio.csv"
    bond_file.write_text(CORP_HEADER + CORP_ROW.format(asset_type="Government_Bond"))

    with pytest.raises(ValueError, match="Row 1 of .*Asset_ID XS0000001234.*Asset_Type is 'Government_Bond'"):
        list(get_corporate_bonds(str(bond_file)))


def test_bond_file_without_asset_type_column_is_rejected(tmp_path: Path)-> None:
    bond_file = tmp_path / "Government_Bond_Portfolio.csv"
    bond_file.write_text(
        GOV_HEADER.replace("Asset_Type,", "") + GOV_ROW.format(asset_type="").replace(",,", ",")
    )

    with pytest.raises(ValueError, match="no Asset_Type column"):
        list(get_government_bonds(str(bond_file)))


def test_get_equity_share_rejects_duplicate_positions(tmp_path: Path) -> None:
    equity_file = tmp_path / "Equity_Portfolio.csv"
    header = (
        "Asset_ID,Asset_Type,NACE,Sector,Issue_Date,Dividend_Yield,Frequency,Units,"
        "Market_Price,Growth_Rate,Spread_Country,Spread_Sector,Spread_Stress\n"
    )
    row = "{},Equity_Share,A1.4.5,Consumer Goods,3/12/2021,0.03,1,{},123.01,0.01,0,0,0\n"
    equity_file.write_text(header + row.format("XXEQ00011250", 5) + row.format(" XXEQ00011250 ", 10))

    with pytest.raises(ValueError, match="XXEQ00011250"):
        list(get_equity_share(str(equity_file)))


def test_get_equity_share_reads_the_asset_id_as_text(tmp_path: Path)-> None:
    equity_file = tmp_path / "Equity_Portfolio.csv"
    equity_file.write_text(
        "Asset_ID,Asset_Type,NACE,Sector,Issue_Date,Dividend_Yield,Frequency,Units,Market_Price,Growth_Rate,"
        "Spread_Country,Spread_Sector,Spread_Stress\n"
        " XXEQ00011250 ,Equity_Share,A1.4.5,Consumer Goods,3/12/2021,0.03,1,100,123.01,0.01,0,0,0\n"
    )

    shares = list(get_equity_share(str(equity_file)))

    assert [share.asset_id for share in shares] == ["XXEQ00011250"]
    assert shares[0].sector == Sector.CONSUMER_GOODS


def test_get_cash_reads_the_asset_id_as_text(tmp_path: Path)-> None:
    cash_file = tmp_path / "Cash_Portfolio.csv"
    cash_file.write_text("Asset_ID,Bank_Account\nXXCA00000014,100000\n")

    cash = get_cash(str(cash_file))

    assert cash.asset_id == "XXCA00000014"
    assert cash.bank_account == 100000


def test_get_configuration_reads_the_index_file(tmp_path: Path) -> None:
    ini_file = tmp_path / "ALM.ini"
    ini_file.write_text(INPUT_SECTION)

    configuration = get_configuration(str(ini_file), os)

    assert configuration.input_index_portfolio == os.path.join("base", "Input", "Index_Portfolio.csv")


def test_get_total_return_indices(tmp_path: Path) -> None:
    index_file = tmp_path / "Index_Portfolio.csv"
    # Spaces around the id, which is read as text and stripped
    index_file.write_text(INDEX_HEADER + INDEX_ROW.format(asset_type="Total_Return_Index").replace("XXIX00000011", " XXIX00000011 "))

    indices = list(get_total_return_indices(str(index_file)))

    assert len(indices) == 1
    index = indices[0]
    assert isinstance(index, TotalReturnIndex)
    assert index.asset_id == "XXIX00000011"
    assert index.nace == "C"
    assert index.sector == Sector.INDUSTRIALS
    assert index.units == 10.0
    assert index.market_price == 220.0
    assert index.total_return_rate == 0.065
    assert index.index_fee == 0.003


def test_get_total_return_indices_rejects_an_equity_row(tmp_path: Path) -> None:
    index_file = tmp_path / "Index_Portfolio.csv"
    index_file.write_text(INDEX_HEADER + INDEX_ROW.format(asset_type="Equity_Share"))

    with pytest.raises(ValueError, match="Row 1 of .*Asset_ID XXIX00000011.*Asset_Type is 'Equity_Share'"):
        list(get_total_return_indices(str(index_file)))


def test_fixture_index_file_holds_the_15_dummy_indices() -> None:
    conf = get_configuration(os.path.join(os.getcwd(), "unit_tests", "fixed_settings", "ALM.ini"), os)

    indices = indices_by_asset_id(get_total_return_indices(conf.input_index_portfolio))

    assert len(indices) == 15
    assert all(asset_id.startswith("XXIX") for asset_id in indices)
    assert all(index.units == 10.0 for index in indices.values())
    # Different fees, so a run on the fixture uses each index's own fee
    assert len({index.index_fee for index in indices.values()}) > 1


def test_spaces_around_a_sector_are_ignored(tmp_path: Path) -> None:
    index_file = tmp_path / "Index_Portfolio.csv"
    index_file.write_text(INDEX_HEADER + INDEX_ROW.format(asset_type="Total_Return_Index").replace("Industrials", " Health Care "))

    assert [index.sector for index in get_total_return_indices(str(index_file))] == [Sector.HEALTH_CARE]


@pytest.mark.parametrize("value", ["", "   ", "financials", "Financial", "Telecom", "Health_Care"])
def test_read_sector_rejects_a_value_that_is_not_a_sector(value: str) -> None:
    # The message lists every allowed spelling
    with pytest.raises(ValueError, match=r"Sector is .* Basic Materials, .* Utilities"):
        read_sector({"Asset_ID": "XXEQ00011250", "Sector": value})


def test_asset_file_without_sector_column_is_rejected(tmp_path: Path) -> None:
    index_file = tmp_path / "Index_Portfolio.csv"
    index_file.write_text(
        INDEX_HEADER.replace("Sector,", "") + INDEX_ROW.format(asset_type="Total_Return_Index").replace("Industrials,", "")
    )

    with pytest.raises(ValueError, match="Index_Portfolio.csv has no Sector column"):
        list(get_total_return_indices(str(index_file)))


def test_government_bond_file_rejects_a_sector_other_than_government(tmp_path: Path) -> None:
    bond_file = tmp_path / "Government_Bond_Portfolio.csv"
    bond_file.write_text(GOV_HEADER + GOV_ROW.format(asset_type="Government_Bond").replace("Government,", "Financials,"))

    with pytest.raises(ValueError, match="Sector of government bond 5004 must be Government"):
        list(get_government_bonds(str(bond_file)))


def test_fixture_files_give_every_asset_a_sector() -> None:
    conf = get_configuration(os.path.join(os.getcwd(), "unit_tests", "fixed_settings", "ALM.ini"), os)

    equities = list(get_equity_share(conf.input_equity_portfolio))
    corporate_bonds = list(get_corporate_bonds(conf.input_corporate_bond_portfolio))
    government_bonds = list(get_government_bonds(conf.input_government_bond_portfolio))
    indices = list(get_total_return_indices(conf.input_index_portfolio))

    # The loaders already reject a missing or unknown sector; this checks the committed files load
    assert all(isinstance(asset.sector, Sector) for asset in equities + corporate_bonds + indices)
    assert all(bond.sector is Sector.GOVERNMENT for bond in government_bonds)
    assert {share.sector for share in equities} == {Sector.BASIC_MATERIALS, Sector.CONSUMER_GOODS, Sector.ENERGY,
                                                     Sector.FINANCIALS, Sector.HEALTH_CARE, Sector.TECHNOLOGY}


def test_fixture_new_bond_files_hold_only_a_header() -> None:
    # So the test runs buy no new bonds, unless a test writes its own rows
    conf = get_configuration(os.path.join(os.getcwd(), "unit_tests", "fixed_settings", "ALM.ini"), os)

    for filename in (conf.input_new_corporate_bonds, conf.input_new_government_bonds):
        assert len(Path(filename).read_text(encoding="utf-8-sig").splitlines()) == 1
    assert get_new_corporate_bonds(conf.input_new_corporate_bonds) == {}
    assert get_new_government_bonds(conf.input_new_government_bonds) is None
