import os
import pandas as pd
import csv
import configparser
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set
from datetime import date, datetime
from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationGroup, AssetClass
from osem.CashClass import Cash
from osem.SocietyClass import Society
from osem.BondClasses import CorpBond, GovBond
from osem.FrequencyClass import Frequency
from osem.SectorClass import Sector
from osem.SettingsClasses import Settings
from osem.EquityClasses import EquityShare
from osem.IndexClasses import TotalReturnIndex
from osem.NewBondClasses import NewCorporateBondTerms, NewGovernmentBondTerms
from osem.LiabilityClasses import Liability, NewBusinessCashFlow
from osem.ManagerClass import ManagerDecision, ManagerSettings
from osem.ConfigurationClass import Configuration
from osem.ScenarioClass import SCENARIO_COLUMNS, Scenario, ScenarioYear
from osem.UnitLinkedClasses import NewBusinessPolicy, UnitLinkedPolicy, UnitLinkedFund
from osem.logging_utils import get_file_logger

logger = get_file_logger(__name__, "ALM.log")


def get_configuration(ini_file: str, op_sys: Any = os, config_parser: Optional[configparser.ConfigParser] = None) -> Configuration:
    """
    Read the configuration parameters of the specific run and the logging settings.

    Parameters
    ----------
    ini_file: string
    
    op_sys: Any
        Operating system module (os) or a mock object for testing purposes
    
    config_parser: Optional[configparser.ConfigParser]

    ini_file
        Relative path to the setting file

    Returns
    -------
    Configuration
        Populated Configuration class instance
    """
    configuration = Configuration()

    if config_parser is None:
        config_parser = configparser.ConfigParser()

    config_parser.read(ini_file)

    if "BASE" in config_parser:
        configuration.base_folder = config_parser["BASE"]["base_folder"]
    else:
        configuration.base_folder = op_sys.getcwd()

    if "TRACE" in config_parser:
        configuration.trace_enabled = config_parser.getboolean("TRACE", "enabled")
    else:
        configuration.trace_enabled = False

    if "LOGGING" in config_parser:
        configuration.logging_level = config_parser["LOGGING"]["level"]

    if "INTERMEDIATE" in config_parser:
        intermediate = config_parser["INTERMEDIATE"]
        configuration.intermediate_enabled = config_parser.getboolean("INTERMEDIATE", "enabled")
        intermediate_path = op_sys.path.join(configuration.base_folder, intermediate["file_path"])
        configuration.intermediate_path = intermediate_path
        configuration.intermediate_cash_portfolio = op_sys.path.join(intermediate_path,
                                                                     intermediate["cash_portfolio_file"])
        configuration.intermediate_equity_portfolio_file = op_sys.path.join(intermediate_path,
                                                                            intermediate["equity_portfolio_file"])


    else:
        configuration.intermediate_enabled = False

    if "INPUT" in config_parser:
        inp = config_parser["INPUT"]
        input_path = op_sys.path.join(configuration.base_folder, inp["file_path"])
        configuration.input_path = input_path
        configuration.input_corporate_bond_portfolio = op_sys.path.join(input_path, inp["corporate_bonds"])
        configuration.input_government_bond_portfolio = op_sys.path.join(input_path, inp["government_bonds"])
        configuration.input_index_portfolio = op_sys.path.join(input_path, inp["indices"])
        configuration.input_allocation_bands = op_sys.path.join(input_path, inp["allocation_bands"])
        configuration.input_new_corporate_bonds = op_sys.path.join(input_path, inp["new_corporate_bonds"])
        configuration.input_new_government_bonds = op_sys.path.join(input_path, inp["new_government_bonds"])
        configuration.input_manager_settings = op_sys.path.join(input_path, inp["manager_settings"])
        configuration.input_manager_character = op_sys.path.join(input_path, inp["manager_character"])
        configuration.input_manager_decisions = op_sys.path.join(input_path, inp["manager_decisions"])
        configuration.input_scenarios = op_sys.path.join(input_path, inp["scenarios"])
        configuration.input_cash_portfolio = op_sys.path.join(input_path, inp["cash"])
        configuration.input_equity_portfolio = op_sys.path.join(input_path, inp["equities"])
        configuration.input_param_no_VA = op_sys.path.join(input_path, inp["param_no_VA"])
        configuration.input_spread = op_sys.path.join(input_path, inp["sector_spread"])
        configuration.input_parameters = op_sys.path.join(input_path, inp["parameters"])
        configuration.input_liability_cashflow = op_sys.path.join(input_path,
                                                                  inp["liability"])
        configuration.input_cashflow_new_business = op_sys.path.join(input_path, inp["cashflow_new_business"])
        configuration.input_mortality = op_sys.path.join(input_path, inp["mortality"])
        configuration.input_unit_linked_policies = op_sys.path.join(input_path, inp["unit_linked_policies"])
        configuration.input_unit_linked_new_business = op_sys.path.join(input_path, inp["unit_linked_new_business"])
        configuration.input_unit_linked_fund = op_sys.path.join(input_path, inp["unit_linked_fund"])

        output_path = op_sys.path.join(configuration.base_folder, inp["output_path"])
        configuration.output_path = output_path
        
    return configuration


def import_SWEiopa(param_file: str, curves_file: str, country: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Load the input files related to the risk free curve into the liquid maturities, the yields and the parameters related to the Smith&Wilson algorithm.

    Parameters
    ----------
    param_file: string
        Relative path to the risk-free-curve parameter file input file

    curves_file: string
        Relative path to the risk-free-curve shape input file

    country: string
        Country name used to filter the correct curve and parameters from other files
        
    Returns
    -------
    tuple
        Tuple with 4 Pandas Series: the liquid maturities, the yield for every maturity in curves_file, the parameters, and the calibration vector for the liquid maturities
    """
    
    param_raw = pd.read_csv(param_file, sep=",", index_col=0)
    maturities_country_raw = param_raw.loc[:, country + "_Maturities"].iloc[6:]
    param_country_raw = param_raw.loc[:, country + "_Values"].iloc[6:]
    extra_param = param_raw.loc[:, country + "_Values"].iloc[:6]
    relevant_positions = maturities_country_raw.notna()
    maturities_country = maturities_country_raw.loc[relevant_positions]
    Qb = param_country_raw.loc[relevant_positions]
    curve_raw = pd.read_csv(curves_file, sep=",", index_col=0)
    curve_country = curve_raw.loc[:, country]
    return maturities_country, curve_country, extra_param, Qb


def check_columns(fieldnames: Optional[Sequence[str]], columns: List[str], filename: str) -> None:
    """
    Check that an input file has every column that its loader reads.

    Parameters
    ----------
    fieldnames: Optional[Sequence[str]]
        The column names of the file, as read by csv.DictReader; None for an empty file
    columns: List[str]
        The columns the loader reads. Ex. columns = ["Asset_Type", "Sector"]
    filename: str
        Path to the input file, used in the error message

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If a column is missing
    """
    missing = [column for column in columns if column not in (fieldnames or [])]
    if missing:
        raise ValueError(f"{filename} has no {', '.join(missing)} column; the columns are {', '.join(columns)}")


def describe_row(row: Dict[str, str]) -> str:
    """
    Name a row of an input file in an error message: by its asset id, or as "A row" in a file
    without an Asset_ID column, such as the two new bond files.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, as read by csv.DictReader

    Returns
    -------
    str
        The start of the message. Ex. "Asset XXEQ00011250"
    """
    return f"Asset {row['Asset_ID']}" if "Asset_ID" in row else "A row"


def check_asset_type(row: Dict[str, str], expected: str, filename: str) -> None:
    """
    Check that a row of an asset input file holds the asset type that its loader builds, so that
    a row placed in the wrong file is reported instead of being read with the wrong columns.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, as read by csv.DictReader
    expected: str
        The Asset_Type value the loader accepts. Ex. expected = "Government_Bond"
    filename: str
        Path to the input file, used in the error message

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the row has no Asset_Type column or its Asset_Type is not expected
    """
    asset_type = row.get("Asset_Type")
    if asset_type is None:
        raise ValueError(f"{filename} has no Asset_Type column; every row must have Asset_Type {expected}")
    if asset_type != expected:
        raise ValueError(
            f"{describe_row(row)} in {filename} has Asset_Type {asset_type}, "
            f"but this file can only hold {expected} rows"
        )


def read_sector(row: Dict[str, str], filename: str) -> Sector:
    """
    Read the Sector column of one row of an asset input file. The value must be spelled exactly
    as one of the Sector values, such as Health Care; spaces around it are ignored. There is no
    default: a row without a valid sector is reported.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, as read by csv.DictReader
    filename: str
        Path to the input file, used in the error message

    Returns
    -------
    Sector
        The sector of the asset in that row. Ex. Sector.HEALTH_CARE for the value Health Care

    Raises
    ------
    ValueError
        If the file has no Sector column, or the row's Sector is empty or not one of the Sector
        values
    """
    if "Sector" not in row:
        raise ValueError(f"{filename} has no Sector column; every asset needs a sector, such as Financials")
    value = (row["Sector"] or "").strip()
    try:
        return Sector(value)
    except ValueError:
        allowed = ", ".join(sector.value for sector in Sector)
        raise ValueError(
            f"{describe_row(row)} in {filename} has Sector {value!r}, which is not one of the "
            f"sectors: {allowed}"
        ) from None


def get_corporate_bonds(filename: str) -> Iterator[CorpBond]:
    """
    Load the corporate bond input file into a CorpBond generator. Asset_ID is read as text, like
    every asset id.

    Parameters
    ----------
    filename: string
        Relative path to the corporate bond input file

    Returns
    -------
    generator
        Generator yielding one CorpBond instance per CSV row

    Raises
    ------
    ValueError
        If a row's Asset_Type is not Corporate_Bond, or its Sector is not valid (see read_sector)
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            check_asset_type(row, "Corporate_Bond", filename)
            corp_bond = CorpBond(asset_id=row["Asset_ID"].strip(),
                                 nace=row["NACE"],
                                 sector=read_sector(row, filename),
                                 issuer=None,
                                 issue_date=datetime.strptime(row["Issue_Date"], "%d/%m/%Y").date(),
                                 maturity_date=datetime.strptime(row["Maturity_Date"], "%d/%m/%Y").date(),
                                 coupon_rate=float(row["Coupon_Rate"]),
                                 spread_country=float(row["Spread_Country"]),
                                 spread_sector=float(row["Spread_Sector"]),
                                 zspread=float(row["Z_Spread"]),
                                 spread_stress=float(row["Spread_Stress"]),
                                 notional_amount=float(row["Notional_Amount"]),
                                 frequency=Frequency(int(row["Frequency"])),
                                 recovery_rate=float(row["Recovery_Rate"]),
                                 default_probability=float(row["Default_Probability"]),
                                 units=float(row["Units"]),
                                 market_price=float(row["Market_Price"]))
            yield corp_bond


def get_government_bonds(filename: str) -> Iterator[GovBond]:
    """
    Load the government bond input file into a GovBond generator. Asset_ID is read as text, like
    every asset id.

    Parameters
    ----------
    filename: string
        Relative path to the government bond input file

    Returns
    -------
    generator
        Generator yielding one GovBond instance per CSV row

    Raises
    ------
    ValueError
        If a row's Asset_Type is not Government_Bond, or its Sector is not valid (see read_sector).
        Every government bond's Sector must be Government.
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            check_asset_type(row, "Government_Bond", filename)
            gov_bond = GovBond(asset_id=row["Asset_ID"].strip(),
                               issuer_country=row["Issuer_Country"],
                               sector=read_sector(row, filename),
                               issue_date=datetime.strptime(row["Issue_Date"], "%d/%m/%Y").date(),
                               maturity_date=datetime.strptime(row["Maturity_Date"], "%d/%m/%Y").date(),
                               coupon_rate=float(row["Coupon_Rate"]),
                               notional_amount=float(row["Notional_Amount"]),
                               zspread=float(row["Z_Spread"]),
                               frequency=Frequency(int(row["Frequency"])),
                               units=float(row["Units"]),
                               market_price=float(row["Market_Price"]))
            yield gov_bond


def get_total_return_indices(filename: str) -> Iterator[TotalReturnIndex]:
    """
    Load the total return index input file into a TotalReturnIndex generator. Asset_ID is read as
    text, like every asset id. Index_Name is there for the reader and is not read.

    Parameters
    ----------
    filename: string
        Relative path to the total return index input file

    Returns
    -------
    generator
        Generator yielding one TotalReturnIndex instance per CSV row

    Raises
    ------
    ValueError
        If a row's Asset_Type is not Total_Return_Index, or its Sector is not valid (see
        read_sector)
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            check_asset_type(row, "Total_Return_Index", filename)
            total_return_index = TotalReturnIndex(asset_id=row["Asset_ID"].strip(),
                                                  nace=row["NACE"].strip(),
                                                  sector=read_sector(row, filename),
                                                  units=float(row["Units"]),
                                                  market_price=float(row["Market_Price"]),
                                                  total_return_rate=float(row["Total_Return_Rate"]),
                                                  index_fee=float(row["Index_Fee"]))
            yield total_return_index


def get_allocation_bands(filename: str) -> AllocationBands:
    """
    Load the strategic asset allocation band file. Each row sets the band of one asset class or
    one sector, in the columns Group_Type, Group, Min_Weight and Max_Weight:

    - Group_Type is Asset_Class or Sector;
    - Group is an AssetClass value (Equity, Corporate_Bond, Government_Bond, Total_Return_Index)
      for an Asset_Class row and a Sector value, such as Health Care, for a Sector row, spelled
      exactly; spaces around either are ignored;
    - Min_Weight and Max_Weight are shares of the invested assets, cash excluded: 0.25 is 25%.

    A group with no row has no band. A file with only the header row sets no band, and the run
    then trades as it did before bands existed.

    Parameters
    ----------
    filename: string
        Relative path to the allocation band file

    Returns
    -------
    AllocationBands
        The bands of the run

    Raises
    ------
    ValueError
        If a column is missing, a row's Group_Type or Group is not one of the allowed values, a
        weight is not a number, or the bands break a check of AllocationBand or AllocationBands
        (a weight outside 0 to 1, a minimum above its maximum, two bands on one group, or bands
        that no portfolio could meet at once)
    """
    columns = ["Group_Type", "Group", "Min_Weight", "Max_Weight"]
    bands: List[AllocationBand] = []
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, columns, filename)
        for row in reader:
            group_type = (row["Group_Type"] or "").strip()
            value = (row["Group"] or "").strip()
            group: AllocationGroup
            if group_type == "Asset_Class":
                try:
                    group = AssetClass(value)
                except ValueError:
                    allowed = ", ".join(asset_class.value for asset_class in AssetClass)
                    raise ValueError(
                        f"{filename} has a band on asset class {value!r}, which is not one of: {allowed}"
                    ) from None
            elif group_type == "Sector":
                try:
                    group = Sector(value)
                except ValueError:
                    allowed = ", ".join(sector.value for sector in Sector)
                    raise ValueError(
                        f"{filename} has a band on sector {value!r}, which is not one of: {allowed}"
                    ) from None
            else:
                raise ValueError(
                    f"{filename} has Group_Type {group_type!r} for {value!r}; it must be Asset_Class or Sector"
                )
            try:
                min_weight = float(row["Min_Weight"])
                max_weight = float(row["Max_Weight"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"{filename} has a weight that is not a number in the band on {value}: "
                    f"Min_Weight {row['Min_Weight']!r}, Max_Weight {row['Max_Weight']!r}"
                ) from None
            bands.append(AllocationBand(group, min_weight, max_weight))
    return AllocationBands(bands)


def read_term_years(row: Dict[str, str], filename: str) -> int:
    """
    Read the Term_Years column of one row of a new bond file.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, as read by csv.DictReader
    filename: str
        Path to the input file, used in the error message

    Returns
    -------
    int
        The term in years. Ex. 10

    Raises
    ------
    ValueError
        If the value is empty or not a whole number
    """
    try:
        return int(row["Term_Years"])
    except (TypeError, ValueError):
        raise ValueError(
            f"{describe_row(row)} in {filename} has Term_Years {row['Term_Years']!r}, which is not a whole number"
        ) from None


def read_frequency(row: Dict[str, str], filename: str) -> Frequency:
    """
    Read the Frequency column of one row of a new bond file: the number of coupons paid a year.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, as read by csv.DictReader
    filename: str
        Path to the input file, used in the error message

    Returns
    -------
    Frequency
        The coupon frequency. Ex. Frequency.BIANNUAL for the value 2

    Raises
    ------
    ValueError
        If the value is not one of the Frequency values
    """
    try:
        return Frequency(int(row["Frequency"]))
    except (TypeError, ValueError):
        allowed = ", ".join(str(frequency.value) for frequency in Frequency)
        raise ValueError(
            f"{describe_row(row)} in {filename} has Frequency {row['Frequency']!r}, which is not one of the "
            f"numbers of coupons a year: {allowed}"
        ) from None


def get_new_corporate_bonds(filename: str) -> Dict[Sector, NewCorporateBondTerms]:
    """
    Load the file with the terms on which new corporate bonds are bought during the projection.
    Each row sets the terms of one sector, in the columns Asset_Type (always Corporate_Bond),
    Sector, Term_Years (whole years from issue to maturity) and Frequency (coupons paid a year).

    A sector with no row gets no new bonds. A file with only the header row switches new
    corporate bonds off.

    Parameters
    ----------
    filename: string
        Relative path to the new corporate bond file

    Returns
    -------
    Dict[Sector, NewCorporateBondTerms]
        The terms of each sector with a row, in file order. Empty if there are no rows

    Raises
    ------
    ValueError
        If a column is missing, a row's Asset_Type is not Corporate_Bond, its Sector is not valid
        (see read_sector) or is Government, its Term_Years is not a whole number above 0, its
        Frequency is not one of the Frequency values, or a sector has more than one row
    """
    columns = ["Asset_Type", "Sector", "Term_Years", "Frequency"]
    terms: Dict[Sector, NewCorporateBondTerms] = {}
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, columns, filename)
        for row in reader:
            check_asset_type(row, "Corporate_Bond", filename)
            sector = read_sector(row, filename)
            term_years = read_term_years(row, filename)
            frequency = read_frequency(row, filename)
            if sector in terms:
                raise ValueError(f"{filename} has more than one row for {sector}; each sector can have only one")
            try:
                terms[sector] = NewCorporateBondTerms(sector, term_years, frequency)
            except ValueError as error:
                raise ValueError(f"{filename}: {error}") from None
    return terms


def get_new_government_bonds(filename: str) -> Optional[NewGovernmentBondTerms]:
    """
    Load the file with the terms on which new government bonds are bought during the projection.
    Its only row sets the terms of all of them, in the columns Asset_Type (always
    Government_Bond), Issuer_Country, Term_Years (whole years from issue to maturity) and
    Frequency (coupons paid a year). A file with only the header row switches new government
    bonds off.

    Parameters
    ----------
    filename: string
        Relative path to the new government bond file

    Returns
    -------
    Optional[NewGovernmentBondTerms]
        The terms of the new government bonds. None if there are no rows

    Raises
    ------
    ValueError
        If a column is missing, the row's Asset_Type is not Government_Bond, its Issuer_Country
        is empty, its Term_Years is not a whole number above 0, its Frequency is not one of the
        Frequency values, or there is more than one row
    """
    columns = ["Asset_Type", "Issuer_Country", "Term_Years", "Frequency"]
    terms: Optional[NewGovernmentBondTerms] = None
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, columns, filename)
        for row in reader:
            check_asset_type(row, "Government_Bond", filename)
            if terms is not None:
                raise ValueError(f"{filename} has more than one row; all new government bonds have the same terms")
            term_years = read_term_years(row, filename)
            frequency = read_frequency(row, filename)
            try:
                terms = NewGovernmentBondTerms((row["Issuer_Country"] or "").strip(), term_years, frequency)
            except ValueError as error:
                raise ValueError(f"{filename}: {error}") from None
    return terms


def get_manager_settings(settings_file: str, character_file: str) -> ManagerSettings:
    """
    Load the settings of the investment manager that an LLM plays. The settings file has one row,
    in the columns Model (the name of a Claude model), Past_Years (how many earlier years of
    returns the manager sees) and Past_Decisions (how many of its own last decisions it sees). The
    character file is free text that says who the manager is.

    Parameters
    ----------
    settings_file: string
        Relative path to the csv file with the settings
    character_file: string
        Relative path to the text file with the character

    Returns
    -------
    ManagerSettings
        The settings and the character

    Raises
    ------
    ValueError
        If a column is missing, there is not exactly one row, or a value is empty, not a whole
        number or not allowed (see ManagerSettings)
    """
    with open(settings_file, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, ["Model", "Past_Years", "Past_Decisions"], settings_file)
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError(f"{settings_file} must have exactly one row, not {len(rows)}")
    with open(character_file, mode="r", encoding="utf-8-sig") as text_file:
        character = text_file.read().strip()
    if not character:
        raise ValueError(f"{character_file} is empty. It must say who the manager is")
    try:
        return ManagerSettings(
            model=rows[0]["Model"].strip(),
            past_years=int(rows[0]["Past_Years"]),
            past_decisions=int(rows[0]["Past_Decisions"]),
            character=character,
        )
    except (TypeError, ValueError) as error:  # A row that is cut short gives None, a TypeError
        raise ValueError(f"{settings_file}: {error}") from None


def get_manager_decisions(filename: str, decision_dates: Sequence[date]) -> Dict[date, ManagerDecision]:
    """
    Load the decisions that the manager takes in a replay run. Each row is the decision of one
    date, in the columns Date (dd/mm/yyyy), one for the weight of each asset class (Equity,
    Corporate_Bond, Government_Bond and Total_Return_Index, as a share: 0.25 means 25%) and
    Reason (free text, can be empty).

    Manager_Decisions.csv in the output folder has these columns too, so the decisions of an
    earlier run can be copied to the input folder as they are. Its other columns, the weights that
    were used, are not read: the run finds them again.

    Parameters
    ----------
    filename: string
        Relative path to the file with the manager's decisions
    decision_dates: Sequence[date]
        The dates on which the manager decides in this run

    Returns
    -------
    Dict[date, ManagerDecision]
        The decision of each date

    Raises
    ------
    ValueError
        If a column is missing, a date or a weight cannot be read, a weight is not from 0 to 1, a
        date has more than one row, or the dates are not exactly those in decision_dates
    """
    decisions: Dict[date, ManagerDecision] = {}
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, ["Date", *(asset_class.value for asset_class in AssetClass), "Reason"], filename)
        for row_number, row in enumerate(reader, start=1):
            try:
                decision = ManagerDecision(
                    decision_date=datetime.strptime(row["Date"], "%d/%m/%Y").date(),
                    weights={asset_class: float(row[asset_class.value]) for asset_class in AssetClass},
                    reason=(row["Reason"] or "").strip(),
                )
                if decision.decision_date in decisions:
                    raise ValueError(f"{row['Date']} already has a decision")
            except (TypeError, ValueError) as error:  # A row that is cut short gives None, a TypeError
                raise ValueError(f"Row {row_number} of {filename}: {error}") from None
            decisions[decision.decision_date] = decision

    missing = [a_date for a_date in decision_dates if a_date not in decisions]
    if missing:
        raise ValueError(
            f"{filename} has no decision for {missing[0]:%d/%m/%Y}. This run needs one for every projection "
            f"date but the last. Dates without one: {len(missing)} of {len(decision_dates)}"
        )
    unused = [a_date for a_date in decisions if a_date not in decision_dates]
    if unused:
        raise ValueError(
            f"{filename} has a decision for {unused[0]:%d/%m/%Y}, on which this run does not need one. It needs "
            f"one for every projection date but the last. Rows for other dates: {len(unused)}"
        )
    return decisions


def get_scenarios(filename: str, projection_dates: Sequence[date]) -> Dict[str, Scenario]:
    """
    Load the scenarios. Each row is one year of one scenario, in the columns Scenario (its name),
    Date (dd/mm/yyyy, the projection date on which the year ends), Equity and Total_Return_Index
    (how much the prices change in that year, instead of their usual growth: -0.3 means that they
    fall by 30%), Interest_Rate and Corporate_Spread (how much the risk-free yields and the spreads
    of corporate bonds change, for the rest of the run: 0.01 means one percentage point). An empty
    cell means that nothing unusual happens. A file with only the header row has no scenarios.

    A row for a date after the last projection date is left out with a warning, so that a shorter
    run can use the same file.

    Parameters
    ----------
    filename: string
        Relative path to the file with the scenarios
    projection_dates: Sequence[date]
        Every projection date of the run, the first one first

    Returns
    -------
    Dict[str, Scenario]
        The scenarios by name, in the order of the file

    Raises
    ------
    ValueError
        If a column is missing, a date or a change cannot be read or is not allowed, a scenario has
        no name or two rows for a date, a date up to the last projection date is not one itself, or
        the changes of the interest rates or the spreads in a scenario add up to too much
    """
    # What happens in each scenario by date, also in a scenario of which no row is kept
    years_by_name: Dict[str, Dict[date, ScenarioYear]] = {}
    dates_read: Dict[str, Set[date]] = {}
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, ["Scenario", "Date", *SCENARIO_COLUMNS], filename)
        for row_number, row in enumerate(reader, start=1):
            try:
                name = (row["Scenario"] or "").strip()
                Scenario(name)  # Raises if the name is not allowed
                years = years_by_name.setdefault(name, {})
                spelling = next(other for other in years_by_name if other.lower() == name.lower())
                if spelling != name:  # Windows would save both in the same folder
                    raise ValueError(f"The scenario {name} is spelled {spelling} in an earlier row")
                year_end = datetime.strptime((row["Date"] or "").strip(), "%d/%m/%Y").date()
                changes = {
                    field: float(row[column]) if (row[column] or "").strip() else None
                    for column, field in SCENARIO_COLUMNS.items()
                }
                year = ScenarioYear(**changes)
                if year_end in dates_read.setdefault(name, set()):
                    raise ValueError(f"{name} already has a row for {year_end:%d/%m/%Y}")
                dates_read[name].add(year_end)
                if year_end in projection_dates:
                    years[year_end] = year
                elif projection_dates and year_end < projection_dates[-1]:
                    raise ValueError(
                        f"{year_end:%d/%m/%Y} is not a projection date. The first one is "
                        f"{projection_dates[0]:%d/%m/%Y}, and the others follow a year apart"
                    )
                else:
                    logger.warning(
                        f"Row {row_number} of {filename} is left out: {year_end:%d/%m/%Y} is after the end of the run"
                    )
            except ValueError as error:
                raise ValueError(f"Row {row_number} of {filename}: {error}") from None
    try:
        return {name: Scenario(name, years) for name, years in years_by_name.items()}
    except ValueError as error:
        raise ValueError(f"{filename}: {error}") from None


def get_equity_share(filename: str) -> Iterator[EquityShare]:
    """
    Load an equity input file into an EquityShare class generator. Each Asset_ID must be unique.

    Parameters
    ----------
    filename: string
        Relative path to the equity input file

    Returns
    -------
    generator
        Generator returning a filled EquityShare class of a single position

    Raises
    ------
    ValueError
        If a row's Sector is not valid (see read_sector) or an Asset_ID occurs more than once
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        seen_ids: set[str] = set()
        for row in reader:
            asset_id = row["Asset_ID"].strip()
            if asset_id in seen_ids:
                raise ValueError(f"Equity asset ID {asset_id} is used more than once in {filename}")
            seen_ids.add(asset_id)
            equity_share = EquityShare(asset_id=asset_id,
                                       nace=row["NACE"],
                                       sector=read_sector(row, filename),
                                       issuer=None,
                                       issue_date=datetime.strptime(row["Issue_Date"], "%d/%m/%Y").date(),
                                       dividend_yield=float(row["Dividend_Yield"]),
                                       frequency=Frequency(int(row["Frequency"])),
                                       units = float(row["Units"]),
                                       market_price=float(row["Market_Price"]),
                                       growth_rate=float(row["Growth_Rate"]),
                                       spread_country=float(row["Spread_Country"]),
                                       spread_sector=float(row["Spread_Sector"]),
                                       spread_stress=float(row["Spread_Stress"]))
            yield equity_share


def get_cash(filename: str) -> Cash:
    """
    Load the initial cash input file into a Cash class object. Asset_ID is read as text, like
    every asset id.

    Parameters
    ----------
    filename: string
        Relative path to the cash input file

    Returns
    -------
    Cash
        Returning a filled Cash class with the initial cash position

    Raises
    ------
    ValueError
        If the file has no data row
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        cash: Optional[Cash] = None
        for row in reader:
            cash = Cash(asset_id=row["Asset_ID"].strip(),
                        bank_account=float(row["Bank_Account"]))
        if cash is None:
            raise ValueError(f"No cash row found in {filename}")
        return cash
        

def get_liability(filename: str) -> Liability:
    """
    Load the liability cash-flow input file into a Liability object.

    Parameters
    ----------
    filename: string
        Relative path to the liability cash flows input file

    Returns
    -------
    Liability
        A Liability instance with cash flow dates and amounts from the CSV

    """
    liability_id = 1  # To Remove and abstract away
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        cash_flow_series: list[float] = []
        cash_flow_date: list[date] = []
        for row in reader:
            cash_flow_date.append(datetime.strptime(row["Liability_Date"], '%d/%m/%Y').date())
            cash_flow_series.append(float(row["Liability_Size"]))
        liabilities = Liability(liability_id=liability_id, cash_flow_dates=cash_flow_date,
                                cash_flow_series=cash_flow_series)
        return liabilities


def get_cashflow_new_business(filename: str) -> NewBusinessCashFlow:
    """
    Load the two amounts that new business adds to every projection date in cashflow mode. The
    file has one row, in the columns Premium (the amount received) and Payment (the amount paid
    out, also as a positive number).

    A file with only the header row switches new business off, the same as two zeros.

    Parameters
    ----------
    filename: string
        Relative path to the cashflow new business file

    Returns
    -------
    NewBusinessCashFlow
        The two amounts. Both are 0 if there are no rows

    Raises
    ------
    ValueError
        If a column is missing, there is more than one row, or a value is empty, not a number or
        not allowed (see NewBusinessCashFlow)
    """
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, ["Premium", "Payment"], filename)
        rows = list(reader)
    if not rows:
        return NewBusinessCashFlow(premium=0.0, payment=0.0)
    if len(rows) > 1:
        raise ValueError(f"{filename} has more than one row; the amounts are the same on every projection date")
    try:
        return NewBusinessCashFlow(premium=float(rows[0]["Premium"]), payment=float(rows[0]["Payment"]))
    except (TypeError, ValueError) as error:  # A row that is cut short gives None, a TypeError
        raise ValueError(f"{filename}: {error}") from None


def get_settings(filename: str) -> Settings:
    """
    Load the settings files into a Settings class object.

    Parameters
    ----------
    filename: string
        Relative path to the settings input file

    Returns
    -------
    Settings
        A populated Settings class

    """
    with open(filename, mode="r", encoding="utf-8-sig") as csvfile:
        read_dict: dict[str, str] = {}
        reader = csv.DictReader(csvfile)
        for row in reader:
            read_dict[row["Parameter"]] = row["Value"]

        setting = Settings(EIOPA_param_file=read_dict["EIOPA_param_file"],
                           EIOPA_curves_file=read_dict["EIOPA_curves_file"],
                           country=read_dict["country"],
                           n_proj_years=int(read_dict["n_proj_years"]),
                           precision=float(read_dict["Precision"]),
                           tau=float(read_dict["Tau"]),
                           modelling_date=datetime.strptime(read_dict["Modelling_Date"], '%d/%m/%Y').date(),
                           liability_mode=read_dict["liability_mode"].strip(),
                           random_seed=int(read_dict["random_seed"]),
                           manager_mode=read_dict["manager_mode"].strip(),
                           scenario=read_dict["scenario"].strip())

        return setting


def get_unit_linked_policies(filename: str) -> Iterator[UnitLinkedPolicy]:
    """
    Load unit-linked in-force policies from CSV into a UnitLinkedPolicy generator.

    Parameters
    ----------
    filename: string
        Relative path to the unit-linked policies input file

    Returns
    -------
    generator
        Generator yielding one UnitLinkedPolicy instance per CSV row

    Raises
    ------
    ValueError
        If two rows have the same policy ID, or a value is not allowed (see UnitLinkedPolicy), such
        as a GV above 0 for a policy without a guarantee.
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        seen_ids: set[int] = set()
        for row in reader:
            policy_id = int(row["Policy_ID"])
            if policy_id in seen_ids:
                raise ValueError(f"Policy ID {policy_id} is used more than once in {filename}")
            seen_ids.add(policy_id)
            policy = UnitLinkedPolicy(
                policy_id=policy_id,
                birth_date=datetime.strptime(row["Birth_Date"], "%d/%m/%Y").date(),
                is_female=bool(int(row["Is_Female"])),
                is_guaranteed=bool(int(row["Is_Guaranteed"])),
                premium=float(row["Premium"]),
                mv=float(row["MV"]),
                gv=float(row["GV"]),
            )
            yield policy


def get_unit_linked_new_business(filename: str) -> List[NewBusinessPolicy]:
    """
    Load the profile of the unit-linked policies that are sold on every projection date. Each row
    is one policy, in the columns Age (whole years on joining), Is_Female (0 or 1), Is_Guaranteed (0
    or 1), Premium (the yearly premium) and MV (the market value the policy opens with). The same set of policies is
    sold on every date, so the file has no policy ids and no birth dates.

    A file with only the header row switches new business off.

    Parameters
    ----------
    filename: string
        Relative path to the unit-linked new business file

    Returns
    -------
    List[NewBusinessPolicy]
        The policies in file order. Empty if there are no rows

    Raises
    ------
    ValueError
        If a column is missing, a value is empty or not a number, Age is not a whole number,
        Is_Female or Is_Guaranteed is not 0 or 1, or a value is not allowed (see NewBusinessPolicy). The message
        gives the row, counting the first one below the header as row 1
    """
    profile: List[NewBusinessPolicy] = []
    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(reader.fieldnames, ["Age", "Is_Female", "Is_Guaranteed", "Premium", "MV"], filename)
        for row_number, row in enumerate(reader, start=1):
            try:
                for column in ("Is_Female", "Is_Guaranteed"):
                    if (row[column] or "").strip() not in ("0", "1"):
                        raise ValueError(f"{column} must be 0 or 1, not {row[column]!r}")
                profile.append(
                    NewBusinessPolicy(
                        age=int(row["Age"]),
                        is_female=row["Is_Female"].strip() == "1",
                        is_guaranteed=row["Is_Guaranteed"].strip() == "1",
                        premium=float(row["Premium"]),
                        mv=float(row["MV"]),
                    )
                )
            except (TypeError, ValueError) as error:  # A row that is cut short gives None, a TypeError
                raise ValueError(f"Row {row_number} of {filename}: {error}") from None
    return profile


def get_unit_linked_fund(filename: str) -> UnitLinkedFund:
    """
    Load single-pool unit-linked fund parameters from CSV.

    Parameters
    ----------
    filename: string
        Relative path to the unit-linked fund input file

    Returns
    -------
    UnitLinkedFund
        Fund parameters from the first CSV data row

    Raises
    ------
    ValueError
        If a column is missing, a value is empty, not a number or not allowed (see UnitLinkedFund),
        or the file has no data row
    """

    with open(filename, mode="r", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        check_columns(
            reader.fieldnames,
            ["Fund_ID", "Lapse_Rate", "Admin_Fee", "Entry_Fee", "Premium_Growth", "Guaranteed_Rate",
             "Guarantee_On_Death", "Guarantee_On_Lapse"],
            filename,
        )
        for row in reader:
            try:
                for column in ("Guarantee_On_Death", "Guarantee_On_Lapse"):
                    if (row[column] or "").strip() not in ("0", "1"):
                        raise ValueError(f"{column} must be 0 or 1, not {row[column]!r}")
                return UnitLinkedFund(
                    fund_id=int(row["Fund_ID"]),
                    lapse_rate=float(row["Lapse_Rate"]),
                    admin_fee=float(row["Admin_Fee"]),
                    entry_fee=float(row["Entry_Fee"]),
                    premium_growth=float(row["Premium_Growth"]),
                    guaranteed_rate=float(row["Guaranteed_Rate"]),
                    guarantee_on_death=row["Guarantee_On_Death"].strip() == "1",
                    guarantee_on_lapse=row["Guarantee_On_Lapse"].strip() == "1",
                )
            except (TypeError, ValueError) as error:  # A row that is cut short gives None, a TypeError
                raise ValueError(f"{filename}: {error}") from None
    raise ValueError(f"No fund row found in {filename}")


def get_society(filename: str) -> Society:
    """
    Load mortality rates from CSV into a Society object.

    Parameters
    ----------
    filename: string
        Relative path to mortality.csv (AGE, MALE, FEMALE columns)

    Returns
    -------
    Society
        Populated Society with male and female mortality series
    """

    mortality_df = pd.read_csv(filename, encoding="utf-8-sig", index_col="AGE",
                           dtype={"MALE": float, "FEMALE": float})
    return Society(mortality_male=mortality_df["MALE"], mortality_female=mortality_df["FEMALE"])
