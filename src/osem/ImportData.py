import os
import math
import pandas as pd
import csv
import configparser
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple
from datetime import date, datetime
from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationGroup, AssetClass
from osem.CashClass import Cash
from osem.SocietyClass import Society
from osem.BondClasses import CorpBond, FixedCouponBond, GovBond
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
        configuration.runs_path = op_sys.path.join(configuration.base_folder, inp["runs_path"])
        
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

    Raises
    ------
    ValueError
        If the country is not in both files, the UFR or a yield is empty, not a number or outside
        -100% to 100%, or the maturities in curves_file are not 1, 2, 3 and so on
    """
    
    param_raw = pd.read_csv(param_file, sep=",", index_col=0)
    check_columns(list(param_raw.columns), [country + "_Maturities", country + "_Values"], param_file)
    maturities_country_raw = param_raw.loc[:, country + "_Maturities"].iloc[6:]
    param_country_raw = param_raw.loc[:, country + "_Values"].iloc[6:]
    extra_param = param_raw.loc[:, country + "_Values"].iloc[:6]
    relevant_positions = maturities_country_raw.notna()
    maturities_country = maturities_country_raw.loc[relevant_positions]
    Qb = param_country_raw.loc[relevant_positions]
    curve_raw = pd.read_csv(curves_file, sep=",", index_col=0)
    if country not in curve_raw.columns:
        raise ValueError(f"{curves_file} has no curve for the country {country}")
    curve_country = curve_raw.loc[:, country]
    if "UFR" not in extra_param.index:
        raise ValueError(f"{param_file} has no UFR row above the maturities")
    with name_place(param_file):
        ufr = read_number({"UFR": "" if pd.isna(extra_param["UFR"]) else str(extra_param["UFR"])}, "UFR")
        if not -100 < ufr < 100:
            raise ValueError(f"UFR must be above -100 and below 100, where 3.3 means 3.3%, not {ufr}")
    for row_number, (maturity, value) in enumerate(curve_country.items(), start=1):
        with name_place(f"Row {row_number} of {curves_file}"):
            if str(maturity) != str(row_number):
                raise ValueError(f"The maturity must be {row_number}, not {maturity}. There is one row for every year")
            rate = read_number({country: "" if pd.isna(value) else str(value)}, country)
            if not -1 < rate < 1:
                raise ValueError(f"{country} must be above -1 and below 1, where 0.03 means 3%, not {rate}")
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


@contextmanager
def name_place(place: str) -> Iterator[None]:
    """
    Put the place of a wrong input in front of the error message, for every ValueError raised in
    the with block, also one raised by the class that the row is loaded into.

    Parameters
    ----------
    place: str
        Where the input is, as given by read_rows. Ex. place = "Row 3 of Input/Cash_Portfolio.csv"

    Returns
    -------
    Iterator[None]
        The context manager

    Raises
    ------
    ValueError
        If the with block raises one. Ex. "Row 3 of Input/Cash_Portfolio.csv: Bank_Account is empty"
    """
    try:
        yield
    except ValueError as error:
        raise ValueError(f"{place}: {error}") from None


def read_rows(filename: str, columns: List[str], id_column: Optional[str] = None) -> Iterator[Tuple[str, Dict[str, str]]]:
    """
    Read the rows of an input file, with the place of each one for the error messages. Every csv
    loader but the one of the EIOPA files reads its file with this function.

    Parameters
    ----------
    filename: str
        Path to the input file
    columns: List[str]
        The columns the loader reads. The file can have others. Ex. columns = ["Premium", "Payment"]
    id_column: Optional[str]
        The column with the id of the row, if it has one. The id is then part of the place, and
        must not be empty or occur twice. Ex. id_column = "Asset_ID"

    Returns
    -------
    Iterator[Tuple[str, Dict[str, str]]]
        For each row its place, to pass to name_place, and its cells by column, without the spaces
        around them. A missing cell is an empty text. The first row below the header is row 1.
        Ex. "Row 1 of Input/Cash_Portfolio.csv (Asset_ID XEUR00000014)"

    Raises
    ------
    ValueError
        If the file is not saved as UTF-8, a column is missing, a row has more cells than there are
        columns, or an id is empty or used twice
    """
    with open(filename, mode="r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file, restkey="", restval="")
        try:
            fieldnames = reader.fieldnames
            raw_rows: List[Dict[str, Any]] = list(reader)
        except UnicodeDecodeError:
            raise ValueError(f"{filename} is not saved as UTF-8. In Excel, save it as 'CSV UTF-8'") from None
    check_columns(fieldnames, columns, filename)
    seen_ids: Set[str] = set()
    for row_number, raw_row in enumerate(raw_rows, start=1):
        place = f"Row {row_number} of {filename}"
        # The cells beyond the last column are in a list. Excel can leave empty ones, but one with
        # a value means that the cells before it have moved, such as by the comma in 1,5
        extra_cells = [cell for cells in raw_row.values() if isinstance(cells, list) for cell in cells]
        if any(cell.strip() for cell in extra_cells):
            raise ValueError(f"{place} has more cells than there are columns. Check it for a comma inside a value")
        row = {column: cell.strip() for column, cell in raw_row.items() if isinstance(cell, str)}
        if id_column is not None:
            with name_place(place):
                row_id = read_text(row, id_column)
                if row_id in seen_ids:
                    raise ValueError(f"{id_column} {row_id} is used more than once")
            seen_ids.add(row_id)
            place = f"{place} ({id_column} {row_id})"
        yield place, row


def read_text(row: Dict[str, str], column: str) -> str:
    """
    Read a cell that must not be empty.

    Parameters
    ----------
    row: Dict[str, str]
        One row of an input file, from read_rows
    column: str
        The column to read. Ex. column = "Asset_ID"

    Returns
    -------
    str
        The text of the cell

    Raises
    ------
    ValueError
        If the cell is empty
    """
    if not row[column]:
        raise ValueError(f"{column} is empty")
    return row[column]


def read_number(row: Dict[str, str], column: str) -> float:
    """
    Read a cell with a number.

    Parameters
    ----------
    row: Dict[str, str]
        One row of an input file, from read_rows
    column: str
        The column to read. Ex. column = "Units"

    Returns
    -------
    float
        The number

    Raises
    ------
    ValueError
        If the cell is empty or not a number. nan and inf are not numbers here
    """
    text = read_text(row, column)
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise ValueError(f"{column} must be a number, such as 0.05, not {text!r}")
    return number


def read_whole_number(row: Dict[str, str], column: str) -> int:
    """
    Read a cell with a whole number.

    Parameters
    ----------
    row: Dict[str, str]
        One row of an input file, from read_rows
    column: str
        The column to read. Ex. column = "Term_Years"

    Returns
    -------
    int
        The number

    Raises
    ------
    ValueError
        If the cell is empty or not a whole number
    """
    text = read_text(row, column)
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"{column} must be a whole number, not {text!r}") from None


def read_date(row: Dict[str, str], column: str) -> date:
    """
    Read a cell with a date.

    Parameters
    ----------
    row: Dict[str, str]
        One row of an input file, from read_rows
    column: str
        The column to read. Ex. column = "Issue_Date"

    Returns
    -------
    date
        The date

    Raises
    ------
    ValueError
        If the cell is empty or not a date in the form dd/mm/yyyy
    """
    text = read_text(row, column)
    try:
        return datetime.strptime(text, "%d/%m/%Y").date()
    except ValueError:
        raise ValueError(f"{column} must be a date as day/month/year, such as 31/12/2026, not {text!r}") from None


def read_yes_no(row: Dict[str, str], column: str) -> bool:
    """
    Read a cell with 1 for yes or 0 for no.

    Parameters
    ----------
    row: Dict[str, str]
        One row of an input file, from read_rows
    column: str
        The column to read. Ex. column = "Is_Female"

    Returns
    -------
    bool
        True for 1

    Raises
    ------
    ValueError
        If the cell is not 0 or 1
    """
    if row[column] not in ("0", "1"):
        raise ValueError(f"{column} must be 0 or 1, not {row[column]!r}")
    return row[column] == "1"


def check_not_after(column: str, value: date, modelling_date: Optional[date]) -> None:
    """
    Check that something that already exists at the modelling date did not start after it.

    Parameters
    ----------
    column: str
        The column of the date, used in the error message. Ex. column = "Birth_Date"
    value: date
        The date to check
    modelling_date: Optional[date]
        The modelling date, or None to skip the check

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If value is after modelling_date
    """
    if modelling_date is not None and value > modelling_date:
        raise ValueError(f"{column} {value:%d/%m/%Y} is after the modelling date {modelling_date:%d/%m/%Y}")


def check_asset_type(row: Dict[str, str], expected: str) -> None:
    """
    Check that a row of an asset input file holds the asset type that its loader builds, so that
    a row placed in the wrong file is reported instead of being read with the wrong columns.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, from read_rows
    expected: str
        The Asset_Type value the loader accepts. Ex. expected = "Government_Bond"

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the row's Asset_Type is not expected
    """
    if row["Asset_Type"] != expected:
        raise ValueError(f"Asset_Type is {row['Asset_Type']!r}, but this file can only hold {expected} rows")


def read_sector(row: Dict[str, str]) -> Sector:
    """
    Read the Sector column of one row of an asset input file. The value must be spelled exactly
    as one of the Sector values, such as Health Care. There is no default: a row without a valid
    sector is reported.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, from read_rows

    Returns
    -------
    Sector
        The sector of the asset in that row. Ex. Sector.HEALTH_CARE for the value Health Care

    Raises
    ------
    ValueError
        If the row's Sector is empty or not one of the Sector values
    """
    try:
        return Sector(row["Sector"])
    except ValueError:
        allowed = ", ".join(sector.value for sector in Sector)
        raise ValueError(f"Sector is {row['Sector']!r}, which is not one of the sectors: {allowed}") from None


def read_frequency(row: Dict[str, str]) -> Frequency:
    """
    Read the Frequency column of one row of an asset or new bond file: the number of coupons or
    dividends paid a year.

    Parameters
    ----------
    row: Dict[str, str]
        One row of the input file, from read_rows

    Returns
    -------
    Frequency
        The payment frequency. Ex. Frequency.BIANNUAL for the value 2

    Raises
    ------
    ValueError
        If the value is not one of the Frequency values
    """
    try:
        return Frequency(int(row["Frequency"]))
    except ValueError:
        allowed = ", ".join(str(frequency.value) for frequency in Frequency)
        raise ValueError(
            f"Frequency is {row['Frequency']!r}, which is not one of the numbers of payments a year: {allowed}"
        ) from None


def check_bond_dates(bond: FixedCouponBond, modelling_date: Optional[date]) -> None:
    """
    Check that a bond of the starting portfolio exists at the modelling date.

    Parameters
    ----------
    bond: FixedCouponBond
        The bond
    modelling_date: Optional[date]
        The modelling date, or None to skip the check

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the bond is issued after the modelling date, or matures on or before it
    """
    check_not_after("Issue_Date", bond.issue_date, modelling_date)
    if modelling_date is not None and bond.maturity_date <= modelling_date:
        raise ValueError(
            f"Maturity_Date {bond.maturity_date:%d/%m/%Y} is not after the modelling date {modelling_date:%d/%m/%Y}"
        )


def get_corporate_bonds(filename: str, modelling_date: Optional[date] = None) -> Iterator[CorpBond]:
    """
    Load the corporate bond input file into a CorpBond generator. Asset_ID is read as text, like
    every asset id.

    Parameters
    ----------
    filename: string
        Relative path to the corporate bond input file
    modelling_date: Optional[date]
        If given, the bond must have been issued by this date and mature after it

    Returns
    -------
    generator
        Generator yielding one CorpBond instance per CSV row

    Raises
    ------
    ValueError
        If a column is missing, an Asset_ID occurs twice, a row's Asset_Type is not Corporate_Bond,
        or a value is empty, cannot be read or is not allowed (see CorpBond). The message gives the row
    """
    columns = ["Asset_ID", "Asset_Type", "NACE", "Sector", "Issue_Date", "Maturity_Date", "Notional_Amount",
               "Coupon_Rate", "Spread_Country", "Spread_Sector", "Z_Spread", "Spread_Stress", "Frequency",
               "Recovery_Rate", "Default_Probability", "Units", "Market_Price"]
    for place, row in read_rows(filename, columns, id_column="Asset_ID"):
        with name_place(place):
            check_asset_type(row, "Corporate_Bond")
            corp_bond = CorpBond(asset_id=row["Asset_ID"],
                                 nace=row["NACE"],
                                 sector=read_sector(row),
                                 issuer=None,
                                 issue_date=read_date(row, "Issue_Date"),
                                 maturity_date=read_date(row, "Maturity_Date"),
                                 coupon_rate=read_number(row, "Coupon_Rate"),
                                 spread_country=read_number(row, "Spread_Country"),
                                 spread_sector=read_number(row, "Spread_Sector"),
                                 zspread=read_number(row, "Z_Spread"),
                                 spread_stress=read_number(row, "Spread_Stress"),
                                 notional_amount=read_number(row, "Notional_Amount"),
                                 frequency=read_frequency(row),
                                 recovery_rate=read_number(row, "Recovery_Rate"),
                                 default_probability=read_number(row, "Default_Probability"),
                                 units=read_number(row, "Units"),
                                 market_price=read_number(row, "Market_Price"))
            check_bond_dates(corp_bond, modelling_date)
        yield corp_bond


def get_government_bonds(filename: str, modelling_date: Optional[date] = None) -> Iterator[GovBond]:
    """
    Load the government bond input file into a GovBond generator. Asset_ID is read as text, like
    every asset id.

    Parameters
    ----------
    filename: string
        Relative path to the government bond input file
    modelling_date: Optional[date]
        If given, the bond must have been issued by this date and mature after it

    Returns
    -------
    generator
        Generator yielding one GovBond instance per CSV row

    Raises
    ------
    ValueError
        If a column is missing, an Asset_ID occurs twice, a row's Asset_Type is not Government_Bond,
        or a value is empty, cannot be read or is not allowed (see GovBond). Every government bond's
        Sector must be Government. The message gives the row
    """
    columns = ["Asset_ID", "Asset_Type", "Issuer_Country", "Sector", "Issue_Date", "Maturity_Date",
               "Notional_Amount", "Coupon_Rate", "Z_Spread", "Frequency", "Units", "Market_Price"]
    for place, row in read_rows(filename, columns, id_column="Asset_ID"):
        with name_place(place):
            check_asset_type(row, "Government_Bond")
            gov_bond = GovBond(asset_id=row["Asset_ID"],
                               issuer_country=row["Issuer_Country"],
                               sector=read_sector(row),
                               issue_date=read_date(row, "Issue_Date"),
                               maturity_date=read_date(row, "Maturity_Date"),
                               coupon_rate=read_number(row, "Coupon_Rate"),
                               notional_amount=read_number(row, "Notional_Amount"),
                               zspread=read_number(row, "Z_Spread"),
                               frequency=read_frequency(row),
                               units=read_number(row, "Units"),
                               market_price=read_number(row, "Market_Price"))
            check_bond_dates(gov_bond, modelling_date)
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
        If a column is missing, an Asset_ID occurs twice, a row's Asset_Type is not
        Total_Return_Index, or a value is empty, cannot be read or is not allowed (see
        TotalReturnIndex). The message gives the row
    """
    columns = ["Asset_ID", "Asset_Type", "NACE", "Sector", "Units", "Market_Price", "Total_Return_Rate", "Index_Fee"]
    for place, row in read_rows(filename, columns, id_column="Asset_ID"):
        with name_place(place):
            check_asset_type(row, "Total_Return_Index")
            total_return_index = TotalReturnIndex(asset_id=row["Asset_ID"],
                                                  nace=row["NACE"],
                                                  sector=read_sector(row),
                                                  units=read_number(row, "Units"),
                                                  market_price=read_number(row, "Market_Price"),
                                                  total_return_rate=read_number(row, "Total_Return_Rate"),
                                                  index_fee=read_number(row, "Index_Fee"))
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
    for place, row in read_rows(filename, columns):
        with name_place(place):
            group_type = row["Group_Type"]
            value = row["Group"]
            group: AllocationGroup
            if group_type == "Asset_Class":
                try:
                    group = AssetClass(value)
                except ValueError:
                    allowed = ", ".join(asset_class.value for asset_class in AssetClass)
                    raise ValueError(f"The asset class {value!r} is not one of: {allowed}") from None
            elif group_type == "Sector":
                try:
                    group = Sector(value)
                except ValueError:
                    allowed = ", ".join(sector.value for sector in Sector)
                    raise ValueError(f"The sector {value!r} is not one of: {allowed}") from None
            else:
                raise ValueError(f"Group_Type of {value!r} must be Asset_Class or Sector, not {group_type!r}")
            bands.append(AllocationBand(group, read_number(row, "Min_Weight"), read_number(row, "Max_Weight")))
    with name_place(filename):
        return AllocationBands(bands)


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
    for place, row in read_rows(filename, columns):
        with name_place(place):
            check_asset_type(row, "Corporate_Bond")
            sector = read_sector(row)
            if sector in terms:
                raise ValueError(f"There is more than one row for {sector}; each sector can have only one")
            terms[sector] = NewCorporateBondTerms(sector, read_whole_number(row, "Term_Years"), read_frequency(row))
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
    for place, row in read_rows(filename, columns):
        with name_place(place):
            check_asset_type(row, "Government_Bond")
            if terms is not None:
                raise ValueError("There is more than one row; all new government bonds have the same terms")
            terms = NewGovernmentBondTerms(
                row["Issuer_Country"], read_whole_number(row, "Term_Years"), read_frequency(row)
            )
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
    rows = list(read_rows(settings_file, ["Model", "Past_Years", "Past_Decisions"]))
    if len(rows) != 1:
        raise ValueError(f"{settings_file} must have exactly one row, not {len(rows)}")
    with open(character_file, mode="r", encoding="utf-8-sig") as text_file:
        character = text_file.read().strip()
    if not character:
        raise ValueError(f"{character_file} is empty. It must say who the manager is")
    place, row = rows[0]
    with name_place(place):
        return ManagerSettings(
            model=row["Model"],
            past_years=read_whole_number(row, "Past_Years"),
            past_decisions=read_whole_number(row, "Past_Decisions"),
            character=character,
        )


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
    columns = ["Date", *(asset_class.value for asset_class in AssetClass), "Reason"]
    for place, row in read_rows(filename, columns):
        with name_place(place):
            decision = ManagerDecision(
                decision_date=read_date(row, "Date"),
                weights={asset_class: read_number(row, asset_class.value) for asset_class in AssetClass},
                reason=row["Reason"],
            )
            if decision.decision_date in decisions:
                raise ValueError(f"{row['Date']} already has a decision")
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
    of corporate bonds change, for the rest of the run: 0.01 means one percentage point),
    Lapse_Stress (the same for the lapse rate of the policies) and Mortality_Stress (how much the
    death rates change, for the rest of the run: 0.15 means 15% more deaths). An empty cell means
    that nothing unusual happens. A file with only the header row has no scenarios.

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
        the changes in a scenario that stay for the rest of the run add up to too much
    """
    # What happens in each scenario by date, also in a scenario of which no row is kept
    years_by_name: Dict[str, Dict[date, ScenarioYear]] = {}
    dates_read: Dict[str, Set[date]] = {}
    for place, row in read_rows(filename, ["Scenario", "Date", *SCENARIO_COLUMNS]):
        with name_place(place):
            name = row["Scenario"]
            Scenario(name)  # Raises if the name is not allowed
            years = years_by_name.setdefault(name, {})
            spelling = next(other for other in years_by_name if other.lower() == name.lower())
            if spelling != name:  # Windows would save both in the same folder
                raise ValueError(f"The scenario {name} is spelled {spelling} in an earlier row")
            year_end = read_date(row, "Date")
            changes = {
                field: read_number(row, column) if row[column] else None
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
                logger.warning(f"{place} is left out: {year_end:%d/%m/%Y} is after the end of the run")
    with name_place(filename):
        return {name: Scenario(name, years) for name, years in years_by_name.items()}


def get_equity_share(filename: str, modelling_date: Optional[date] = None) -> Iterator[EquityShare]:
    """
    Load an equity input file into an EquityShare class generator. Each Asset_ID must be unique.

    Parameters
    ----------
    filename: string
        Relative path to the equity input file
    modelling_date: Optional[date]
        If given, the share must have been issued by this date

    Returns
    -------
    generator
        Generator returning a filled EquityShare class of a single position

    Raises
    ------
    ValueError
        If a column is missing, an Asset_ID occurs twice, or a value is empty, cannot be read or is
        not allowed (see EquityShare). The message gives the row
    """
    columns = ["Asset_ID", "NACE", "Sector", "Issue_Date", "Dividend_Yield", "Frequency", "Units", "Market_Price",
               "Growth_Rate", "Spread_Country", "Spread_Sector", "Spread_Stress"]
    for place, row in read_rows(filename, columns, id_column="Asset_ID"):
        with name_place(place):
            equity_share = EquityShare(asset_id=row["Asset_ID"],
                                       nace=row["NACE"],
                                       sector=read_sector(row),
                                       issuer=None,
                                       issue_date=read_date(row, "Issue_Date"),
                                       dividend_yield=read_number(row, "Dividend_Yield"),
                                       frequency=read_frequency(row),
                                       units=read_number(row, "Units"),
                                       market_price=read_number(row, "Market_Price"),
                                       growth_rate=read_number(row, "Growth_Rate"),
                                       spread_country=read_number(row, "Spread_Country"),
                                       spread_sector=read_number(row, "Spread_Sector"),
                                       spread_stress=read_number(row, "Spread_Stress"))
            check_not_after("Issue_Date", equity_share.issue_date, modelling_date)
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
        If a column is missing, there is not exactly one row, or a value is empty or not a number
    """
    rows = list(read_rows(filename, ["Asset_ID", "Bank_Account"], id_column="Asset_ID"))
    if len(rows) != 1:
        raise ValueError(f"{filename} must have exactly one row, not {len(rows)}")
    place, row = rows[0]
    with name_place(place):
        return Cash(asset_id=row["Asset_ID"], bank_account=read_number(row, "Bank_Account"))


def get_liability(filename: str, modelling_date: Optional[date] = None) -> Liability:
    """
    Load the liability cash-flow input file into a Liability object. Every amount is a payment to
    the customers, as a positive number.

    Parameters
    ----------
    filename: string
        Relative path to the liability cash flows input file
    modelling_date: Optional[date]
        If given, no payment can be before this date

    Returns
    -------
    Liability
        A Liability instance with cash flow dates and amounts from the CSV

    Raises
    ------
    ValueError
        If a column is missing, a date or an amount is empty or cannot be read, an amount is
        negative, or a payment is before the modelling date. The message gives the row
    """
    liability_id = 1  # To Remove and abstract away
    cash_flow_series: list[float] = []
    cash_flow_date: list[date] = []
    for place, row in read_rows(filename, ["Liability_Date", "Liability_Size"]):
        with name_place(place):
            payment_date = read_date(row, "Liability_Date")
            if modelling_date is not None and payment_date < modelling_date:
                raise ValueError(
                    f"Liability_Date {payment_date:%d/%m/%Y} is before the modelling date {modelling_date:%d/%m/%Y}"
                )
            amount = read_number(row, "Liability_Size")
            if amount < 0:
                raise ValueError(f"Liability_Size must be 0 or more, not {amount}. A payment is a positive number")
        cash_flow_date.append(payment_date)
        cash_flow_series.append(amount)
    return Liability(liability_id=liability_id, cash_flow_dates=cash_flow_date, cash_flow_series=cash_flow_series)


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
    rows = list(read_rows(filename, ["Premium", "Payment"]))
    if not rows:
        return NewBusinessCashFlow(premium=0.0, payment=0.0)
    if len(rows) > 1:
        raise ValueError(f"{filename} has more than one row; the amounts are the same on every projection date")
    place, row = rows[0]
    with name_place(place):
        return NewBusinessCashFlow(premium=read_number(row, "Premium"), payment=read_number(row, "Payment"))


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

    Raises
    ------
    ValueError
        If a parameter is missing or there twice, a value is empty, cannot be read or is not
        allowed (see Settings), or the EIOPA curves are of another date than the modelling date
    """
    names = ["EIOPA_param_file", "EIOPA_curves_file", "EIOPA_curves_date", "country", "n_proj_years", "Precision",
             "Tau", "Modelling_Date", "liability_mode", "random_seed", "manager_mode", "scenario"]
    values: Dict[str, str] = {
        row["Parameter"]: row["Value"] for _, row in read_rows(filename, ["Parameter", "Value"], id_column="Parameter")
    }
    with name_place(filename):
        missing = [name for name in names if name not in values]
        if missing:
            raise ValueError(f"There is no row for {', '.join(missing)}")
        settings = Settings(EIOPA_param_file=read_text(values, "EIOPA_param_file"),
                            EIOPA_curves_file=read_text(values, "EIOPA_curves_file"),
                            country=read_text(values, "country"),
                            n_proj_years=read_whole_number(values, "n_proj_years"),
                            precision=read_number(values, "Precision"),
                            tau=read_number(values, "Tau"),
                            modelling_date=read_date(values, "Modelling_Date"),
                            liability_mode=read_text(values, "liability_mode"),
                            random_seed=read_whole_number(values, "random_seed"),
                            manager_mode=read_text(values, "manager_mode"),
                            scenario=read_text(values, "scenario"))
        # The curve files hold no date, so the parameter says which month was downloaded
        curves_date = read_date(values, "EIOPA_curves_date")
        if curves_date != settings.modelling_date:
            raise ValueError(
                f"Modelling_Date is {settings.modelling_date:%d/%m/%Y}, but EIOPA_curves_date is "
                f"{curves_date:%d/%m/%Y}. The run must start on the date of its interest rate curves"
            )
    return settings


def get_unit_linked_policies(filename: str, modelling_date: Optional[date] = None) -> Iterator[UnitLinkedPolicy]:
    """
    Load unit-linked in-force policies from CSV into a UnitLinkedPolicy generator.

    Parameters
    ----------
    filename: string
        Relative path to the unit-linked policies input file
    modelling_date: Optional[date]
        If given, every customer must be from 0 to 120 years old on this date

    Returns
    -------
    generator
        Generator yielding one UnitLinkedPolicy instance per CSV row

    Raises
    ------
    ValueError
        If a column is missing, two rows have the same policy ID, or a value is empty, cannot be
        read or is not allowed (see UnitLinkedPolicy), such as a GV above 0 for a policy without a
        guarantee. The message gives the row
    """
    columns = ["Policy_ID", "Birth_Date", "Is_Female", "Is_Guaranteed", "Premium", "MV", "GV"]
    seen_ids: Set[int] = set()
    for place, row in read_rows(filename, columns, id_column="Policy_ID"):
        with name_place(place):
            policy = UnitLinkedPolicy(
                policy_id=read_whole_number(row, "Policy_ID"),
                birth_date=read_date(row, "Birth_Date"),
                is_female=read_yes_no(row, "Is_Female"),
                is_guaranteed=read_yes_no(row, "Is_Guaranteed"),
                premium=read_number(row, "Premium"),
                mv=read_number(row, "MV"),
                gv=read_number(row, "GV"),
            )
            if policy.policy_id in seen_ids:  # As a number, because 01001 is the same policy as 1001
                raise ValueError(f"Policy_ID {policy.policy_id} is used more than once")
            seen_ids.add(policy.policy_id)
            check_not_after("Birth_Date", policy.birth_date, modelling_date)
            if modelling_date is not None and policy.age_at(modelling_date) > 120:
                raise ValueError(
                    f"Birth_Date {policy.birth_date:%d/%m/%Y} makes the customer older than 120 on the modelling date"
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
    for place, row in read_rows(filename, ["Age", "Is_Female", "Is_Guaranteed", "Premium", "MV"]):
        with name_place(place):
            profile.append(
                NewBusinessPolicy(
                    age=read_whole_number(row, "Age"),
                    is_female=read_yes_no(row, "Is_Female"),
                    is_guaranteed=read_yes_no(row, "Is_Guaranteed"),
                    premium=read_number(row, "Premium"),
                    mv=read_number(row, "MV"),
                )
            )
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
        Fund parameters from the only CSV data row

    Raises
    ------
    ValueError
        If a column is missing, a value is empty, not a number or not allowed (see UnitLinkedFund),
        or the file does not have exactly one data row
    """
    columns = ["Fund_ID", "Lapse_Rate", "Admin_Fee", "Entry_Fee", "Premium_Growth", "Guaranteed_Rate",
               "Guarantee_On_Death", "Guarantee_On_Lapse"]
    rows = list(read_rows(filename, columns))
    if len(rows) != 1:
        raise ValueError(f"{filename} must have exactly one row, not {len(rows)}")
    place, row = rows[0]
    with name_place(place):
        return UnitLinkedFund(
            fund_id=read_whole_number(row, "Fund_ID"),
            lapse_rate=read_number(row, "Lapse_Rate"),
            admin_fee=read_number(row, "Admin_Fee"),
            entry_fee=read_number(row, "Entry_Fee"),
            premium_growth=read_number(row, "Premium_Growth"),
            guaranteed_rate=read_number(row, "Guaranteed_Rate"),
            guarantee_on_death=read_yes_no(row, "Guarantee_On_Death"),
            guarantee_on_lapse=read_yes_no(row, "Guarantee_On_Lapse"),
        )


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

    Raises
    ------
    ValueError
        If a column is missing, there are no rows, a value is empty or cannot be read, the ages do
        not follow each other in steps of 1, or a rate is not from 0 to 1. The message gives the row
    """
    ages: List[int] = []
    rates: Dict[str, List[float]] = {"MALE": [], "FEMALE": []}
    for place, row in read_rows(filename, ["AGE", *rates]):
        with name_place(place):
            age = read_whole_number(row, "AGE")
            if ages and age != ages[-1] + 1:
                raise ValueError(f"AGE must be {ages[-1] + 1}, one more than in the row before, not {age}")
            ages.append(age)
            for column, column_rates in rates.items():
                rate = read_number(row, column)
                if not 0 <= rate <= 1:
                    raise ValueError(f"{column} must be from 0 to 1, not {rate}")
                column_rates.append(rate)
    if not ages:
        raise ValueError(f"{filename} has no rows")
    index = pd.Index(ages, name="AGE")
    return Society(
        mortality_male=pd.Series(rates["MALE"], index=index, name="MALE", dtype=float),
        mortality_female=pd.Series(rates["FEMALE"], index=index, name="FEMALE", dtype=float),
    )
