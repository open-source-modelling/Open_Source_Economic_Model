import numpy as np
import numpy.typing as npt
import pandas as pd
import datetime
import math
import datetime as dt
import hashlib
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, cast
from dateutil.relativedelta import relativedelta
from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationCell, AllocationGroup, AssetClass
from osem.BondClasses import BondPortfolio, FixedCouponBond, bonds_by_asset_id
from osem.CurvesClass import Curves
from osem.SectorClass import Sector
from osem.SocietyClass import Society
from osem.LiabilityClasses import Liability
from osem.ManagerClass import AssetMix, AssetReturns, bands_at_mix
from osem.UnitLinkedClasses import PolicyExit, UnitLinkedFund, UnitLinkedPolicy, UnitLinkedPortfolio

def running_total(values: pd.Series) -> float:
    """
    Add the values one at a time in index order, as a plain running total.

    Unlike sum_series, this does not use the compensated summation of Python's sum (3.12 and
    later), so it gives exactly the total of a `total += value` loop over the sorted index. The
    unit-linked premium and fee totals use it to keep the results they had when they were
    computed policy by policy.

    Parameters
    ----------
    values: pd.Series
        The values to add up

    Returns
    -------
    float
        The running total, 0.0 for an empty Series
    """
    total = 0.0
    for value in cast(List[float], values.sort_index().tolist()):
        total += value
    return total


def sum_series(values: pd.Series) -> float:
    """
    Add up the values of a Series in order. Used instead of Series.sum, which skips missing
    values, so that a missing price or cash flow still shows up as NaN in the total.

    Parameters
    ----------
    values: pd.Series
        The values to add up

    Returns
    -------
    float
        The sum of the values
    """
    return float(sum(cast(List[float], values.tolist())))

def create_cashflow_dataframe(cf_dict: dict[str, dict[datetime.date, float]], unique_dates: list[datetime.date]) -> pd.DataFrame:
    """
    Create a dataframe with dates as columns and assets as rows, for the dividends of equities or the
    coupons or notionals of bonds. If a cell has a non zero value, that means that there is a cash flow
    from one unit of that particular asset at that time.

    Parameters
    ----------
    cf_dict: dict[str, dict[datetime.date, float]]
        Dictionary of date/cash-flow pairs for each security
    unique_dates: list[datetime.date]
        List of all relevant dates for the modelling run

    Returns
    -------
    pd.DataFrame
        Dataframe matrix with cash flows in a matrix form    
    """

    cash_flows = pd.DataFrame(data=np.zeros((len(cf_dict), len(unique_dates))),
                            columns=unique_dates, index=list(cf_dict.keys()))  # Dataframe of cashflows (columns are dates, rows, assets)

    for asset_id, keys in cf_dict.items():
        for key in keys:
            cash_flows.loc[asset_id, key] = keys[key]
    return cash_flows

def calculate_expired_dates(list_of_dates: list[datetime.date], deadline: dt.date) -> list[datetime.date]:
    """
    Returns all dates on or before the deadline date.

    Parameters
    ----------
    list_of_dates: list[datetime.date]
        List of all the dates considered
        
    deadline: dt.date
        Last date considered

    Returns
    -------
    list[datetime.date]
        List of dates that occur on or before the deadline date
    """

    return [a_date for a_date in list_of_dates if a_date <= deadline]

def set_dates_of_interest(modelling_date: dt.date, end_date: dt.date, years_interval: int = 1) -> pd.Series:
    """
    Calculates all dates at which the modelling run will run. The dates are anniversaries of the
    modelling date (MD + k years), so projection date k lines up with the projected curve for year k,
    and none falls after the end of the modelling window. When end_date is MD + n years (as
    Settings.end_date is), the last date equals end_date and there are exactly n dates.

    Parameters
    ----------
    modelling_date: dt.date
        The starting modelling date

    end_date: dt.date
        The end of the modelling window

    years_interval: int
        Number of years between two modelling dates of interest

    Returns
    -------
    pd.Series
        Series of dates at which the modell will run
    """
    dates_of_interest: list[dt.date] = []
    k = 1
    next_date_of_interest: dt.date = modelling_date + relativedelta(years=k * years_interval)
    while next_date_of_interest <= end_date:
        dates_of_interest.append(next_date_of_interest)
        k += 1
        # Always offset from the modelling date, so a 29 February start is not stuck on 28 February
        next_date_of_interest = modelling_date + relativedelta(years=k * years_interval)

    return pd.Series(dates_of_interest, name="Dates of interest")

def create_liabilities_df(liabilities: Liability) -> pd.DataFrame:
    """
    Create a liability DataFrame with dates as columns and a single row of aggregated cash flows.
    Amounts on a repeated date are added together, so each date is one column.

    Parameters
    ----------
    liabilities: Liability
        The liability with its cash flow dates and amounts

    Returns
    -------
    pd.DataFrame
        The DataFrame with liability cash flows, with liability_id as the index and the dates in
        the order they first appear in liabilities.cash_flow_dates
    """
    amounts: Dict[dt.date, float] = {}
    for cash_flow_date, amount in zip(liabilities.cash_flow_dates, liabilities.cash_flow_series):
        amounts[cash_flow_date] = amounts.get(cash_flow_date, 0.0) + amount

    cash_flows = pd.DataFrame(columns=list(amounts.keys()))
    cash_flows.loc[-1] = list(amounts.values())
    cash_flows.index = [liabilities.liability_id]
    return cash_flows

def check_unique_asset_ids(asset_ids_by_class: Dict[str, Iterable[str]]) -> None:
    """
    Check that no asset id is used by more than one asset class. Each asset class has its own
    DataFrames, but an asset id names one position across the whole portfolio, and the sector
    of a position is looked up by its asset id alone. A repeated id within one asset class is
    not reported here: the loader of that class checks for it.

    Parameters
    ----------
    asset_ids_by_class: Dict[str, Iterable[str]]
        The asset ids of each asset class, keyed by the name of the class shown in the error
        message. Ex. asset_ids_by_class = {"equity": eq_input, "bond": bond_input}

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If an asset id is used by more than one asset class. The message lists every such id
        with the classes that use it.
    """
    classes_by_id: Dict[str, List[str]] = {}
    for class_name, asset_ids in asset_ids_by_class.items():
        for asset_id in set(asset_ids):
            classes_by_id.setdefault(asset_id, []).append(class_name)

    shared_ids = sorted(asset_id for asset_id, class_names in classes_by_id.items() if len(class_names) > 1)
    if shared_ids:
        details = "; ".join(f"{asset_id} ({', '.join(classes_by_id[asset_id])})" for asset_id in shared_ids)
        raise ValueError(f"Asset ids used by more than one asset class: {details}")

@dataclass(frozen=True)
class Holdings:
    """
    The price and units tables of one asset class, such as the equities or the bonds. Both tables
    have one row per asset_id and one column per modelling date, so units x price at a date is
    the market value of each position. Keeping the two tables together means a price table
    cannot be paired with the units of another asset class.

    The dataclass is frozen, so a Holdings cannot be pointed at other tables, but the tables are
    the caller's own DataFrames, not copies: trade() writes the new units into them.

    Parameters
    ----------
    price : pd.DataFrame
        Per-asset prices indexed by asset_id with date columns.
    units : pd.DataFrame
        Per-asset units indexed by asset_id with date columns.
    """
    price: pd.DataFrame
    units: pd.DataFrame

def holdings_market_value(price: pd.DataFrame, units: pd.DataFrame, as_of: dt.date) -> float:
    """
    Calculate the market value of the holdings in the given tables at a given date.

    Parameters
    ----------
    price : pd.DataFrame
        Per-asset prices indexed by asset_id with date columns.
    units : pd.DataFrame
        Per-asset units indexed by asset_id with date columns.
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).

    Returns
    -------
    float
        Market value of the holdings at as_of.
    """
    return sum_series(units[as_of] * price[as_of])

def portfolio_market_value(asset_classes: Sequence[Holdings], as_of: dt.date) -> float:
    """
    Calculate the total market value of the invested portfolio at a given date: the market value
    of each asset class, added up in the order given. The total is a plain running total, so with
    the equities first and the bonds second it is exactly the equity value plus the bond value.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio, such as
        [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)].
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).

    Returns
    -------
    float
        Combined market value of all the asset classes at as_of; 0.0 if there are none.
    """
    total = 0.0
    for asset_class in asset_classes:
        total += holdings_market_value(asset_class.price, asset_class.units, as_of)
    return total

def sector_market_values(
    asset_classes: Sequence[Holdings], asset_sectors: Dict[str, Sector], as_of: dt.date
) -> Dict[Sector, float]:
    """
    Calculate the market value of each sector at a given date. Within each asset class, the
    positions of a sector are valued with holdings_market_value, and the values of the asset
    classes are added up in the order given.

    The values add up to portfolio_market_value of the same asset classes, apart from float
    rounding. Only government bonds have Sector.GOVERNMENT, so the Government value is exactly
    the market value of the government bonds.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio, as for
        portfolio_market_value.
    asset_sectors : Dict[str, Sector]
        The sector of every position, keyed by asset_id, such as the sectors() of the equity,
        bond and index portfolios merged into one dict. Ids that are not in the tables are
        ignored.
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).

    Returns
    -------
    Dict[Sector, float]
        The market value of each sector at as_of, keyed by every Sector member in reporting
        order; 0.0 for a sector with no position.

    Raises
    ------
    ValueError
        If a row of a units table has an asset_id that has no sector in asset_sectors.
    """
    values: Dict[Sector, float] = {sector: 0.0 for sector in Sector}
    for asset_class in asset_classes:
        asset_ids = cast(List[str], asset_class.units.index.tolist())
        missing_ids = [asset_id for asset_id in asset_ids if asset_id not in asset_sectors]
        if missing_ids:
            raise ValueError(f"No sector for asset ids: {', '.join(map(str, missing_ids))}")

        for sector in Sector:
            # In the order of the units table. The government bonds are then added up in the same
            # order as for Government bond market value in main.py, which makes the two equal
            sector_ids = [asset_id for asset_id in asset_ids if asset_sectors[asset_id] is sector]
            if sector_ids:
                values[sector] += holdings_market_value(
                    asset_class.price.loc[sector_ids], asset_class.units.loc[sector_ids], as_of
                )
    return values

def grow_prices(
    price: pd.DataFrame,
    growth_rate: pd.Series,
    previous_date: dt.date,
    current_date: dt.date,
    time_frac: float,
) -> pd.DataFrame:
    """
    Grow the price of each asset from previous_date to current_date at its own fixed annual
    growth rate, compounded over the part of a year between the two dates:
    price[current_date] = price[previous_date] * (1 + growth_rate) ** time_frac.

    Parameters
    ----------
    price : pd.DataFrame
        Per-asset prices indexed by asset_id with date columns. The current_date column is
        added, or replaced if it is already there.
    growth_rate : pd.Series
        Annual growth rate of each asset, indexed by asset_id.
    previous_date : dt.date
        The date the prices are grown from; must be a column of price.
    current_date : dt.date
        The date the prices are grown to.
    time_frac : float
        Years between the two dates, (current_date - previous_date).days / 365.25.

    Returns
    -------
    pd.DataFrame
        The price DataFrame, with the current_date column filled in.
    """
    price[current_date] = price[previous_date] * (1 + growth_rate) ** time_frac
    return price

def set_price_change(
    price: pd.DataFrame, price_change: float, previous_date: dt.date, current_date: dt.date
) -> pd.DataFrame:
    """
    Change the price of every asset by the same percentage from previous_date to current_date, as
    a scenario does for a whole asset class. Takes the place of grow_prices in that period.

    Parameters
    ----------
    price : pd.DataFrame
        Per-asset prices indexed by asset_id with date columns. The current_date column is
        added, or replaced if it is already there.
    price_change : float
        The change over the whole period. Ex. price_change = -0.3 for a fall of 30%
    previous_date : dt.date
        The date the prices change from; must be a column of price.
    current_date : dt.date
        The date the prices change to.

    Returns
    -------
    pd.DataFrame
        The price DataFrame, with the current_date column filled in.
    """
    price[current_date] = price[previous_date] * (1 + price_change)
    return price

def scale_dividends(
    dividends: pd.DataFrame,
    price_change: float,
    growth_rate: pd.Series,
    previous_date: dt.date,
    current_date: dt.date,
    time_frac: float,
) -> pd.DataFrame:
    """
    Make the dividends follow the price in a period in which a scenario sets the price change. The
    dividends are calculated before the run from a price that grows at its usual rate. The price
    now ends the period at (1 + price_change) / (1 + growth_rate) ** time_frac times that level,
    and stays that much off it, so every later dividend is multiplied by this ratio. Within the
    period the price moves evenly to its new level, so a dividend after half of the period is
    multiplied by the square root of the ratio.

    Must be called before the dividends of the period are paid out by process_expired_cf.

    Parameters
    ----------
    dividends : pd.DataFrame
        Dividends per unit that are not paid yet (rows = asset_id, columns = payment dates).
    price_change : float
        The change of every share price over the period. Ex. price_change = -0.3
    growth_rate : pd.Series
        Usual annual growth rate of each share, indexed by asset_id.
    previous_date : dt.date
        Start of the period.
    current_date : dt.date
        End of the period.
    time_frac : float
        Years between the two dates, as in grow_prices.

    Returns
    -------
    pd.DataFrame
        The dividends at the new price level, as a new table.
    """
    ratio = (1 + price_change) / (1 + growth_rate) ** time_frac
    period_days = (current_date - previous_date).days
    scaled = dividends.copy()
    for payment_date in cast(List[dt.date], dividends.columns.tolist()):
        # A dividend on the modelling date itself is paid in the first period, at the old price
        share_of_period = min((payment_date - previous_date).days / period_days, 1.0)
        scaled[payment_date] = dividends[payment_date] * ratio ** share_of_period
    return scaled

def change_spreads(zspread: pd.DataFrame, asset_ids: List[str], change: float) -> pd.DataFrame:
    """
    Change the z-spread of some bonds by the same amount, as a scenario does for the corporate
    bonds. The new spreads count from the next repricing on.

    Parameters
    ----------
    zspread : pd.DataFrame
        Z-spread of each bond, indexed by asset_id.
    asset_ids : List[str]
        The bonds whose spread changes. Ex. the ids of all corporate bonds
    change : float
        The change as a decimal. Ex. change = 0.02 for two percentage points more

    Returns
    -------
    pd.DataFrame
        The z-spreads after the change, as a new table.
    """
    changed = zspread.copy()
    changed.loc[asset_ids] += change
    return changed

def remaining_liability_payments(cash_flows: pd.DataFrame) -> float:
    """
    Add up the liability cash flows that have not expired yet, without discounting. Includes any
    payment scheduled after the end of the modelling window.

    Parameters
    ----------
    cash_flows : pd.DataFrame
        The dataframe of aggregated liability cash flows (absolute amounts, not per unit)

    Returns
    -------
    float
        Total of the remaining liability cash flows
    """
    remaining = 0.0
    for payment_date in cash_flows.columns:
        remaining += sum_series(cash_flows[payment_date])
    return remaining

def discounted_liability_payments(cash_flows: pd.DataFrame, current_date: dt.date, proj_period: int, curves: Curves) -> float:
    """
    Give the present value on current_date of the liability cash flows that have not expired yet,
    discounted with the risk-free curve of that date. Includes any payment scheduled after the end
    of the modelling window, as remaining_liability_payments does.

    Parameters
    ----------
    cash_flows : pd.DataFrame
        The dataframe of aggregated liability cash flows (absolute amounts, not per unit). Every
        date must be after current_date
    current_date : dt.date
        The date to which the payments are discounted
    proj_period : int
        Projection year of current_date (0 at the modelling date); selects the projected curve
    curves : Curves
        The calibrated risk-free curves

    Returns
    -------
    float
        Present value of the remaining liability cash flows; 0 if none are left
    """
    if cash_flows.columns.empty:
        return 0.0
    maturities = np.array([(payment_date - current_date).days / 365.25 for payment_date in cash_flows.columns])
    discount = curves.retrieve_rates(proj_period, maturities, "Discount", 0.0)
    assert discount is not None
    payments = np.array([sum_series(cash_flows[payment_date]) for payment_date in cash_flows.columns])
    return float(payments @ np.asarray(discount["Discount"], dtype=np.float64))

def portfolio_total_return(start_market_value: float, end_market_value: float, asset_income: float) -> float:
    """
    Calculate the period total return of the invested portfolio. Cash paid out by the assets
    during the period (dividends, coupons, bond notionals) is added back to the end market value,
    because those flows are removed from the asset cash-flow matrices before repricing. Without
    them, a maturing bond would show up as a loss of its full value. Only include flows whose
    asset is no longer in end_market_value, otherwise the same value is counted twice.

    Parameters
    ----------
    start_market_value : float
        Portfolio market value at the end of the previous period.
    end_market_value : float
        Portfolio market value after growth and repricing in this period, before trading.
    asset_income : float
        Sum of asset cash flows credited to the bank account in this period. Liability and
        unit-linked policyholder flows are excluded, as they are funding flows, not performance.

    Returns
    -------
    float
        Total return of the portfolio over the period.

    Raises
    ------
    ValueError
        If start_market_value is not greater than 0: a portfolio with no assets has no return
    """
    if start_market_value <= 0:
        raise ValueError(
            f"Cannot calculate a portfolio return from a start market value of {start_market_value}: "
            f"the portfolio held no assets at the start of the period"
        )
    return float((end_market_value + asset_income) / start_market_value - 1)

class AssetsExhaustedError(RuntimeError):
    """The assets of a run have run out, so it cannot go on (see assets_exhausted)."""


def assets_exhausted(market_value: float, cash: float) -> bool:
    """
    Check whether the portfolio has run out of assets while still owing cash. trade() sells at
    most the whole portfolio, so when the outflows of a period exceed it, every position is sold
    and the bank account stays overdrawn. The model has nothing left to sell or to earn a return
    on, so main stops the run. A portfolio that holds only cash at the end of the run, after its
    assets paid out, is not exhausted.

    Parameters
    ----------
    market_value : float
        Portfolio market value after trading.
    cash : float
        Bank account balance after trading.

    Returns
    -------
    bool
        True if no assets are left and the bank account is overdrawn by more than rounding noise.
    """
    return market_value <= 0 and cash < -1e-6

def process_expired_cf(unique_dates: list[datetime.date], expiration_date: dt.date, cash_flows: pd.DataFrame, units: pd.DataFrame) -> tuple[float, pd.DataFrame, list[datetime.date]]:
    """
    Remove columns with expired dates from the cash-flow DataFrame and sum
    per-unit expired flows into cash.

    Parameters
    ----------
    unique_dates : list[datetime.date]
        Dates at which cash flows may occur (not yet expired).
    expiration_date : dt.date
        Period-end date; flows on or before this date are treated as expired.
    cash_flows : pd.DataFrame
        Per-unit cash flows (rows = asset_id, columns = dates).
    units : pd.DataFrame
        Holdings per asset_id; the expiration_date column is used for unit counts.

    Returns
    -------
    tuple[float, pd.DataFrame, list[datetime.date]]
        Expired cash total, remaining cash-flow DataFrame, and remaining dates.
    """

    expired_dates = calculate_expired_dates(list_of_dates = unique_dates, 
                                            deadline = expiration_date)
 
    cash = 0.0
    for expired_date in expired_dates:
        cash += sum_series(units[expiration_date] * cash_flows[expired_date])
    if expired_dates:
        cash_flows = cash_flows.drop(columns=expired_dates)
        unique_dates = [d for d in unique_dates if d not in expired_dates]
    return cash, cash_flows, unique_dates

def find_terminated_positions(unique_dates: list[datetime.date], expiration_date: dt.date, cash_flows: pd.DataFrame) -> list[str]:
    """
    Find the assets whose terminal cash flow expires on or before the expiration date.
    Must be called before process_expired_cf, which drops the expired columns.

    Parameters
    ----------
    unique_dates : list[datetime.date]
        Dates at which terminal cash flows may occur (not yet expired).
    expiration_date : dt.date
        Period-end date; flows on or before this date are treated as expired.
    cash_flows : pd.DataFrame
        Per-unit terminal cash flows (rows = asset_id, columns = dates).

    Returns
    -------
    list[str]
        Asset ids with a non-zero terminal cash flow in the expired window.
    """

    expired_dates = calculate_expired_dates(list_of_dates = unique_dates,
                                            deadline = expiration_date)
    if not expired_dates:
        return []
    has_terminal: npt.NDArray[np.bool_] = np.any(np.asarray(cash_flows[expired_dates], dtype=np.float64) != 0, axis=1)
    return list(cash_flows.index[has_terminal])

def liquidate_positions(units: pd.DataFrame, asset_ids: list[str], current_date: dt.date) -> pd.DataFrame:
    """
    Set the units of the given assets to zero at the current date. Used after a terminal
    cash flow has been credited to the bank account, so the position is not also kept in
    the market value (which would double count it).

    Parameters
    ----------
    units : pd.DataFrame
        Holdings per asset_id with date columns.
    asset_ids : list[str]
        Assets whose positions are sold.
    current_date : dt.date
        Modelling date column to update.

    Returns
    -------
    pd.DataFrame
        Updated units DataFrame.
    """

    if asset_ids:
        units.loc[asset_ids, current_date] = 0.0
    return units

def process_expired_liab(unique_dates: list[datetime.date], date_of_interest: dt.date, cash_flows: pd.DataFrame) -> tuple[float, pd.DataFrame, list[datetime.date]]:
    """
    Remove columns with expired dates from dataframe and sum cashflows within those columns into cash.
    The cash flows are aggregated liabilities without any units
        
    Parameters
    ----------
    unique_dates: list[datetime.date]
        The list of unique dates at which cash flows occur
    date_of_interest: dt.date
        The period-end date; cash flows on or before this date are treated as expired
    cash_flows: pd.DataFrame
        The dataframe of aggregated liability cash flows (absolute amounts, not per unit)
        
    Returns
    -------
    tuple[float, pd.DataFrame, list[datetime.date]]
        Expired cash total, remaining cash-flow DataFrame, and remaining dates.
    """

    expired_dates = calculate_expired_dates(unique_dates, date_of_interest)
    cash = 0.0
    for expired_date in expired_dates:
        cash += sum_series(cash_flows[expired_date])
    if expired_dates:
        cash_flows = cash_flows.drop(columns=expired_dates)
        unique_dates = [d for d in unique_dates if d not in expired_dates]
    return cash, cash_flows, unique_dates

def trade(current_date: dt.date, bank_account: pd.DataFrame, asset_classes: Sequence[Holdings], invest_surplus: bool = True) -> tuple[List[pd.DataFrame], pd.DataFrame]:
    """
    Proportionally buy or sell every asset class to drive the bank account toward zero. Every
    position is scaled by the same percentage, so the portfolio keeps its mix.
    A shortfall is always covered by selling; a surplus is invested only if invest_surplus is
    True. main passes False on the last date, so the run ends with the cash left as cash.

    Parameters
    ----------
    current_date : date
        The modelling date for this trading step.
    bank_account : DataFrame
        Cash balance at each modelling date (single row).
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class that is traded, such as
        [Holdings(eq_price, eq_units), Holdings(bd_price, bd_units)]. The units at
        current_date are updated in these tables.
    invest_surplus : bool
        Whether a positive bank account is used to buy assets. If False, it is left as cash.

    Returns
    -------
    tuple[List[pd.DataFrame], pd.DataFrame]
        The updated units table of each asset class, in the order of asset_classes, and the
        updated bank_account DataFrame.
    """
    
    total_market_value = portfolio_market_value(asset_classes, current_date)

    if total_market_value <= 0:
        pass
    elif bank_account[current_date][0] < 0:  # Sell assets
        percent_to_sell = min(1, -bank_account[current_date][0] / total_market_value)  # How much of the portfolio needs to be sold
        for asset_class in asset_classes:
            asset_class.units[current_date] = asset_class.units[current_date] * (1 - percent_to_sell)

        bank_account[current_date] += total_market_value - portfolio_market_value(asset_classes, current_date)
        
    elif bank_account[current_date][0] > 0 and invest_surplus:  # Buy assets
        percent_to_buy = bank_account[current_date][0] / total_market_value  # What % of the portfolio is the excess cash
        for asset_class in asset_classes:
            asset_class.units[current_date] = asset_class.units[current_date] * (1 + percent_to_buy)

        bank_account[current_date] += total_market_value - portfolio_market_value(asset_classes, current_date)
    else:  # No cash to balance, or a surplus that is kept as cash
        pass

    return [asset_class.units for asset_class in asset_classes], bank_account


BAND_TOLERANCE = 1e-9
"""Weights within this distance of a band edge count as inside the band (rounding noise)."""

MAX_BAND_ITERATIONS = 20000
"""Most rounds of nearest_banded_values. Bands that can be met take from 1 to a few thousand, rarely more."""

BAND_CONVERGENCE = 1e-13
"""A round of nearest_banded_values stands still if it moves no value by more than this share of the total."""

MIN_PURCHASE_SHARE = 5e-11
"""A purchase of new bonds below this share of the portfolio is left out as rounding noise: one cent
on 200 million. Leaving one out in every sector still keeps every weight within BAND_TOLERANCE."""


@dataclass(frozen=True)
class BandRebalance:
    """
    What rebalance_to_bands or rebalance_to_mix did on one date.

    Parameters
    ----------
    units : List[pd.DataFrame]
        The updated units table of each asset class, in the order given.
    bank_account : pd.DataFrame
        The bank account. The rebalancing is cash-neutral, so it changed only by float rounding
        and by the money for the purchases, which waits there until add_new_bonds spends it.
    sales : float
        Market value sold to bring the weights back inside their bands, or to the mix; the same
        amount was bought, apart from float rounding. 0.0 if no band was breached.
    purchases : Dict[AllocationCell, float]
        The amounts still to be spent on newly issued bonds, by asset class and sector. Empty if
        no band was breached or no bonds can be issued.
    breaches : List[AllocationBand]
        The bands still breached after rebalancing, which it could not reach on this date. The
        purchases count as made.
    """
    units: List[pd.DataFrame]
    bank_account: pd.DataFrame
    sales: float
    purchases: Dict[AllocationCell, float]
    breaches: List[AllocationBand]

    def purchases_of(self, asset_class: AssetClass) -> float:
        """
        Add up the purchases of newly issued bonds of one asset class over its sectors.

        Parameters
        ----------
        asset_class : AssetClass
            The asset class. Ex. asset_class = AssetClass.CORPORATE_BOND

        Returns
        -------
        float
            The amount to spend on new bonds of the asset class; 0.0 if none are bought.
        """
        return math.fsum(amount for (cell_class, _), amount in self.purchases.items() if cell_class is asset_class)


@dataclass(frozen=True)
class BandedPartition:
    """
    One way of splitting the cells of nearest_banded_values into groups, such as by asset class,
    with the band of each group as amounts rather than weights.

    Parameters
    ----------
    groups : npt.NDArray[np.int64]
        The group of each cell, numbered from 0.
    lower : npt.NDArray[np.float64]
        The lowest total of each group: its minimum weight times the portfolio total.
    upper : npt.NDArray[np.float64]
        The highest total of each group: its maximum weight times the portfolio total.
    """
    groups: npt.NDArray[np.int64]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]


def _project_on_partition(
    values: npt.NDArray[np.float64], sizes: npt.NDArray[np.float64], partition: BandedPartition, total: float
) -> npt.NDArray[np.float64]:
    """
    Nearest values to the given ones, adding up to total, whose group totals are inside the
    bands of one partition. Distance is the sum of each squared change divided by the cell's
    size, so every cell of a group changes by the same share of its size: the group is scaled.

    The share of group g is mu_g = clip(lam, (lower_g - Y_g) / S_g, (upper_g - Y_g) / S_g),
    where Y_g and S_g are the group's value and size and lam is the one number that makes the
    totals add up. The sum is piecewise linear and increasing in lam, so lam is found exactly
    between two of the clip points.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        Value of each cell to start from.
    sizes : npt.NDArray[np.float64]
        Size of each cell that changes are measured against, all above 0: the trading weights of
        nearest_banded_values.
    partition : BandedPartition
        The groups of the cells and their bands.
    total : float
        The total the new values must add up to.

    Returns
    -------
    npt.NDArray[np.float64]
        The new value of each cell.
    """
    group_count = len(partition.lower)
    group_values = np.bincount(partition.groups, weights=values, minlength=group_count)
    group_sizes = np.bincount(partition.groups, weights=sizes, minlength=group_count)
    low_share = (partition.lower - group_values) / group_sizes
    high_share = (partition.upper - group_values) / group_sizes

    clip_points: npt.NDArray[np.float64] = np.unique(np.concatenate([low_share, high_share]))
    totals: npt.NDArray[np.float64] = np.array(
        [float(np.sum(group_values + group_sizes * np.clip(point, low_share, high_share))) for point in clip_points],
        dtype=np.float64,
    )
    if total <= totals[0]:
        lam = float(clip_points[0])
    elif total >= totals[-1]:
        lam = float(clip_points[-1])
    else:
        i = int(np.searchsorted(totals, total))  # totals[i - 1] < total <= totals[i]
        step = totals[i] - totals[i - 1]
        lam = float(clip_points[i - 1] + (total - totals[i - 1]) * (clip_points[i] - clip_points[i - 1]) / step)
    shares: npt.NDArray[np.float64] = np.clip(lam, low_share, high_share)
    return values + sizes * shares[partition.groups]


def nearest_banded_values(
    sizes: npt.NDArray[np.float64],
    partitions: Sequence[BandedPartition],
    trading_weights: Optional[npt.NDArray[np.float64]] = None,
) -> npt.NDArray[np.float64]:
    """
    Find the new market value of each cell that puts every group of every partition inside its
    band, keeps the total, holds no negative value and trades as little as possible. Trading is
    measured as the sum over the cells of (change)^2 / (trading weight), where the trading weight
    of a cell is its market value before, unless trading_weights are given. So:

    - a group that breaches its band is traded back to the band edge, not beyond;
    - when one band alone is breached, every other group is scaled by the same percentage to
      pay for it, as trade() does with cash;
    - when an asset class band and a sector band pull on the same cells, the trades are shared
      between the cells so that each moves as little as it can, relative to its size.

    The constraints are three convex sets (the bands of the first partition with the total, the
    same for the second, and no negative values), and Dykstra's alternating projection
    algorithm finds the nearest point in all three at once: it projects on each in turn,
    carrying a correction for each set, which plain alternating projection lacks and needs to
    reach the nearest point rather than just some point. Each projection is exact
    (_project_on_partition, and clipping at 0). It stops when a round moves no value by more
    than BAND_CONVERGENCE of the total and every step of that round would end at the same point
    without its correction. While a correction still matters, the values can stand still for
    many rounds and then move on. It also stops after MAX_BAND_ITERATIONS rounds. Bands that
    cannot all be met end up breached, and the values are scaled to keep the total.

    Parameters
    ----------
    sizes : npt.NDArray[np.float64]
        Market value of each cell before rebalancing. All above 0, unless trading_weights are given.
    partitions : Sequence[BandedPartition]
        The ways the cells are grouped, each with the bands of its groups.
    trading_weights : npt.NDArray[np.float64], optional
        The trading weight of each cell, all above 0. The default is sizes. An empty cell has a
        size of 0, so it can only be bought if it is given a weight here.

    Returns
    -------
    npt.NDArray[np.float64]
        The new market value of each cell, adding up to the same total.
    """
    if trading_weights is None:
        trading_weights = sizes
    total = float(np.sum(sizes))
    # The steps of a round: one projection for each partition, and one on the non-negative values
    steps: List[Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]] = [
        partial(_project_on_partition, sizes=trading_weights, partition=partition, total=total)
        for partition in partitions
    ]
    steps.append(lambda amounts: np.maximum(amounts, 0.0, dtype=np.float64))
    values: npt.NDArray[np.float64] = np.array(sizes, dtype=np.float64)
    corrections: List[npt.NDArray[np.float64]] = [np.zeros_like(sizes) for _ in steps]
    for _ in range(MAX_BAND_ITERATIONS):
        points = [values]  # The values at the start of the round and after each step
        for k, step in enumerate(steps):
            point = step(points[-1] + corrections[k])
            corrections[k] = points[-1] + corrections[k] - point
            points.append(point)
        values = points[-1]
        stands_still = np.allclose(values, points[0], rtol=0.0, atol=BAND_CONVERGENCE * total)
        # Later rounds change the values again, unless every step ends at the same point without its correction
        if stands_still and all(
            np.allclose(step(before), after, rtol=0.0, atol=BAND_TOLERANCE * total)
            for step, before, after in zip(steps, points, points[1:])
        ):
            break
    # Exact already when the bands can be met; when they cannot, the last step may have lost some
    # of the total, which is spread back pro rata
    return values * (total / float(np.sum(values)))


def rebalance_to_bands(
    current_date: dt.date,
    bank_account: pd.DataFrame,
    asset_classes: Sequence[Holdings],
    position_asset_classes: Dict[str, AssetClass],
    asset_sectors: Dict[str, Sector],
    bands: AllocationBands,
    issuable_shares: Optional[Dict[AllocationCell, float]] = None,
) -> BandRebalance:
    """
    Bring the weight of every asset class and every sector that has a band back inside it, by
    selling what is above its maximum and buying what is below its minimum with the proceeds.
    main.py calls it right after trade(), on every date.

    Every position is in one asset class and one sector, so the positions fall into cells, such
    as the corporate bonds in Financials. nearest_banded_values finds the new value of each
    cell, and every position in a cell is scaled by the same percentage. Nothing is traded when
    every weight is already inside its band.

    In a cell of issuable_shares, newly issued bonds can be bought. When such a cell has to grow,
    the bonds already held keep their units, and the increase is returned in purchases, for the
    caller to spend on a new bond. The cell can also grow from nothing, once its last bond has
    matured. When trades are shared out, it then counts for its share of the minimum of its asset
    class: with a minimum of 10% on corporate bonds and a share of 35%, for 3.5% of the portfolio.
    A cell that still holds more than that counts for its value, like every other cell.

    The rebalancing is cash-neutral: what is sold pays for what is bought. The bank account takes
    only the float rounding, as in trade(), and holds the money for the purchases until they are
    made. Any other group with no position left cannot be bought, so a minimum on it stays
    breached; it and any other band that cannot be met are returned in breaches.

    Parameters
    ----------
    current_date : date
        The modelling date for this step.
    bank_account : DataFrame
        Cash balance at each modelling date (single row).
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class that is held, as for trade(). The units
        at current_date are updated in these tables.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    asset_sectors : Dict[str, Sector]
        The Sector of every position, keyed by asset_id.
    bands : AllocationBands
        The bands to meet. With no bands, nothing is traded.
    issuable_shares : Dict[AllocationCell, float], optional
        The cells in which newly issued bonds can be bought, each with its share of its asset
        class, such as NewBondAssumptions.issuable_shares(). By default there are none.

    Returns
    -------
    BandRebalance
        The units tables in the order given, the bank account, the market value sold, the
        amounts to spend on newly issued bonds and the bands still breached.

    Raises
    ------
    ValueError
        If a row of a units table has an asset_id with no asset class or no sector.
    """
    unchanged = BandRebalance([asset_class.units for asset_class in asset_classes], bank_account, 0.0, {}, [])
    if bands.is_empty():
        return unchanged
    breaches = allocation_band_breaches(asset_classes, position_asset_classes, asset_sectors, bands, current_date)
    if not breaches:
        return unchanged

    cell_values = cell_market_values(asset_classes, position_asset_classes, asset_sectors, current_date)
    total_market_value = portfolio_market_value(asset_classes, current_date)

    # What each cell counts for when trades are shared out: its value, but where new bonds can be
    # bought, at least its share of the minimum of its asset class
    issuable_shares = issuable_shares or {}
    trading_weights = dict(cell_values)
    for cell, share in issuable_shares.items():
        class_minimum = bands.band_of(cell[0]).min_weight * total_market_value
        trading_weights[cell] = max(cell_values.setdefault(cell, 0.0), share * class_minimum)
    # A cell that counts for nothing has nothing to scale or to buy, so it stays at 0 and is left out
    cells = [cell for cell, weight in trading_weights.items() if weight > 0]
    sizes = np.array([cell_values[cell] for cell in cells], dtype=np.float64)

    partitions: List[BandedPartition] = []
    for position, partition_bands in (
        (0, cast(Dict[AllocationGroup, AllocationBand], bands.asset_class_bands)),
        (1, cast(Dict[AllocationGroup, AllocationBand], bands.sector_bands)),
    ):
        if not partition_bands:
            continue
        group_list: List[AllocationGroup] = []
        for cell in cells:
            if cell[position] not in group_list:
                group_list.append(cell[position])
        lower = [partition_bands[group].min_weight if group in partition_bands else 0.0 for group in group_list]
        upper = [partition_bands[group].max_weight if group in partition_bands else 1.0 for group in group_list]
        partitions.append(
            BandedPartition(
                groups=np.array([group_list.index(cell[position]) for cell in cells], dtype=np.int64),
                lower=np.array(lower, dtype=np.float64) * float(np.sum(sizes)),
                upper=np.array(upper, dtype=np.float64) * float(np.sum(sizes)),
            )
        )

    new_values = nearest_banded_values(
        sizes, partitions, np.array([trading_weights[cell] for cell in cells], dtype=np.float64)
    )
    factors: Dict[AllocationCell, float] = {}
    purchases: Dict[AllocationCell, float] = {}
    for cell, new_value, size in zip(cells, new_values, sizes):
        if cell in issuable_shares and new_value >= size:
            # The bonds already held keep their units: the increase is for a newly issued one
            if new_value - size > MIN_PURCHASE_SHARE * total_market_value:
                purchases[cell] = float(new_value - size)
        else:
            factors[cell] = float(new_value / size)
    sales = math.fsum(float(size - new_value) for new_value, size in zip(new_values, sizes) if new_value < size)

    for asset_class in asset_classes:
        cell_factors = pd.Series(
            [
                factors.get((position_asset_classes[asset_id], asset_sectors[asset_id]), 1.0)
                for asset_id in cast(List[str], asset_class.units.index.tolist())
            ],
            index=asset_class.units.index,
            dtype=np.float64,
        )
        asset_class.units[current_date] = asset_class.units[current_date] * cell_factors
    # Cash-neutral: the bank account only takes the float rounding of the scaling, and the money
    # for the purchases until the new bonds are paid for
    bank_account[current_date] += total_market_value - portfolio_market_value(asset_classes, current_date)

    breaches = allocation_band_breaches(
        asset_classes, position_asset_classes, asset_sectors, bands, current_date, purchases
    )
    return BandRebalance(
        [asset_class.units for asset_class in asset_classes], bank_account, sales, purchases, breaches
    )


def rebalance_to_mix(
    current_date: dt.date,
    bank_account: pd.DataFrame,
    asset_classes: Sequence[Holdings],
    position_asset_classes: Dict[str, AssetClass],
    asset_sectors: Dict[str, Sector],
    bands: AllocationBands,
    mix: AssetMix,
    issuable_shares: Optional[Dict[AllocationCell, float]] = None,
) -> tuple[BandRebalance, bool]:
    """
    Bring every asset class to its weight in the mix that an investment manager chose, and every
    sector back inside its band. rebalance_to_bands does the trades, to bands that have the
    weights of the mix as both minimum and maximum.

    A mix from closest_mix can nearly always be reached. An exception is when two asset classes
    are only in one sector, and the band of that sector has no room for both weights. The sector
    band then comes first: the portfolio is only brought back inside the strategic bands, as in a
    run without a manager.

    Parameters
    ----------
    current_date : date
        The modelling date for this step.
    bank_account : DataFrame
        Cash balance at each modelling date (single row). It is not changed.
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class that is held, as for trade(). They are not
        changed.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    asset_sectors : Dict[str, Sector]
        The Sector of every position, keyed by asset_id.
    bands : AllocationBands
        The strategic allocation bands of the run.
    mix : AssetMix
        The weight of every asset class, from closest_mix.
    issuable_shares : Dict[AllocationCell, float], optional
        The cells in which newly issued bonds can be bought, as for rebalance_to_bands.

    Returns
    -------
    tuple[BandRebalance, bool]
        As for rebalance_to_bands, but in new tables and with the strategic bands that are still
        breached, and whether the mix was reached.
    """
    def rebalance_copies(target_bands: AllocationBands) -> BandRebalance:
        return rebalance_to_bands(
            current_date=current_date,
            bank_account=bank_account.copy(),
            asset_classes=[Holdings(asset_class.price, asset_class.units.copy()) for asset_class in asset_classes],
            position_asset_classes=position_asset_classes,
            asset_sectors=asset_sectors,
            bands=target_bands,
            issuable_shares=issuable_shares,
        )

    rebalance = rebalance_copies(bands_at_mix(mix, bands))
    if any(isinstance(band.group, AssetClass) for band in rebalance.breaches):
        return rebalance_copies(bands), False
    changed = [Holdings(asset_class.price, units) for asset_class, units in zip(asset_classes, rebalance.units)]
    breaches = allocation_band_breaches(
        changed, position_asset_classes, asset_sectors, bands, current_date, rebalance.purchases
    )
    return replace(rebalance, breaches=breaches), True


def cell_market_values(
    asset_classes: Sequence[Holdings],
    position_asset_classes: Dict[str, AssetClass],
    asset_sectors: Dict[str, Sector],
    as_of: dt.date,
) -> Dict[AllocationCell, float]:
    """
    Calculate the market value of each cell at a given date: of all positions in one asset class
    and one sector, such as the corporate bonds in Financials.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    asset_sectors : Dict[str, Sector]
        The Sector of every position, keyed by asset_id.
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).

    Returns
    -------
    Dict[AllocationCell, float]
        The market value of each cell that has a position, in the order the cells are first met.
        0.0 if every position in it was sold or repaid.
    """
    values: Dict[AllocationCell, float] = {}
    for asset_class in asset_classes:
        position_value = asset_class.units[as_of] * asset_class.price[as_of]
        for asset_id in cast(List[str], asset_class.units.index.tolist()):
            cell = (position_asset_classes[asset_id], asset_sectors[asset_id])
            values[cell] = values.get(cell, 0.0) + float(position_value.loc[asset_id])
    return values


def tradable_cells(
    asset_classes: Sequence[Holdings],
    position_asset_classes: Dict[str, AssetClass],
    asset_sectors: Dict[str, Sector],
    issuable_shares: Dict[AllocationCell, float],
    as_of: dt.date,
) -> Set[AllocationCell]:
    """
    Find the cells that can be bought at a given date. Trading only scales the positions that are
    held, so a cell in which nothing is held can only be bought if new bonds can be issued in it.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    asset_sectors : Dict[str, Sector]
        The Sector of every position, keyed by asset_id.
    issuable_shares : Dict[AllocationCell, float]
        The cells in which newly issued bonds can be bought, such as
        NewBondAssumptions.issuable_shares().
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).

    Returns
    -------
    Set[AllocationCell]
        The cells that are held or in which new bonds can be issued.
    """
    values = cell_market_values(asset_classes, position_asset_classes, asset_sectors, as_of)
    return {cell for cell, value in values.items() if value > 0} | set(issuable_shares)


def asset_class_market_values(
    asset_classes: Sequence[Holdings], position_asset_classes: Dict[str, AssetClass], as_of: dt.date
) -> Dict[AssetClass, float]:
    """
    Calculate the market value of each AssetClass at a given date, as sector_market_values does
    for sectors.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).

    Returns
    -------
    Dict[AssetClass, float]
        The market value of each AssetClass at as_of, keyed by every member in reporting order;
        0.0 for one with no position.

    Raises
    ------
    ValueError
        If a row of a units table has an asset_id that has no asset class.
    """
    values: Dict[AssetClass, float] = {group: 0.0 for group in AssetClass}
    for holdings in asset_classes:
        asset_ids = cast(List[str], holdings.units.index.tolist())
        missing_ids = [asset_id for asset_id in asset_ids if asset_id not in position_asset_classes]
        if missing_ids:
            raise ValueError(f"No asset class for asset ids: {', '.join(map(str, missing_ids))}")
        for group in AssetClass:
            group_ids = [asset_id for asset_id in asset_ids if position_asset_classes[asset_id] is group]
            if group_ids:
                values[group] += holdings_market_value(holdings.price.loc[group_ids], holdings.units.loc[group_ids], as_of)
    return values


def asset_class_returns(
    asset_classes: Sequence[Holdings],
    cash_flows: Sequence[Sequence[pd.DataFrame]],
    position_asset_classes: Dict[str, AssetClass],
    previous_date: dt.date,
    current_date: dt.date,
) -> AssetReturns:
    """
    Calculate the total return of each AssetClass over one period, as portfolio_total_return does
    for the whole portfolio: the change in market value plus the cash that the assets paid out.

    Must be called before the trades at current_date, while the units are still those that were
    held during the period.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio.
    cash_flows : Sequence[Sequence[pd.DataFrame]]
        For each entry of asset_classes, the tables with the cash flows of one unit (rows =
        asset_id, columns = dates), such as the coupons and the notionals of the bonds. Their
        columns up to current_date are the flows of this period, so they are the tables from
        before process_expired_cf.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    previous_date : dt.date
        Start of the period.
    current_date : dt.date
        End of the period.

    Returns
    -------
    AssetReturns
        The return of each AssetClass, in reporting order; None for one that was not held.
    """
    income: Dict[AssetClass, float] = {group: 0.0 for group in AssetClass}
    for holdings, tables in zip(asset_classes, cash_flows):
        for table in tables:
            for paid_on in calculate_expired_dates(cast(List[dt.date], table.columns.tolist()), current_date):
                paid = holdings.units[current_date] * table[paid_on]
                for asset_id, amount in zip(cast(List[str], paid.index.tolist()), cast(List[float], paid.tolist())):
                    income[position_asset_classes[asset_id]] += amount
    start = asset_class_market_values(asset_classes, position_asset_classes, previous_date)
    end = asset_class_market_values(asset_classes, position_asset_classes, current_date)
    return {
        group: portfolio_total_return(start[group], end[group], income[group]) if start[group] > 0 else None
        for group in AssetClass
    }


def allocation_band_breaches(
    asset_classes: Sequence[Holdings],
    position_asset_classes: Dict[str, AssetClass],
    asset_sectors: Dict[str, Sector],
    bands: AllocationBands,
    as_of: dt.date,
    purchases: Optional[Dict[AllocationCell, float]] = None,
) -> List[AllocationBand]:
    """
    List the bands whose group has a weight outside the band at a given date. The weights are
    shares of portfolio_market_value, cash excluded. With no invested assets, nothing is breached.

    Parameters
    ----------
    asset_classes : Sequence[Holdings]
        The price and units tables of each asset class in the portfolio.
    position_asset_classes : Dict[str, AssetClass]
        The AssetClass of every position, keyed by asset_id.
    asset_sectors : Dict[str, Sector]
        The Sector of every position, keyed by asset_id.
    bands : AllocationBands
        The bands to check.
    as_of : dt.date
        Valuation date (column name in the price and units DataFrames).
    purchases : Dict[AllocationCell, float], optional
        Amounts by asset class and sector that are still to be spent on newly issued bonds. The
        weights are those after the purchases.

    Returns
    -------
    List[AllocationBand]
        The breached bands, in the order of bands.bands().
    """
    if bands.is_empty():
        return []
    purchases = purchases or {}
    total = portfolio_market_value(asset_classes, as_of) + sum(purchases.values())
    if not total > 0:
        return []
    weights: Dict[AllocationGroup, float] = {}
    for group, value in asset_class_market_values(asset_classes, position_asset_classes, as_of).items():
        weights[group] = value / total
    for group, value in sector_market_values(asset_classes, asset_sectors, as_of).items():
        weights[group] = value / total
    for cell, amount in purchases.items():
        for group in cell:
            weights[group] += amount / total
    return [band for band in bands.bands() if not band.contains(weights[band.group], BAND_TOLERANCE)]


@dataclass(frozen=True)
class BondTables:
    """
    The five bond tables of the main loop. Every table has one row per asset_id, for the same
    bonds in the same order. As in Holdings, the tables are the caller's own DataFrames.

    Parameters
    ----------
    price : pd.DataFrame
        Price of each bond, with one column per modelling date.
    zspread : pd.DataFrame
        Z-spread of each bond, in a single column.
    units : pd.DataFrame
        Units held of each bond, with one column per modelling date.
    coupons : pd.DataFrame
        Coupons per unit that are still to be paid, with one column per payment date.
    notionals : pd.DataFrame
        Notional repayments per unit that are still to be paid, with one column per payment date.
    """
    price: pd.DataFrame
    zspread: pd.DataFrame
    units: pd.DataFrame
    coupons: pd.DataFrame
    notionals: pd.DataFrame


def _add_rows(table: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Add rows below a table that has dates as columns. The result has the dates of both, in order.
    Where the table or the new rows did not have a date, such as a modelling date before the new
    bonds were issued, their rows hold 0 on it.

    Parameters
    ----------
    table : pd.DataFrame
        The table to add to.
    new_rows : pd.DataFrame
        The rows to add, with dates as columns too.

    Returns
    -------
    pd.DataFrame
        A new table with the rows of the table first and the new rows below them.
    """
    old_dates = cast(List[dt.date], table.columns.tolist())
    new_dates = cast(List[dt.date], new_rows.columns.tolist())
    columns: Dict[dt.date, List[float]] = {}
    for a_date in sorted({*old_dates, *new_dates}):
        old_values = table[a_date].tolist() if a_date in old_dates else [0.0] * len(table)
        new_values = new_rows[a_date].tolist() if a_date in new_dates else [0.0] * len(new_rows)
        columns[a_date] = old_values + new_values
    return pd.DataFrame(columns, index=[*table.index, *new_rows.index])


def add_new_bonds(
    current_date: dt.date, bank_account: pd.DataFrame, bond_tables: BondTables, new_bonds: Sequence[FixedCouponBond]
) -> tuple[BondTables, pd.DataFrame]:
    """
    Add bonds that are issued and bought at the current date to the bond tables, and pay for them
    from the bank account. From then on they are like any other bond: they pay coupons, are
    repriced, traded and repaid.

    Parameters
    ----------
    current_date : date
        The modelling date, which is the issue date of the new bonds.
    bank_account : DataFrame
        Cash balance at each modelling date (single row).
    bond_tables : BondTables
        The tables of the bonds in the portfolio.
    new_bonds : Sequence[FixedCouponBond]
        The new positions, each with its units and with its price at current_date as market_price,
        such as the output of create_new_bonds.

    Returns
    -------
    tuple[BondTables, pd.DataFrame]
        New tables with one more row for each new bond, and the updated bank_account DataFrame.
        Without new bonds, both are returned as they are.

    Raises
    ------
    ValueError
        If the asset id of a new bond is already in the tables, or is used by two new bonds.
    """
    if not new_bonds:
        return bond_tables, bank_account
    new_ptf = BondPortfolio(bonds_by_asset_id(new_bonds))
    used_ids = [asset_id for asset_id in new_ptf.bonds if asset_id in bond_tables.units.index]
    if used_ids:
        raise ValueError(f"New bonds have an asset id that is already in use: {', '.join(used_ids)}")

    price, zspread, units = new_ptf.init_bond_portfolio_to_dataframe(modelling_date=current_date)
    zspread.columns = bond_tables.zspread.columns
    # From the day after issue: generate_coupon_dates counts the issue date as a coupon date
    cpn_flows = new_ptf.create_coupon_flows(modelling_date=current_date + dt.timedelta(days=1))
    not_flows = new_ptf.create_maturity_flows()
    coupons = create_cashflow_dataframe(cpn_flows, new_ptf.unique_dates_profile(cpn_flows))
    notionals = create_cashflow_dataframe(not_flows, new_ptf.unique_dates_profile(not_flows))

    bond_tables = BondTables(
        price=_add_rows(bond_tables.price, price),
        zspread=_add_rows(bond_tables.zspread, zspread),
        units=_add_rows(bond_tables.units, units),
        coupons=_add_rows(bond_tables.coupons, coupons),
        notionals=_add_rows(bond_tables.notionals, notionals),
    )
    bank_account[current_date] -= holdings_market_value(price, units, current_date)
    return bond_tables, bank_account


@dataclass(frozen=True)
class PolicyTables:
    """
    The three state tables of a group of unit-linked policies. Every table has one row per
    policy_id and one column per modelling date, for the same policies in the same order. As in
    BondTables, the tables are the caller's own DataFrames.

    Parameters
    ----------
    mv : pd.DataFrame
        Market value of each policy.
    gv : pd.DataFrame
        Guaranteed value of each policy.
    premium : pd.DataFrame
        Yearly premium of each policy.
    """
    mv: pd.DataFrame
    gv: pd.DataFrame
    premium: pd.DataFrame


def add_new_policies(
    current_date: dt.date,
    policy_tables: PolicyTables,
    policies: Dict[int, UnitLinkedPolicy],
    new_policies: Sequence[UnitLinkedPolicy],
) -> tuple[PolicyTables, Dict[int, UnitLinkedPolicy]]:
    """
    Add policies that are sold at the current date to the policy tables, at their opening values.
    From the next period on they are like any other policy. The premiums the customers pay on
    joining are not booked here (see new_business_premium).

    Parameters
    ----------
    current_date : date
        The modelling date on which the customers join.
    policy_tables : PolicyTables
        The tables of the policies in force, with a column for current_date.
    policies : Dict[int, UnitLinkedPolicy]
        Every policy the tables have held, including those that have since died or lapsed.
    new_policies : Sequence[UnitLinkedPolicy]
        The policies to add, such as the output of create_new_policies.

    Returns
    -------
    tuple[PolicyTables, Dict[int, UnitLinkedPolicy]]
        New tables with one more row for each new policy, holding 0 on the dates before it joined,
        and a new dictionary with the new policies added. Without new policies, both are returned
        as they are.

    Raises
    ------
    ValueError
        If a new policy has an id that is already in use, or that another new policy has too.
    """
    if not new_policies:
        return policy_tables, policies
    added: Dict[int, UnitLinkedPolicy] = {}
    for policy in new_policies:
        if policy.policy_id in policies or policy.policy_id in added:
            raise ValueError(f"New policy has a policy id that is already in use: {policy.policy_id}")
        added[policy.policy_id] = policy

    mv, gv, premium = UnitLinkedPortfolio(added).init_policy_state_to_dataframe(modelling_date=current_date)
    policy_tables = PolicyTables(
        mv=_add_rows(policy_tables.mv, mv),
        gv=_add_rows(policy_tables.gv, gv),
        premium=_add_rows(policy_tables.premium, premium),
    )
    return policy_tables, {**policies, **added}


def exit_draws(random_seed: int, proj_period: int, exit_type: str) -> Callable[[int], float]:
    """
    Create the random draws that decide which policies die, or which lapse, in one period. The draw
    of a policy follows only from the seed, the period, the type of exit and its own id. So another
    policy that leaves, or a new one that is sold, never changes it, and two runs with different
    lapse or mortality rates differ only by those rates.

    Parameters
    ----------
    random_seed : int
        Base seed for reproducible draws, from Parameters.csv.
    proj_period : int
        Projection period index, which gives every period its own draws.
    exit_type : str
        What the draws decide: "Death" or "Lapse".

    Returns
    -------
    Callable[[int], float]
        A function that gives the draw of a policy id: a number from 0 up to, but not including, 1.
    """
    # A hash gives the same number on every computer, and is much faster than a new random.Random
    # for every policy
    period_hash = hashlib.blake2b(f"{random_seed} {proj_period} {exit_type} ".encode(), digest_size=8)

    def draw(policy_id: int) -> float:
        policy_hash = period_hash.copy()
        policy_hash.update(str(policy_id).encode())
        # The first 53 of the 64 bits, which is what a float can hold. With all of them, the largest
        # numbers would be rounded up to 1
        return (int.from_bytes(policy_hash.digest(), "big") >> 11) / 2 ** 53

    return draw


def capitalize_policies(mv_df: pd.DataFrame, current_date: dt.date, portfolio_return: float) -> pd.DataFrame:
    """
    Capitalize active policy MV by the period portfolio return. The guaranteed value does not
    follow the portfolio (see grow_guarantees).

    Parameters
    ----------
    mv_df: pd.DataFrame
        Market-value state matrix.
    current_date: date
        Current modelling date column.
    portfolio_return: float
        Period portfolio return from the asset MTM step.

    Returns
    -------
    pd.DataFrame
        Updated mv_df.
    """
    # One operation per column, not one .loc write per policy: the per-policy arithmetic is the
    # same, so the values are identical, but a cell-by-cell write costs a full pandas lookup each
    mv_df[current_date] = mv_df[current_date] * (1.0 + portfolio_return)
    return mv_df


def apply_premiums(
    mv_df: pd.DataFrame,
    premium_df: pd.DataFrame,
    fund: UnitLinkedFund,
    current_date: dt.date,
    time: float,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """
    Grow premiums, allocate net to MV, and record gross premium and entry fee cash.

    Parameters
    ----------
    mv_df: pd.DataFrame
        Market-value state matrix.
    premium_df: pd.DataFrame
        Premium state matrix.
    fund: UnitLinkedFund
        Fund parameters (premium_growth, entry_fee).
    current_date: date
        Current modelling date column.
    time: float
        Elapsed year fraction for the period.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, float, float]
        Updated mv_df, premium_df, total gross premium, and total entry fee.
    """
    # Whole-column operations (see capitalize_policies). The totals are a running sum in policy id
    # order, as the per-policy loop this replaced kept them, so they round exactly the same way.
    gross = premium_df.loc[mv_df.index, current_date] * ((1.0 + fund.premium_growth) ** time)
    entry = gross * fund.entry_fee
    premium_df.loc[mv_df.index, current_date] = gross
    mv_df[current_date] = mv_df[current_date] + (gross - entry)
    return mv_df, premium_df, running_total(gross), running_total(entry)


def grow_guarantees(
    gv_df: pd.DataFrame,
    premium_df: pd.DataFrame,
    policies: Dict[int, UnitLinkedPolicy],
    fund: UnitLinkedFund,
    current_date: dt.date,
    time: float,
) -> pd.DataFrame:
    """
    Grow the GV of the guaranteed policies by the guaranteed rate, and add the premium of the
    period after the entry fee. The portfolio return and the admin fee do not change GV, so the
    promise to the customer holds when markets fall. Runs after apply_premiums, which sets the
    premium of the period.

    Parameters
    ----------
    gv_df: pd.DataFrame
        Guaranteed-value state matrix.
    premium_df: pd.DataFrame
        Premium state matrix, with the gross premium of the period, for the same policies as gv_df.
    policies: dict[int, UnitLinkedPolicy]
        Static policy metadata including is_guaranteed.
    fund: UnitLinkedFund
        Fund parameters (guaranteed_rate, entry_fee).
    current_date: date
        Current modelling date column.
    time: float
        Elapsed year fraction for the period.

    Returns
    -------
    pd.DataFrame
        Updated gv_df. The policies without a guarantee keep their GV of 0.
    """
    guaranteed = np.fromiter((policies[policy_id].is_guaranteed for policy_id in gv_df.index), dtype=bool, count=len(gv_df.index))
    gross = premium_df.loc[guaranteed, current_date]
    net = gross - gross * fund.entry_fee
    growth = (1.0 + fund.guaranteed_rate) ** time
    gv_df.loc[guaranteed, current_date] = gv_df.loc[guaranteed, current_date] * growth + net
    return gv_df


def apply_admin_fees(
    mv_df: pd.DataFrame,
    fund: UnitLinkedFund,
    current_date: dt.date,
    time: float,
) -> tuple[pd.DataFrame, float]:
    """
    Deduct period-scaled admin fees from MV of active policies.

    Parameters
    ----------
    mv_df: pd.DataFrame
        Market-value state matrix.
    fund: UnitLinkedFund
        Fund parameters (admin_fee).
    current_date: date
        Current modelling date column.
    time: float
        Elapsed year fraction for the period.

    Returns
    -------
    tuple[pd.DataFrame, float]
        Updated mv_df and total admin fee cash.
    """
    fee_factor = 1.0 - ((1.0 - fund.admin_fee) ** time)
    # Whole-column operations, totals in policy id order (see apply_premiums)
    fee = mv_df[current_date] * fee_factor
    mv_df[current_date] = mv_df[current_date] - fee
    return mv_df, running_total(fee)


def apply_mortality(
    mv_df: pd.DataFrame,
    gv_df: pd.DataFrame,
    premium_df: pd.DataFrame,
    policies: Dict[int, UnitLinkedPolicy],
    society: Society,
    current_date: dt.date,
    time: float,
    draw: Callable[[int], float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, int]:
    """
    Stochastic mortality sampling: pay out full MV and remove the policy's row from every
    state matrix if drawn against period-scaled q, so it cannot be re-funded by a later
    premium/fee step or sampled again in a future period.

    Parameters
    ----------
    mv_df: pd.DataFrame
        Market-value state matrix.
    gv_df: pd.DataFrame
        Guaranteed-value state matrix.
    premium_df: pd.DataFrame
        Premium state matrix.
    policies: dict[int, UnitLinkedPolicy]
        Static policy metadata for age and sex.
    society: Society
        Mortality tables.
    current_date: date
        Current modelling date column.
    time: float
        Elapsed year fraction.
    draw: Callable[[int], float]
        The random draw of each policy id, from exit_draws.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, int]
        Updated mv_df, gv_df, premium_df (dead policies removed), death benefit total, and death count.
    """
    death_total = 0.0
    death_ids: List[int] = []
    policy_values = mv_df[current_date]
    q_periods: Dict[tuple[int, bool], float] = {}
    for policy_id in sorted(mv_df.index):
        policy = policies[policy_id]
        group = (policy.age_at(current_date), policy.is_female)
        if group not in q_periods:
            q_periods[group] = 1.0 - ((1.0 - society.mortality_rate(*group)) ** time)
        if draw(policy_id) < q_periods[group]:
            death_total += float(policy_values.loc[policy_id])
            death_ids.append(policy_id)
    mv_df = mv_df.drop(index=death_ids)
    gv_df = gv_df.drop(index=death_ids)
    premium_df = premium_df.drop(index=death_ids)
    return mv_df, gv_df, premium_df, death_total, len(death_ids)


def apply_lapse(
    mv_df: pd.DataFrame,
    gv_df: pd.DataFrame,
    premium_df: pd.DataFrame,
    fund: UnitLinkedFund,
    current_date: dt.date,
    time: float,
    draw: Callable[[int], float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, int]:
    """
    Stochastic lapse sampling on survivors: pay out full MV and remove the policy's row from
    every state matrix if drawn against period-scaled lapse, so it cannot be re-funded by a
    later premium/fee step or sampled again in a future period.

    Parameters
    ----------
    mv_df: pd.DataFrame
        Market-value state matrix.
    gv_df: pd.DataFrame
        Guaranteed-value state matrix.
    premium_df: pd.DataFrame
        Premium state matrix.
    fund: UnitLinkedFund
        Fund parameters (lapse_rate).
    current_date: date
        Current modelling date column.
    time: float
        Elapsed year fraction.
    draw: Callable[[int], float]
        The random draw of each policy id, from exit_draws.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, int]
        Updated mv_df, gv_df, premium_df (lapsed policies removed), surrender total, and lapse count.
    """
    lapse_period = 1.0 - ((1.0 - fund.lapse_rate) ** time)
    surrender_total = 0.0
    lapse_ids: List[int] = []
    for policy_id in sorted(mv_df.index):
        if draw(policy_id) < lapse_period:
            surrender_total += float(mv_df[current_date].loc[policy_id])
            lapse_ids.append(policy_id)
    mv_df = mv_df.drop(index=lapse_ids)
    gv_df = gv_df.drop(index=lapse_ids)
    premium_df = premium_df.drop(index=lapse_ids)
    return mv_df, gv_df, premium_df, surrender_total, len(lapse_ids)


def find_policy_exits(
    mv_before: pd.DataFrame,
    mv_after: pd.DataFrame,
    gv_before: pd.DataFrame,
    current_date: dt.date,
    exit_type: str,
    guarantee_covered: bool,
) -> List[PolicyExit]:
    """
    Identify the policies removed by a mortality or lapse step and what each one was paid: its MV
    from the fund and, if the guarantee covers this type of exit, what GV is above MV from the insurer.

    Parameters
    ----------
    mv_before: pd.DataFrame
        Market-value state matrix before the step.
    mv_after: pd.DataFrame
        Market-value state matrix after the step.
    gv_before: pd.DataFrame
        Guaranteed-value state matrix before the step, with the same policies as mv_before.
    current_date: date
        Current modelling date column.
    exit_type: str
        How the policies left: "Death" or "Lapse".
    guarantee_covered: bool
        Whether the insurer pays the guarantee on this type of exit.

    Returns
    -------
    List[PolicyExit]
        One entry per removed policy, ordered by policy_id.
    """
    exits: List[PolicyExit] = []
    policy_id: int
    for policy_id in sorted(mv_before.index):
        if policy_id not in mv_after.index:
            market_value = float(mv_before[current_date].loc[policy_id])
            guarantee_paid = 0.0
            if guarantee_covered:
                # GV is 0 for a policy without a guarantee
                guarantee_paid = max(float(gv_before[current_date].loc[policy_id]) - market_value, 0.0)
            exits.append(PolicyExit(policy_id, exit_type, market_value + guarantee_paid, guarantee_paid))
    return exits


def record_policy_history(
    current_date: dt.date,
    mv_df: pd.DataFrame,
    exits: List[PolicyExit],
    policies: Dict[int, UnitLinkedPolicy],
) -> List[Dict[str, object]]:
    """
    Build one history row per policy that was in force during the period. A policy that exits is
    removed from mv_df, so this is the only record of its path once the run has finished.

    Parameters
    ----------
    current_date: date
        Modelling date of the rows.
    mv_df: pd.DataFrame
        Market-value state matrix after the period, holding only the policies still in force.
    exits: List[PolicyExit]
        Policies that left during the period.
    policies: dict[int, UnitLinkedPolicy]
        Static policy metadata including is_guaranteed.

    Returns
    -------
    List[Dict[str, object]]
        Rows with Date, Policy_ID, Is_Guaranteed, Closing_MV, Exit_Type, Amount_Paid and
        Guarantee_Paid, the part of Amount_Paid that the insurer paid.
    """
    rows: List[Dict[str, object]] = []
    policy_id: int
    policy_values = mv_df[current_date].to_dict()
    for policy_id in sorted(policy_values):
        rows.append({
            "Date": current_date,
            "Policy_ID": policy_id,
            "Is_Guaranteed": policies[policy_id].is_guaranteed,
            "Closing_MV": float(policy_values[policy_id]),
            "Exit_Type": "",
            "Amount_Paid": 0.0,
            "Guarantee_Paid": 0.0,
        })
    for policy_exit in exits:
        rows.append({
            "Date": current_date,
            "Policy_ID": policy_exit.policy_id,
            "Is_Guaranteed": policies[policy_exit.policy_id].is_guaranteed,
            "Closing_MV": 0.0,
            "Exit_Type": policy_exit.exit_type,
            "Amount_Paid": policy_exit.amount_paid,
            "Guarantee_Paid": policy_exit.guarantee_paid,
        })
    return rows


def process_unit_linked_period(
    current_date: dt.date,
    previous_date: dt.date,
    portfolio_return: float,
    time: float,
    mv_df: pd.DataFrame,
    gv_df: pd.DataFrame,
    premium_df: pd.DataFrame,
    policies: Dict[int, UnitLinkedPolicy],
    fund: UnitLinkedFund,
    society: Society,
    random_seed: int,
    proj_period: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, float], List[PolicyExit]]:
    """
    Run one unit-linked period: carry forward, capitalize, premiums, guarantees, fees, mortality, lapse.

    Parameters
    ----------
    :type current_date: date
        New modelling date.
    :type previous_date: date
        Previous modelling date to carry forward from.
    :type portfolio_return: float
        Period portfolio return from asset MTM.
    :type time: float
        Elapsed year fraction.
    :type mv_df: pd.DataFrame
        Market-value state matrix.
    :type gv_df: pd.DataFrame
        Guaranteed-value state matrix.
    :type premium_df: pd.DataFrame
        Premium state matrix.
    :type policies: dict[int, UnitLinkedPolicy]
        Static policy metadata.
    :type fund: UnitLinkedFund
        Fund parameters.
    :type society: Society
        Mortality tables.
    :type random_seed: int
        Base seed for reproducible draws.
    :type proj_period: int
        Projection period index used with random_seed.

    Returns
    -------
    :rtype: tuple
        Updated mv_df, gv_df, premium_df, a cashflow dict with absolute amounts, and the list of
        policies that left during the period. In the dict, death and surrender are what the fund paid,
        and death_guarantee and lapse_guarantee what the insurer has to add to it.
    """
    mv_df[current_date] = mv_df[previous_date]
    gv_df[current_date] = gv_df[previous_date]
    premium_df[current_date] = premium_df[previous_date]

    reserve_before_return = sum_series(mv_df[current_date])
    mv_df = capitalize_policies(mv_df, current_date, portfolio_return)
    return_credited = sum_series(mv_df[current_date]) - reserve_before_return

    mv_df, premium_df, gross_premium, entry_fee = apply_premiums(
        mv_df, premium_df, fund, current_date, time
    )
    gv_df = grow_guarantees(gv_df, premium_df, policies, fund, current_date, time)
    mv_df, admin_fee = apply_admin_fees(mv_df, fund, current_date, time)

    mv_before_mortality, gv_before_mortality = mv_df, gv_df
    mv_df, gv_df, premium_df, death, deaths = apply_mortality(
        mv_df, gv_df, premium_df, policies, society, current_date, time, exit_draws(random_seed, proj_period, "Death")
    )
    death_exits = find_policy_exits(
        mv_before_mortality, mv_df, gv_before_mortality, current_date, "Death", fund.guarantee_on_death
    )

    mv_before_lapse, gv_before_lapse = mv_df, gv_df
    mv_df, gv_df, premium_df, surrender, lapses = apply_lapse(
        mv_df, gv_df, premium_df, fund, current_date, time, exit_draws(random_seed, proj_period, "Lapse")
    )
    lapse_exits = find_policy_exits(
        mv_before_lapse, mv_df, gv_before_lapse, current_date, "Lapse", fund.guarantee_on_lapse
    )

    in_force = int(mv_df.shape[0])
    cashflows: Dict[str, float] = {
        "return_credited": float(return_credited),
        "gross_premium": float(gross_premium),
        "entry_fee": float(entry_fee),
        "admin_fee": float(admin_fee),
        "death": float(death),
        "surrender": float(surrender),
        "death_guarantee": sum((policy_exit.guarantee_paid for policy_exit in death_exits), 0.0),
        "lapse_guarantee": sum((policy_exit.guarantee_paid for policy_exit in lapse_exits), 0.0),
        "deaths": float(deaths),
        "lapses": float(lapses),
        "in_force": float(in_force),
    }
    return mv_df, gv_df, premium_df, cashflows, death_exits + lapse_exits
