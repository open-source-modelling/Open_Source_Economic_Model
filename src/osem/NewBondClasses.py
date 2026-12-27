from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from osem.AllocationClasses import AllocationCell, AssetClass
from osem.BondClasses import BondPortfolio, CorpBond, GovBond
from osem.CurvesClass import Curves
from osem.FrequencyClass import Frequency
from osem.SectorClass import Sector


@dataclass(frozen=True)
class NewCorporateBondTerms:
    """
    The terms on which newly issued corporate bonds of one sector are bought during the
    projection: one row of the new corporate bond file, read with get_new_corporate_bonds. The
    coupon is not part of the terms: it is set when a bond is issued (see create_new_bond).

    Parameters
    ----------
    sector: Sector
        Sector of the issuers, never Government. Ex. sector = Sector.FINANCIALS
    term_years: int
        Whole years from the issue date to the maturity date, at least 1. Ex. term_years = 10
    frequency: Frequency
        Number of coupons paid a year. Ex. frequency = Frequency.ANNUAL
    """
    sector: Sector
    term_years: int
    frequency: Frequency

    def __post_init__(self) -> None:
        if self.sector is Sector.GOVERNMENT:
            raise ValueError("New corporate bonds cannot be in the Government sector, which only holds government bonds")
        if not self.term_years > 0:
            raise ValueError(f"The term of new {self.sector} bonds must be at least 1 year, not {self.term_years}")


@dataclass(frozen=True)
class NewGovernmentBondTerms:
    """
    The terms on which newly issued government bonds are bought during the projection: the only
    row of the new government bond file, read with get_new_government_bonds. The coupon is set
    when a bond is issued, as for NewCorporateBondTerms.

    Parameters
    ----------
    issuer_country: str
        Issuer_Country of the new bonds, a label as on every GovBond. Ex. issuer_country = "Generic"
    term_years: int
        Whole years from the issue date to the maturity date, at least 1. Ex. term_years = 15
    frequency: Frequency
        Number of coupons paid a year. Ex. frequency = Frequency.ANNUAL
    """
    issuer_country: str
    term_years: int
    frequency: Frequency

    def __post_init__(self) -> None:
        if not self.issuer_country.strip():
            raise ValueError("Issuer country of new government bonds cannot be empty")
        if not self.term_years > 0:
            raise ValueError(f"The term of new government bonds must be at least 1 year, not {self.term_years}")


# The terms of one new bond, corporate or government
NewBondTerms = Union[NewCorporateBondTerms, NewGovernmentBondTerms]


@dataclass(frozen=True)
class NewBondAssumptions:
    """
    What the model assumes about newly issued bonds, taken from the bonds held at the modelling
    date (see derive_new_bond_assumptions). Corporate and government bonds are kept apart. The
    spreads stay the same for the whole run, as the calibrated z-spreads of the existing bonds do,
    unless a scenario changes both.

    Parameters
    ----------
    corporate_spreads: Dict[Sector, float]
        Z-spread of a new corporate bond of each sector in the new corporate bond file. Ex.
        {Sector.FINANCIALS: 0.0048}
    corporate_shares: Dict[Sector, float]
        How the starting corporate bonds of these sectors are split between them, by market
        value. The shares add up to 1. Ex. {Sector.FINANCIALS: 0.35, Sector.ENERGY: 0.65}
    government_spread: Optional[float]
        Z-spread of a new government bond; None if no new government bonds are bought
    """
    corporate_spreads: Dict[Sector, float]
    corporate_shares: Dict[Sector, float]
    government_spread: Optional[float]

    def issuable_shares(self) -> Dict[AllocationCell, float]:
        """
        List where newly issued bonds can be bought, for rebalance_to_bands.

        Parameters
        ----------
        self: NewBondAssumptions

        Returns
        -------
        Dict[AllocationCell, float]
            The asset class and sector of each kind of new bond, with its share of the asset
            class: corporate_shares for the corporate bonds, and 1 for the government bonds,
            which are all in one sector. Empty if no new bonds are bought.
        """
        shares: Dict[AllocationCell, float] = {
            (AssetClass.CORPORATE_BOND, sector): share for sector, share in self.corporate_shares.items()
        }
        if self.government_spread is not None:
            shares[(AssetClass.GOVERNMENT_BOND, Sector.GOVERNMENT)] = 1.0
        return shares

    def with_corporate_spread_change(self, change: float) -> "NewBondAssumptions":
        """
        Change the spread of new corporate bonds in every sector, as a scenario does.

        Parameters
        ----------
        self: NewBondAssumptions
        change: float
            The change of the spreads as a decimal. Ex. change = 0.02 for two percentage points more

        Returns
        -------
        NewBondAssumptions
            The assumptions from then on. The ones that the method is called on stay the same.
        """
        spreads = {sector: spread + change for sector, spread in self.corporate_spreads.items()}
        return replace(self, corporate_spreads=spreads)

    def average_corporate_spread(self) -> Optional[float]:
        """
        Average the spreads of new corporate bonds over their sectors, weighted by corporate_shares.

        Parameters
        ----------
        self: NewBondAssumptions

        Returns
        -------
        Optional[float]
            The average z-spread; None if no new corporate bonds are bought
        """
        if not self.corporate_spreads:
            return None
        return sum(self.corporate_shares[sector] * spread for sector, spread in self.corporate_spreads.items())


def starting_value_and_spread(
    asset_ids: List[str], zspreads: pd.Series, market_values: pd.Series, description: str
) -> Tuple[float, float]:
    """
    Add up the market values of a group of bonds held at the modelling date, and average their
    calibrated z-spreads, weighted by market value.

    Parameters
    ----------
    asset_ids: List[str]
        The asset ids of the bonds in the group
    zspreads: pd.Series
        Calibrated z-spread of each bond, indexed by asset_id
    market_values: pd.Series
        Market value of each bond at the modelling date, indexed by asset_id
    description: str
        What the group holds, used in the error message. Ex. "Financials corporate bond"

    Returns
    -------
    Tuple[float, float]
        The market value and the average z-spread of the group

    Raises
    ------
    ValueError
        If the group has no market value, such as a group without bonds, so it gives no spread
    """
    values = np.asarray(market_values.loc[asset_ids], dtype=np.float64)
    total_value = float(np.sum(values))
    if not total_value > 0:
        raise ValueError(
            f"The portfolio holds no {description} at the modelling date to take the spread of new ones from. "
            f"Remove their row from the new bond file, or add such a bond to the portfolio"
        )
    spreads = np.asarray(zspreads.loc[asset_ids], dtype=np.float64)
    return total_value, float(np.sum(values * spreads)) / total_value


def derive_new_bond_assumptions(
    bond_portfolio: BondPortfolio,
    zspreads: pd.Series,
    market_values: pd.Series,
    corporate_terms: Dict[Sector, NewCorporateBondTerms],
    government_terms: Optional[NewGovernmentBondTerms],
) -> NewBondAssumptions:
    """
    Take the assumptions for newly issued bonds from the bonds held at the modelling date. New
    corporate bonds of a sector get the average z-spread of the corporate bonds held in that
    sector, and new government bonds that of the government bonds held, weighted by market value.

    Parameters
    ----------
    bond_portfolio: BondPortfolio
        The bonds held at the modelling date
    zspreads: pd.Series
        Calibrated z-spread of each bond, indexed by asset_id: the column of bd_zspread_df
    market_values: pd.Series
        Market value of each bond at the modelling date, indexed by asset_id
    corporate_terms: Dict[Sector, NewCorporateBondTerms]
        The terms of new corporate bonds by sector, from get_new_corporate_bonds
    government_terms: Optional[NewGovernmentBondTerms]
        The terms of new government bonds, from get_new_government_bonds

    Returns
    -------
    NewBondAssumptions
        The spread and the share of each sector in corporate_terms, and the government spread

    Raises
    ------
    ValueError
        If a sector in corporate_terms has no corporate bond at the modelling date, or there are
        government_terms but no government bond
    """
    sectors = bond_portfolio.sectors()
    corporate_ids = bond_portfolio.asset_ids_of(CorpBond)
    corporate_values: Dict[Sector, float] = {}
    corporate_spreads: Dict[Sector, float] = {}
    for sector in corporate_terms:
        asset_ids = [asset_id for asset_id in corporate_ids if sectors[asset_id] is sector]
        corporate_values[sector], corporate_spreads[sector] = starting_value_and_spread(
            asset_ids, zspreads, market_values, f"{sector} corporate bond"
        )
    corporate_total = sum(corporate_values.values())

    government_spread: Optional[float] = None
    if government_terms is not None:
        _, government_spread = starting_value_and_spread(
            bond_portfolio.asset_ids_of(GovBond), zspreads, market_values, "government bond"
        )

    return NewBondAssumptions(
        corporate_spreads=corporate_spreads,
        corporate_shares={sector: value / corporate_total for sector, value in corporate_values.items()},
        government_spread=government_spread,
    )


def create_new_bond(
    terms: NewBondTerms, spread: float, issue_date: date, amount: float, proj_period: int, curves: Curves
) -> Union[CorpBond, GovBond]:
    """
    Create the bond position that results from investing an amount in a newly issued bond on its
    issue date. The bond has a notional of 100 and pays the coupon rate at which it is worth 100
    on that date (see FixedCouponBond.par_coupon_rate). Only when that rate is held at 0, because
    of negative yields, is the price above 100.

    The asset id says what was bought and when, such as NEW-Corporate_Bond-Financials-2031. The
    fields that do not affect pricing yet, such as the recovery rate, are left empty or at 0.

    Parameters
    ----------
    terms: NewBondTerms
        The terms of the bond. They also decide its class: a CorpBond for NewCorporateBondTerms
        and a GovBond for NewGovernmentBondTerms
    spread: float
        Z-spread of the bond, from NewBondAssumptions. Ex. spread = 0.0048
    issue_date: date
        The date on which the bond is issued and bought
    amount: float
        The market value to buy, greater than 0
    proj_period: int
        Projection year of issue_date (0 at the modelling date), which selects the projected curve
    curves: Curves
        Instance of the Curves class with calibrated term structure

    Returns
    -------
    Union[CorpBond, GovBond]
        The position, with market_price set to its price on issue_date and units x price = amount
    """
    maturity_date = issue_date + relativedelta(years=terms.term_years)
    # Without a coupon at first: the par coupon rate follows from the bond's own coupon dates
    draft: Union[CorpBond, GovBond]
    if isinstance(terms, NewCorporateBondTerms):
        draft = CorpBond(
            asset_id=f"NEW-Corporate_Bond-{terms.sector}-{issue_date.year}".replace(" ", "_"),
            nace="",
            sector=terms.sector,
            issuer=None,
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=0.0,
            notional_amount=100.0,
            spread_country=0.0,
            spread_sector=0.0,
            zspread=spread,
            spread_stress=0.0,
            frequency=terms.frequency,
            recovery_rate=0.0,
            default_probability=0.0,
            units=1.0,
            market_price=100.0,
        )
    else:
        draft = GovBond(
            asset_id=f"NEW-Government_Bond-{terms.issuer_country}-{issue_date.year}".replace(" ", "_"),
            issuer_country=terms.issuer_country,
            sector=Sector.GOVERNMENT,
            issue_date=issue_date,
            maturity_date=maturity_date,
            coupon_rate=0.0,
            notional_amount=100.0,
            zspread=spread,
            frequency=terms.frequency,
            units=1.0,
            market_price=100.0,
        )
    bond = replace(draft, coupon_rate=draft.par_coupon_rate(proj_period, curves, spread))
    price = bond.price_bond(
        # From the day after issue, as in par_coupon_rate: no coupon is paid on the issue date
        coupons=bond.create_single_cash_flows(issue_date + timedelta(days=1)),
        notional=bond.create_single_maturity(),
        valuation_date=issue_date,
        proj_period=proj_period,
        curves=curves,
        spread=spread,
    )
    return replace(bond, units=amount / price, market_price=price)


def create_new_bonds(
    purchases: Dict[AllocationCell, float],
    corporate_terms: Dict[Sector, NewCorporateBondTerms],
    government_terms: Optional[NewGovernmentBondTerms],
    assumptions: NewBondAssumptions,
    issue_date: date,
    proj_period: int,
    curves: Curves,
) -> List[Union[CorpBond, GovBond]]:
    """
    Create the bonds that rebalancing buys on one date: one newly issued bond for each amount.

    Parameters
    ----------
    purchases: Dict[AllocationCell, float]
        The amount to spend in each asset class and sector, from rebalance_to_bands
    corporate_terms: Dict[Sector, NewCorporateBondTerms]
        The terms of new corporate bonds by sector, from get_new_corporate_bonds
    government_terms: Optional[NewGovernmentBondTerms]
        The terms of new government bonds, from get_new_government_bonds
    assumptions: NewBondAssumptions
        The spreads of new bonds, from derive_new_bond_assumptions
    issue_date: date
        The date on which the bonds are issued and bought
    proj_period: int
        Projection year of issue_date (0 at the modelling date), which selects the projected curve
    curves: Curves
        Instance of the Curves class with calibrated term structure

    Returns
    -------
    List[Union[CorpBond, GovBond]]
        The new positions, in the order of purchases (see create_new_bond)

    Raises
    ------
    ValueError
        If there is an amount for bonds that have no terms or no spread
    """
    bonds: List[Union[CorpBond, GovBond]] = []
    for (asset_class, sector), amount in purchases.items():
        terms: Optional[NewBondTerms]
        if asset_class is AssetClass.GOVERNMENT_BOND:
            terms, spread = government_terms, assumptions.government_spread
        else:
            terms, spread = corporate_terms.get(sector), assumptions.corporate_spreads.get(sector)
        if terms is None or spread is None:
            raise ValueError(f"There are no terms or no spread to issue a new {asset_class} in {sector} with")
        bonds.append(create_new_bond(terms, spread, issue_date, amount, proj_period, curves))
    return bonds


def new_bonds_to_frame(bonds: List[Union[CorpBond, GovBond]]) -> pd.DataFrame:
    """
    Arrange newly issued bonds as the rows of New_Bonds.csv, the list of the bonds a run bought.
    The columns are named as in the bond input files. Units and Market_Price are those on the
    issue date, before any later trade or repricing, and Amount is what was paid: units x price.

    Parameters
    ----------
    bonds: List[Union[CorpBond, GovBond]]
        The new positions as they were bought, from create_new_bonds

    Returns
    -------
    pd.DataFrame
        One row per bond, in the order given, with the columns Asset_ID, Asset_Type, Sector,
        Issue_Date, Maturity_Date, Coupon_Rate, Z_Spread, Frequency, Units, Market_Price and
        Amount
    """
    return pd.DataFrame(
        [
            {
                "Asset_ID": bond.asset_id,
                "Asset_Type": (
                    AssetClass.CORPORATE_BOND if isinstance(bond, CorpBond) else AssetClass.GOVERNMENT_BOND
                ).value,
                "Sector": bond.sector.value,
                "Issue_Date": bond.issue_date,
                "Maturity_Date": bond.maturity_date,
                "Coupon_Rate": bond.coupon_rate,
                "Z_Spread": bond.zspread,
                "Frequency": int(bond.frequency),
                "Units": bond.units,
                "Market_Price": bond.market_price,
                "Amount": bond.units * bond.market_price,
            }
            for bond in bonds
        ],
        # Listed so that the file keeps its header when no bonds were bought
        columns=[
            "Asset_ID", "Asset_Type", "Sector", "Issue_Date", "Maturity_Date", "Coupon_Rate", "Z_Spread",
            "Frequency", "Units", "Market_Price", "Amount",
        ],
    )
