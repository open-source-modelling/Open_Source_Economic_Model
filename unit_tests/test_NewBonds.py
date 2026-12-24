"""Tests for newly issued bonds: the two input files, the par coupon rate, the assumptions taken
from the starting portfolio, the bonds that are created, the list of them for New_Bonds.csv, and
how they are added to the bond tables."""
from datetime import date, timedelta
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from dateutil.relativedelta import relativedelta

from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationCell, AssetClass
from osem.BondClasses import BondPortfolio, CorpBond, GovBond, bonds_by_asset_id
from osem.CurvesClass import Curves
from osem.FrequencyClass import Frequency
from osem.ImportData import (
    get_configuration,
    get_new_corporate_bonds,
    get_new_government_bonds,
    get_settings,
    import_SWEiopa,
)
from osem.MainLoop import (
    BondTables,
    Holdings,
    add_new_bonds,
    allocation_band_breaches,
    create_cashflow_dataframe,
    find_terminated_positions,
    liquidate_positions,
    process_expired_cf,
    rebalance_to_bands,
)
from osem.NewBondClasses import (
    NewBondAssumptions,
    NewBondTerms,
    NewCorporateBondTerms,
    NewGovernmentBondTerms,
    create_new_bond,
    create_new_bonds,
    derive_new_bond_assumptions,
    new_bonds_to_frame,
)
from osem.SectorClass import Sector

FIXTURE = Path(__file__).resolve().parent / "fixed_settings"
CORP_HEADER = "Asset_Type,Sector,Term_Years,Frequency\n"
GOV_HEADER = "Asset_Type,Issuer_Country,Term_Years,Frequency\n"
T0 = date(2023, 4, 29)
ISSUE_DATES = [date(2031, 4, 29), date(2031, 2, 28), date(2032, 2, 29)]


class SlopedCurve(Curves):
    """Stand-in for Curves with an annually compounded rate that rises with the maturity and the projection year."""

    def __init__(self, rate: float, slope: float = 0.0):
        # Curves.__init__ is not called on purpose: the stand-in needs only these two fields.
        self.rate = rate
        self.slope = slope

    def retrieve_rates(self, proj_step: int, target_mat: npt.NDArray[np.float64], type: str, spread: float) -> pd.DataFrame:
        rates = self.rate + self.slope * (target_mat + proj_step) + spread
        if type == "Yield":
            return pd.DataFrame(data=rates, columns=["Yield"])
        return pd.DataFrame(data=(1 + rates) ** (-target_mat), columns=["Discount"])


@pytest.fixture(scope="module")
def projected_curves() -> Curves:
    """The risk free curve of the test inputs, projected for 10 years in the same steps as in main.py."""
    settings = get_settings(get_configuration(str(FIXTURE / "ALM.ini")).input_parameters)
    _, curve_country, extra_param, _ = import_SWEiopa(
        settings.EIOPA_param_file, settings.EIOPA_curves_file, settings.country
    )
    curves = Curves(extra_param["UFR"] / 100, settings.precision, settings.tau, settings.modelling_date, settings.country)
    curves.set_observed_term_structure(
        maturity_vec=np.asarray(curve_country.index, dtype=np.float64),
        yield_vec=np.asarray(curve_country, dtype=np.float64),
    )
    curves.calc_fwd_rates()
    curves.project_forward_rate(11)
    curves.calibrate_projected(11, 0.05, 0.5, 1000)
    return curves


def _file(tmp_path: Path, name: str, text: str) -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _corporate_file(tmp_path: Path, rows: str) -> str:
    return _file(tmp_path, "New_Corporate_Bonds.csv", CORP_HEADER + rows)


def _government_file(tmp_path: Path, rows: str) -> str:
    return _file(tmp_path, "New_Government_Bonds.csv", GOV_HEADER + rows)


# -------- Input files --------

def test_get_new_corporate_bonds(tmp_path: Path) -> None:
    filename = _corporate_file(tmp_path, "Corporate_Bond, Health Care ,10,1\nCorporate_Bond,Financials,5,2\n")

    assert get_new_corporate_bonds(filename) == {
        Sector.HEALTH_CARE: NewCorporateBondTerms(Sector.HEALTH_CARE, 10, Frequency.ANNUAL),
        Sector.FINANCIALS: NewCorporateBondTerms(Sector.FINANCIALS, 5, Frequency.BIANNUAL),
    }


def test_get_new_government_bonds(tmp_path: Path) -> None:
    filename = _government_file(tmp_path, "Government_Bond, Generic ,15,1\n")

    assert get_new_government_bonds(filename) == NewGovernmentBondTerms("Generic", 15, Frequency.ANNUAL)


def test_files_with_only_a_header_give_no_terms(tmp_path: Path) -> None:
    assert get_new_corporate_bonds(_corporate_file(tmp_path, "")) == {}
    assert get_new_government_bonds(_government_file(tmp_path, "")) is None


@pytest.mark.parametrize("rows, message", [
    ("Corporate_Bond,Financials,0,1\n", "at least 1 year, not 0"),
    ("Corporate_Bond,Financials,-5,1\n", "at least 1 year, not -5"),
    ("Corporate_Bond,Financials,7.5,1\n", "Term_Years '7.5', which is not a whole number"),
    ("Corporate_Bond,Financials,,1\n", "Term_Years '', which is not a whole number"),
    ("Corporate_Bond,Financials\n", "Term_Years None, which is not a whole number"),
    ("Corporate_Bond,Financials,10,5\n", "Frequency '5', which is not one of .* 1, 2, 3, 4, 12"),
    ("Corporate_Bond,Financials,10,annual\n", "Frequency 'annual'"),
    ("Corporate_Bond,Banks,10,1\n", "A row in .* has Sector 'Banks', which is not one of the sectors"),
    ("Corporate_Bond,Government,10,1\n", "cannot be in the Government sector"),
    ("Corporate_Bond,Energy,10,1\nCorporate_Bond,Energy,5,1\n", "more than one row for Energy"),
    ("Government_Bond,Financials,10,1\n", "A row in .* has Asset_Type Government_Bond, .* only hold Corporate_Bond"),
])
def test_get_new_corporate_bonds_rejects_bad_rows(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        get_new_corporate_bonds(_corporate_file(tmp_path, rows))
    assert "New_Corporate_Bonds.csv" in str(error.value)


@pytest.mark.parametrize("rows, message", [
    ("Government_Bond,Generic,0,1\n", "at least 1 year, not 0"),
    ("Government_Bond,Generic,ten,1\n", "Term_Years 'ten', which is not a whole number"),
    ("Government_Bond,Generic,15,6\n", "Frequency '6', which is not one of"),
    ("Government_Bond, ,15,1\n", "Issuer country of new government bonds cannot be empty"),
    ("Government_Bond,Italy,15,1\nGovernment_Bond,France,10,1\n", "more than one row"),
    ("Corporate_Bond,Generic,15,1\n", "A row in .* has Asset_Type Corporate_Bond, .* only hold Government_Bond"),
])
def test_get_new_government_bonds_rejects_bad_rows(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        get_new_government_bonds(_government_file(tmp_path, rows))
    assert "New_Government_Bonds.csv" in str(error.value)


@pytest.mark.parametrize("column", ["Asset_Type", "Sector", "Term_Years", "Frequency"])
def test_get_new_corporate_bonds_rejects_a_missing_column(tmp_path: Path, column: str) -> None:
    header = CORP_HEADER.replace(column, "Other")
    with pytest.raises(ValueError, match=f"New_Corporate_Bonds.csv has no {column} column"):
        get_new_corporate_bonds(_file(tmp_path, "New_Corporate_Bonds.csv", header))


@pytest.mark.parametrize("column", ["Asset_Type", "Issuer_Country", "Term_Years", "Frequency"])
def test_get_new_government_bonds_rejects_a_missing_column(tmp_path: Path, column: str) -> None:
    header = GOV_HEADER.replace(column, "Other")
    with pytest.raises(ValueError, match=f"New_Government_Bonds.csv has no {column} column"):
        get_new_government_bonds(_file(tmp_path, "New_Government_Bonds.csv", header))


# -------- Par coupon rate --------

def _bond(issue_date: date, term_years: int, frequency: Frequency, coupon_rate: float = 0.0) -> GovBond:
    return GovBond(
        asset_id="XS0000000001",
        issuer_country="Generic",
        sector=Sector.GOVERNMENT,
        issue_date=issue_date,
        maturity_date=issue_date + relativedelta(years=term_years),
        coupon_rate=coupon_rate,
        notional_amount=100.0,
        zspread=0.0,
        frequency=frequency,
        units=1.0,
        market_price=100.0,
    )


def _price_on_issue_date(bond: CorpBond | GovBond, proj_period: int, curves: Curves, spread: float) -> float:
    coupons = bond.create_single_cash_flows(bond.issue_date + timedelta(days=1))
    return bond.price_bond(coupons, bond.create_single_maturity(), bond.issue_date, proj_period, curves, spread)


@pytest.mark.parametrize("issue_date", ISSUE_DATES)
@pytest.mark.parametrize("frequency", [Frequency.ANNUAL, Frequency.BIANNUAL, Frequency.QUARTERLY])
@pytest.mark.parametrize("spread", [0.0, 0.012])
def test_bond_with_the_par_coupon_rate_is_worth_its_notional(issue_date: date, frequency: Frequency, spread: float) -> None:
    curves = SlopedCurve(0.02, slope=0.001)
    coupon_rate = _bond(issue_date, 10, frequency).par_coupon_rate(8, curves, spread)

    bond = _bond(issue_date, 10, frequency, coupon_rate)

    assert coupon_rate > 0
    assert _price_on_issue_date(bond, 8, curves, spread) == pytest.approx(100.0, abs=1e-8)


def test_par_coupon_rate_of_a_one_year_bond_is_the_one_year_rate() -> None:
    # One payment of (1 + c) x 100 after a year that counts as 366 / 365.25 years, on the curve of
    # projection year 3: 100 = 100 (1 + c) / 1.034 ** (366 / 365.25)
    bond = _bond(date(2031, 4, 29), 1, Frequency.ANNUAL)
    years = 366 / 365.25

    coupon_rate = bond.par_coupon_rate(3, SlopedCurve(0.03, slope=0.0), 0.004)

    assert coupon_rate == pytest.approx(1.034 ** years - 1, abs=1e-14)


def test_par_coupon_rate_uses_the_curve_of_the_projection_year() -> None:
    bond = _bond(date(2031, 4, 29), 10, Frequency.ANNUAL)
    curves = SlopedCurve(0.02, slope=0.001)

    assert bond.par_coupon_rate(8, curves, 0.0) > bond.par_coupon_rate(0, curves, 0.0)


def test_par_coupon_rate_is_not_negative() -> None:
    curves = SlopedCurve(-0.01)
    bond = _bond(date(2031, 4, 29), 10, Frequency.ANNUAL)

    assert bond.par_coupon_rate(8, curves, 0.0) == 0.0
    assert _price_on_issue_date(bond, 8, curves, 0.0) == pytest.approx(110.574, abs=1e-3)


# -------- Assumptions from the starting portfolio --------

def _corporate_bond(asset_id: str, sector: Sector) -> CorpBond:
    return CorpBond(
        asset_id=asset_id,
        nace="A1.4.5",
        sector=sector,
        issuer=None,
        issue_date=date(2020, 4, 29),
        maturity_date=date(2030, 4, 29),
        coupon_rate=0.03,
        notional_amount=100.0,
        spread_country=0.0,
        spread_sector=0.0,
        zspread=0.5,  # The starting value from the file, which must not be used
        spread_stress=0.0,
        frequency=Frequency.ANNUAL,
        recovery_rate=0.4,
        default_probability=0.0,
        units=1.0,
        market_price=100.0,
    )


def _government_bond(asset_id: str) -> GovBond:
    return GovBond(
        asset_id=asset_id,
        issuer_country="Italy",
        sector=Sector.GOVERNMENT,
        issue_date=date(2020, 4, 29),
        maturity_date=date(2040, 4, 29),
        coupon_rate=0.02,
        notional_amount=100.0,
        zspread=0.5,
        frequency=Frequency.ANNUAL,
        units=1.0,
        market_price=100.0,
    )


@pytest.fixture
def portfolio() -> BondPortfolio:
    return BondPortfolio(bonds_by_asset_id([
        _corporate_bond("FIN_1", Sector.FINANCIALS),
        _government_bond("GOV_1"),
        _corporate_bond("ENERGY", Sector.ENERGY),
        _corporate_bond("FIN_2", Sector.FINANCIALS),
        _corporate_bond("UTILITIES", Sector.UTILITIES),
        _government_bond("GOV_2"),
    ]))


ZSPREADS = pd.Series({
    "FIN_1": 0.002, "GOV_1": 0.001, "ENERGY": 0.005, "FIN_2": 0.010, "UTILITIES": 0.020, "GOV_2": -0.003
})
# In another order than the spreads: the two are matched by asset id
MARKET_VALUES = pd.Series({
    "GOV_2": 3000.0, "UTILITIES": 400.0, "FIN_2": 100.0, "ENERGY": 200.0, "GOV_1": 1000.0, "FIN_1": 300.0
})


def _corporate_terms(*sectors: Sector) -> dict[Sector, NewCorporateBondTerms]:
    return {sector: NewCorporateBondTerms(sector, 10, Frequency.ANNUAL) for sector in sectors}


def test_new_bonds_get_the_average_spread_of_the_starting_bonds(portfolio: BondPortfolio) -> None:
    assumptions = derive_new_bond_assumptions(
        portfolio,
        ZSPREADS,
        MARKET_VALUES,
        _corporate_terms(Sector.FINANCIALS, Sector.ENERGY),
        NewGovernmentBondTerms("Generic", 15, Frequency.ANNUAL),
    )

    # Financials: (300 x 0.2% + 100 x 1.0%) / 400. Utilities has no row, so it is left out
    assert assumptions.corporate_spreads == pytest.approx({Sector.FINANCIALS: 0.004, Sector.ENERGY: 0.005})
    # 400 and 200 of the 600 in the two sectors with a row
    assert assumptions.corporate_shares == pytest.approx({Sector.FINANCIALS: 2 / 3, Sector.ENERGY: 1 / 3})
    # (1000 x 0.1% - 3000 x 0.3%) / 4000
    assert assumptions.government_spread == pytest.approx(-0.002)


def test_corporate_shares_add_up_to_1(portfolio: BondPortfolio) -> None:
    for sectors in ([Sector.ENERGY], [Sector.UTILITIES, Sector.ENERGY], [Sector.FINANCIALS, Sector.UTILITIES, Sector.ENERGY]):
        assumptions = derive_new_bond_assumptions(portfolio, ZSPREADS, MARKET_VALUES, _corporate_terms(*sectors), None)

        assert list(assumptions.corporate_shares) == sectors
        assert sum(assumptions.corporate_shares.values()) == pytest.approx(1.0)


def test_corporate_assumptions_do_not_depend_on_the_government_bonds(portfolio: BondPortfolio) -> None:
    terms = _corporate_terms(Sector.FINANCIALS, Sector.ENERGY)
    other_government = {"GOV_1": 9.0, "GOV_2": 9.0}

    assumptions = derive_new_bond_assumptions(portfolio, ZSPREADS, MARKET_VALUES, terms, None)
    changed = derive_new_bond_assumptions(
        portfolio,
        pd.Series({**ZSPREADS.to_dict(), **other_government}),
        pd.Series({**MARKET_VALUES.to_dict(), **other_government}),
        terms,
        None,
    )

    assert changed == assumptions
    assert assumptions.government_spread is None


def test_no_terms_give_no_assumptions() -> None:
    # Header-only files switch new bonds off, whatever the portfolio holds
    assumptions = derive_new_bond_assumptions(BondPortfolio(), pd.Series(dtype=float), pd.Series(dtype=float), {}, None)

    assert assumptions.corporate_spreads == {}
    assert assumptions.corporate_shares == {}
    assert assumptions.government_spread is None


def test_a_sector_without_a_starting_corporate_bond_is_rejected(portfolio: BondPortfolio) -> None:
    with pytest.raises(ValueError, match="holds no Retail corporate bond"):
        derive_new_bond_assumptions(
            portfolio, ZSPREADS, MARKET_VALUES, _corporate_terms(Sector.FINANCIALS, Sector.RETAIL), None
        )


def test_government_terms_without_a_starting_government_bond_are_rejected() -> None:
    corporate_only = BondPortfolio(bonds_by_asset_id([_corporate_bond("ENERGY", Sector.ENERGY)]))

    with pytest.raises(ValueError, match="holds no government bond"):
        derive_new_bond_assumptions(
            corporate_only,
            pd.Series({"ENERGY": 0.005}),
            pd.Series({"ENERGY": 200.0}),
            _corporate_terms(Sector.ENERGY),
            NewGovernmentBondTerms("Generic", 15, Frequency.ANNUAL),
        )


CORPORATE_FINANCIALS: AllocationCell = (AssetClass.CORPORATE_BOND, Sector.FINANCIALS)
CORPORATE_ENERGY: AllocationCell = (AssetClass.CORPORATE_BOND, Sector.ENERGY)
GOVERNMENT_BONDS: AllocationCell = (AssetClass.GOVERNMENT_BOND, Sector.GOVERNMENT)


def test_issuable_shares() -> None:
    shares = {Sector.FINANCIALS: 0.75, Sector.ENERGY: 0.25}
    spreads = {Sector.FINANCIALS: 0.004, Sector.ENERGY: 0.005}

    assert NewBondAssumptions(spreads, shares, 0.0).issuable_shares() == {
        CORPORATE_FINANCIALS: 0.75, CORPORATE_ENERGY: 0.25, GOVERNMENT_BONDS: 1.0,
    }
    # Each type can be switched off on its own. A government spread of 0 is not the same as none
    assert NewBondAssumptions(spreads, shares, None).issuable_shares() == {
        CORPORATE_FINANCIALS: 0.75, CORPORATE_ENERGY: 0.25,
    }
    assert NewBondAssumptions({}, {}, 0.0).issuable_shares() == {GOVERNMENT_BONDS: 1.0}
    assert NewBondAssumptions({}, {}, None).issuable_shares() == {}


def test_average_corporate_spread() -> None:
    shares = {Sector.FINANCIALS: 0.75, Sector.ENERGY: 0.25}
    spreads = {Sector.FINANCIALS: 0.004, Sector.ENERGY: 0.008}

    assert NewBondAssumptions(spreads, shares, 0.0).average_corporate_spread() == pytest.approx(0.005)
    # Without new corporate bonds there is no spread, which is not the same as a spread of 0
    assert NewBondAssumptions({}, {}, 0.0).average_corporate_spread() is None


# -------- Creating the bond --------

FINANCIALS_TERMS = NewCorporateBondTerms(Sector.FINANCIALS, 10, Frequency.ANNUAL)
GOVERNMENT_TERMS = NewGovernmentBondTerms("Generic", 15, Frequency.BIANNUAL)


def test_create_new_corporate_bond() -> None:
    bond = create_new_bond(FINANCIALS_TERMS, 0.0048, date(2031, 4, 29), 250_000.0, 8, SlopedCurve(0.03))

    assert isinstance(bond, CorpBond)
    assert bond.asset_id == "NEW-Corporate_Bond-Financials-2031"
    assert bond.sector is Sector.FINANCIALS
    assert bond.issue_date == date(2031, 4, 29)
    assert bond.maturity_date == date(2041, 4, 29)
    assert bond.frequency is Frequency.ANNUAL
    assert bond.notional_amount == 100.0
    assert bond.zspread == 0.0048
    assert bond.coupon_rate == pytest.approx(0.0348, abs=1e-4)  # Curve plus spread
    assert bond.market_price == pytest.approx(100.0, abs=1e-8)
    assert bond.units == pytest.approx(2500.0)


def test_create_new_government_bond() -> None:
    bond = create_new_bond(GOVERNMENT_TERMS, 0.0, date(2031, 4, 29), 250_000.0, 8, SlopedCurve(0.03))

    assert isinstance(bond, GovBond)
    assert bond.asset_id == "NEW-Government_Bond-Generic-2031"
    assert bond.sector is Sector.GOVERNMENT
    assert bond.issuer_country == "Generic"
    assert bond.issue_date == date(2031, 4, 29)
    assert bond.maturity_date == date(2046, 4, 29)
    assert bond.frequency is Frequency.BIANNUAL
    assert bond.notional_amount == 100.0
    assert bond.zspread == 0.0
    assert bond.coupon_rate == pytest.approx(0.03 / 2, abs=2e-4)  # Paid twice a year
    assert bond.market_price == pytest.approx(100.0, abs=1e-8)
    assert bond.units == pytest.approx(2500.0)


@pytest.mark.parametrize("terms", [FINANCIALS_TERMS, GOVERNMENT_TERMS])
@pytest.mark.parametrize("proj_period", [0, 1, 10])
def test_new_bond_costs_100_on_the_projected_curve(projected_curves: Curves, terms: NewBondTerms, proj_period: int) -> None:
    issue_date = T0 + relativedelta(years=proj_period)

    bond = create_new_bond(terms, 0.0048, issue_date, 1000.0, proj_period, projected_curves)

    assert 0 < bond.coupon_rate * terms.frequency < 0.1
    assert bond.market_price == pytest.approx(100.0, abs=1e-8)


def test_new_bond_id_has_no_spaces() -> None:
    terms = NewCorporateBondTerms(Sector.HEALTH_CARE, 10, Frequency.ANNUAL)

    bond = create_new_bond(terms, 0.004, date(2031, 4, 29), 100.0, 8, SlopedCurve(0.03))

    assert bond.asset_id == "NEW-Corporate_Bond-Health_Care-2031"


@pytest.mark.parametrize("terms", [FINANCIALS_TERMS, GOVERNMENT_TERMS])
@pytest.mark.parametrize("rate", [0.03, -0.01])
def test_units_times_price_is_the_amount(terms: NewBondTerms, rate: float) -> None:
    bond = create_new_bond(terms, 0.0, date(2031, 4, 29), 123_456.78, 8, SlopedCurve(rate))

    assert bond.units * bond.market_price == pytest.approx(123_456.78, rel=1e-14)
    # At negative yields the coupon is held at 0, and the bond costs more than its notional
    assert bond.coupon_rate > 0 if rate > 0 else bond.coupon_rate == 0
    assert bond.market_price == pytest.approx(100.0, abs=1e-8) if rate > 0 else bond.market_price > 110


@pytest.mark.parametrize("issue_date", ISSUE_DATES)
@pytest.mark.parametrize("frequency", list(Frequency))
def test_new_bond_pays_from_one_period_after_issue_until_maturity(issue_date: date, frequency: Frequency) -> None:
    terms = NewCorporateBondTerms(Sector.FINANCIALS, 10, frequency)

    bond = create_new_bond(terms, 0.004, issue_date, 100.0, 8, SlopedCurve(0.03))

    coupon_dates = list(bond.generate_coupon_dates(issue_date + timedelta(days=1)))
    assert len(coupon_dates) == 10 * frequency
    assert coupon_dates[0] == issue_date + relativedelta(months=12 // frequency)
    assert coupon_dates[-1] == bond.maturity_date


@pytest.mark.parametrize("amount", [0.0, -100.0])
def test_a_new_bond_needs_an_amount_above_0(amount: float) -> None:
    with pytest.raises(ValueError, match="Units must be greater than 0"):
        create_new_bond(FINANCIALS_TERMS, 0.004, date(2031, 4, 29), amount, 8, SlopedCurve(0.03))


ASSUMPTIONS = NewBondAssumptions(
    corporate_spreads={Sector.FINANCIALS: 0.004, Sector.ENERGY: 0.005},
    corporate_shares={Sector.FINANCIALS: 0.75, Sector.ENERGY: 0.25},
    government_spread=0.001,
)


def test_create_new_bonds_creates_one_bond_for_each_purchase() -> None:
    corporate_terms = {
        Sector.FINANCIALS: FINANCIALS_TERMS, Sector.ENERGY: NewCorporateBondTerms(Sector.ENERGY, 5, Frequency.ANNUAL),
    }
    purchases = {CORPORATE_ENERGY: 100.0, GOVERNMENT_BONDS: 200.0, CORPORATE_FINANCIALS: 300.0}

    bonds = create_new_bonds(
        purchases, corporate_terms, GOVERNMENT_TERMS, ASSUMPTIONS, date(2031, 4, 29), 8, SlopedCurve(0.03)
    )

    assert [(bond.sector, bond.zspread, bond.maturity_date.year) for bond in bonds] == [
        (Sector.ENERGY, 0.005, 2036), (Sector.GOVERNMENT, 0.001, 2046), (Sector.FINANCIALS, 0.004, 2041),
    ]
    assert [bond.units * bond.market_price for bond in bonds] == pytest.approx([100.0, 200.0, 300.0])
    assert [type(bond) for bond in bonds] == [CorpBond, GovBond, CorpBond]


@pytest.mark.parametrize("cell", [CORPORATE_ENERGY, GOVERNMENT_BONDS])
def test_create_new_bonds_needs_terms_for_every_purchase(cell: AllocationCell) -> None:
    with pytest.raises(ValueError, match=f"new {cell[0]} in {cell[1]}"):
        create_new_bonds(
            {cell: 100.0},
            {Sector.FINANCIALS: FINANCIALS_TERMS},
            None,
            ASSUMPTIONS,
            date(2031, 4, 29),
            8,
            SlopedCurve(0.03),
        )


def test_new_bonds_to_frame_lists_the_bonds_as_they_were_bought() -> None:
    bonds = create_new_bonds(
        {CORPORATE_FINANCIALS: 300.0, GOVERNMENT_BONDS: 200.0},
        {Sector.FINANCIALS: FINANCIALS_TERMS}, GOVERNMENT_TERMS, ASSUMPTIONS, date(2031, 4, 29), 8, SlopedCurve(0.03),
    )

    corporate, government = bonds
    expected = pd.DataFrame([
        {
            "Asset_ID": "NEW-Corporate_Bond-Financials-2031", "Asset_Type": "Corporate_Bond", "Sector": "Financials",
            "Issue_Date": date(2031, 4, 29), "Maturity_Date": date(2041, 4, 29),
            "Coupon_Rate": corporate.coupon_rate, "Z_Spread": 0.004, "Frequency": 1,
            "Units": corporate.units, "Market_Price": corporate.market_price, "Amount": 300.0,
        },
        {
            "Asset_ID": "NEW-Government_Bond-Generic-2031", "Asset_Type": "Government_Bond", "Sector": "Government",
            "Issue_Date": date(2031, 4, 29), "Maturity_Date": date(2046, 4, 29),
            "Coupon_Rate": government.coupon_rate, "Z_Spread": 0.001, "Frequency": 2,
            "Units": government.units, "Market_Price": government.market_price, "Amount": 200.0,
        },
    ])
    pd.testing.assert_frame_equal(new_bonds_to_frame(bonds), expected, rtol=1e-12)


def test_new_bonds_to_frame_keeps_its_columns_without_bonds() -> None:
    assert new_bonds_to_frame([]).to_csv(index=False).strip() == (
        "Asset_ID,Asset_Type,Sector,Issue_Date,Maturity_Date,Coupon_Rate,Z_Spread,Frequency,Units,Market_Price,Amount"
    )


# -------- Adding the bond to the bond tables --------

def _bond_tables(portfolio: BondPortfolio, start_date: date, current_date: date) -> BondTables:
    """The bond tables as they are at current_date in a run that started at start_date."""
    price, zspread, units = portfolio.init_bond_portfolio_to_dataframe(start_date)
    price[current_date] = price[start_date]
    units[current_date] = units[start_date]
    coupon_flows = portfolio.create_coupon_flows(start_date)
    notional_flows = portfolio.create_maturity_flows()
    coupon_dates = portfolio.unique_dates_profile(coupon_flows)
    notional_dates = portfolio.unique_dates_profile(notional_flows)
    _, coupons, _ = process_expired_cf(
        coupon_dates, current_date, create_cashflow_dataframe(coupon_flows, coupon_dates), units
    )
    notionals = create_cashflow_dataframe(notional_flows, notional_dates)
    units = liquidate_positions(units, find_terminated_positions(notional_dates, current_date, notionals), current_date)
    _, notionals, _ = process_expired_cf(notional_dates, current_date, notionals, units)
    return BondTables(price, zspread, units, coupons, notionals)


def _dates(table: pd.DataFrame) -> list[date]:
    return cast(list[date], table.columns.tolist())


def _row(table: pd.DataFrame, asset_id: str) -> dict[date, float]:
    """The values other than 0 in one row, by date."""
    values = {a_date: float(table[a_date].loc[asset_id]) for a_date in _dates(table)}
    return {a_date: value for a_date, value in values.items() if value != 0}


@pytest.mark.parametrize("issue_date", [
    date(2025, 4, 29),  # Every old bond still has payments to make
    date(2041, 4, 29),  # Every old bond has matured, so no payment dates are left
])
def test_new_bonds_get_one_row_in_every_bond_table(portfolio: BondPortfolio, issue_date: date) -> None:
    tables = _bond_tables(portfolio, T0, issue_date)
    old_ids = list(portfolio.bonds)
    bank_account = pd.DataFrame({issue_date: [1000.0]})
    new_bonds = [
        create_new_bond(FINANCIALS_TERMS, 0.004, issue_date, 300.0, 8, SlopedCurve(0.03)),
        create_new_bond(GOVERNMENT_TERMS, 0.001, issue_date, 200.0, 8, SlopedCurve(0.03)),
    ]

    updated, bank_account = add_new_bonds(issue_date, bank_account, tables, new_bonds)

    for table, old_table in [
        (updated.price, tables.price),
        (updated.zspread, tables.zspread),
        (updated.units, tables.units),
        (updated.coupons, tables.coupons),
        (updated.notionals, tables.notionals),
    ]:
        assert table.index.tolist() == old_ids + [bond.asset_id for bond in new_bonds]
        assert _dates(table) == sorted({*_dates(table)})
        assert np.isfinite(np.asarray(table, dtype=np.float64)).all()  # No missing values
        # The rows of the old bonds hold what they held, and 0 on the dates that are new
        for a_date in _dates(table):
            old_values = old_table[a_date].tolist() if a_date in _dates(old_table) else [0.0] * len(old_ids)
            assert table[a_date].tolist()[:len(old_ids)] == old_values
    for bond in new_bonds:
        # Nothing is held, and nothing has a price, before the issue date
        assert _row(updated.price, bond.asset_id) == {issue_date: bond.market_price}
        assert _row(updated.units, bond.asset_id) == {issue_date: bond.units}
        assert _row(updated.zspread, bond.asset_id) == {T0: bond.zspread}
        # Coupons from one period after issue until maturity, and then the notional
        coupons = _row(updated.coupons, bond.asset_id)
        assert min(coupons) == issue_date + relativedelta(months=12 // bond.frequency)
        assert max(coupons) == bond.maturity_date
        assert len(coupons) == (bond.maturity_date.year - issue_date.year) * bond.frequency
        assert set(coupons.values()) == {bond.coupon_amount()}
        assert _row(updated.notionals, bond.asset_id) == {bond.maturity_date: 100.0}
    assert float(bank_account[issue_date].iloc[0]) == pytest.approx(500.0)


def test_without_new_bonds_the_tables_and_the_cash_stay_as_they_are(portfolio: BondPortfolio) -> None:
    tables = _bond_tables(portfolio, T0, date(2031, 4, 29))
    bank_account = pd.DataFrame({date(2031, 4, 29): [1000.0]})

    updated, updated_account = add_new_bonds(date(2031, 4, 29), bank_account, tables, [])

    assert updated is tables
    assert updated_account is bank_account
    assert create_new_bonds({}, {}, None, ASSUMPTIONS, date(2031, 4, 29), 8, SlopedCurve(0.03)) == []


def test_new_bonds_are_repriced_from_the_tables(portfolio: BondPortfolio) -> None:
    # On the issue date, the row in the tables gives the price at which the bond was bought
    issue_date = date(2031, 4, 29)
    curves = SlopedCurve(0.02, slope=0.001)
    bond = create_new_bond(FINANCIALS_TERMS, 0.004, issue_date, 300.0, 8, curves)
    tables, _ = add_new_bonds(
        issue_date, pd.DataFrame({issue_date: [300.0]}), _bond_tables(portfolio, T0, issue_date), [bond]
    )
    portfolio.add(bond)

    price = portfolio.price_bond_portfolio(
        tables.coupons, tables.notionals, 8, curves, tables.zspread, tables.price, issue_date
    )

    assert float(price[issue_date].loc[bond.asset_id]) == pytest.approx(100.0, abs=1e-8)


@pytest.mark.parametrize("frequency", [Frequency.ANNUAL, Frequency.BIANNUAL])
def test_a_new_bond_pays_its_coupons_and_is_repaid_once(portfolio: BondPortfolio, frequency: Frequency) -> None:
    issue_date = date(2041, 4, 29)  # Every old bond has matured, so all the cash comes from the new one
    bond = create_new_bond(
        NewCorporateBondTerms(Sector.FINANCIALS, 3, frequency), 0.004, issue_date, 5000.0, 8, SlopedCurve(0.03)
    )
    tables, _ = add_new_bonds(
        issue_date, pd.DataFrame({issue_date: [5000.0]}), _bond_tables(portfolio, T0, issue_date), [bond]
    )
    units, coupons, notionals = tables.units, tables.coupons, tables.notionals
    coupon_dates, notional_dates = _dates(coupons), _dates(notionals)

    paid: list[tuple[float, float, float]] = []  # Coupons, notional and units left, one year after another
    for years in range(1, 5):
        previous_date, current_date = issue_date + relativedelta(years=years - 1), issue_date + relativedelta(years=years)
        units[current_date] = units[previous_date]
        coupon, coupons, coupon_dates = process_expired_cf(coupon_dates, current_date, coupons, units)
        matured_ids = find_terminated_positions(notional_dates, current_date, notionals)
        notional, notionals, notional_dates = process_expired_cf(notional_dates, current_date, notionals, units)
        units = liquidate_positions(units, matured_ids, current_date)
        paid.append((coupon, notional, float(units[current_date].loc[bond.asset_id])))

    yearly_coupons = bond.units * bond.coupon_amount() * frequency
    assert paid == [
        pytest.approx((yearly_coupons, 0.0, bond.units)),
        pytest.approx((yearly_coupons, 0.0, bond.units)),
        pytest.approx((yearly_coupons, bond.units * 100.0, 0.0)),
        (0.0, 0.0, 0.0),
    ]


def test_an_asset_id_that_is_already_in_use_is_rejected(portfolio: BondPortfolio) -> None:
    issue_date = date(2031, 4, 29)
    bond = create_new_bond(FINANCIALS_TERMS, 0.004, issue_date, 300.0, 8, SlopedCurve(0.03))
    tables = _bond_tables(portfolio, T0, issue_date)
    bank_account = pd.DataFrame({issue_date: [1000.0]})

    with pytest.raises(ValueError, match="used by two bonds"):
        add_new_bonds(issue_date, bank_account, tables, [bond, bond])
    tables, bank_account = add_new_bonds(issue_date, bank_account, tables, [bond])
    with pytest.raises(ValueError, match="already in use: NEW-Corporate_Bond-Financials-2031"):
        add_new_bonds(issue_date, bank_account, tables, [bond])

    assert float(bank_account[issue_date].iloc[0]) == pytest.approx(700.0)  # Paid for once


def test_buying_new_bonds_meets_the_bands_and_leaves_the_cash_as_it_was(portfolio: BondPortfolio) -> None:
    # Rebalancing, creating the bonds and adding them to the tables, as main.py does on each date.
    # Every corporate bond has matured, and government bonds are below their minimum
    current_date = date(2031, 4, 29)
    equities = Holdings(
        pd.DataFrame({current_date: [10.0]}, index=["EQUITY"]), pd.DataFrame({current_date: [80.0]}, index=["EQUITY"])
    )
    tables = _bond_tables(portfolio, T0, current_date)
    bank_account = pd.DataFrame({current_date: [7.0]})
    sectors = {"EQUITY": Sector.TECHNOLOGY, **portfolio.sectors()}
    asset_classes = {
        asset_id: AssetClass.EQUITY if asset_id == "EQUITY"
        else AssetClass.GOVERNMENT_BOND if sector is Sector.GOVERNMENT
        else AssetClass.CORPORATE_BOND
        for asset_id, sector in sectors.items()
    }
    bands = AllocationBands([
        AllocationBand(AssetClass.CORPORATE_BOND, 0.10, 0.30), AllocationBand(AssetClass.GOVERNMENT_BOND, 0.40, 0.75),
    ])
    assert len(allocation_band_breaches([equities, Holdings(tables.price, tables.units)], asset_classes, sectors, bands, current_date)) == 2

    result = rebalance_to_bands(
        current_date,
        bank_account,
        [equities, Holdings(tables.price, tables.units)],
        asset_classes,
        sectors,
        bands,
        ASSUMPTIONS.issuable_shares(),
    )
    new_bonds = create_new_bonds(
        result.purchases,
        {sector: NewCorporateBondTerms(sector, 10, Frequency.ANNUAL) for sector in (Sector.FINANCIALS, Sector.ENERGY)},
        GOVERNMENT_TERMS,
        ASSUMPTIONS,
        current_date,
        8,
        SlopedCurve(0.03),
    )
    tables, bank_account = add_new_bonds(current_date, result.bank_account, tables, new_bonds)

    for bond in new_bonds:
        sectors[bond.asset_id] = bond.sector
        asset_classes[bond.asset_id] = AssetClass.GOVERNMENT_BOND if isinstance(bond, GovBond) else AssetClass.CORPORATE_BOND
    assert len(new_bonds) == 3
    assert result.breaches == []
    holdings = [equities, Holdings(tables.price, tables.units)]
    assert allocation_band_breaches(holdings, asset_classes, sectors, bands, current_date) == []
    assert float(bank_account[current_date].iloc[0]) == pytest.approx(7.0)
