"""Tests for newly issued bonds: the two input files, the par coupon rate, the assumptions taken
from the starting portfolio, and the bonds that are created."""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from dateutil.relativedelta import relativedelta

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
from osem.NewBondClasses import (
    NewBondTerms,
    NewCorporateBondTerms,
    NewGovernmentBondTerms,
    create_new_bond,
    derive_new_bond_assumptions,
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
