from dataclasses import replace

import pytest

from osem.UnitLinkedClasses import UnitLinkedFund


@pytest.fixture
def sample_fund() -> UnitLinkedFund:
    return UnitLinkedFund(
        fund_id=1,
        lapse_rate=0.03,
        admin_fee=0.005,
        entry_fee=0.02,
        premium_growth=0.02,
        guaranteed_rate=0.01,
        guarantee_on_death=True,
        guarantee_on_lapse=True,
    )


def test_construct(sample_fund: UnitLinkedFund) -> None:
    assert sample_fund.fund_id == 1
    assert sample_fund.lapse_rate == 0.03
    assert sample_fund.admin_fee == 0.005
    assert sample_fund.entry_fee == 0.02
    assert sample_fund.premium_growth == 0.02
    assert sample_fund.guaranteed_rate == 0.01
    assert sample_fund.guarantee_on_death is True
    assert sample_fund.guarantee_on_lapse is True


def test_invalid_lapse_rate() -> None:
    with pytest.raises(ValueError):
        UnitLinkedFund(
            fund_id=1,
            lapse_rate=1.5,
            admin_fee=0.005,
            entry_fee=0.02,
            premium_growth=0.02,
            guaranteed_rate=0.01,
            guarantee_on_death=True,
            guarantee_on_lapse=True,
        )


def test_negative_premium_growth() -> None:
    with pytest.raises(ValueError):
        UnitLinkedFund(
            fund_id=1,
            lapse_rate=0.03,
            admin_fee=0.005,
            entry_fee=0.02,
            premium_growth=-0.01,
            guaranteed_rate=0.01,
            guarantee_on_death=True,
            guarantee_on_lapse=True,
        )


@pytest.mark.parametrize("rate", [-0.01, 1.5, float("nan")])
def test_invalid_guaranteed_rate(rate: float) -> None:
    with pytest.raises(ValueError, match="Guaranteed rate"):
        UnitLinkedFund(
            fund_id=1,
            lapse_rate=0.03,
            admin_fee=0.005,
            entry_fee=0.02,
            premium_growth=0.02,
            guaranteed_rate=rate,
            guarantee_on_death=True,
            guarantee_on_lapse=True,
        )


def test_with_lapse_stress(sample_fund: UnitLinkedFund) -> None:
    assert sample_fund.with_lapse_stress(0.36) == replace(sample_fund, lapse_rate=0.39)
    assert sample_fund.with_lapse_stress(-0.03).lapse_rate == 0.0
    assert sample_fund.with_lapse_stress(0.0) is sample_fund
    assert sample_fund.lapse_rate == 0.03
    with pytest.raises(ValueError, match="Lapse rate must be between 0 and 1"):
        sample_fund.with_lapse_stress(0.98)
