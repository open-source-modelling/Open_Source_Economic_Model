import pandas as pd
import pytest

from osem.SocietyClass import Society


@pytest.fixture
def society() -> Society:
    ages = list(range(0, 5))
    male = pd.Series([0.01, 0.02, 0.03, 0.04, 0.05], index=ages)
    female = pd.Series([0.005, 0.015, 0.025, 0.035, 0.045], index=ages)
    return Society(mortality_male=male, mortality_female=female)


def test_mortality_rate_male(society: Society) -> None:
    assert society.mortality_rate(2, is_female=False) == pytest.approx(0.03)


def test_mortality_rate_female(society: Society) -> None:
    assert society.mortality_rate(1, is_female=True) == pytest.approx(0.015)


def test_age_clamped_low(society: Society) -> None:
    assert society.mortality_rate(-5, is_female=False) == pytest.approx(0.01)


def test_age_clamped_high(society: Society) -> None:
    assert society.mortality_rate(100, is_female=True) == pytest.approx(0.045)


@pytest.mark.parametrize("rate", [float("nan"), -0.01, 1.01])
def test_rejects_invalid_mortality_rate(rate: float) -> None:
    rates = pd.Series([rate], index=[65])
    with pytest.raises(ValueError, match="mortality"):
        Society(rates, rates).mortality_rate(65, is_female=True)


def test_with_mortality_stress() -> None:
    ages = [50, 51, 52]
    society = Society(
        mortality_male=pd.Series([0.01, 0.5, 1.0], index=ages), mortality_female=pd.Series([0.0, 0.02, 0.9], index=ages)
    )

    more, none = society.with_mortality_stress(0.15), society.with_mortality_stress(-1.0)

    assert [more.mortality_rate(age, False) for age in ages] == pytest.approx([0.0115, 0.575, 1.0])
    # A rate never goes above 1, also beyond the last age of the table
    assert [more.mortality_rate(age, True) for age in (50, 51, 52, 90)] == pytest.approx([0.0, 0.023, 1.0, 1.0])
    assert {none.mortality_rate(age, is_female) for age in ages for is_female in (False, True)} == {0.0}
    assert society.with_mortality_stress(0.0) is society
    assert society.mortality_rate(50, False) == 0.01
