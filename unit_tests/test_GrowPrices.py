from datetime import date

import pandas as pd
import pytest

from osem.MainLoop import grow_prices

EQ1, EQ2 = "XXEQ00000014", "XXEQ00000022"
PREVIOUS = date(2023, 4, 29)
CURRENT = date(2024, 4, 29)


@pytest.fixture
def price() -> pd.DataFrame:
    return pd.DataFrame({PREVIOUS: [100.0, 50.0]}, index=[EQ1, EQ2])


def test_grow_prices_grows_each_asset_at_its_own_rate(price: pd.DataFrame) -> None:
    growth_rate = pd.Series([0.05, -0.02], index=[EQ1, EQ2])

    price = grow_prices(price, growth_rate, PREVIOUS, CURRENT, time_frac=1.0)

    assert float(price[CURRENT].loc[EQ1]) == pytest.approx(105.0)
    assert float(price[CURRENT].loc[EQ2]) == pytest.approx(49.0)


def test_grow_prices_compounds_over_part_of_a_year(price: pd.DataFrame) -> None:
    growth_rate = pd.Series([0.21, 0.0], index=[EQ1, EQ2])

    price = grow_prices(price, growth_rate, PREVIOUS, CURRENT, time_frac=0.5)

    # Half a year at 21% a year is 10%, not 10.5%
    assert float(price[CURRENT].loc[EQ1]) == pytest.approx(110.0)
    assert float(price[CURRENT].loc[EQ2]) == pytest.approx(50.0)


def test_grow_prices_matches_rates_to_assets_by_asset_id(price: pd.DataFrame) -> None:
    # The rates are listed in the opposite order to the price rows
    growth_rate = pd.Series([-0.02, 0.05], index=[EQ2, EQ1])

    price = grow_prices(price, growth_rate, PREVIOUS, CURRENT, time_frac=1.0)

    assert float(price[CURRENT].loc[EQ1]) == pytest.approx(105.0)
    assert float(price[CURRENT].loc[EQ2]) == pytest.approx(49.0)


def test_grow_prices_gives_exactly_the_old_inline_formula(price: pd.DataFrame) -> None:
    # main.py used to grow equity prices with this expression; Results.csv stays the same only
    # if grow_prices gives the same numbers to the last digit
    growth_rate = pd.Series([0.0123, 0.0456], index=[EQ1, EQ2])
    time_frac = (CURRENT - PREVIOUS).days / 365.25
    expected = price[PREVIOUS] * (1 + growth_rate) ** time_frac

    price = grow_prices(price, growth_rate, PREVIOUS, CURRENT, time_frac)

    pd.testing.assert_series_equal(price[CURRENT], expected, check_names=False, rtol=0, atol=0)


def test_grow_prices_leaves_earlier_dates_unchanged(price: pd.DataFrame) -> None:
    growth_rate = pd.Series([0.05, -0.02], index=[EQ1, EQ2])

    price = grow_prices(price, growth_rate, PREVIOUS, CURRENT, time_frac=1.0)

    assert list(price.columns) == [PREVIOUS, CURRENT]
    assert float(price[PREVIOUS].loc[EQ1]) == 100.0
    assert float(price[PREVIOUS].loc[EQ2]) == 50.0
