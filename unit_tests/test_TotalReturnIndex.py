"""Tests for TotalReturnIndex and indices_by_asset_id."""
from dataclasses import FrozenInstanceError, replace
from typing import Any, Dict

import pytest

from osem.IndexClasses import TotalReturnIndex, indices_by_asset_id
from osem.SectorClass import Sector


@pytest.fixture
def financials() -> TotalReturnIndex:
    # 10 units of an index at level 145 with an expected total return of 6% a year and a fee of 0.25% a year
    return TotalReturnIndex(
        asset_id="XXIX00000029",
        nace="K",
        sector=Sector.FINANCIALS,
        units=10.0,
        market_price=145.0,
        total_return_rate=0.06,
        index_fee=0.0025,
    )


def test_keeps_its_inputs(financials: TotalReturnIndex) -> None:
    assert financials.asset_id == "XXIX00000029"
    assert financials.nace == "K"
    assert financials.sector == Sector.FINANCIALS
    assert financials.units == 10.0
    assert financials.market_price == 145.0
    assert financials.total_return_rate == 0.06
    assert financials.index_fee == 0.0025


def test_is_frozen(financials: TotalReturnIndex) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(financials, "units", 20.0)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"asset_id": ""}, "Asset ID must be a non-empty string"),
        ({"asset_id": "   "}, "Asset ID must be a non-empty string"),
        ({"asset_id": 11}, "Asset ID must be a non-empty string"),  # An id read as a number
        ({"nace": ""}, "NACE sector code of index XXIX00000029 must be a non-empty string"),
        ({"nace": "  "}, "NACE sector code of index XXIX00000029 must be a non-empty string"),
        ({"sector": "Financials"}, "Sector of asset XXIX00000029 must be a Sector"),  # The text, not the Sector member
        ({"sector": Sector.GOVERNMENT}, "Sector of asset XXIX00000029 is Government"),
        ({"units": 0.0}, "Units of index XXIX00000029 must be greater than 0"),
        ({"units": -5.0}, "Units of index XXIX00000029 must be greater than 0"),
        ({"units": float("nan")}, "Units of index XXIX00000029 must be greater than 0"),
        ({"market_price": 0.0}, "Market price of index XXIX00000029 must be greater than 0"),
        ({"market_price": float("nan")}, "Market price of index XXIX00000029 must be greater than 0"),
        ({"total_return_rate": -1.0}, "Total return rate of index XXIX00000029 must be greater than -1"),
        ({"total_return_rate": float("nan")}, "Total return rate of index XXIX00000029 must be greater than -1"),
        ({"index_fee": -0.001}, "Index fee of index XXIX00000029 must be at least 0 and below 1"),
        ({"index_fee": 1.0}, "Index fee of index XXIX00000029 must be at least 0 and below 1"),
        ({"index_fee": 1.5}, "Index fee of index XXIX00000029 must be at least 0 and below 1"),
        ({"index_fee": float("nan")}, "Index fee of index XXIX00000029 must be at least 0 and below 1"),
    ],
)
def test_rejects_invalid_inputs(financials: TotalReturnIndex, changes: Dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        replace(financials, **changes)


def test_accepts_a_negative_total_return_above_minus_100_percent(financials: TotalReturnIndex) -> None:
    falling = replace(financials, total_return_rate=-0.2)
    assert falling.total_return_rate == -0.2


def test_net_growth_rate_without_a_fee_is_the_total_return_rate(financials: TotalReturnIndex) -> None:
    no_fee = replace(financials, index_fee=0.0)
    assert no_fee.net_growth_rate() == pytest.approx(0.06)


def test_net_growth_rate_takes_the_fee_off_the_value_each_year(financials: TotalReturnIndex) -> None:
    # 1.06 x (1 - 0.005) = 1.0547: the fee is a share of the value, so the net rate is 5.47%, not 5.5%
    half_percent_fee = replace(financials, index_fee=0.005)
    assert half_percent_fee.net_growth_rate() == pytest.approx(0.0547)


def test_net_growth_rate_is_negative_when_the_fee_exceeds_the_return(financials: TotalReturnIndex) -> None:
    flat = replace(financials, total_return_rate=0.0, index_fee=0.01)
    assert flat.net_growth_rate() == pytest.approx(-0.01)


def test_indices_by_asset_id_keys_each_index_by_its_id(financials: TotalReturnIndex) -> None:
    utilities = replace(financials, asset_id="XXIX00000045", nace="D", sector=Sector.UTILITIES)

    by_id = indices_by_asset_id([financials, utilities])

    assert list(by_id) == ["XXIX00000029", "XXIX00000045"]
    assert by_id["XXIX00000029"] is financials
    assert by_id["XXIX00000045"] is utilities


def test_indices_by_asset_id_rejects_a_repeated_id(financials: TotalReturnIndex) -> None:
    # A plain dict comprehension would keep the second position and drop the first without a word
    with pytest.raises(ValueError, match="Asset ID XXIX00000029 is used by two indices"):
        indices_by_asset_id([financials, replace(financials, units=5.0)])
