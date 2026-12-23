"""Property tests for nearest_banded_values and edge cases of rebalance_to_bands.

test_BandRebalance.py checks the band solver on cases worked out by hand. These tests check it
on many random portfolios instead, against conditions that any correct answer must meet, so
they need no reference solver.
"""
from datetime import date
from typing import List, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from osem import MainLoop
from osem.AllocationClasses import AllocationBand, AllocationBands, AssetClass
from osem.MainLoop import (
    BandedPartition,
    Holdings,
    asset_class_market_values,
    nearest_banded_values,
    portfolio_market_value,
    rebalance_to_bands,
)
from osem.SectorClass import Sector

T0 = date(2024, 4, 29)


def _violation(values: npt.NDArray[np.float64], partitions: List[BandedPartition]) -> float:
    """Largest amount by which a group total is outside its band."""
    worst = 0.0
    for partition in partitions:
        totals = np.bincount(partition.groups, weights=values, minlength=len(partition.lower))
        worst = max(worst, float(np.max(totals - partition.upper)), float(np.max(partition.lower - totals)))
    return worst


def _random_case(
    rng: np.random.Generator,
) -> Tuple[npt.NDArray[np.float64], List[BandedPartition], List[Tuple[int, int]]]:
    """Cells of a random portfolio, by asset class and sector, with random bands on both."""
    cells: List[Tuple[int, int]] = []
    while len(cells) < 3:
        n_classes, n_sectors = int(rng.integers(2, 5)), int(rng.integers(2, 9))
        cells = [(a, s) for a in range(n_classes) for s in range(n_sectors) if rng.random() < 0.6]
    sizes = rng.lognormal(0.0, 1.5, len(cells))
    total = float(np.sum(sizes))
    partitions: List[BandedPartition] = []
    for position in (0, 1):
        groups = sorted({cell[position] for cell in cells})
        lower = rng.uniform(0.0, 0.25, len(groups)) * (rng.random(len(groups)) < 0.5)
        upper = np.minimum(1.0, lower + rng.uniform(0.1, 0.8, len(groups)))
        partitions.append(
            BandedPartition(
                groups=np.array([groups.index(cell[position]) for cell in cells], dtype=np.int64),
                lower=lower * total,
                upper=upper * total,
            )
        )
    return sizes, partitions, cells


# The sizes, the trading weights and the bands of a case, and the solver's answer
FeasibleCase = Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], List[BandedPartition], npt.NDArray[np.float64]]


def _feasible_cases(count: int) -> List[FeasibleCase]:
    """Random cases whose bands can all be met, each with the solver's answer. The trading weights are the sizes."""
    rng = np.random.default_rng(20261215)
    cases: List[FeasibleCase] = []
    while len(cases) < count:
        sizes, partitions, _ = _random_case(rng)
        values = nearest_banded_values(sizes, partitions)
        if _violation(values, partitions) <= 1e-10 * float(np.sum(sizes)):
            cases.append((sizes, sizes, partitions, values))
    return cases


def _feasible_cases_with_empty_cells(count: int) -> List[FeasibleCase]:
    """The same, but about a third of the cells are worth nothing and still have a trading weight."""
    rng = np.random.default_rng(20261222)
    cases: List[FeasibleCase] = []
    while len(cases) < count:
        trading_weights, partitions, _ = _random_case(rng)
        held = rng.random(len(trading_weights)) > 1 / 3
        if held.all() or not held.any():
            continue
        sizes = trading_weights * held
        sizes *= float(np.sum(trading_weights)) / float(np.sum(sizes))  # The bands are amounts of this total
        values = nearest_banded_values(sizes, partitions, trading_weights)
        if _violation(values, partitions) <= 1e-10 * float(np.sum(sizes)):
            cases.append((sizes, trading_weights, partitions, values))
    return cases


FEASIBLE_CASES = _feasible_cases(40) + _feasible_cases_with_empty_cells(40)


@pytest.mark.parametrize("case", range(len(FEASIBLE_CASES)))
def test_nearest_banded_values_is_feasible(case: int) -> None:
    sizes, _, partitions, values = FEASIBLE_CASES[case]
    total = float(np.sum(sizes))

    assert float(np.sum(values)) == pytest.approx(total, rel=1e-12)
    assert float(np.min(values)) >= -1e-12 * total
    assert _violation(values, partitions) <= 1e-9 * total


@pytest.mark.parametrize("case", range(len(FEASIBLE_CASES)))
def test_nearest_banded_values_is_the_least_trading_answer(case: int) -> None:
    # The answer x minimises f(y) = sum((y - s)^2 / w) over a convex set, where w are the trading
    # weights, so for every other point y of that set the gradient of f at x points away from y:
    # sum(2 (x - s) / w * (y - x)) >= 0. The answers for other starting sizes with the same
    # total and bands are such points y. A solver that stopped early, or found a point that
    # meets the bands but trades more than needed, fails this for some y.
    sizes, trading_weights, partitions, values = FEASIBLE_CASES[case]
    total = float(np.sum(sizes))
    gradient = 2.0 * (values - sizes) / trading_weights
    rng = np.random.default_rng(case)
    for _ in range(5):
        other_sizes = rng.lognormal(0.0, 1.5, len(sizes))
        other_sizes *= total / float(np.sum(other_sizes))
        other = nearest_banded_values(other_sizes, partitions)
        if _violation(other, partitions) > 1e-10 * total:
            continue
        assert float(np.dot(gradient, other - values)) >= -1e-7 * total


@pytest.mark.parametrize("case", range(len(FEASIBLE_CASES)))
def test_nearest_banded_values_does_not_depend_on_the_order_of_the_cells(case: int) -> None:
    sizes, trading_weights, partitions, values = FEASIBLE_CASES[case]
    order = np.random.default_rng(case).permutation(len(sizes))
    shuffled = [BandedPartition(p.groups[order], p.lower, p.upper) for p in partitions]

    shuffled_values = nearest_banded_values(sizes[order], shuffled, trading_weights[order])

    np.testing.assert_allclose(shuffled_values, values[order], atol=1e-8 * float(np.sum(sizes)))


def _small_portfolio(
    rng: np.random.Generator,
) -> Tuple[npt.NDArray[np.float64], List[BandedPartition], npt.NDArray[np.float64]]:
    """
    Sizes of 3 to 5 cells, bands on their asset classes and sectors, and other values of the same
    cells that meet every band: each band is drawn around the total of its group in those values.
    """
    count = int(rng.integers(3, 6))
    cells = [divmod(int(cell), 6) for cell in rng.permutation(4 * 6)[:count]]  # Asset class and sector
    sizes = rng.lognormal(0.0, 1.0, count)
    other = rng.lognormal(0.0, 1.0, count)
    total = float(np.sum(sizes))
    other *= total / float(np.sum(other))
    partitions: List[BandedPartition] = []
    for position in (0, 1):
        names = sorted({cell[position] for cell in cells})
        groups = np.array([names.index(cell[position]) for cell in cells], dtype=np.int64)
        group_totals = np.bincount(groups, weights=other)
        room = 0.05 * total * rng.random((2, len(names)))
        partitions.append(BandedPartition(groups, np.maximum(group_totals - room[0], 0.0), group_totals + room[1]))
    return sizes, partitions, other


@pytest.mark.parametrize("case", range(60))
def test_nearest_banded_values_does_not_give_up_on_bands_that_can_be_met(case: int) -> None:
    # The cases above keep only answers that meet the bands, so they do not show a solver that
    # stops too early. Here the other values prove that the bands can be met. With so few cells
    # the solver often stands still for many rounds before it moves on
    sizes, partitions, other = _small_portfolio(np.random.default_rng(case))
    total = float(np.sum(sizes))

    values = nearest_banded_values(sizes, partitions)

    assert float(np.sum(values)) == pytest.approx(total, rel=1e-12)
    assert float(np.min(values)) >= -1e-12 * total
    assert _violation(values, partitions) <= 1e-9 * total
    # The least trading, by the same condition as in the test above
    assert float(np.dot(2.0 * (values - sizes) / sizes, other - values)) >= -1e-7 * total


def test_nearest_banded_values_notices_that_the_bands_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each cell is alone in its asset class and in its sector, and the lower of its two maximums
    # is 25, 30 or 40, so 5 of the 100 have no place. The solver must see that no later round
    # changes the values, and not go on for all of its 20,000 rounds
    by_class = BandedPartition(np.array([0, 1, 2]), np.zeros(3), np.array([30.0, 30.0, 60.0]))
    by_sector = BandedPartition(np.array([0, 1, 2]), np.zeros(3), np.array([25.0, 50.0, 40.0]))
    project = MainLoop._project_on_partition
    steps: List[BandedPartition] = []

    def counted(
        values: npt.NDArray[np.float64], sizes: npt.NDArray[np.float64], partition: BandedPartition, total: float
    ) -> npt.NDArray[np.float64]:
        steps.append(partition)
        return project(values, sizes, partition, total)

    monkeypatch.setattr(MainLoop, "_project_on_partition", counted)
    values = nearest_banded_values(np.array([45.0, 48.0, 7.0]), [by_class, by_sector])

    assert float(np.sum(values)) == pytest.approx(100.0)
    assert len(steps) < 1000


def test_nearest_banded_values_keeps_the_total_when_the_bands_conflict() -> None:
    # Four sectors held, each capped so that together they can hold only 85%: no answer meets
    # every band. The solver must still keep the total, hold nothing negative and stay finite
    sizes = np.array([30.0, 30.0, 10.0, 30.0])
    by_class = BandedPartition(np.array([0, 0, 1, 2]), np.array([5.0, 10.0, 0.0]), np.array([60.0, 30.0, 40.0]))
    by_sector = BandedPartition(np.array([0, 1, 2, 3]), np.zeros(4), np.array([15.0, 15.0, 15.0, 40.0]))

    values = nearest_banded_values(sizes, [by_class, by_sector])

    assert np.all(np.isfinite(values))
    assert float(np.min(values)) >= 0.0
    assert float(np.sum(values)) == pytest.approx(100.0)


def _two_class_portfolio() -> Tuple[List[Holdings], dict[str, AssetClass], dict[str, Sector]]:
    """Equities over their band, and bonds with one position that matured (0 units, price 0)."""
    equities = Holdings(
        pd.DataFrame({T0: [10.0, 20.0]}, index=["EQ_FIN", "EQ_TECH"]),
        pd.DataFrame({T0: [40.0, 20.0]}, index=["EQ_FIN", "EQ_TECH"]),
    )
    bonds = Holdings(
        pd.DataFrame({T0: [100.0, 0.0, 50.0]}, index=["GOV", "MATURED", "CORP_FIN"]),
        pd.DataFrame({T0: [1.0, 0.0, 2.0]}, index=["GOV", "MATURED", "CORP_FIN"]),
    )
    classes = {
        "EQ_FIN": AssetClass.EQUITY, "EQ_TECH": AssetClass.EQUITY,
        "GOV": AssetClass.GOVERNMENT_BOND, "MATURED": AssetClass.CORPORATE_BOND, "CORP_FIN": AssetClass.CORPORATE_BOND,
    }
    sectors = {
        "EQ_FIN": Sector.FINANCIALS, "EQ_TECH": Sector.TECHNOLOGY,
        "GOV": Sector.GOVERNMENT, "MATURED": Sector.INDUSTRIALS, "CORP_FIN": Sector.FINANCIALS,
    }
    return [equities, bonds], classes, sectors


def test_rebalance_leaves_a_matured_position_at_zero() -> None:
    # The matured bond is alone in its cell (corporate bonds in Industrials), which is worth 0
    # and left out of the solver. It must stay at 0 units, not become NaN
    holdings, classes, sectors = _two_class_portfolio()
    bank = pd.DataFrame({T0: [7.0]})
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.0, 0.5)])

    result = rebalance_to_bands(T0, bank, holdings, classes, sectors, bands)

    _, bonds = result.units
    assert float(bonds[T0].loc["MATURED"]) == 0.0
    for units in result.units:
        assert not units[T0].isna().any()
    assert result.breaches == []
    assert asset_class_market_values(holdings, classes, T0)[AssetClass.EQUITY] == pytest.approx(500.0)


def test_rebalance_sales_equal_purchases_and_keep_the_cash() -> None:
    holdings, classes, sectors = _two_class_portfolio()
    before = {
        asset_id: float(h.units[T0].loc[asset_id] * h.price[T0].loc[asset_id])
        for h in holdings
        for asset_id in h.units.index
    }
    bank = pd.DataFrame({T0: [7.0]})
    bands = AllocationBands([AllocationBand(AssetClass.EQUITY, 0.0, 0.5), AllocationBand(Sector.FINANCIALS, 0.0, 0.45)])

    result = rebalance_to_bands(T0, bank, holdings, classes, sectors, bands)

    after = {
        asset_id: float(h.units[T0].loc[asset_id] * h.price[T0].loc[asset_id])
        for h in holdings
        for asset_id in h.units.index
    }
    sold = sum(max(before[a] - after[a], 0.0) for a in before)
    bought = sum(max(after[a] - before[a], 0.0) for a in before)
    assert result.breaches == []
    assert result.sales == pytest.approx(sold)
    assert bought == pytest.approx(sold)
    assert portfolio_market_value(holdings, T0) == pytest.approx(1000.0)
    assert float(result.bank_account[T0].iloc[0]) == pytest.approx(7.0)
