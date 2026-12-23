import math
from dataclasses import dataclass
from datetime import date
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from osem.AllocationClasses import AllocationBand, AllocationBands, AllocationCell, AssetClass
from osem.SectorClass import Sector

# The weight of every asset class as a share of the invested assets, cash excluded. 0.25 means 25%
AssetMix = Dict[AssetClass, float]

# The return of every asset class over one year. 0.05 means 5%, and None that nothing was held
AssetReturns = Dict[AssetClass, Optional[float]]

# What the manager is told that each asset class is called
ASSET_CLASS_NAMES: Dict[AssetClass, str] = {
    AssetClass.EQUITY: "Equities",
    AssetClass.CORPORATE_BOND: "Corporate bonds",
    AssetClass.GOVERNMENT_BOND: "Government bonds",
    AssetClass.TOTAL_RETURN_INDEX: "Indices",
}

MIN_MANAGER_WEIGHT = 0.001
"""Lowest weight that a manager's mix leaves in an asset class. Trading only scales the positions
that are held, so equities or indices that were all sold could never be bought back."""


@dataclass(frozen=True)
class ManagerDecision:
    """
    What the investment manager decides on one projection date: the mix of asset classes that the
    portfolio should hold, and why. The weights are the ones the manager asks for. closest_mix
    checks them and gives the mix that the model trades to.

    Parameters
    ----------
    decision_date: date
        The projection date of the decision. Ex. decision_date = date(2031, 9, 30)
    weights: AssetMix
        The weight of every asset class, each from 0 to 1. They do not have to add up to 1
    reason: str
        Why the manager chose these weights. Can be empty
    """
    decision_date: date
    weights: AssetMix
    reason: str

    def __post_init__(self) -> None:
        if set(self.weights) != set(AssetClass):
            raise ValueError(f"A decision must have one weight for each of {', '.join(map(str, AssetClass))}")
        for asset_class, weight in self.weights.items():
            # Written as "not ... <= ..." so that a NaN, for which every comparison is false, fails too
            if not 0.0 <= weight <= 1.0:
                raise ValueError(f"The {asset_class} weight must be from 0 to 1, not {weight}")


class ManagerCallError(RuntimeError):
    """
    The LLM that plays the investment manager could not be asked, or its answer cannot be used.
    The message says what went wrong and, where that is known, what to do about it.
    """


@dataclass(frozen=True)
class ManagerSettings:
    """
    How the investment manager that an LLM plays is set up, read with get_manager_settings.

    Parameters
    ----------
    model: str
        Name of the Claude model that plays the manager. Ex. model = "claude-opus-5-6"
    past_years: int
        How many earlier years of returns the manager sees, besides those of the year that just
        ended. Ex. past_years = 5
    past_decisions: int
        How many of its own last decisions the manager sees. Ex. past_decisions = 3
    character: str
        Who the manager is, in plain words. Ex. character = "You are the careful manager of a fund."
    """
    model: str
    past_years: int
    past_decisions: int
    character: str

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("The name of the manager's model cannot be empty")
        if self.past_years < 0:
            raise ValueError(f"The number of past years that the manager sees cannot be negative: {self.past_years}")
        if self.past_decisions < 0:
            raise ValueError(f"The number of past decisions that the manager sees cannot be negative: {self.past_decisions}")
        if not self.character.strip():
            raise ValueError("The description of the manager's character cannot be empty")


def _amount_text(amount: float) -> str:
    """
    Write an amount for the manager's summary, in millions if it is a million or more.

    Parameters
    ----------
    amount: float
        The amount

    Returns
    -------
    str
        The text. Ex. "182.3 million" or "816,000"
    """
    return f"{amount / 1e6:,.1f} million" if abs(amount) >= 1e6 else f"{amount:,.0f}"


def _mix_text(mix: AssetMix) -> str:
    """
    Write the weights of a mix for the manager's summary.

    Parameters
    ----------
    mix: AssetMix
        The weight of every asset class

    Returns
    -------
    str
        The text. Ex. "equities 22.0%, corporate bonds 14.0%, government bonds 57.0%, indices 7.0%"
    """
    return ", ".join(f"{name.lower()} {mix[asset_class]:.1%}" for asset_class, name in ASSET_CLASS_NAMES.items())


@dataclass(frozen=True)
class ManagerSummary:
    """
    What the investment manager that an LLM plays knows before deciding on one projection date.
    It only has facts that a person could know on that date. The growth rates in the input files,
    which say how the assets will do, are not among them.

    Parameters
    ----------
    summary_date: date
        The projection date of the decision. Ex. summary_date = date(2031, 9, 30)
    assets: float
        Market value of the invested assets and the cash, after this year's cash was invested
    liability_name: str
        What the assets are held for. Ex. liability_name = "Value of the policies"
    liability_value: float
        The amount of it
    cash_invested: float
        The cash that this year's income left to invest after the payments. Negative if assets
        had to be sold to make the payments
    risk_free_yield: float
        The 10-year risk-free yield on this date. Ex. risk_free_yield = 0.0372
    new_bond_spread: Optional[float]
        The average spread of newly issued corporate bonds over the risk-free yield; None if no
        new corporate bonds are bought
    weights: AssetMix
        The weight of every asset class now, before the decision
    limits: Dict[AssetClass, AllocationBand]
        The lowest and the highest weight that the manager can choose, from manager_limits
    returns: Dict[date, AssetReturns]
        The returns of every year so far, by the date on which the year ended, oldest first. The
        last one ended on summary_date
    decisions: Sequence[Tuple[ManagerDecision, AssetMix]]
        The decisions on earlier dates, oldest first, each with the mix that was used
    """
    summary_date: date
    assets: float
    liability_name: str
    liability_value: float
    cash_invested: float
    risk_free_yield: float
    new_bond_spread: Optional[float]
    weights: AssetMix
    limits: Dict[AssetClass, AllocationBand]
    returns: Dict[date, AssetReturns]
    decisions: Sequence[Tuple[ManagerDecision, AssetMix]]

    def to_text(self, past_years: int, past_decisions: int) -> str:
        """
        Write the summary as the text that the LLM reads.

        Parameters
        ----------
        self: ManagerSummary
        past_years: int
            How many earlier years of returns to show, besides those of the year that just ended
        past_decisions: int
            How many of the last decisions to show

        Returns
        -------
        str
            The amounts, a table with the asset classes, and then the earlier returns and
            decisions, if there are any to show
        """
        def table_text(table: pd.DataFrame) -> str:
            return table.to_string(float_format="{:.1%}".format, na_rep="none held", col_space=10)

        moved = "Cash invested" if self.cash_invested >= 0.0 else "Assets sold to make payments"
        lines = [
            f"Date: {self.summary_date:%d %B %Y}",
            f"Assets: {_amount_text(self.assets)}",
            f"{self.liability_name}: {_amount_text(self.liability_value)}",
            f"{moved} this year: {_amount_text(abs(self.cash_invested))}",
            f"10-year risk-free yield: {self.risk_free_yield:.2%}",
        ]
        if self.new_bond_spread is not None:
            lines.append(f"Spread of new corporate bonds: {self.new_bond_spread:.2%}")
        this_year = self.returns[self.summary_date]
        asset_classes = pd.DataFrame(
            {
                "Weight now": [self.weights[asset_class] for asset_class in ASSET_CLASS_NAMES],
                "Lowest": [self.limits[asset_class].min_weight for asset_class in ASSET_CLASS_NAMES],
                "Highest": [self.limits[asset_class].max_weight for asset_class in ASSET_CLASS_NAMES],
                "Return this year": [this_year[asset_class] for asset_class in ASSET_CLASS_NAMES],
            },
            index=list(ASSET_CLASS_NAMES.values()),
            dtype=float,
        )
        lines += ["", table_text(asset_classes)]

        # Counted from the start, because the last 0 entries as [-0:] would be the whole list
        earlier_years = [year_end for year_end in self.returns if year_end < self.summary_date]
        shown_years = earlier_years[max(len(earlier_years) - past_years, 0):]
        if shown_years:
            earlier_returns = pd.DataFrame(
                {
                    name: [self.returns[year_end][asset_class] for year_end in shown_years]
                    for asset_class, name in ASSET_CLASS_NAMES.items()
                },
                index=[f"{year_end:%d %B %Y}" for year_end in shown_years],
                dtype=float,
            )
            lines += ["", "Returns of earlier years, by the date on which the year ended", table_text(earlier_returns)]

        shown_decisions = self.decisions[max(len(self.decisions) - past_decisions, 0):]
        if shown_decisions:
            lines += ["", "Your last decisions"]
        for decision, mix in shown_decisions:
            lines.append(f"{decision.decision_date:%d %B %Y}: {_mix_text(decision.weights)}. Reason: {decision.reason}")
            if _mix_text(mix) != _mix_text(decision.weights):
                lines.append(f"These weights were not allowed. The fund used {_mix_text(mix)}.")
        return "\n".join(lines)


def manager_limits(bands: AllocationBands, tradable: Collection[AllocationCell]) -> Dict[AssetClass, AllocationBand]:
    """
    Give the lowest and the highest weight of every asset class that a manager can choose on one
    date. They follow from the strategic allocation bands:

    - the weight must be inside the band of the asset class;
    - an asset class cannot have more than the highest weights of its sectors together. Ex. when
      the only corporate bonds left are in Industrials, which can be at most 15%, corporate bonds
      can be at most 15% too. An asset class that cannot be bought at all has a weight of 0;
    - it must also leave room for the lowest weights of the sectors that it is not in;
    - in the same way, it needs at least the lowest weights of the sectors that only it is in,
      and what the sectors of the other asset classes cannot hold.

    Every asset class that can be bought keeps at least MIN_MANAGER_WEIGHT, or its highest weight
    if that is lower.

    Parameters
    ----------
    bands: AllocationBands
        The strategic allocation bands of the run
    tradable: Collection[AllocationCell]
        The pairs of an asset class and a sector that can be bought on this date, from
        tradable_cells

    Returns
    -------
    Dict[AssetClass, AllocationBand]
        The limits of every asset class, in reporting order
    """
    lowest: AssetMix = {}
    highest: AssetMix = {}
    for asset_class in AssetClass:
        band = bands.band_of(asset_class)
        sectors = {sector for cell_class, sector in tradable if cell_class == asset_class}
        other_sectors = {sector for cell_class, sector in tradable if cell_class != asset_class}
        most = min(
            band.max_weight,
            math.fsum(bands.band_of(sector).max_weight for sector in sectors),
            1.0 - math.fsum(bands.band_of(sector).min_weight for sector in other_sectors - sectors),
        )
        least = max(
            band.min_weight,
            math.fsum(bands.band_of(sector).min_weight for sector in sectors - other_sectors),
            1.0 - math.fsum(bands.band_of(sector).max_weight for sector in other_sectors),
        )
        highest[asset_class] = max(most, 0.0)
        # A minimum that cannot be reached on this date gives way
        lowest[asset_class] = min(least, highest[asset_class])
    # Less than MIN_MANAGER_WEIGHT if the lowest weights already add up to almost 1 without it
    room = max(1.0 - math.fsum(lowest.values()), 0.0)
    floor = min(MIN_MANAGER_WEIGHT, room / len(lowest))
    return {
        asset_class: AllocationBand(
            asset_class, max(lowest[asset_class], min(floor, highest[asset_class])), highest[asset_class]
        )
        for asset_class in AssetClass
    }


def closest_mix(weights: AssetMix, limits: Dict[AssetClass, AllocationBand]) -> AssetMix:
    """
    Give the mix that the model trades to: the weights the manager asks for if they are inside
    the limits and add up to 1, and otherwise the closest mix that is.

    The closest mix has the smallest sum of squared differences from the weights asked for. To
    get there, every weight moves by the same number of percentage points, except that none goes
    past its limits. Ex. a manager who asks for 35% equities, 15% corporate bonds, 45% government
    bonds and 5% indices, when equities can be at most 25% and indices at most 10%, gets 25%,
    18.33%, 48.33% and 8.33%.

    Sometimes no mix is inside every limit, such as when corporate bonds can no longer be bought
    and the highest weights of the others add up to 95%. All weights are then at their limits,
    scaled to add up to 1. rebalance_to_bands does the same with bands that cannot all be met.

    Parameters
    ----------
    weights: AssetMix
        The weight of every asset class that the manager asks for
    limits: Dict[AssetClass, AllocationBand]
        The limits of every asset class, from manager_limits

    Returns
    -------
    AssetMix
        The weight of every asset class, adding up to 1, or only zeros if nothing can be traded
    """
    def moved_by(shift: float) -> AssetMix:
        return {
            asset_class: min(max(weights[asset_class] + shift, limit.min_weight), limit.max_weight)
            for asset_class, limit in limits.items()
        }

    mix = moved_by(0.0)
    if mix == weights and math.isclose(math.fsum(mix.values()), 1.0, abs_tol=1e-12):
        return mix
    # The total grows with the shift: every weight is at its lowest at -1 and at its highest at 1.
    # Halving that range 60 times finds the shift that makes the total 1, up to float rounding
    low, high = -1.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2.0
        if math.fsum(moved_by(middle).values()) < 1.0:
            low = middle
        else:
            high = middle
    mix = moved_by(high)
    total = math.fsum(mix.values())
    if total > 0.0 and not math.isclose(total, 1.0, abs_tol=1e-12):
        mix = {asset_class: weight / total for asset_class, weight in mix.items()}
    return mix


def bands_at_mix(mix: AssetMix, bands: AllocationBands) -> AllocationBands:
    """
    Give the bands that make rebalance_to_bands trade to a mix: the weight of every asset class is
    fixed, and the sector bands of the run still apply. The band of the Government sector is left
    out, as the weight of the government bonds already fixes it.

    Parameters
    ----------
    mix: AssetMix
        The weight of every asset class, from closest_mix
    bands: AllocationBands
        The strategic allocation bands of the run

    Returns
    -------
    AllocationBands
        The bands to trade to on this date. The bands of the run if the mix holds only zeros
    """
    if not any(mix.values()):
        return bands
    fixed = [AllocationBand(asset_class, weight, weight) for asset_class, weight in mix.items()]
    sector_bands = [band for sector, band in bands.sector_bands.items() if sector is not Sector.GOVERNMENT]
    return AllocationBands([*fixed, *sector_bands])


def used_weight_column(asset_class: AssetClass) -> str:
    """
    Name the Manager_Decisions.csv column with the weight of an asset class in the mix that was
    used. The weight the manager asked for is in the column with the name of the asset class.

    Parameters
    ----------
    asset_class: AssetClass
        The asset class. Ex. asset_class = AssetClass.EQUITY

    Returns
    -------
    str
        The column name. Ex. "Equity_Used"
    """
    return f"{asset_class.value}_Used"


def decisions_to_frame(decisions: List[Tuple[ManagerDecision, AssetMix]]) -> pd.DataFrame:
    """
    Arrange the decisions of a run as the rows of Manager_Decisions.csv. The file can be copied to
    the input folder and followed in a replay, so it has the columns that get_manager_decisions
    reads and its dates are written as in the input files (dd/mm/yyyy).

    Parameters
    ----------
    decisions: List[Tuple[ManagerDecision, AssetMix]]
        Each decision of the run with the mix that was used, from closest_mix

    Returns
    -------
    pd.DataFrame
        One row per decision, in the order given, with the columns Date, the weight asked for of
        each asset class (such as Equity), the weight used (such as Equity_Used) and Reason
    """
    return pd.DataFrame(
        [
            {
                "Date": decision.decision_date.strftime("%d/%m/%Y"),
                **{asset_class.value: decision.weights[asset_class] for asset_class in AssetClass},
                **{used_weight_column(asset_class): mix[asset_class] for asset_class in AssetClass},
                "Reason": decision.reason,
            }
            for decision, mix in decisions
        ],
        # Listed so that the file keeps its header in a run without a manager
        columns=[
            "Date",
            *(asset_class.value for asset_class in AssetClass),
            *(used_weight_column(asset_class) for asset_class in AssetClass),
            "Reason",
        ],
    )
