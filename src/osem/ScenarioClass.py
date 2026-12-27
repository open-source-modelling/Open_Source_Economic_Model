import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

import pandas as pd

# The scenario setting of a run without a scenario, in which every year is a normal one
NORMAL_RUN = "none"
# The scenario setting that runs the model without a scenario and with every scenario in the file
ALL_SCENARIOS = "all"

# The columns of Scenarios.csv with a change, and the field of ScenarioYear that holds each of them
SCENARIO_COLUMNS: Dict[str, str] = {
    "Equity": "equity",
    "Total_Return_Index": "total_return_index",
    "Interest_Rate": "interest_rate",
    "Corporate_Spread": "corporate_spread",
    "Lapse_Stress": "lapse_stress",
    "Mortality_Stress": "mortality_stress",
}
# The columns with a change of a price, which is for one year only
PRICE_COLUMNS = ("Equity", "Total_Return_Index")
# The columns with a change that stays for the rest of the run, and the smallest and the largest
# change that is allowed in one year and also in total
LASTING_LIMITS: Dict[str, Tuple[float, float]] = {
    "Interest_Rate": (-0.2, 0.2),
    "Corporate_Spread": (-0.2, 0.2),
    "Lapse_Stress": (-1.0, 1.0),
    "Mortality_Stress": (-1.0, 5.0),
}
# The columns with a change in percent. The other ones are in percentage points
PERCENT_COLUMNS = (*PRICE_COLUMNS, "Mortality_Stress")
# The columns that only change something in a run with unit-linked policies
POLICY_COLUMNS = ("Lapse_Stress", "Mortality_Stress")

# Names that Windows does not allow for a folder
RESERVED_FOLDER_NAMES = re.compile(r"con|prn|aux|nul|com\d|lpt\d", re.IGNORECASE)

# What the report calls each change
CHANGE_NAMES: Dict[str, str] = {
    "Equity": "equities",
    "Total_Return_Index": "indices",
    "Interest_Rate": "interest rates",
    "Corporate_Spread": "corporate spreads",
    "Lapse_Stress": "lapses",
    "Mortality_Stress": "deaths",
}


@dataclass(frozen=True)
class ScenarioYear:
    """
    What happens in one year of a scenario. None means that nothing unusual happens to it. A price
    grows as usual again after the year, but every other change stays for the rest of the run, until
    another year changes it back.

    Parameters
    ----------
    equity: Optional[float]
        How much the price of every share changes in the year, instead of its usual growth. The
        dividends come on top. Ex. equity = -0.3 for a fall of 30%
    total_return_index: Optional[float]
        How much the level of every index changes in the year, instead of its usual growth. The fee
        of the index is already in it. Ex. total_return_index = 0.15
    interest_rate: Optional[float]
        How much the risk-free yield of every maturity changes. Ex. interest_rate = 0.01 for one
        percentage point more, so 4% instead of 3%
    corporate_spread: Optional[float]
        How much the z-spread of every corporate bond changes, also of the bonds that are issued
        from then on. Ex. corporate_spread = 0.02
    lapse_stress: Optional[float]
        How much the yearly lapse rate of every policy changes. Ex. lapse_stress = 0.36 for 36
        percentage points more, so 40% instead of 4%
    mortality_stress: Optional[float]
        How much the death rates of every age and sex change, as a part of the rates in the
        mortality table. Ex. mortality_stress = 0.15 for 15% more deaths
    """
    equity: Optional[float] = None
    total_return_index: Optional[float] = None
    interest_rate: Optional[float] = None
    corporate_spread: Optional[float] = None
    lapse_stress: Optional[float] = None
    mortality_stress: Optional[float] = None

    def __post_init__(self) -> None:
        for column, change in self.changes().items():
            if change is None:
                continue
            # Written as "not ... < ..." so that a NaN, for which every comparison is false, fails too.
            # The upper limits catch a change that was typed in percent, such as 15 for 0.15
            if column in PRICE_COLUMNS:
                if not -1.0 < change <= 1.0:
                    raise ValueError(f"{column} must be above -1 and at most 1, where 0.01 means 1%, not {change}")
                continue
            lowest, highest = LASTING_LIMITS[column]
            if not lowest <= change <= highest:
                unit = "1%" if column in PERCENT_COLUMNS else "one percentage point"
                raise ValueError(f"{column} must be from {lowest:g} to {highest:g}, where 0.01 means {unit}, not {change}")

    def changes(self) -> Dict[str, Optional[float]]:
        """
        Give the changes of the year by their column of Scenarios.csv.

        Parameters
        ----------
        self: ScenarioYear instance
            The year of interest

        Returns
        -------
        Dict[str, Optional[float]]
            The change in each column, in the order of the file; None if there is none
        """
        return {
            "Equity": self.equity,
            "Total_Return_Index": self.total_return_index,
            "Interest_Rate": self.interest_rate,
            "Corporate_Spread": self.corporate_spread,
            "Lapse_Stress": self.lapse_stress,
            "Mortality_Stress": self.mortality_stress,
        }


@dataclass(frozen=True)
class Scenario:
    """
    A what-if story for the markets and the customers: the years in which they do not follow their
    usual course.

    Parameters
    ----------
    name: str
        The name that the scenario setting in Parameters.csv picks it by. Ex. name = "crash"
    years: Dict[date, ScenarioYear]
        What happens in each of these years, by the projection date on which the year ends. Every
        other year is a normal one
    """
    name: str
    years: Dict[date, ScenarioYear] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A scenario must have a name")
        if self.name.lower() in (NORMAL_RUN, ALL_SCENARIOS):
            raise ValueError(f"A scenario cannot be called {self.name!r}, because the scenario setting has its own use for it")
        # The name is also the name of the folder with the results, which has to work on Windows too
        if not re.fullmatch(r"[\w -]{1,50}", self.name) or RESERVED_FOLDER_NAMES.fullmatch(self.name):
            raise ValueError(
                f"The name {self.name!r} cannot be used for a folder. A name can have up to 50 letters, "
                "digits, spaces, hyphens and underscores"
            )
        # Far below its usual course, a yield could even fall under -100%, and no bond would have a price
        for column, (lowest, highest) in LASTING_LIMITS.items():
            for year_end in sorted(self.years):
                total = self.lasting_change(column, year_end)
                if not lowest <= total <= highest:
                    raise ValueError(
                        f"The changes of {column} in the scenario {self.name} add up to {total:.4g} on "
                        f"{year_end:%d/%m/%Y}. Each of them stays for the rest of the run, so together they "
                        f"must be from {lowest:g} to {highest:g}"
                    )

    def lasting_change(self, column: str, current_date: date) -> float:
        """
        Add up the changes of one column that stay for the rest of the run, up to a date.

        Parameters
        ----------
        self: Scenario instance
            The scenario of interest
        column: str
            A column in LASTING_LIMITS. Ex. column = "Lapse_Stress"
        current_date: date
            The projection date of interest. The change of the year that ends on it is included

        Returns
        -------
        float
            The total change. It is exactly 0 when a later year has changed everything back
        """
        total = sum(
            year.changes()[column] or 0.0 for year_end, year in sorted(self.years.items()) if year_end <= current_date
        )
        # Rounded, as 0.07 + 0.13 - 0.2 is 2.7755575615628914e-17
        return round(total, 10)

    def description(self) -> str:
        """
        Say in words what happens in the scenario, for the report.

        Parameters
        ----------
        self: Scenario instance
            The scenario of interest

        Returns
        -------
        str
            The changes by year. Ex. "2031 equities −30%, indices −30%; 2032 equities +15%"
        """
        years: List[str] = []
        for year_end, year in sorted(self.years.items()):
            changes = [
                f"{CHANGE_NAMES[column]} {_change_text(column, change)}"
                for column, change in year.changes().items() if change is not None
            ]
            if changes:
                years.append(f"{year_end.year} {', '.join(changes)}")
        return "; ".join(years) if years else "no changes"


def _change_text(column: str, change: float) -> str:
    """
    Write a change with its sign, in percent or in percentage points.

    Parameters
    ----------
    column: str
        The column of Scenarios.csv that the change is in
    change: float
        The change as a decimal. Ex. change = -0.3

    Returns
    -------
    str
        The change without needless decimals. Ex. "−30%" or "+1.5 points"
    """
    # Rounded first, as 0.07 * 100 is 7.000000000000001
    percent = round(change * 100, 4)
    number = f"{percent:+g}".replace("-", "−")
    if column in PERCENT_COLUMNS:
        return f"{number}%"
    return f"{number} {'point' if abs(percent) == 1 else 'points'}"


def scenario_to_frame(scenario: Optional[Scenario]) -> pd.DataFrame:
    """
    Arrange a scenario as the rows of the scenario file, so that the output folder shows what
    happened in the run.

    Parameters
    ----------
    scenario: Optional[Scenario]
        The scenario of the run, or None for the normal run

    Returns
    -------
    pd.DataFrame
        One row per year of the scenario, in the columns of Scenarios.csv; no rows for the normal run
    """
    rows: List[Dict[str, object]] = []
    if scenario is not None:
        for year_end, year in sorted(scenario.years.items()):
            rows.append({
                "Scenario": scenario.name, "Date": f"{year_end:%d/%m/%Y}", **year.changes()
            })
    return pd.DataFrame(rows, columns=["Scenario", "Date", *SCENARIO_COLUMNS])
