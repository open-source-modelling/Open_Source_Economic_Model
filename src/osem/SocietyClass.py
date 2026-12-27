from dataclasses import dataclass

import pandas as pd


@dataclass
class Society:
    """
    Demographic tables used by liability decrement sampling.

    Parameters
    ----------
    mortality_male: pd.Series
        Annual mortality rates indexed by integer age.
    mortality_female: pd.Series
        Annual mortality rates indexed by integer age.
    """

    mortality_male: pd.Series
    mortality_female: pd.Series

    def mortality_rate(self, age: int, is_female: bool) -> float:
        """
        Look up the annual mortality rate q at age, clamping to table bounds.

        Parameters
        ----------
        age: int
            Age in completed years.
        is_female: bool
            If True, use the female table; otherwise the male table.

        Returns
        -------
        float
            Annual mortality probability in [0, 1].

        Raises
        ------
        ValueError
            If the rate in the table is not from 0 to 1.
        """
        table = self.mortality_female if is_female else self.mortality_male
        min_age = int(table.index.min())
        max_age = int(table.index.max())
        clamped = min(max(age, min_age), max_age)
        rate = float(table.loc[clamped])
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"Invalid mortality rate {rate} at age {clamped}: expected a probability from 0 to 1")
        return rate

    def with_mortality_stress(self, change: float) -> "Society":
        """
        Raise or lower every mortality rate by the same percentage, for a scenario. A rate never
        goes above 1.

        Parameters
        ----------
        self: Society instance
            The society with its usual rates. It does not change
        change: float
            The change as a part of the rates. Ex. change = 0.15 for 15% more deaths

        Returns
        -------
        Society
            The society with the changed rates, or the society itself if the change is 0
        """
        if change == 0:
            return self
        return Society(
            mortality_male=(self.mortality_male * (1.0 + change)).clip(upper=1.0),
            mortality_female=(self.mortality_female * (1.0 + change)).clip(upper=1.0),
        )
