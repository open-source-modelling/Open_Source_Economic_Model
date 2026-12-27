from dataclasses import dataclass, replace
from typing import List, Dict, Optional, Sequence, Tuple
from datetime import date
import math

import pandas as pd
from dateutil.relativedelta import relativedelta


@dataclass(frozen=True)
class UnitLinkedPolicy:
    """
    Static metadata and opening account values for one unit-linked policy.

    Parameters
    ----------
    policy_id: int
        Unique policy identifier.
    birth_date: date
        Policyholder date of birth.
    is_female: bool
        Sex for mortality table lookup.
    is_guaranteed: bool
        Whether the policy has a guarantee, so that its guaranteed value (GV) grows every period.
    premium: float
        Opening annual premium amount.
    mv: float
        Opening account / market value.
    gv: float
        Opening guaranteed value. Has to be 0 if the policy is not guaranteed.
    """

    policy_id: int
    birth_date: date
    is_female: bool
    is_guaranteed: bool
    premium: float
    mv: float
    gv: float

    def __post_init__(self) -> None:
        if self.policy_id <= 0:
            raise ValueError("Policy ID must be greater than 0")
        if self.premium < 0:
            raise ValueError("Premium cannot be negative")
        if self.mv < 0:
            raise ValueError("Market value cannot be negative")
        if self.gv < 0:
            raise ValueError("Guaranteed value cannot be negative")
        if self.gv > 0 and not self.is_guaranteed:
            raise ValueError(f"Policy {self.policy_id} has a guaranteed value of {self.gv} but Is_Guaranteed is 0")

    def age_at(self, as_of: date) -> int:
        """
        Age in completed years at as_of, using days / 365.25.

        Parameters
        ----------
        as_of: date
            Valuation date.

        Returns
        -------
        int
            Floor age in years (non-negative).
        """
        age = math.floor((as_of - self.birth_date).days / 365.25)
        return max(0, age)


@dataclass(frozen=True)
class NewBusinessPolicy:
    """
    One policy that is sold on every projection date: one row of the unit-linked new business
    file, read with get_unit_linked_new_business.

    Parameters
    ----------
    age: int
        Age of the customer in completed years on the joining date, from 0 to 120. Ex. age = 40
    is_female: bool
        Sex for mortality table lookup.
    is_guaranteed: bool
        Whether the policy has a guarantee. Its guaranteed value then opens at mv.
    premium: float
        Yearly premium, before premium growth. The first one is paid a year after joining. Ex. premium = 50
    mv: float
        Market value the policy opens with, which the customer pays for with the initial premium
        (see new_business_premium). Ex. mv = 5000
    """

    age: int
    is_female: bool
    is_guaranteed: bool
    premium: float
    mv: float

    def __post_init__(self) -> None:
        if not 0 <= self.age <= 120:
            raise ValueError(f"Age must be between 0 and 120, not {self.age}")
        # Written so that nan is rejected too, as every comparison with nan is False
        if not 0 <= self.premium < math.inf:
            raise ValueError(f"Premium must be 0 or more, not {self.premium}")
        if not 0 <= self.mv < math.inf:
            raise ValueError(f"MV must be 0 or more, not {self.mv}")
        if self.premium == 0 and self.mv == 0:
            raise ValueError("Premium and MV cannot both be 0")


@dataclass(frozen=True)
class PolicyExit:
    """
    One policy leaving the portfolio during a period.

    Parameters
    ----------
    :type policy_id: int
        Unique identifier of the policy.
    :type exit_type: str
        How the policy left: "Death" or "Lapse".
    :type amount_paid: float
        Everything the customer received: the market value, which the fund pays, and guarantee_paid.
    :type guarantee_paid: float
        The part the insurer paid, because the guaranteed value was above the market value. 0 if it
        was not, or if the fund does not cover this type of exit.
    """
    policy_id: int
    exit_type: str
    amount_paid: float
    guarantee_paid: float


@dataclass(frozen=True)
class UnitLinkedFund:
    """
    Single-pool fund parameters for unit-linked business.

    Parameters
    ----------
    fund_id: int
        Fund identifier (single pool MVP uses one row).
    lapse_rate: float
        Annual lapse probability in [0, 1].
    admin_fee: float
        Annual admin fee as a proportion of MV in [0, 1].
    entry_fee: float
        Entry fee as a proportion of gross premium in [0, 1].
    premium_growth: float
        Annual premium growth rate (non-negative).
    guaranteed_rate: float
        Annual rate in [0, 1] at which the guaranteed value of every guaranteed policy grows. With 0
        the promise is the opening guaranteed value plus the premiums after the entry fee. Ex. guaranteed_rate = 0.02
    guarantee_on_death: bool
        Whether the insurer pays the difference when a customer dies while GV is above MV.
    guarantee_on_lapse: bool
        Whether the insurer pays the difference when a customer lapses while GV is above MV.
    """

    fund_id: int
    lapse_rate: float
    admin_fee: float
    entry_fee: float
    premium_growth: float
    guaranteed_rate: float
    guarantee_on_death: bool
    guarantee_on_lapse: bool

    def __post_init__(self) -> None:
        if self.fund_id <= 0:
            raise ValueError("Fund ID must be greater than 0")
        if not 0 <= self.lapse_rate <= 1:
            raise ValueError("Lapse rate must be between 0 and 1")
        if not 0 <= self.admin_fee <= 1:
            raise ValueError("Admin fee must be between 0 and 1")
        if not 0 <= self.entry_fee <= 1:
            raise ValueError("Entry fee must be between 0 and 1")
        if self.premium_growth < 0:
            raise ValueError("Premium growth cannot be negative")
        if not 0 <= self.guaranteed_rate <= 1:
            raise ValueError("Guaranteed rate must be between 0 and 1")

    def with_lapse_stress(self, change: float) -> "UnitLinkedFund":
        """
        Change the lapse rate, for a scenario.

        Parameters
        ----------
        self: UnitLinkedFund instance
            The fund with its usual lapse rate. It does not change
        change: float
            What is added to the yearly lapse rate. Ex. change = 0.36 for 36 percentage points more

        Returns
        -------
        UnitLinkedFund
            The fund with the changed lapse rate, or the fund itself if the change is 0

        Raises
        ------
        ValueError
            If the changed lapse rate is not from 0 to 1
        """
        if change == 0:
            return self
        return replace(self, lapse_rate=round(self.lapse_rate + change, 10))


def create_new_policies(
    profile: Sequence[NewBusinessPolicy], joining_date: date, first_policy_id: int
) -> List[UnitLinkedPolicy]:
    """
    Create the policies that are sold on one date, one for each row of the new business file.
    The guarantee of a policy that has one opens at its market value, so it promises at least the
    initial premium after the entry fee.

    Parameters
    ----------
    profile: Sequence[NewBusinessPolicy]
        The policies to sell, from get_unit_linked_new_business
    joining_date: date
        The projection date on which the customers join
    first_policy_id: int
        Policy id of the first new policy; the others follow in steps of 1. It has to be above
        every id used so far. Ex. first_policy_id = 11394603

    Returns
    -------
    List[UnitLinkedPolicy]
        The new policies, in the order of the profile. Empty if the profile is empty
    """
    return [
        UnitLinkedPolicy(
            policy_id=policy_id,
            # Half a year past the birthday, as customers are on average. age_at counts years of
            # 365.25 days, so on the birthday itself the age often comes out a year too low
            birth_date=joining_date - relativedelta(years=row.age, months=6),
            is_female=row.is_female,
            is_guaranteed=row.is_guaranteed,
            premium=row.premium,
            mv=row.mv,
            gv=row.mv if row.is_guaranteed else 0.0,
        )
        for policy_id, row in enumerate(profile, start=first_policy_id)
    ]


def new_business_premium(policies: Sequence[UnitLinkedPolicy], fund: UnitLinkedFund) -> Tuple[float, float]:
    """
    Calculate the initial premium that new customers pay when they join, and the entry fee taken
    from it. What is left after the fee is the market value the policies open with.

    Parameters
    ----------
    policies: Sequence[UnitLinkedPolicy]
        The policies sold on one date, from create_new_policies
    fund: UnitLinkedFund
        Fund parameters (entry_fee)

    Returns
    -------
    Tuple[float, float]
        The initial premiums of all the policies together, and the entry fees that are part of them.
        Ex. (5000.0, 150.0) for one policy with an MV of 4850 and an entry fee of 3%

    Raises
    ------
    ValueError
        If the policies open with a market value but the entry fee is 100%, which leaves nothing for it
    """
    opening_value = sum(policy.mv for policy in policies)
    if opening_value == 0:
        return 0.0, 0.0
    if fund.entry_fee == 1:
        raise ValueError("New policies cannot open with a market value when the entry fee is 100% of the premium")
    initial_premium = opening_value / (1.0 - fund.entry_fee)
    return initial_premium, initial_premium - opening_value


class UnitLinkedPortfolio:
    """
    Portfolio wrapper for unit-linked policies keyed by policy_id.
    """

    def __init__(self, policies: Optional[Dict[int, UnitLinkedPolicy]] = None) -> None:
        """
        Parameters
        ----------
        policies: dict[int, UnitLinkedPolicy]
            Mapping of policy_id to UnitLinkedPolicy.
        """
        self.policies = policies if policies is not None else {}

    def is_empty(self) -> bool:
        """
        Returns
        -------
        bool
            True if the portfolio has no policies.
        """
        return len(self.policies) == 0

    def add(self, policy: UnitLinkedPolicy) -> None:
        """
        Add or replace a policy in the portfolio.

        Parameters
        ----------
        policy: UnitLinkedPolicy
            Policy instance to insert.
        """
        self.policies[policy.policy_id] = policy

    def init_policy_state_to_dataframe(
        self, modelling_date: date
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Build initial MV, GV, and premium DataFrames for modelling_date.

        Parameters
        ----------
        modelling_date: date
            Opening modelling date column.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            ul_mv_df, ul_gv_df, ul_premium_df
            (rows = policy_id, columns = dates).
        """
        policy_ids: List[int] = []
        mv_tmp: List[float] = []
        gv_tmp: List[float] = []
        premium_tmp: List[float] = []

        for policy_id in sorted(self.policies.keys()):
            policy = self.policies[policy_id]
            policy_ids.append(policy_id)
            mv_tmp.append(policy.mv)
            gv_tmp.append(policy.gv)
            premium_tmp.append(policy.premium)

        ul_mv_df = pd.DataFrame(data=mv_tmp, index=policy_ids, columns=[modelling_date])
        ul_gv_df = pd.DataFrame(data=gv_tmp, index=policy_ids, columns=[modelling_date])
        ul_premium_df = pd.DataFrame(data=premium_tmp, index=policy_ids, columns=[modelling_date])

        return ul_mv_df, ul_gv_df, ul_premium_df

    def total_reserve(self, mv_df: pd.DataFrame, as_of: date) -> float:
        """
        Sum MV over all policies at as_of.

        Parameters
        ----------
        mv_df: pd.DataFrame
            Market-value state matrix.
        as_of: date
            Column date.

        Returns
        -------
        float
            Total UL reserve.
        """
        return float(mv_df[as_of].sum())

    def total_guaranteed_value(self, gv_df: pd.DataFrame, as_of: date) -> float:
        """
        Sum GV over all policies at as_of.

        Parameters
        ----------
        gv_df: pd.DataFrame
            Guaranteed-value state matrix.
        as_of: date
            Column date.

        Returns
        -------
        float
            Total guaranteed value. Policies without a guarantee have a GV of 0.
        """
        return float(gv_df[as_of].sum())

    def guarantee_shortfall(self, mv_df: pd.DataFrame, gv_df: pd.DataFrame, as_of: date) -> float:
        """
        Sum the amounts by which GV is above MV at as_of: what it would cost to pay every
        guarantee if all customers claimed on that date, whichever events the fund covers. A policy worth more than its guarantee
        counts as 0, so it does not make up for the shortfall of another one.

        Parameters
        ----------
        mv_df: pd.DataFrame
            Market-value state matrix.
        gv_df: pd.DataFrame
            Guaranteed-value state matrix, with the same policies as mv_df.
        as_of: date
            Column date.

        Returns
        -------
        float
            Total shortfall, 0 or more.
        """
        return float((gv_df[as_of] - mv_df[as_of]).clip(lower=0.0).sum())
