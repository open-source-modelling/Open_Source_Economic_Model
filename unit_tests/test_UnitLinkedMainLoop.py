from dataclasses import replace
from datetime import date
import random
from typing import Callable

import pandas as pd
import pytest

from osem.UnitLinkedClasses import PolicyExit, UnitLinkedPolicy, UnitLinkedFund, UnitLinkedPortfolio
from osem.SocietyClass import Society
from osem.MainLoop import (
    capitalize_policies,
    apply_premiums,
    grow_guarantees,
    apply_admin_fees,
    apply_mortality,
    apply_lapse,
    exit_draws,
    find_policy_exits,
    process_unit_linked_period,
    record_policy_history,
)


@pytest.fixture
def policies() -> dict[int, UnitLinkedPolicy]:
    p1 = UnitLinkedPolicy(
        policy_id=1,
        birth_date=date(1970, 1, 1),
        is_female=False,
        is_guaranteed=False,
        premium=1000.0,
        mv=100000.0,
        gv=0.0,
    )
    p2 = UnitLinkedPolicy(
        policy_id=2,
        birth_date=date(1965, 1, 1),
        is_female=True,
        is_guaranteed=True,
        premium=2000.0,
        mv=200000.0,
        gv=150000.0,
    )
    return {1: p1, 2: p2}


@pytest.fixture
def fund() -> UnitLinkedFund:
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


@pytest.fixture
def society() -> Society:
    ages = list(range(50, 61))
    male = pd.Series([0.01] * len(ages), index=ages)
    female = pd.Series([0.008] * len(ages), index=ages)
    return Society(mortality_male=male, mortality_female=female)


def _state(previous: date, policies: dict[int, UnitLinkedPolicy])-> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ptf = UnitLinkedPortfolio(policies)
    mv, gv, prem = ptf.init_policy_state_to_dataframe(previous)
    return mv, gv, prem


def test_capitalize_policies(policies: dict[int, UnitLinkedPolicy])-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)
    mv, _, _ = _state(previous, policies)
    mv[current] = mv[previous]

    mv = capitalize_policies(mv, current, portfolio_return=0.05)

    assert mv.loc[1, current] == pytest.approx(105000.0)
    assert mv.loc[2, current] == pytest.approx(210000.0)


def test_grow_guarantees(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund)-> None:
    previous = date(2023, 4, 29)
    current = date(2023, 10, 29)
    _, gv, prem = _state(previous, policies)
    gv[current] = gv[previous]
    prem[current] = prem[previous]

    gv = grow_guarantees(gv, prem, policies, fund, current, 0.5)

    # Policy 1 has no guarantee, so its premium does not give it one
    assert gv.loc[1, current] == 0.0
    # Half a year at 1%, and a premium of 2,000 less the entry fee of 2%
    assert gv.loc[2, current] == pytest.approx(150000.0 * 1.01 ** 0.5 + 1960.0)
    assert gv.loc[2, previous] == 150000.0


def test_two_periods_with_a_crash_match_a_hand_calculation(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund)-> None:
    # Nobody dies or lapses, so both policies stay for both years
    safe = Society(mortality_male=pd.Series([0.0] * 121), mortality_female=pd.Series([0.0] * 121))
    fund = replace(fund, lapse_rate=0.0)
    dates = [date(2023, 4, 29), date(2024, 4, 28), date(2025, 4, 28)]
    mv, gv, prem = _state(dates[0], policies)
    for period, portfolio_return in enumerate((0.05, -0.3)):
        mv, gv, prem, _, _ = process_unit_linked_period(
            current_date=dates[period + 1], previous_date=dates[period], portfolio_return=portfolio_return, time=1.0,
            mv_df=mv, gv_df=gv, premium_df=prem, policies=policies, fund=fund, society=safe,
            random_seed=42, proj_period=period,
        )

    # Policy 2: net premiums of 2000 x 1.02 x 0.98 = 1999.2 and 2000 x 1.02^2 x 0.98 = 2039.184
    assert mv.loc[2, dates[1]] == pytest.approx((200000.0 * 1.05 + 1999.2) * 0.995)
    assert gv.loc[2, dates[1]] == pytest.approx(150000.0 * 1.01 + 1999.2)
    assert mv.loc[2, dates[2]] == pytest.approx((210939.204 * 0.7 + 2039.184) * 0.995)
    assert gv.loc[2, dates[2]] == pytest.approx(153499.2 * 1.01 + 2039.184)
    # The crash takes the policy below its guarantee, which itself does not fall
    assert mv.loc[2, dates[2]] < gv.loc[2, dates[1]] < gv.loc[2, dates[2]]
    assert (gv.loc[1] == 0.0).all()


def test_apply_premiums(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund)-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)
    mv, _, prem = _state(previous, policies)
    mv[current] = mv[previous]
    prem[current] = prem[previous]

    time_frac = 1.0
    mv, prem, gross, entry = apply_premiums(mv, prem, fund, current, time_frac)

    expected_gross = 1000.0 * 1.02 + 2000.0 * 1.02
    expected_entry = expected_gross * 0.02
    expected_net = expected_gross - expected_entry

    assert gross == pytest.approx(expected_gross)
    assert entry == pytest.approx(expected_entry)
    assert mv.loc[1, current] == pytest.approx(100000.0 + 1000.0 * 1.02 * 0.98)
    assert mv.loc[2, current] == pytest.approx(200000.0 + 2000.0 * 1.02 * 0.98)
    assert expected_net == pytest.approx(
        (mv.loc[1, current] - 100000.0) + (mv.loc[2, current] - 200000.0)
    )


def test_apply_admin_fees_half_year(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund):
    previous = date(2023, 4, 29)
    current = date(2023, 10, 29)
    mv, _, _ = _state(previous, policies)
    mv[current] = mv[previous]

    time_frac = 0.5
    fee_factor = 1.0 - ((1.0 - 0.005) ** time_frac)
    expected = (100000.0 + 200000.0) * fee_factor

    mv, admin = apply_admin_fees(mv, fund, current, time_frac)
    assert admin == pytest.approx(expected)
    assert mv.loc[1, current] == pytest.approx(100000.0 * (1.0 - fee_factor))


def test_apply_mortality_forced_draw_removes_policies(policies: dict[int, UnitLinkedPolicy], society: Society, fund: UnitLinkedFund)-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)
    mv, gv, prem = _state(previous, policies)
    mv[current] = mv[previous]
    gv[current] = gv[previous]
    prem[current] = prem[previous]

    mv, gv, prem, death, deaths = apply_mortality(
        mv, gv, prem, policies, society, current, 1.0, lambda policy_id: 0.0
    )
    assert deaths == 2
    assert death == pytest.approx(300000.0)
    # Dead policies are removed entirely, not zeroed in place
    assert mv.empty
    assert gv.empty
    assert prem.empty
    assert list(mv.index) == []


def test_apply_lapse_forced_survive_keeps_policies(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund)-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)
    mv, gv, prem = _state(previous, policies)
    mv[current] = mv[previous]
    gv[current] = gv[previous]
    prem[current] = prem[previous]

    mv, gv, prem, surrender, lapses = apply_lapse(
        mv, gv, prem, fund, current, 1.0, lambda policy_id: 0.99
    )
    assert lapses == 0
    assert surrender == 0.0
    assert list(mv.index) == [1, 2]
    assert mv.loc[1, current] == 100000.0


def test_apply_lapse_forced_draw_removes_policies(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund)-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)
    mv, gv, prem = _state(previous, policies)
    mv[current] = mv[previous]
    gv[current] = gv[previous]
    prem[current] = prem[previous]

    mv, gv, prem, surrender, lapses = apply_lapse(
        mv, gv, prem, fund, current, 1.0, lambda policy_id: 0.0
    )
    assert lapses == 2
    assert surrender == pytest.approx(300000.0)
    assert mv.empty
    assert gv.empty
    assert prem.empty


def test_dead_policy_not_resurrected_by_next_period_premium(policies: dict[int, UnitLinkedPolicy], society: Society, fund: UnitLinkedFund)-> None:
    """
    Regression test: a policy that dies in one period must not receive a premium
    (or be sampled for death/lapse again) in a later period, since its row should
    no longer exist in any of the state matrices.
    """
    t0 = date(2023, 4, 29)
    t1 = date(2024, 4, 28)
    t2 = date(2025, 4, 28)
    mv, gv, prem = _state(t0, policies)
    # Everybody dies in the first period
    society = Society(mortality_male=pd.Series([1.0] * 121), mortality_female=pd.Series([1.0] * 121))

    mv, gv, prem, cfs, _ = process_unit_linked_period(
        current_date=t1,
        previous_date=t0,
        portfolio_return=0.05,
        time=1.0,
        mv_df=mv,
        gv_df=gv,
        premium_df=prem,
        policies=policies,
        fund=fund,
        society=society,
        random_seed=42,
        proj_period=1,
    )
    assert cfs["deaths"] == 2
    assert cfs["in_force"] == 0
    assert mv.empty

    mv, gv, prem, cfs2, _ = process_unit_linked_period(
        current_date=t2,
        previous_date=t1,
        portfolio_return=0.05,
        time=1.0,
        mv_df=mv,
        gv_df=gv,
        premium_df=prem,
        policies=policies,
        fund=fund,
        society=society,
        random_seed=42,
        proj_period=2,
    )
    # No policies left to capitalize, receive premium, or be sampled again
    assert cfs2["gross_premium"] == 0.0
    assert cfs2["deaths"] == 0
    assert cfs2["lapses"] == 0
    assert cfs2["in_force"] == 0
    assert mv.empty


def test_process_unit_linked_period_orchestrator(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society, monkeypatch: pytest.MonkeyPatch)-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)
    mv, gv, prem = _state(previous, policies)
    monkeypatch.setattr("osem.MainLoop.exit_draws", _draws_for({}))

    mv, gv, prem, cfs, _ = process_unit_linked_period(
        current_date=current,
        previous_date=previous,
        portfolio_return=0.05,
        time=1.0,
        mv_df=mv,
        gv_df=gv,
        premium_df=prem,
        policies=policies,
        fund=fund,
        society=society,
        random_seed=42,
        proj_period=1,
    )

    assert cfs["deaths"] == 0
    assert cfs["lapses"] == 0
    assert cfs["in_force"] == 2
    assert cfs["gross_premium"] == pytest.approx(1000.0 * 1.02 + 2000.0 * 1.02)
    assert cfs["entry_fee"] == pytest.approx(cfs["gross_premium"] * 0.02)
    assert mv.loc[1, current] > 0
    assert list(mv.index) == [1, 2]


def test_reproducibility_same_seed(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society)-> None:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 28)

    def run_once(seed: int):
        mv, gv, prem = _state(previous, policies)
        mv_out, _, _, cfs, _ = process_unit_linked_period(
            current_date=current,
            previous_date=previous,
            portfolio_return=0.05,
            time=1.0,
            mv_df=mv,
            gv_df=gv,
            premium_df=prem,
            policies=policies,
            fund=fund,
            society=society,
            random_seed=seed,
            proj_period=1,
        )
        return cfs["deaths"], cfs["lapses"], list(mv_out.index)

    assert run_once(42) == run_once(42)


def test_a_draw_follows_only_from_seed_period_exit_type_and_policy() -> None:
    draw = exit_draws(42, 3, "Death")
    first = draw(10010012)

    # Other policies asked for in between do not change it
    draw(1)
    assert draw(10010012) == exit_draws(42, 3, "Death")(10010012) == first
    others = [exit_draws(42, 3, "Lapse"), exit_draws(42, 4, "Death"), exit_draws(43, 3, "Death"), exit_draws(43, 2, "Death")]
    assert first not in [other(10010012) for other in others]
    # The same number on every computer and with every version of Python
    assert first == 0.2974906590341255


def test_draws_are_spread_evenly_from_0_to_1() -> None:
    draw = exit_draws(42, 0, "Lapse")
    draws = pd.Series([draw(policy_id) for policy_id in range(20_000)])

    assert ((draws >= 0.0) & (draws < 1.0)).all()
    # 2,000 are expected in each tenth, with a standard deviation of about 42
    assert (draws * 10).astype(int).value_counts().between(1_800, 2_200).all()
    # A policy that is likely to die is not also likely to lapse
    deaths = exit_draws(42, 0, "Death")
    assert abs(draws.corr(pd.Series([deaths(policy_id) for policy_id in range(20_000)]))) < 0.03


def test_more_lapses_or_deaths_change_nothing_for_the_other_policies(fund: UnitLinkedFund) -> None:
    policies = {
        policy_id: UnitLinkedPolicy(policy_id, date(1970, 1, 1), policy_id % 2 == 0, False, 100.0, 1000.0, 0.0)
        for policy_id in range(1, 1001)
    }

    def exits_by_policy(lapse_rate: float, mortality: float) -> dict[int, tuple[int, str]]:
        """The period and the type of every exit, when the rates are other than usual in the first period only."""
        exits_found: dict[int, tuple[int, str]] = {}
        mv, gv, premium = _state(date(2026, 9, 30), policies)
        for period in range(5):
            rate, q = (lapse_rate, mortality) if period == 0 else (0.03, 0.01)
            table = pd.Series([q] * 121)
            mv, gv, premium, _, exits = process_unit_linked_period(
                current_date=date(2027 + period, 9, 30), previous_date=date(2026 + period, 9, 30),
                portfolio_return=0.05, time=1.0, mv_df=mv, gv_df=gv, premium_df=premium, policies=policies,
                fund=replace(fund, lapse_rate=rate), society=Society(mortality_male=table, mortality_female=table),
                random_seed=42, proj_period=period,
            )
            exits_found.update({policy_exit.policy_id: (period, policy_exit.exit_type) for policy_exit in exits})
        return exits_found

    usual = exits_by_policy(0.03, 0.01)
    for lapse_rate, mortality, exit_type in ((0.2, 0.01, "Lapse"), (0.03, 0.1, "Death")):
        stressed = exits_by_policy(lapse_rate, mortality)
        changed = {policy_id for policy_id in policies if usual.get(policy_id) != stressed.get(policy_id)}
        assert len(changed) > 50
        # Only policies that now leave in the first period have another fate
        assert all(stressed[policy_id] == (0, exit_type) for policy_id in changed)


def _draws_for(exits: dict[int, str]) -> Callable[[int, int, str], Callable[[int], float]]:
    """Stands in for exit_draws, so a test can pick who dies and who lapses. Everybody else stays."""
    return lambda random_seed, proj_period, exit_type: (
        lambda policy_id: 0.0 if exits.get(policy_id) == exit_type else 0.99
    )


def _run_period(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society, exits: dict[int, str])-> tuple[date, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float], list]:
    previous = date(2023, 4, 29)
    current = date(2024, 4, 29)
    mv, gv, prem = _state(previous, policies)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("osem.MainLoop.exit_draws", _draws_for(exits))
        return (current, *process_unit_linked_period(
            current_date=current,
            previous_date=previous,
            portfolio_return=0.05,
            time=1.0,
            mv_df=mv,
            gv_df=gv,
            premium_df=prem,
            policies=policies,
            fund=fund,
            society=society,
            random_seed=42,
            proj_period=1,
        ))


def test_return_credited_is_opening_reserve_times_return(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society)-> None:
    *_, cfs, _ = _run_period(policies, fund, society, {})
    assert cfs["return_credited"] == pytest.approx(300000.0 * 0.05)


def test_exits_record_each_death_and_lapse(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society)-> None:
    _, _, _, _, cfs, exits = _run_period(policies, fund, society, {1: "Death", 2: "Lapse"})
    assert [(e.policy_id, e.exit_type) for e in exits] == [(1, "Death"), (2, "Lapse")]
    assert exits[0].amount_paid == pytest.approx(cfs["death"])
    assert exits[1].amount_paid == pytest.approx(cfs["surrender"])


def test_no_exits_when_all_survive(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society)-> None:
    *_, exits = _run_period(policies, fund, society, {})
    assert exits == []


def test_reserve_movement_adds_up(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society)-> None:
    current, mv, _, _, cfs, _ = _run_period(policies, fund, society, {1: "Death"})
    net_premium = cfs["gross_premium"] - cfs["entry_fee"]
    closing = 300000.0 + cfs["return_credited"] + net_premium - cfs["admin_fee"] - cfs["death"] - cfs["surrender"]
    assert closing == pytest.approx(float(mv[current].sum()))


def test_record_policy_history_keeps_exited_policy(policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society)-> None:
    current, mv, _, _, _, exits = _run_period(policies, fund, society, {1: "Death"})
    rows = record_policy_history(current, mv, exits, policies)
    by_policy = {row["Policy_ID"]: row for row in rows}

    assert set(by_policy) == {1, 2}
    assert by_policy[1]["Exit_Type"] == "Death"
    assert by_policy[1]["Closing_MV"] == 0.0
    assert by_policy[1]["Amount_Paid"] == pytest.approx(exits[0].amount_paid)
    assert by_policy[1]["Guarantee_Paid"] == 0.0
    assert by_policy[2]["Exit_Type"] == ""
    assert by_policy[2]["Closing_MV"] == pytest.approx(float(mv[current].loc[2]))
    assert by_policy[2]["Is_Guaranteed"] is True


# Policy 2 a period later: 5% return and the premium of 2,000 with 2% growth after the entry fee of 2%,
# in MV also less the admin fee of 0.5%
CLOSING_MV = (200000.0 * 1.05 + 2000.0 * 1.02 * 0.98) * 0.995


@pytest.mark.parametrize("exit_type, paid, other", [
    ("Death", "death_guarantee", "lapse_guarantee"), ("Lapse", "lapse_guarantee", "death_guarantee"),
])
def test_insurer_tops_up_to_the_guaranteed_value(
    policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society, exit_type: str, paid: str, other: str
) -> None:
    policies[2] = replace(policies[2], gv=250000.0)
    closing_gv = 250000.0 * 1.01 + 2000.0 * 1.02 * 0.98

    _, _, _, _, cfs, exits = _run_period(policies, fund, society, {2: exit_type})

    assert [(e.policy_id, e.exit_type) for e in exits] == [(2, exit_type)]
    assert exits[0].amount_paid == pytest.approx(closing_gv)
    assert exits[0].guarantee_paid == pytest.approx(closing_gv - CLOSING_MV)
    assert cfs[paid] == exits[0].guarantee_paid
    assert cfs[other] == 0.0
    # The fund pays only the policy's own value
    assert cfs["death"] + cfs["surrender"] == pytest.approx(CLOSING_MV)


@pytest.mark.parametrize("exit_type", ["Death", "Lapse"])
@pytest.mark.parametrize("reason", ["gv below mv", "event not covered", "not guaranteed"])
def test_no_top_up(
    policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society, exit_type: str, reason: str
) -> None:
    if reason == "event not covered":
        policies[2] = replace(policies[2], gv=250000.0)
        fund = replace(fund, guarantee_on_death=exit_type != "Death", guarantee_on_lapse=exit_type != "Lapse")
    elif reason == "not guaranteed":
        policies[2] = replace(policies[2], is_guaranteed=False, gv=0.0)

    *_, cfs, exits = _run_period(policies, fund, society, {2: exit_type})

    assert exits[0].guarantee_paid == 0.0
    assert exits[0].amount_paid == pytest.approx(CLOSING_MV)
    assert cfs["death_guarantee"] == cfs["lapse_guarantee"] == 0.0


def test_no_top_up_when_the_guarantee_equals_the_value() -> None:
    day = date(2024, 4, 29)
    values = pd.DataFrame({day: [100.0]}, index=[1])
    exits = find_policy_exits(values, values.drop(index=[1]), values, day, "Death", True)
    assert exits == [PolicyExit(1, "Death", 100.0, 0.0)]


def test_guarantee_over_two_years_matches_a_hand_calculation(
    policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, society: Society, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Policy 2 starts with MV 200,000 and GV 150,000. The market falls by 40% and then stays flat
    mv, gv, premium = _state(date(2023, 4, 29), {2: policies[2]})
    dates = [date(2023, 4, 29), date(2024, 4, 29), date(2025, 4, 29)]
    for period, (portfolio_return, exits_wanted) in enumerate([(-0.4, {}), (0.0, {2: "Lapse"})]):
        monkeypatch.setattr("osem.MainLoop.exit_draws", _draws_for(exits_wanted))
        mv, gv, premium, cfs, exits = process_unit_linked_period(
            current_date=dates[period + 1],
            previous_date=dates[period],
            portfolio_return=portfolio_return,
            time=1.0,
            mv_df=mv,
            gv_df=gv,
            premium_df=premium,
            policies=policies,
            fund=fund,
            society=society,
            random_seed=42,
            proj_period=period,
        )
    # Net premiums: 1999.2 and 2039.184
    # MV: (120000 + 1999.2) x 0.995 = 121389.204, then (121389.204 + 2039.184) x 0.995 = 122811.24606
    # GV: 150000 x 1.01 + 1999.2 = 153499.2, then 153499.2 x 1.01 + 2039.184 = 157073.376
    assert cfs["surrender"] == pytest.approx(122811.24606)
    assert cfs["lapse_guarantee"] == pytest.approx(157073.376 - 122811.24606)
    assert exits[0].amount_paid == pytest.approx(157073.376)


# Per-policy loops for capitalize_policies, apply_premiums, grow_guarantees and apply_admin_fees,
# which work on whole columns. Kept here as the reference: the column versions
# must give bit-identical values and totals, not just close ones.
def _loop_capitalize_policies(mv_df: pd.DataFrame, current_date: date, portfolio_return: float)-> pd.DataFrame:
    factor = 1.0 + portfolio_return
    for policy_id in sorted(mv_df.index):
        mv_df.loc[policy_id, current_date] = float(mv_df[current_date].loc[policy_id]) * factor
    return mv_df


def _loop_apply_premiums(mv_df: pd.DataFrame, premium_df: pd.DataFrame, fund: UnitLinkedFund, current_date: date, time: float):
    gross_total = 0.0
    entry_total = 0.0
    for policy_id in sorted(mv_df.index):
        prev_premium = float(premium_df[current_date].loc[policy_id])
        gross = prev_premium * ((1.0 + fund.premium_growth) ** time)
        entry = gross * fund.entry_fee
        net = gross - entry
        premium_df.loc[policy_id, current_date] = gross
        mv_df.loc[policy_id, current_date] = float(mv_df[current_date].loc[policy_id]) + net
        gross_total += gross
        entry_total += entry
    return mv_df, premium_df, gross_total, entry_total


def _loop_grow_guarantees(gv_df: pd.DataFrame, premium_df: pd.DataFrame, policies: dict[int, UnitLinkedPolicy], fund: UnitLinkedFund, current_date: date, time: float)-> pd.DataFrame:
    growth = (1.0 + fund.guaranteed_rate) ** time
    for policy_id in sorted(gv_df.index):
        if policies[policy_id].is_guaranteed:
            gross = float(premium_df[current_date].loc[policy_id])
            net = gross - gross * fund.entry_fee
            gv_df.loc[policy_id, current_date] = float(gv_df[current_date].loc[policy_id]) * growth + net
    return gv_df


def _loop_apply_admin_fees(mv_df: pd.DataFrame, fund: UnitLinkedFund, current_date: date, time: float)-> tuple[pd.DataFrame, float]:
    fee_factor = 1.0 - ((1.0 - fund.admin_fee) ** time)
    admin_total = 0.0
    for policy_id in sorted(mv_df.index):
        mv = float(mv_df[current_date].loc[policy_id])
        fee = mv * fee_factor
        mv_df.loc[policy_id, current_date] = mv - fee
        admin_total += fee
    return mv_df, admin_total


def _random_book(seed: int, n: int, unsorted: bool)-> tuple[dict[int, UnitLinkedPolicy], pd.DataFrame, pd.DataFrame, pd.DataFrame, date]:
    rng = random.Random(seed)
    t0, t1 = date(2023, 4, 29), date(2024, 4, 29)
    ids = rng.sample(range(1, 10 * n), n)
    if not unsorted:
        ids.sort()
    guaranteed = {pid: rng.random() < 0.3 for pid in ids}
    policies = {
        pid: UnitLinkedPolicy(
            policy_id=pid,
            birth_date=date(1950 + rng.randrange(50), 1 + rng.randrange(12), 1 + rng.randrange(28)),
            is_female=rng.random() < 0.5,
            is_guaranteed=guaranteed[pid],
            premium=rng.uniform(0.0, 10000.0),
            mv=rng.uniform(0.0, 500000.0),
            gv=rng.uniform(0.0, 400000.0) if guaranteed[pid] else 0.0,
        )
        for pid in ids
    }

    def frame(attr: str) -> pd.DataFrame:
        return pd.DataFrame({t0: [getattr(policies[p], attr) for p in ids],
                             t1: [getattr(policies[p], attr) for p in ids]}, index=ids)

    return policies, frame("mv"), frame("gv"), frame("premium"), t1


@pytest.mark.parametrize("seed, n, unsorted", [(1, 0, False), (2, 1, False), (3, 500, False), (4, 500, True)])
def test_column_policy_steps_match_the_per_policy_loops_exactly(seed: int, n: int, unsorted: bool)-> None:
    fund = UnitLinkedFund(
        fund_id=1, lapse_rate=0.03, admin_fee=0.0123, entry_fee=0.0371, premium_growth=0.0217,
        guaranteed_rate=0.0123, guarantee_on_death=True, guarantee_on_lapse=True,
    )
    time = 366 / 365.25
    policies, mv, gv, prem, t1 = _random_book(seed, n, unsorted)

    mv_new = capitalize_policies(mv.copy(), t1, 0.0457)
    mv_old = _loop_capitalize_policies(mv.copy(), t1, 0.0457)
    pd.testing.assert_frame_equal(mv_new, mv_old, check_exact=True)

    mv_new, prem_new, gross_new, entry_new = apply_premiums(mv_new, prem.copy(), fund, t1, time)
    mv_old, prem_old, gross_old, entry_old = _loop_apply_premiums(mv_old, prem.copy(), fund, t1, time)
    pd.testing.assert_frame_equal(mv_new, mv_old, check_exact=True)
    pd.testing.assert_frame_equal(prem_new, prem_old, check_exact=True)
    assert gross_new == gross_old
    assert entry_new == entry_old

    gv_new = grow_guarantees(gv.copy(), prem_new, policies, fund, t1, time)
    gv_old = _loop_grow_guarantees(gv.copy(), prem_old, policies, fund, t1, time)
    pd.testing.assert_frame_equal(gv_new, gv_old, check_exact=True)

    mv_new, admin_new = apply_admin_fees(mv_new, fund, t1, time)
    mv_old, admin_old = _loop_apply_admin_fees(mv_old, fund, t1, time)
    pd.testing.assert_frame_equal(mv_new, mv_old, check_exact=True)
    assert admin_new == admin_old
