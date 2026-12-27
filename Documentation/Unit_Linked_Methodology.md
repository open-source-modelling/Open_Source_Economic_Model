# Unit-Linked Liability Methodology (MVP)

## Scope

Single-pool unit-linked pension model for OSEM MVP. All policies share the same portfolio return `r`.
Policy account values (`MV`) are tracked separately from the asset book; reserve equals the sum of
**active** policy `MV` after stochastic decrements.

A run moves forward **one year at a time**. A year has 365 or 366 days, so its length in years,
`time_frac`, is close to 1 but not exactly 1. The liability steps use the same `time_frac` as the
asset side:

```
time_frac = (current_date − previous_date).days / 365.25
```

Fund parameters (`premium_growth`, `guaranteed_rate`, `admin_fee`, `lapse_rate`) and mortality rates `q` are defined
on an annual basis and converted to the elapsed period using `time_frac` (see formulas below). The
portfolio return `r` is not an annual rate. It is already the return of the whole period.

Visual guide: [`Unit_Linked_Methodology.html`](Unit_Linked_Methodology.html)

## Liability modes

| Mode | Input | Behaviour |
|------|-------|-----------|
| `cashflow` | `Liability_Cashflow.csv`, `Cashflow_New_Business.csv` | Static pre-uploaded outflows (existing POC), and a fixed premium and payment for new business on every projection date |
| `unit_linked` | `Unit_Linked_Policies.csv`, `Unit_Linked_New_Business.csv`, `Unit_Linked_Fund.csv`, `mortality.csv`, and the stresses in `Scenarios.csv` | Dynamic per-period cash flows from policy state |

The mode is set by the `liability_mode` row of `Parameters.csv`, which every run needs.

## Dual cash accounts

| Account | Owner | Credits | Debits |
|---------|-------|---------|--------|
| `bank_account` | Fund / policyholder pool | Gross premium inflows, initial premiums of new policies | Entry fee, admin fee, full MV on liquidated policies |
| `company_account` | Insurer | Entry fee (gross − net), admin fee | Guarantees paid on death and lapse |

**Key rule:** Fees never pass through `trade()` — they are insurer revenue, not investable fund liquidity.
Both fees are paid out of `bank_account` before trading, and `company_account` is not invested, so it earns no return. The guarantees go straight from
`company_account` to the customer, so they do not change the fund.

## Per-period calculation order

Executed **after** portfolio mark-to-market growth and **before** `trade()`:

1. Capitalize `MV` by `(1 + r)`
2. Grow gross premium; credit full gross to `bank_account`; move the entry fee (gross − net) from `bank_account` to `company_account`; allocate net to `MV`. Grow `GV` of the guaranteed policies by the guaranteed rate and add the net premium
3. Deduct admin fee from `MV`; move it from `bank_account` to `company_account`
4. Mortality sampling (stochastic, all active policies)
5. Lapse sampling (stochastic, survivors only)
6. Sell the new policies of the period (see [New business](#new-business))
7. Reserve = sum of `MV` over the remaining active policies and the new ones

## Formulas

Let `time_frac = (current_date − previous_date).days / 365.25`, and let `r` = the return of the
portfolio over the period:

```
r = (market value after growth + dividends + coupons + repaid notionals)
    / market value at the end of the previous period − 1
```

It is the `Portfolio return` in `Results.csv`. It covers the whole period, so it is applied once and
not raised to the power `time_frac`.

**Capitalize:** `MV ← MV × (1 + r)`.

**Premium and entry fee (step 2):**
```
gross_premium ← premium × (1 + premium_growth)^time_frac
premium ← gross_premium
entry_fee_cash ← gross_premium × entry_fee          # = gross − net
net_premium ← gross_premium − entry_fee_cash

bank_account += gross_premium
bank_account −= entry_fee_cash
company_account += entry_fee_cash                     # gross − net (insurer revenue)
MV += net_premium
```

`bank_account` receives the full gross premium and pays the entry fee to `company_account`, so the fund
keeps the net premium, the same amount that is added to `MV`.

**Guaranteed value (step 2, policies with `Is_Guaranteed` = 1 only):**
```
GV ← GV × (1 + guaranteed_rate)^time_frac + net_premium
```

See [Guarantees](#guarantees).

**Admin fee (period-scaled):**
```
admin_fee_cash ← MV × (1 − (1 − admin_fee)^time_frac)
MV ← MV − admin_fee_cash
bank_account −= admin_fee_cash
company_account += admin_fee_cash
```

**Mortality (stochastic, period-scaled):** For each active policy, using its own random number
(see [Random seed](#random-seed)):
```
age ← floor((current_date − birth_date).days / 365.25)
q_annual ← min(mortality_table[sex, age] × (1 + mortality_stress), 1)
q_period ← 1 − (1 − q_annual)^time_frac
draw u ~ Uniform(0, 1)
if u < q_period: bank_account −= MV; pay the guarantee; remove policy
else: keep policy unchanged
```

**Lapse (stochastic, survivors only, period-scaled):**
```
lapse_period ← 1 − (1 − lapse_rate − lapse_stress)^time_frac
draw u ~ Uniform(0, 1)
if u < lapse_period: bank_account −= MV; pay the guarantee; remove policy
else: keep policy unchanged
```

**Lapses and deaths in a scenario:** `mortality_stress` and `lapse_stress` are 0 in a run without a scenario.
In a scenario they are the sums of every `Mortality_Stress` and `Lapse_Stress` in `Scenarios.csv` up to and
including the current date, so a change stays until a later row changes it back. They are the same for all
policies. For example, 0.15 means 15% more deaths, and a `Lapse_Stress` of 0.36 raises a lapse rate of 4% to 40%.
The market return of the period comes first (step 1), so a customer who leaves in a crash year is paid the
value after the crash. The model does not raise the lapses by itself when a guarantee becomes valuable.

**Paying the guarantee (steps 4 and 5):**
```
if the event is covered: company_account −= max(GV − MV, 0)
```

**New policies (step 6):** for each row of `Unit_Linked_New_Business.csv`:
```
initial_premium ← MV / (1 − entry_fee)
entry_fee_cash ← initial_premium − MV

bank_account += initial_premium
bank_account −= entry_fee_cash
company_account += entry_fee_cash
add a policy with this MV and Premium, and GV = MV if Is_Guaranteed = 1
```

**Reserve:** `sum(MV)` across all active policies, including those sold in the period.

## New business

`Unit_Linked_New_Business.csv` lists the policies that are sold on every projection date, one row per
policy. The same set is sold each time. A file with only the header row sells none.

| Column | Meaning |
|--------|---------|
| `Age` | Age of the customer in whole years on joining |
| `Is_Female` | 0 or 1, selects the mortality table |
| `Is_Guaranteed` | 0 or 1, whether the policy has a guarantee. Its `GV` then opens at `MV` |
| `Premium` | Yearly premium. The first one is paid a year after joining, with a year of premium growth |
| `MV` | Market value the policy opens with. The customer pays for it with the initial premium |

- **They join at the end of the period.** The first return, yearly premium, admin fee and chance of death
  or lapse of a new policy come in the next period. No policies are sold at the modelling date.
- **Their money is invested on the same date**, by `trade()`, except on the last date, when a surplus stays in cash.
- **The surplus of the fund does not change when they join.** Assets and reserve both rise by the opening `MV`.
- **From then on they are ordinary policies**, with the same premium growth, fees and lapse rate, and the
  same [guarantee](#guarantees) if they have one. Their ids follow the highest id of the policy file.
- **Birth date:** `Age` years and 6 months before joining, so that the age formula above gives `Age` on joining.
- **Random draws:** every policy has its own (see [Random seed](#random-seed)). So selling new policies does
  not change which of the opening policies die or lapse.

## Guarantees

A policy with `Is_Guaranteed` = 1 in `Unit_Linked_Policies.csv` starts with the guaranteed value in its
`GV` column. Every other policy must have a `GV` of 0, or the run stops. A policy sold during the run with
`Is_Guaranteed` = 1 in `Unit_Linked_New_Business.csv` starts with a `GV` equal to its `MV`, which is the initial
premium after the entry fee.

- **`Guaranteed_Rate`** in `Unit_Linked_Fund.csv` is the fixed yearly growth of every guaranteed value,
  from 0 to 1. With 0.02 the promise grows by 2% a year. With 0 it is the opening `GV` plus the net premiums.
- **It does not depend on the market.** The portfolio return and the admin fee change `MV` but not `GV`, so
  `GV` can be above `MV` after a fall in the market or years of low returns.
- **`Guarantee_On_Death`** and **`Guarantee_On_Lapse`** in the same file say which events are covered, 1 for
  yes and 0 for no. If the event is not covered, the customer receives `MV`.
- **The insurer pays the difference.** The fund pays `MV` to every customer who dies or lapses. If `GV` is
  higher, the company account adds `GV − MV`. For example, for a policy worth 90,000 with a guarantee of
  100,000, the fund pays 90,000 and the insurer 10,000.
- **The fund does not change.** The investments, `UL reserve` and the customers who die or lapse are the same
  with and without guarantees.
- **The company account can go below zero.** It starts at 0 and earns no return, so this means that the
  guarantees have cost more than all the fees so far. The run logs a warning and goes on.

```
UL guaranteed value                       = sum(GV)
UL guarantee shortfall                    = sum(max(GV − MV, 0))
Company account after guarantee shortfall = Company account − UL guarantee shortfall
```

The first two cover all policies in force at the date, after the deaths and lapses of the period. The shortfall is
what the guarantees would cost if every customer claimed on that date. A policy worth more than its
guarantee counts as 0 and does not make up for another one. The switches do not change it.

The third is what the insurer would have left if it set the shortfall aside each year. Only a payment moves
money, so no other column depends on it. Policies still in force at the end of the run are not paid out, so
any guarantee on them shows only in the shortfall. The shortfall leaves out what the guarantees may cost in
later years.

## Random seed

`Parameters.csv` includes `random_seed` (integer). Same seed and inputs produce identical
death/lapse outcomes across runs.

In every period, each policy has one random number for death and one for lapse. They follow only from
`random_seed`, the number of the period (counted from 0), the type of exit and the `Policy_ID`:
```
u ← BLAKE2b-64("<random_seed> <period> <Death or Lapse> <Policy_ID>") / 2^64, cut off to 53 bits
```
BLAKE2b is a standard hash function. It turns the text into a number that looks random, and into the same
number on every computer. So what happens to one policy never changes the luck of another one. Two runs with
different lapse rates, or with and without new policies, differ only by what was changed, and not also by
chance. Every other seed gives new numbers for all policies, also a seed right next to the first one.

## Cash and reporting sign convention

| Flow | Destination | Summary column | Sign |
|------|-------------|----------------|------|
| Gross premium (yearly) | `bank_account` | UL gross premium cash flow | Positive |
| Initial premium of new policies | `bank_account` | UL new business premium cash flow | Positive |
| Entry fee, on yearly and initial premiums | `bank_account` → `company_account` | UL entry fee cash flow | Positive |
| Net premium (to MV) | — (MV only) | — (not a column of `Results.csv`) | — |
| Admin fee | `bank_account` → `company_account` | UL admin fee cash flow | Positive |
| Death liquidation | `bank_account` debit | UL mortality cash flow | Negative |
| Surrender liquidation | `bank_account` debit | UL lapse cash flow | Negative |
| Guarantee paid on death | `company_account` debit | UL mortality guarantee cash flow | 0 or negative |
| Guarantee paid on lapse | `company_account` debit | UL lapse guarantee cash flow | 0 or negative |
| Reserve | — | UL reserve | Level |
| Company balance | — | Company account | Level |
| Policy counts | — | UL policies in force / UL deaths / UL lapses / UL new policies | Count |
| Reserve of the policies sold during the run | — | UL new business reserve (part of UL reserve) | Level |
| Guaranteed value of the policies in force | — | UL guaranteed value | Level |
| Guarantees above the policies' MV | — | UL guarantee shortfall | Level (0 or more) |
| Company balance less the shortfall | — | Company account after guarantee shortfall | Level |

Every column covers all policies, including those sold during the run.

## Comparing scenarios

With `scenario` `all` in `Parameters.csv`, the model runs once without a scenario and once for each scenario in
`Scenarios.csv`. `Scenario_Comparison.csv` has one row for each run and date, with the main columns of
`Results.csv` under the same names and with the same signs. `Scenario_Comparison.html` compares the runs in a table
and in charts by year. The table has three totals for each run:

| Total | Sum over all years of |
|-------|-----------------------|
| Deaths | UL deaths |
| Lapses | UL lapses |
| Guarantees paid | −(UL mortality guarantee cash flow + UL lapse guarantee cash flow) |

- **A customer leaves only once.** After a year with many lapses, fewer customers are left who could die or lapse
  later. So the deaths of the whole run fall, and its lapses rise by less than the extra ones of that year.
- **The lowest company account does not show the cost of extra lapses in their own year.** The page shows the account
  after the shortfall, which already counts the guarantees of everyone who could leave. If lapses are covered, extra
  ones only turn a part of the shortfall into payments, so the account after the shortfall stays the same in that year.
- **The cost comes later.** The insurer loses the later fees of these customers, and the chance that their policies
  recover before the guarantee has to be paid. This shows in the guarantees paid and in the company account at the
  end of the run, which are both in the table.

## Reconciliation checks

- Reserve bridge: changes reflect capitalization, net premiums, admin fees on every policy in force (charged before deaths and lapses), full MV removals, and the opening MV of new policies
- t0 reserve = sum of uploaded in-force MV
- Fund cash bridge: start + asset CFs + gross premiums + initial premiums − entry and admin fees − liquidations + trade ≈ end
- Company account bridge: closing = opening + entry fees + admin fees − guarantees paid
- Policy count: previous in force + new policies − deaths − lapses = in force
- Reproducibility: same `random_seed` → same outcomes

## Out of scope (MVP)

Sales that change from year to year, separate lapse rates or fees for new policies, selling costs,
a separate guaranteed rate for each policy, lifecycle fund migration, full DCF `RESERVE()`, morbidity/retirement tables,
multi-fund asset buckets, company account payouts to shareholders.
