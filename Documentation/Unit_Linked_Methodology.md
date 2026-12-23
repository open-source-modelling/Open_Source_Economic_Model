# Unit-Linked Liability Methodology (MVP)

## Scope

Single-pool unit-linked pension model for OSEM MVP. All policies share the same portfolio return `r`.
Policy account values (`MV`) are tracked separately from the asset book; reserve equals the sum of
**active** policy `MV` after stochastic decrements.

Modelling periods are **not required to be exactly one year**. The same `time_frac` used on the
asset side applies to liability steps:

```
time_frac = (current_date − previous_date).days / 365.25
```

Fund parameters (`premium_growth`, `admin_fee`, `lapse_rate`) and mortality rates `q` are defined
on an annual basis and converted to the elapsed period using `time_frac` (see formulas below).

Visual guide: [`Unit_Linked_Methodology.html`](Unit_Linked_Methodology.html)

## Liability modes

| Mode | Input | Behaviour |
|------|-------|-----------|
| `cashflow` | `Liability_Cashflow.csv`, `Cashflow_New_Business.csv` | Static pre-uploaded outflows (existing POC), and a fixed premium and payment for new business on every projection date |
| `unit_linked` | `Unit_Linked_Policies.csv`, `Unit_Linked_New_Business.csv`, `Unit_Linked_Fund.csv`, `mortality.csv` | Dynamic per-period cash flows from policy state |

The mode is set by the `liability_mode` row of `Parameters.csv`, which every run needs.

## Dual cash accounts

| Account | Owner | Credits | Debits |
|---------|-------|---------|--------|
| `bank_account` | Fund / policyholder pool | Gross premium inflows, initial premiums of new policies | Entry fee, admin fee, full MV on liquidated policies |
| `company_account` | Insurer | Entry fee (gross − net), admin fee | — (accumulates in MVP) |

**Key rule:** Fees never pass through `trade()` — they are insurer revenue, not investable fund liquidity.
Both fees are paid out of `bank_account` before trading, and `company_account` is not invested, so it earns no return.

## Per-period calculation order

Executed **after** portfolio mark-to-market growth and **before** `trade()`:

1. Capitalize `MV` (and `GV` if guaranteed) by `(1 + r)^time_frac`
2. Grow gross premium; credit full gross to `bank_account`; move the entry fee (gross − net) from `bank_account` to `company_account`; allocate net to `MV`
3. Deduct admin fee from `MV`; move it from `bank_account` to `company_account`
4. Mortality sampling (stochastic, all active policies)
5. Lapse sampling (stochastic, survivors only)
6. Sell the new policies of the period (see [New business](#new-business))
7. Reserve = sum of `MV` over the remaining active policies and the new ones

## Formulas

Let `r` = annual portfolio return rate (same economic basis as asset-side growth) and
`time_frac = (current_date − previous_date).days / 365.25`. The period portfolio return
reported in summary is `(1 + r)^time_frac − 1`.

**Capitalize:** `MV ← MV × (1 + r)^time_frac`; if guaranteed: `GV ← GV × (1 + r)^time_frac`.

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

**Admin fee (period-scaled):**
```
admin_fee_cash ← MV × (1 − (1 − admin_fee)^time_frac)
MV ← MV − admin_fee_cash
bank_account −= admin_fee_cash
company_account += admin_fee_cash
```

**Mortality (stochastic, period-scaled):** For each active policy, using `random_seed`:
```
age ← floor((current_date − birth_date).days / 365.25)
q_annual ← mortality_table[sex, age]
q_period ← 1 − (1 − q_annual)^time_frac
draw u ~ Uniform(0, 1)
if u < q_period: bank_account −= MV; remove policy
else: keep policy unchanged
```

**Lapse (stochastic, survivors only, period-scaled):**
```
lapse_period ← 1 − (1 − lapse_rate)^time_frac
draw u ~ Uniform(0, 1)
if u < lapse_period: bank_account −= MV; remove policy
else: keep policy unchanged
```

**New policies (step 6):** for each row of `Unit_Linked_New_Business.csv`:
```
initial_premium ← MV / (1 − entry_fee)
entry_fee_cash ← initial_premium − MV

bank_account += initial_premium
bank_account −= entry_fee_cash
company_account += entry_fee_cash
add a policy with this MV and Premium
```

**Reserve:** `sum(MV)` across all active policies, including those sold in the period.

## New business

`Unit_Linked_New_Business.csv` lists the policies that are sold on every projection date, one row per
policy. The same set is sold each time. A file with only the header row sells none.

| Column | Meaning |
|--------|---------|
| `Age` | Age of the customer in whole years on joining |
| `Is_Female` | 0 or 1, selects the mortality table |
| `Premium` | Yearly premium. The first one is paid a year after joining, with a year of premium growth |
| `MV` | Market value the policy opens with. The customer pays for it with the initial premium |

- **They join at the end of the period.** The first return, yearly premium, admin fee and chance of death
  or lapse of a new policy come in the next period. No policies are sold at the modelling date.
- **Their money is invested on the same date**, by `trade()`, except on the last date, when a surplus stays in cash.
- **The surplus of the fund does not change when they join.** Assets and reserve both rise by the opening `MV`.
- **From then on they are ordinary policies**, with the same premium growth, fees and lapse rate, and no
  guarantee. Their ids follow the highest id of the policy file.
- **Birth date:** `Age` years and 6 months before joining, so that the age formula above gives `Age` on joining.
- **Random draws:** the policies sold during the run have their own random sequence, derived from
  `random_seed`. So selling new policies does not change which of the opening policies die or lapse.

## Random seed

`Parameters.csv` includes `random_seed` (integer). Same seed and inputs produce identical
death/lapse outcomes across runs.

## Cash and reporting sign convention

| Flow | Destination | Summary column | Sign |
|------|-------------|----------------|------|
| Gross premium (yearly) | `bank_account` | UL gross premium cash flow | Positive |
| Initial premium of new policies | `bank_account` | UL new business premium cash flow | Positive |
| Entry fee, on yearly and initial premiums | `bank_account` → `company_account` | UL entry fee cash flow | Positive |
| Net premium (to MV) | — (MV only) | UL net premium allocated | — |
| Admin fee | `bank_account` → `company_account` | UL admin fee cash flow | Positive |
| Death liquidation | `bank_account` debit | UL mortality cash flow | Negative |
| Surrender liquidation | `bank_account` debit | UL lapse cash flow | Negative |
| Reserve | — | UL reserve | Level |
| Company balance | — | Company account | Level |
| Policy counts | — | UL policies in force / UL deaths / UL lapses / UL new policies | Count |
| Reserve of the policies sold during the run | — | UL new business reserve (part of UL reserve) | Level |

Every column covers all policies, including those sold during the run.

## Reconciliation checks

- Reserve bridge: changes reflect capitalization, net premiums, admin fees on survivors, full MV removals, and the opening MV of new policies
- t0 reserve = sum of uploaded in-force MV
- Fund cash bridge: start + asset CFs + gross premiums + initial premiums − entry and admin fees − liquidations + trade ≈ end
- Company account bridge: closing = opening + entry fees + admin fees
- Policy count: previous in force + new policies − deaths − lapses = in force
- Reproducibility: same `random_seed` → same outcomes

## Out of scope (MVP)

Sales that change from year to year, separate lapse rates or fees for new policies, selling costs,
lifecycle fund migration, full DCF `RESERVE()`, morbidity/retirement tables,
multi-fund asset buckets, company account payouts to shareholders.
