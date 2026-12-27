# OSEM Agent Instructions

Instructions for AI coding agents working on the **Open-Source Economic Model (OSEM)** — an asset-liability management (ALM) proof-of-concept for life insurers and pension funds.

## Project purpose

OSEM simulates, on an annual discrete timeline:

1. Evolution and performance of investments (equities, corporate and government bonds, total return indices, cash)
2. Liability cash flows: the payments to customers and the premiums they pay, for the existing business and for the new business of every period
3. Proportional rebalancing to absorb liquidity surpluses and deficits, then rebalancing back inside the strategic asset allocation bands, or to the mix of asset classes that an investment manager (who can be played by an LLM) chose for that year, buying newly issued bonds where a group of bonds has to grow

The entry point is `src/osem/main.py`. Configuration comes from `ALM.ini` and CSV files under `Input/`. Results are written to `Output/Results.csv`, and summarised for readers in `Output/Report.html`. Every run is also kept in `Output/Runs/`.

## Architecture

### Project layout

All production code is an installable package under `src/osem/` (`import osem`, `pyproject.toml` uses a `src`-layout with `[tool.setuptools.packages.find] where = ["src"]`). `unit_tests/`, `notebooks/`, `Documentation/`, `Input/`, `Output/`, `Intermediate/`, `Logs/`, and `ALM.ini` stay at the repository root — only the `.py` modules moved.

- **Elsewhere in this file**, a bare filename like `MainLoop.py` or `CurvesClass.py` means `src/osem/MainLoop.py` / `src/osem/CurvesClass.py` unless stated otherwise.
- **Setup:** `pip install -e .` (registers the `osem` package in editable mode; also installs `numpy`/`pandas`/`python-dateutil`). The extra `".[llm]"` adds `anthropic` and `pydantic`, which only a run with `manager_mode` `llm` needs (`LLMManagerClass.py` stops it if `anthropic` is older than `OLDEST_ANTHROPIC`, the same version as in `pyproject.toml`), and `".[dev]"` adds those and `pytest`. With `-c requirements.txt`, pip installs the exact versions listed there.
- **Run:** `python -m osem.main`, or the `osem` console-script installed by the editable install, from the repository root (so `ALM.ini`/`Input/`/`Output/` resolve via `os.getcwd()` as before — this did not change).
- **Import inside the package:** modules import siblings as `from osem.CurvesClass import Curves`, never flat (`from CurvesClass import Curves`). Production code never imports from `unit_tests`: the tests import `osem`, so this creates a circular import that stops the model from loading. Check for stray editor auto-imports.
- **Tests:** `unit_tests/*.py` import the same way (`from osem.CurvesClass import Curves`). `pyproject.toml` sets `pythonpath = ["src"]` under `[tool.pytest.ini_options]`, so `pytest` resolves `osem` without requiring the editable install.
- **Notebooks:** each notebook locates the repo root by walking up for `ALM.ini`, then does `sys.path.insert(0, str(base_folder / "src"))` before importing `osem.*` — keep this bootstrap cell first if you add a new notebook that imports production code. Notebooks never read the live `Input/` or `Output/` folders: they load `notebooks/data/notebooks.ini`, which has the sections and keys of `ALM.ini` except the unused `[INTERMEDIATE]`, and names a small, fixed input set in `notebooks/data/Input`, and `summary_charts.ipynb` and `total_return_index.ipynb` read `notebooks/data/Output/Results.csv`, which `python notebooks/data/make_results.py` regenerates.

### Two-layer design

| Layer | Contents | Mutated during the main loop? |
|-------|----------|-------------------------------|
| Static dataclasses | `EquityShare`, `CorpBond`, `GovBond`, `TotalReturnIndex`, `Cash`, `Liability`, `UnitLinkedPolicy`, `UnitLinkedFund`, `Society` — loaded once from CSV. The loop also creates new ones: a `CorpBond` or `GovBond` for each newly issued bond it buys, and a `UnitLinkedPolicy` for each new policy it sells | No |
| pandas DataFrames | Prices, units, spreads, bank account, company account, cash-flow matrices, UL policy state, summary | Yes |

Individual `EquityShare` / `CorpBond` / `GovBond` / `TotalReturnIndex` instances hold metadata and pricing logic. All simulation state evolves in DataFrames. Do not write back to dataclass instances after import.

The portfolio wrappers `EquitySharePortfolio` and `TotalReturnIndexPortfolio` are also static after setup. `BondPortfolio` is not: `main.py` adds every newly issued bond to it during the run.

### Dataflow

```mermaid
flowchart TB
    subgraph setup [Setup]
        INI[ALM.ini] --> conf[Configuration]
        CSV[Input CSVs] --> settings[Settings]
        CSV --> cashObj[Cash]
        CSV --> eqInput[EquityShare dict]
        CSV --> bdInput[CorpBond + GovBond dict]
        CSV --> ixInput[TotalReturnIndex dict]
        CSV --> bands[AllocationBands]
        CSV --> newTerms[New bond terms]
        CSV --> scenObj[Scenario]
        CSV --> mgrObj[replay: ManagerDecision dict]
        CSV --> llmObj[llm: LLMManager]
        CSV --> liabObj[cashflow mode: Liability]
        CSV --> ulObj[unit_linked mode: UnitLinkedPolicy dict, UnitLinkedFund, Society]
        CSV --> nbObj[New business of the mode]
        EIOPA[EIOPA files] --> curves[Curves]
        scenObj --> curves
        eqInput --> eqPtf[EquitySharePortfolio]
        bdInput --> bdPtf[BondPortfolio]
        ixInput --> ixPtf[TotalReturnIndexPortfolio]
    end

    subgraph preloop [Pre-Loop]
        eqPtf --> divDict[div_dict]
        bdPtf --> bondDicts[cpn_flows / not_flows]
        divDict --> divDf[div_df]
        bondDicts --> bondDfs[cpn_df / not_df]
        liabObj --> liabDf[liab_df]
        ulObj --> ulDfs[ul_mv_df / ul_gv_df / ul_premium_df]
        nbTables[nb_tables, empty at t0]
        eqPtf --> eqDfs[eq_price_df / eq_growth_df / eq_units_df]
        bdPtf --> bdDfs[bd_price_df / bd_zspread_df / bd_units_df]
        ixPtf --> ixDfs[ix_price_df / ix_growth_df / ix_units_df]
        cashObj --> bankDf[bank_account]
        companyDf[company_account, 0 at t0]
        bdPtf --> calib[calibrate_bond_portfolio at t0]
        calib --> newBd[derive_new_bond_assumptions]
        newTerms --> newBd
    end

    subgraph loop [Main Loop per current_date]
        carry[Carry forward units and cash]
        expire[process_expired_cf / process_expired_liab, then the new business of cashflow mode]
        grow[Equity and index growth + bond DCF repricing]
        ulFn[unit_linked mode: process_unit_linked_period / add_new_policies]
        tradeFn[trade - proportional rebalance]
        mixFn[with a manager: closest_mix / rebalance_to_mix]
        bandFn[rebalance_to_bands]
        newFn[create_new_bonds / add_new_bonds]
        carry --> expire --> grow --> ulFn --> tradeFn --> mixFn --> bandFn --> newFn
        nbObj --> expire
        expire --> bankDf
        expire --> divDf
        expire --> bondDfs
        expire --> liabDf
        scenObj --> expire
        scenObj --> grow
        grow --> eqDfs
        grow --> bdDfs
        grow --> ixDfs
        nbObj --> ulFn
        ulFn --> ulDfs
        ulFn --> nbTables
        ulFn --> bankDf
        ulFn --> companyDf
        tradeFn --> eqDfs
        tradeFn --> bdDfs
        tradeFn --> ixDfs
        tradeFn --> bankDf
        mgrObj --> mixFn
        llmObj --> mixFn
        bandFn --> eqDfs
        bandFn --> bdDfs
        bandFn --> ixDfs
        newBd --> newFn
        newFn --> bdDfs
        newFn --> bondDfs
        newFn --> bankDf
        newFn --> bdPtf
    end

    setup --> preloop --> loop
    loop --> results[Output/Results.csv]
    results --> report[Output/Report.html]
    results --> comparison[scenario all: Output/Scenario_Comparison.html]
```

### Key files

| File | Role |
|------|------|
| `src/osem/main.py` | Orchestration. `main` reads the settings and the scenarios and keeps the run with `record_run`, `run_model` is one run (setup, pre-loop, annual loop, output), and `run_all_scenarios` calls it for the normal run and every scenario |
| `src/osem/MainLoop.py` | Cash-flow matrices, date schedules, the asset id check, expiry processing, portfolio, asset class and sector valuation, the return of each asset class, trading, rebalancing to the allocation bands or to a manager's mix, adding newly issued bonds to the bond tables |
| `src/osem/CurvesClass.py` | EIOPA Smith-Wilson term structure (calibration, projection, discounting, the yield changes of a scenario) |
| `src/osem/EquityClasses.py` | Equity pricing, cash flows, portfolio wrapper |
| `src/osem/BondClasses.py` | `FixedCouponBond` (bond cash flows, pricing, z-spread calibration, par coupon rate), `CorpBond`, `GovBond`, `bonds_by_asset_id` (keys bonds by id, rejecting repeats), `BondPortfolio` wrapper (`asset_ids_of` lists the ids of one bond type) |
| `src/osem/NewBondClasses.py` | Newly issued bonds: `NewCorporateBondTerms` and `NewGovernmentBondTerms` (term and coupon frequency, read from the two new bond files), `derive_new_bond_assumptions` (the spreads and the corporate sector shares taken from the starting portfolio, as `NewBondAssumptions`, whose `issuable_shares` lists where new bonds can be bought and whose `average_corporate_spread` an LLM manager is told), `create_new_bond` (a `CorpBond` or `GovBond` issued at par), `create_new_bonds` (one for each amount that rebalancing has to buy) and `new_bonds_to_frame` (the rows of `New_Bonds.csv`) |
| `src/osem/IndexClasses.py` | `TotalReturnIndex` (a total return index position: no cash flows, its level grows at the total return net of its own index fee, `net_growth_rate`), `indices_by_asset_id` (keys indices by id, rejecting repeats), `TotalReturnIndexPortfolio` wrapper |
| `src/osem/LiabilityClasses.py` | The liabilities of `cashflow` mode: `Liability` (aggregated cash-flow profile) and `NewBusinessCashFlow` (the premium and payment of new business) |
| `src/osem/UnitLinkedClasses.py` | Unit-linked policy/fund/portfolio classes (`unit_linked` mode), and new business: `NewBusinessPolicy` (one row of the new business file), `create_new_policies` (the `UnitLinkedPolicy` objects sold on one date) and `new_business_premium` (the initial premiums they pay and the entry fees in them) |
| `src/osem/ScenarioClass.py` | `Scenario` (the years in which the markets or the customers do not follow their usual course; `lasting_change` adds up the changes that stay, `description` says them in words for the report), `ScenarioYear` (what happens in one of them) and `scenario_to_frame` (the rows of `Scenario.csv`) |
| `src/osem/ImportData.py` | Load `ALM.ini`, CSV inputs, EIOPA curve files |
| `src/osem/ConfigurationClass.py` / `src/osem/SettingsClasses.py` | Config and run parameters (`liability_mode`, `random_seed`, `manager_mode`, `scenario`) |
| `src/osem/CashClass.py` | Initial cash balance |
| `src/osem/SocietyClass.py` | Mortality tables for unit-linked decrements |
| `src/osem/TraceClass.py` | Call tracing for debugging: a function under an `@tracer` line prints each call to it when `ALM.ini` `[TRACE]` is on. Every `@tracer` line is commented out for now, so the setting does nothing until one is restored |
| `src/osem/logging_utils.py` | `get_file_logger` (per-module log file in the `Logs` folder) and `set_log_level` (one level for all of them, through the `osem` package logger) |
| `src/osem/FrequencyClass.py` | Dividend/coupon frequency enums used by equity and bond classes |
| `src/osem/SectorClass.py` | `Sector` enum: the 14 economic sectors an asset can be in, spelled as in the input files and listed in reporting order; `check_sector`, which every asset class calls when it is created; `sector_column`, the name of a sector's column in `Results.csv` |
| `src/osem/AllocationClasses.py` | `AssetClass` enum (`Equity`, `Corporate_Bond`, `Government_Bond`, `Total_Return_Index`, spelled as `Asset_Type`), `AllocationCell` (the asset class and sector pair of a position), `AllocationBand` (the min and max weight of one asset class or sector) and `AllocationBands` (the bands of a run, checked so that they could all be met at once; `to_frame` gives the rows of the band file) |
| `src/osem/ManagerClass.py` | The investment manager who chooses the mix of asset classes: `ManagerDecision` (the weights asked for on one date, and the reason), `manager_limits` (the lowest and highest weight of each asset class on a date), `closest_mix` (the allowed mix that is closest to the weights asked for), `bands_at_mix` (the bands that make `rebalance_to_bands` trade to a mix) and `decisions_to_frame` (the rows of `Manager_Decisions.csv`). For a manager who is an LLM also `ManagerSettings` (its model, character and memory), `ManagerSummary` (what it is told on one date; `to_text` writes it as the text that it reads) and `ManagerCallError` |
| `src/osem/LLMManagerClass.py` | The manager who is played by an LLM: `LLMManager` (`decide` sends a `ManagerSummary` to a Claude model and gives its answer as a `ManagerDecision`), `ManagerAnswer` (the form of the answer), `TASK` (the instructions that follow the character) and `sign_in` (the connection to the account of the user). The only module that needs the `anthropic` package, so `main.py` imports it only when `manager_mode` is `llm` |
| `src/osem/ReportClass.py` | Builds and reconciles the run report from the saved csv files; no model logic |
| `src/osem/ComparisonClass.py` | Compares the runs of every scenario from their saved `Results.csv`: `comparison_to_frame` (the rows of `Scenario_Comparison.csv`), `build_comparison_data` and `create_comparison`; no model logic |
| `src/osem/RunRecordClass.py` | Keeps every run in a folder of its own: `record_run` (the `with` statement around a run in `main`), `RunRecord` (the folder, the inputs and the code of a run; writes `run_info.json` and `Run.csv`), `CodeVersion` and `get_code_version` (the version, the commit and the checksum of the code); no model logic |
| `src/osem/__init__.py` | `__version__`, the version of OSEM, which `pyproject.toml` and every run read from here |
| `src/osem/report_template.html` / `src/osem/comparison_template.html` / `src/osem/chart.umd.js` | Report page, comparison page and the Chart.js copy built into both (all are package data in `pyproject.toml`) |
| `requirements.txt` | The exact version of every package, written by `uv`, see [Versions and releases](#versions-and-releases) |
| `CHANGELOG.md` | What changed in each version, and whether the results move |
| `pyproject.toml` | Package metadata, the extras `llm` and `dev`, `src`-layout config, pytest `pythonpath` |
| `ALM.ini` | Paths, logging, trace flags, intermediate output, input file names |
| `Input/` | Portfolio CSVs, parameters, curves, liabilities, UL inputs |
| `unit_tests/` | pytest suite (imports `osem.*`) — update when changing public behaviour |
| `Documentation/Unit_Linked_Methodology.md` | Unit-linked methodology (MVP) |
| `Documentation/Unit_Linked_Methodology.html` | Visual UL methodology guide |

### `ALM.ini` sections

| Section | Maps to |
|---------|---------|
| `[TRACE]` | `Configuration.trace_enabled` → `tracer.enabled` in `main.py`. No effect while every `@tracer` line in the code is commented out |
| `[LOGGING]` | `logging_level`: the level of every log file in `Logs/` and of the console, applied by `main.py` with `set_log_level`. Other packages, such as `anthropic`, show nothing below `INFO`. The log file names are set in code |
| `[INTERMEDIATE]` | Optional folder and file names for intermediate results (`intermediate_enabled`, `intermediate_path`). Read, but not used: a run writes no intermediate files, and the ones in `Intermediate/` are left from an older version |
| `[INPUT]` | Input/output folder paths and file names (`input_*`, `output_path`, `runs_path`). `runs_path` is the folder that keeps every run, and can be outside the repository. Every key is required, including the files that the run's `liability_mode` or `manager_mode` does not read. `corporate_bonds` and `government_bonds` name the two bond files, and `indices` the total return index file (`input_index_portfolio`). `new_corporate_bonds` and `new_government_bonds` name the two files with the terms of newly issued bonds, `manager_settings` and `manager_character` the two files that describe a manager who is an LLM, `manager_decisions` the file with the decisions to replay, and `scenarios` the file with the bad and good market years. There is no `curves` key: the curve file is named in `Parameters.csv` |
| `[BASE]` (optional) | `base_folder`, the folder the `[INPUT]` paths start from; without the section it is the current working directory. `ALM.ini` itself, the two curve files named in `Parameters.csv` and the `Logs` folder are always looked for in the working directory |

Note: `Configuration` also stores paths for `input_param_no_VA` and `input_spread`, but the main run loads EIOPA files via paths in `Settings` (`Parameters.csv`), not those `Configuration` fields directly.

## Methodology principles

### Interest rates

- Risk-free curve loaded from EIOPA files via `import_SWEiopa` (paths from `Input/Parameters.csv`: `EIOPA_param_file`, `EIOPA_curves_file`). The files hold no date, so `EIOPA_curves_date` in `Input/Parameters.csv` says of which date they are, and `get_settings` raises if it is not `Modelling_Date`. After downloading another month, change both. The test fixture gives its curve the date 29/04/2023 to match its modelling date, although it is the one of September 2026
- `Curves` calibrates Smith-Wilson (`set_observed_term_structure` → `calc_fwd_rates` → `project_forward_rate` → `calibrate_projected`)
- After setup, `curves` is read-only in the main loop; asset pricing calls `retrieve_rates(proj_period, maturities, "Discount", spread)`, except `price_bond_portfolio` and `bisection_spread`, which read `"Yield"` once and add the z-spread themselves
- A scenario can move the curve. `main.py` passes each `Interest_Rate` of the scenario to `Curves.change_yields` right after the calibration, before the main loop, and `retrieve_rates` adds the changes up to its projection year to every maturity. It is a parallel shift on top of the calibrated curves, also beyond the last liquid point: nothing is calibrated again, and the curve at the modelling date never changes. Everything that reads yields follows: the bond prices, the coupons of new bonds, and the yield and the liability value that an LLM manager is told. The liabilities themselves do not change

### Assets

- **Equities:** deterministic growth each period using the fixed per-asset `eq_growth_df[modelling_date]` column, applied by `grow_prices`; not re-priced via DCF in the loop. Growth is scaled by `time_frac = (current_date - previous_date).days / 365.25`. Equities are never sold because the run ends: `main.py` builds no terminal flows, so they are held at market value on the last date (`EquitySharePortfolio.create_terminal_flows` stays for `equity_pricing.ipynb`, and `EquityShare.create_single_terminal`, which it calls, also for `bisection_growth`)
- **Bonds:** carry forward `bd_price_df[previous_date]` into the new column, then DCF repricing each period via `price_bond_portfolio` (remaining flows discounted to `current_date` on the year `proj_period + 1` curve); z-spread calibrated once at t0 via `calibrate_bond_portfolio` (stored in `bd_zspread_df`, not on the bond instances). Corporate and government bonds go through all of this together: `main.py` loads both files into one `BondPortfolio`, so they share `cpn_df`, `not_df` and the `bd_*` tables, and their asset ids must not overlap. A bond keeps its whole schedule to maturity, even past `Settings.end_date`: `generate_coupon_dates` and `create_single_maturity` take no end date, so the t0 calibration sees the real bond, and a bond still alive at the end of the run is not redeemed at par there but held at its market value on the last date. Flows dated after `end_date` stay in `cpn_df` / `not_df` and only feed the pricing
- **Newly issued bonds:** rebalancing buys bonds that are issued on the current date, so that the allocation bands can still be met once the existing bonds have matured. They are bought only when needed: when a band is breached and a group of bonds has to grow (see Trading). `trade()` never buys them, and with no bands set none are bought. Corporate and government bonds are kept apart throughout, like the existing ones. The terms are in `Input/New_Corporate_Bonds.csv`, one row per sector, and `Input/New_Government_Bonds.csv`, one row in all. A sector without a row gets no new bonds, and a file with only the header switches that bond type off. Right after the t0 calibration, `derive_new_bond_assumptions` gives each sector in the file the average calibrated z-spread of its starting corporate bonds, weighted by market value, and new government bonds the same average over the starting government bonds. It also gives the split of the starting corporate bonds over those sectors, and it raises if a row has no starting bonds to take its spread from
- **Creating and adding a new bond:** `create_new_bonds` makes one bond for each amount in `BandRebalance.purchases`, so at most one per sector and date. `create_new_bond` issues it at par on the projected curve of its issue date: a notional of 100, the coupon rate from `FixedCouponBond.par_coupon_rate`, and units equal to the amount divided by the price. A coupon cannot be negative, so at negative yields it is 0 and the price is above 100. `add_new_bonds` puts the bond in the five bond tables (`BondTables`) with 0 on the dates it did not exist, and pays for it from the bank account. `main.py` then adds it to `bd_ptf`, `asset_sectors` and `position_asset_classes` and rebuilds `corp_ids` and `gov_ids`. From then on it is an ordinary bond: it pays coupons, is repriced at its own z-spread, traded, rebalanced and repaid by the same code. Count a new bond's coupons from the day after its issue date (`create_coupon_flows(issue_date + timedelta(days=1))`): `generate_coupon_dates` starts with the issue date itself, and a coupon paid on that day would lift the price above par
- **Total return indices:** an index reinvests its income, so a position pays no cash flows and its whole return is in the index level, which is its price. The level grows at the index's fixed annual `Total_Return_Rate` net of its own annual `Index_Fee`, both columns of the index file: `(1 + g)(1 − fee) − 1` (`TotalReturnIndex.net_growth_rate`). The fee is a share of the value taken each year, so it scales the growth factor instead of being subtracted from the rate. Nothing is calibrated at t0. The `NACE` code is a label that changes nothing yet, like `spread_sector`. `main.py` loads the index file after the bonds into a `TotalReturnIndexPortfolio` with its own `ix_*` tables, and stops with a `ValueError` (`check_unique_asset_ids`) if an index reuses the asset id of an equity or a bond. Each period it grows the index levels with `grow_prices` at `ix_growth_df[modelling_date]`, scaled by `time_frac` as for equities, counts the indices in the market value and the portfolio return, and trades them with the other asset classes. The fee only lowers the index level: it is not paid into `company_account` or anywhere else
- **Allocation bands:** see Trading below.
- **Bad market years.** `scenario` in `Input/Parameters.csv` is `none` (every year is a normal one) or the name of a scenario in `Input/Scenarios.csv`. A row there says how much every equity and every index changes in the year that ends on its `Date`. This number **replaces** the usual growth of the whole period (`set_price_change` instead of `grow_prices`), so it is not scaled by `time_frac`, and an empty cell keeps the usual growth. Afterwards the prices grow at their usual rate from the new level. The dividends are calculated before the loop from prices with the usual growth, so `scale_dividends` brings the ones that are not paid yet to the new price, before `process_expired_cf` pays those of the period. `Interest_Rate` and `Corporate_Spread` are changes in decimals that **stay** until another row changes them back. The first moves the curves (see Interest rates). The second is added on its date, before the repricing, to the z-spread of every corporate bond (`change_spreads`) and to the spreads of the ones issued from then on (`NewBondAssumptions.with_corporate_spread_change`). Government bonds keep their spreads. `main.py` reads the whole file at the start, also for a normal run, and `get_scenarios` stops it at a mistake with the number of the row. A row after the end of the run is left out with a warning, so that a shorter run can use the same file. Without a scenario, none of these steps change anything: the results are the same to the last digit
- **More lapses or deaths.** `Lapse_Stress` and `Mortality_Stress` in `Input/Scenarios.csv` stay until another row changes them back, like the interest rates. In every period, `main.py` adds up the changes so far (`Scenario.lasting_change`) and makes the fund and the society of that period with `UnitLinkedFund.with_lapse_stress` (percentage points on `Lapse_Rate`) and `Society.with_mortality_stress` (a percentage of every death rate, at most 1 in the end). Both return the object itself for a change of 0, so a scenario without them gives the same results to the last digit. The opening policies and those sold during the run get the same change. As the market moves first, a customer who leaves in a crash year gets the value after the crash. `check_policy_stresses` stops the run at the start if a scenario in the file brings the lapse rate below 0 or above 1, and in `cashflow` mode if a scenario that will be run has one of these changes, because there are no policies
- **Running every scenario.** With `scenario` `all`, `run_all_scenarios` calls `run_model` for the normal run, whose results go to the results folder of the run as always, and for each scenario, whose results go to `Scenarios/<name>` below it. All of them are one run, in one folder of `runs_path`. `run_model` reads its inputs again and starts its own random draws every time, so a scenario gives the same files as when it is run alone. Keep it that way: never share an object that a run changes. A run whose assets run out raises `AssetsExhaustedError`, and only that error is caught: the next run starts, and the comparison shows the year. A scenario's name is also a folder name, so `Scenario` allows only letters, digits, spaces, hyphens and underscores, and `get_scenarios` no two names that differ only in upper and lower case. `Settings` rejects `all` with `manager_mode` `llm`: an LLM answers differently every time, so the runs would differ by more than the scenario
- **Sectors:** every equity, corporate bond, government bond and total return index has a `sector`, one of the 14 members of `Sector` (`SectorClass.py`), read from the `Sector` column of its input file. A government bond's sector is always `Government` (supranational and agency bonds count as government bonds for now), and no other asset may be in `Government`. The sector changes nothing in valuation, and in trading only through the sector allocation bands. `main.py` builds `asset_sectors`, the sector of every asset id, before the loop from the three portfolios' `sectors()`, adds each newly issued bond to it, and records the market value of each sector at every date (`sector_market_values`, one `Sector market value: …` column per sector at the end of `Results.csv`). The report shows each sector's weight at the start and the end of the run. Because `trade()` scales every position by the same percentage, it never changes the sector weights: they move through price growth, bond repricing and maturities, and are brought back by `rebalance_to_bands`. The sector is not derived from the `NACE` code, and the two are not checked against each other

### Liabilities

Selected by `Settings.liability_mode` from `Input/Parameters.csv`:

- **`cashflow`:** precomputed absolute cash flows from `Input/Liability_Cashflow.csv`, one payment per row of the file, held as the single row of `liab_df`; expired via `process_expired_liab`
- **New business in `cashflow` mode:** on every projection date, including the last, `main.py` adds the `Premium` of `Input/Cashflow_New_Business.csv` to `bank_account` and takes out its `Payment`, right after the expired liabilities. The two amounts are the same on every date. They are traded like any other cash, but they are not asset income, so they are not part of `Portfolio return`. Two zeros, or a file with only the header, give exactly the results of a run without new business
- **`unit_linked`:** policy-level simulation from `Input/Unit_Linked_Policies.csv`, `Input/Unit_Linked_Fund.csv`, and `Input/mortality.csv` via `Society`; state in `ul_mv_df` / `ul_gv_df` / `ul_premium_df` (there is no separate active-flag matrix — a policy that dies or lapses simply has its row dropped from all three, see `apply_mortality` / `apply_lapse` in `MainLoop.py`, so `main.py` records each policy's path with `record_policy_history` as it goes); `process_unit_linked_period` after growth and before `trade()`; insurer fees (entry and admin) are paid out of `bank_account` into `company_account`, which is never traded or invested and earns no return. See `Documentation/Unit_Linked_Methodology.md`
- **Guarantees in `unit_linked` mode:** a policy with `Is_Guaranteed` 1 has a guaranteed value (`GV`). Each period, `grow_guarantees` grows it by the fixed `Guaranteed_Rate` of `Input/Unit_Linked_Fund.csv`, one rate for all policies, and adds the premium after the entry fee. The portfolio return and the admin fee never change it, so it does not fall when markets fall. `Results.csv` records the total `GV` and how far the guarantees are above the policies' `MV`. When a customer dies or lapses with a `GV` above `MV`, `find_policy_exits` finds the difference, and `main.py` pays it from `company_account`, straight to the customer. `Guarantee_On_Death` and `Guarantee_On_Lapse` in the fund file (0 or 1) say which of the two events are covered. The fund still pays `MV` only, so **a guarantee never changes `bank_account`, the investments, the trading or who dies and lapses**. `company_account` may go below zero, which means that the guarantees have cost more than all the fees so far; the run logs a warning and goes on. `Company account after guarantee shortfall` is what the insurer would have left if it set the shortfall of the policies still in force aside. That is only a reported number: no money moves for it. It covers every guaranteed policy, also when a switch is 0. A policy sold during the run has a guarantee if `Is_Guaranteed` is 1 in its row of `Input/Unit_Linked_New_Business.csv`; `create_new_policies` opens its `GV` at its `MV`, and from then on it follows the same rules
- **New business in `unit_linked` mode:** on every projection date, including the last, `main.py` sells the policies of `Input/Unit_Linked_New_Business.csv`, one per row and the same set each time. A file with only the header sells none and gives exactly the results of a run without new business. The policies join at the end of the period, after those in force are processed and before `trade()`, so their first return, yearly premium, admin fee and chance of death or lapse come in the next period. `create_new_policies` makes them, with ids that follow the highest one used, `add_new_policies` puts them in the tables, and `new_business_premium` gives the initial premium (into `bank_account`) and its entry fee (on to `company_account`). What is left is the opening MV, so assets and reserve rise by the same amount
- **Every policy has its own random draws.** `exit_draws` gives a policy one number for death and one for lapse in every period. They follow only from `random_seed`, the period, the type of exit and the policy id, never from the other policies. So a run with new business, other lapse or mortality rates, or a scenario can be compared with one without: only what really changed is different. Never draw from a sequence that the policies share, because one more death would then change the luck of every policy after it
- **The policies sold during the run have their own tables** (`nb_tables`, a `PolicyTables`), and `process_unit_linked_period` runs once for each group. The two sets of cash flows are added up before they are booked, so every `UL …` column covers both groups

### Trading

- `trade()` in `MainLoop.py` proportionally buys or sells every asset class it is given (a list of `Holdings`; in `main.py` the equities, the bonds and the indices), scaling every position by the same percentage, to drive `bank_account` toward zero. On the last date `main.py` passes `invest_surplus=False`, so a shortfall is still covered by selling but a surplus stays in the bank account and the run ends with the portfolio as held
- Use `portfolio_market_value()` for the combined market value of all asset classes at a date (used in `trade()` and `main.py`)
- **Strategic asset allocation bands.** `Input/Allocation_Bands.csv` (`allocation_bands` in `ALM.ini`) gives a minimum and a maximum weight for any `AssetClass` and any `Sector`, as a share of the invested assets, cash excluded (`End market value`). A group without a row has no band, and a file with only the header sets none, which trades exactly as before bands existed. `get_allocation_bands` reads it into `AllocationBands`, which stops the run at load if a weight is outside 0 to 1, a minimum is above its maximum, a group has two bands, the minimums of one kind (asset classes, or sectors) add up to more than 1 or the maximums (1 for a group without a band) to less than 1, or the `Government` sector band and the `Government_Bond` asset class band do not overlap (they hold the same positions). `main.py` builds `position_asset_classes`, the `AssetClass` of every asset id, next to `asset_sectors`
- After `trade()`, on every date including the last (it is cash-neutral), `main.py` calls `rebalance_to_bands`. If a band is breached, it sells what is above its maximum and buys what is below its minimum, back to the band edge, not to a target or midpoint. The positions fall into cells, one per asset class and sector pair, and every position in a cell is scaled by the same percentage. `nearest_banded_values` picks the cell values: the least trading, measured as the sum of (change)² / (trading weight) over the cells, that puts every group inside its band and keeps the total. The trading weight of a cell is its value before, except where new bonds can be bought (next point). So a single breached band is traded to its edge and every other group is scaled by one percentage to pay for it, as `trade()` does with cash; when an asset class band and a sector band pull on the same cells, the trades are shared between them. It is solved with Dykstra's alternating projection algorithm (exact projections on the asset class bands, the sector bands and non-negative values, with a correction per set); plain alternating projection stalls when the two kinds of band pull on one cell, as when corporate bonds are left in only one sector. The result matches a reference quadratic-programming solver to about 1e-8 of the portfolio. With only a few positions the algorithm can stand still for many rounds and then move on, so the solver does not stop just because a round moves nothing. It stops when every projection of such a round would also end at the same point without its correction, as no later round changes the values then. Known limitation: it also stops after `MAX_BAND_ITERATIONS` (20,000) rounds. That can be too few when a position of about 0.02% of the portfolio or less has to grow to several hundred times its value, or when bands set to fractions of a percent leave almost no room, and a band that could be met then stays breached
- Where new bonds can be bought (`issuable_shares`: the corporate bonds of each sector in the new corporate bond file, with its share of the starting corporate bonds, and the government bonds with a share of 1), a cell that has to grow keeps the units of the bonds it holds, and the increase is returned in `BandRebalance.purchases`, for new bonds. Such a cell counts for at least its share of the minimum weight of its asset class when trades are shared out: with a 10% minimum on corporate bonds and a share of 35%, for 3.5% of the portfolio. So a cell can be bought when it is empty, and sectors with little left are bought in line with the starting split, while the sector bands still apply. A cell that has to shrink is scaled down like any other. The money for the purchases stays in the bank account until `add_new_bonds` spends it, right after the rebalancing. Purchases below `MIN_PURCHASE_SHARE` of the portfolio (about a cent on 200 million) are left out as rounding noise
- Everything else is only scaled, as `trade()` does: a group worth 0 in which no new bonds can be bought, such as indices when none are held, or corporate bonds after every one has matured in a run without new bonds, cannot be bought, and a position sold to 0 to meet a band never comes back. A sector band alone buys new bonds only while some bonds of that sector are still held: without a minimum weight on the asset class, an empty cell counts for nothing. A band that cannot be met does not stop the run: `rebalance_to_bands` gets as close as it can, `main.py` logs a warning, `Allocation bands breached` counts it and the report flags it. The modelling date is not rebalanced, so the portfolio may start outside its bands
- **Investment manager.** `manager_mode` in `Input/Parameters.csv` says who chooses the mix of asset classes. With `rule` nobody does, and the bands alone decide, as described above. With `llm` or `replay` there is a decision for every projection date but the last, on which the run ends. It has a weight for each of the four asset classes, as a share of the invested assets, cash excluded, and a reason. With `llm` a Claude model of Anthropic decides (see below). With `replay` the run follows the decisions in `Input/Manager_Decisions.csv` (`manager_decisions` in `ALM.ini`), and `get_manager_decisions` stops it at load if a date has no decision or a row is for another date. A decision comes in after `trade()`: `main.py` turns it into an allowed mix, and `rebalance_to_mix` then trades to that mix instead of to the band edges, as cash-neutral as always, and buys new bonds when a group of bonds has to grow
- **The mix that is used.** The weights of a decision do not have to be allowed, or add up to 1. `manager_limits` gives the lowest and highest weight of each asset class on that date, which follow from the strategic bands. An asset class stays inside its own band, and it cannot have more than the maximums of its sectors together: when the only corporate bonds left are in Industrials, which can be at most 15%, corporate bonds can be at most 15% too. Its sectors are those in which it can be bought on that date (`tradable_cells`), so an asset class that cannot be bought at all gets a weight of 0. An asset class also leaves room for the minimums of the sectors it is not in, and has at least the minimums of the sectors that only it is in and what the sectors of the others cannot hold. Every asset class that can be bought keeps at least 0.1% (`MIN_MANAGER_WEIGHT`), because a position sold to 0 never comes back. `closest_mix` keeps weights that are inside these limits and add up to 1. Otherwise it moves every weight by the same number of percentage points, except that none goes past its limits, which gives the allowed mix with the smallest sum of squared differences
- **Trading to the mix.** `rebalance_to_mix` calls `rebalance_to_bands` with the bands of `bands_at_mix`: one for each asset class, with its weight in the mix as both minimum and maximum, and those of every sector but Government. The limits look at one asset class at a time, so in rare cases the sector bands have no room for the whole mix, such as when corporate bonds and indices are both only in Industrials. The sector bands then come first: `rebalance_to_mix` only brings the portfolio back inside the strategic bands, as in a run without a manager. The same happens if the solver stops at `MAX_BAND_ITERATIONS` before it reaches the mix. `main.py` logs a warning on such a date, and the report names the year. `Allocation bands breached` always counts the strategic bands
- **What an LLM manager is told.** On each date `main.py` builds a `ManagerSummary`: the date, the assets, the value of the policies (or, in `cashflow` mode, the present value of the payments still due, from `discounted_liability_payments`, so that it can be compared with the assets), the cash that was invested or raised, the 10-year risk-free yield, the average spread of new corporate bonds, and for each asset class its weight, its lowest and highest weight and its return this year (`asset_class_returns`). After these come the returns of earlier years and the manager's own last decisions. The instructions are the text of `Input/Manager_Character.txt`, which the user writes, and the fixed `TASK`. `Input/Manager.csv` sets the model and how many earlier years and decisions are shown. Every call stands on its own, so the summary is all that the manager remembers. Keep two promises of `README.md` when you change it. It only has what a person could know on that date: never the growth rates in the input files or the date on which the run ends. And it only has totals: never a policy or a single position. Without a scenario, equities and indices grow at constant rates, so the returns in the summary hardly change from year to year. A bad year of a scenario is in the summary of the date on which it ends, never earlier: do not tell the manager that the run has a scenario
- **The call to the LLM.** `LLMManager.decide` uses the official `anthropic` package with the account that is set up on the computer. Never read a key from a file of the project, and never log one. The answer must have the form of `ManagerAnswer`, with four weights in percent and a reason. The package repeats a call that failed for a reason that can pass (`MAX_RETRIES`), and if the model declines to answer, Anthropic asks another of its models within the same call (`FALLBACK_BETA`). Every other failure is a `ManagerCallError`. `main.py` then saves the periods before that date and stops with a `RuntimeError` that says why. The API has no random seed, so two runs on the same inputs can get different answers. To repeat a run or to compare code, replay its `Manager_Decisions.csv`

### Main loop helpers (`MainLoop.py`)

| Function | Role |
|----------|------|
| `create_cashflow_dataframe(cf_dict, unique_dates)` | Build per-asset cash-flow matrix (rows = asset_id, columns = dates) |
| `create_liabilities_df(liabilities)` | Build liability cash-flow DataFrame from `Liability`, adding up amounts on a repeated date |
| `check_unique_asset_ids(asset_ids_by_class)` | Raise `ValueError` if an asset id is used by more than one asset class (in `main.py` the equities, the bonds and the indices), listing each such id with its classes. A repeated id within one class is left to that class's loader |
| `set_dates_of_interest(modelling_date, end_date)` | Annual projection date schedule (anniversaries of the modelling date, last one = `end_date`) |
| `sum_series(values)` | Add up a Series in order, keeping NaN visible in the total (`Series.sum` would skip it) |
| `running_total(values)` | Plain running total in index order (no compensated summation); used for the unit-linked premium and fee totals so they match the per-policy loop they replaced |
| `Holdings(price, units)` | Frozen dataclass holding the price and units tables of one asset class; `portfolio_market_value` and `trade` take a list of them, one per asset class |
| `portfolio_market_value(asset_classes, as_of)` | Total invested assets MV at a date column: the MV of each `Holdings` in the list, added up in order |
| `holdings_market_value(price, units, as_of)` | MV of the holdings in the given price and units tables at a date column; pass one asset class's tables to get that class's MV |
| `sector_market_values(asset_classes, asset_sectors, as_of)` | MV of each `Sector` at a date column, keyed by every member in reporting order (0.0 for a sector with no position): the rows of each `Holdings` in that sector, valued with `holdings_market_value` and added up in class order. The values add up to `portfolio_market_value`, and `Government` equals the government bond MV exactly. Raises `ValueError` for a row whose asset id has no sector |
| `remaining_liability_payments(cash_flows)` | Undiscounted total of liability flows not yet expired |
| `discounted_liability_payments(cash_flows, current_date, proj_period, curves)` | Present value of the same flows on `current_date`, at the risk-free curve of that date. Only an LLM manager is told it; `Results.csv` and the report show the undiscounted total |
| `portfolio_total_return(start_market_value, end_market_value, asset_income)` | Period total return including asset cash flows received; feeds UL capitalisation. Raises `ValueError` if the start market value is not above 0 |
| `assets_exhausted(market_value, cash)` | True when trading sold every asset and the bank account is still overdrawn (beyond rounding noise); `main.py` then stops the run with an `AssetsExhaustedError`, a `RuntimeError` |
| `process_expired_cf` / `process_expired_liab` | Expire cash flows, return cash amount and shrunk DataFrames |
| `find_terminated_positions` / `liquidate_positions` | Identify positions whose final flow expired (in `main.py`, bonds whose notional was repaid; call before `process_expired_cf`) and zero their units so the paid-out value is not also kept in MV |
| `calculate_expired_dates` | Internal helper: dates on or before the deadline |
| `grow_prices(price, growth_rate, previous_date, current_date, time_frac)` | Grow each price at its own fixed annual rate over `time_frac` years into the `current_date` column; the equity growth step in `main.py` |
| `set_price_change(price, price_change, previous_date, current_date)` | Change every price by the same percentage instead, in a year in which the scenario sets the change |
| `scale_dividends(dividends, price_change, growth_rate, previous_date, current_date, time_frac)` | Bring the dividends that are not paid yet to the price level that such a year leads to. A dividend within the year follows a price that moves evenly to its new level. Call before `process_expired_cf` |
| `change_spreads(zspread, asset_ids, change)` | Add the same change to the z-spread of some bonds, for the scenario; returns a new table. Call before `price_bond_portfolio` |
| `asset_class_market_values(asset_classes, position_asset_classes, as_of)` | MV of each `AssetClass` at a date column, as `sector_market_values` does for sectors |
| `asset_class_returns(asset_classes, cash_flows, position_asset_classes, previous_date, current_date)` | Total return of each `AssetClass` over a period, calculated like `portfolio_total_return`; `None` for one that was not held. Takes the cash-flow tables from before `process_expired_cf` and the units from before the trades |
| `cell_market_values(asset_classes, position_asset_classes, asset_sectors, as_of)` | MV of each cell (asset class and sector pair) that has a position, at a date column |
| `tradable_cells(asset_classes, position_asset_classes, asset_sectors, issuable_shares, as_of)` | The cells that can be bought at a date: those that are held, and those in which new bonds can be issued |
| `allocation_band_breaches(asset_classes, position_asset_classes, asset_sectors, bands, as_of, purchases)` | The bands whose group's weight is outside the band (beyond `BAND_TOLERANCE`, 1e-9) at a date. Purchases of new bonds that are still to be made can be passed, and then count as made |
| `nearest_banded_values(sizes, partitions, trading_weights)` | Least-trading cell values inside every band (see Trading), with each `BandedPartition` holding the group of each cell and the bands as amounts. The trading weights are the sizes unless others are given, which an empty cell needs in order to be bought |
| `rebalance_to_bands(current_date, bank_account, asset_classes, position_asset_classes, asset_sectors, bands, issuable_shares)` | Cash-neutral rebalancing back to the band edges after `trade()`; returns a `BandRebalance` with the units tables in the order given, the bank account, the market value sold, the purchases of new bonds still to be made (`purchases_of` adds them up for one asset class) and the bands still breached. Does nothing when no band is breached |
| `rebalance_to_mix(current_date, bank_account, asset_classes, position_asset_classes, asset_sectors, bands, mix, issuable_shares)` | The same, but to the mix that a manager chose, or only back inside the bands if the mix cannot be reached. Returns the `BandRebalance`, with the strategic bands that are still breached, and whether the mix was reached. Works on copies, so the tables passed to it do not change |
| `BondTables(price, zspread, units, coupons, notionals)` | Frozen dataclass holding the five bond tables, which always have the same rows in the same order |
| `add_new_bonds(current_date, bank_account, bond_tables, new_bonds)` | Add bonds issued at the current date to the bond tables and pay for them from the bank account; returns new `BondTables` and the bank account. Raises `ValueError` if an asset id is already in use |
| `trade(current_date, bank_account, asset_classes, invest_surplus)` | Proportional buy/sell of every asset class in `asset_classes` to balance `bank_account` toward zero; returns the units tables in the order given and the bank account. With `invest_surplus=False` (what `main.py` passes on `Settings.end_date`) it only sells to cover a shortfall and leaves a surplus as cash |
| `process_unit_linked_period` / `capitalize_policies` / `apply_premiums` / `grow_guarantees` / `apply_admin_fees` / `apply_mortality` / `apply_lapse` | Unit-linked period mechanics |
| `PolicyTables(mv, gv, premium)` | Frozen dataclass holding the three state tables of a group of policies, which always have the same rows in the same order |
| `UnitLinkedFund.with_lapse_stress(change)` / `Society.with_mortality_stress(change)` | The fund or the society with the lapse rate or the death rates of a scenario; the original does not change |
| `add_new_policies(current_date, policy_tables, policies, new_policies)` | Add the policies sold at the current date to the tables, with 0 on earlier dates, and to the policy dictionary; returns both. Raises `ValueError` if a policy id was ever used before |
| `exit_draws(random_seed, proj_period, exit_type)` | A function that gives the random draw of each policy id, for the deaths or for the lapses of one period |
| `find_policy_exits` / `record_policy_history` | Identify the policies a mortality or lapse step removed, with what the fund and the insurer paid for each, and build the rows of `UL_Policy_History.csv` |

### Main loop steps (per `current_date`)

1. Carry forward `eq_units_df`, `bd_units_df`, `ix_units_df`, `bank_account` (and `company_account` if UL) from `previous_date`; record start cash and start market value
2. If the scenario changes the equities in this period, `scale_dividends`. Then expire cash flows in sequence, crediting/debiting `bank_account` and logging each to `summary_df`:
   - Dividends (`div_df`), coupons (`cpn_df`), bond notional (`not_df`) via `process_expired_cf`. Equities have no terminal flow: they are not sold at the end of the run
   - Liabilities (`liab_df`) via `process_expired_liab` when `liability_mode=cashflow`, and then the premium and payment of new business (`nb_cash_flow`)
3. Mark-to-market: apply equity growth with `grow_prices` (rate `eq_growth_df[modelling_date]`, scaled by `time_frac`), and index growth the same way (rate `ix_growth_df[modelling_date]`, each index's rate net of its fee), or `set_price_change` for a class that the scenario changes in this period; apply a change of the corporate spreads (`change_spreads`); carry bond prices forward then reprice via `price_bond_portfolio`; record after-growth MV and the period total return (`portfolio_total_return`, which adds back the dividends, coupons and bond notionals credited in step 2 — matured bonds reprice to zero, so a price-only return would book their redemption as a loss). If an LLM is the manager, also calculate `asset_class_returns`
4. If `liability_mode=unit_linked`: `process_unit_linked_period` (capitalize, premiums, guarantees, fees, mortality, lapse) for the opening policies and again for those sold in earlier periods; sell this period's new policies (`create_new_policies`, `add_new_policies`, `new_business_premium`); update `bank_account` and `company_account` (the fees move from the first to the second, before `trade()`, and the second pays the guarantees); record each policy's value and exit with `record_policy_history`
5. Liquidate bonds that matured in step 2 (`liquidate_positions`), record `Cash before trade`, then proportional `trade()`; on `Settings.end_date` with `invest_surplus=False`, so surplus cash is not reinvested. `tradable_cells` and `manager_limits` give the limits of a manager on this date. An LLM is asked now, with a `ManagerSummary`. If a manager decided for this date, `closest_mix` gives the mix, and `rebalance_to_mix` trades to it. Otherwise `rebalance_to_bands` trades back inside the strategic bands. Log a warning if the mix could not be reached and for each strategic band that is still not met. Then `create_new_bonds` and `add_new_bonds` for the purchases of new bonds, on the curve of year `proj_period + 1`, as for the repricing
6. Log period-end cash, end market value, the equity, bond and index split, the government and corporate bond market values (rows picked with `bd_ptf.asset_ids_of`) and the market value of each sector (`sector_market_values` with `asset_sectors`), the market value sold by `rebalance_to_bands`, the number of bands still breached and the amounts spent on newly issued corporate and government bonds to `summary_df`; set `previous_date = current_date`. If `assets_exhausted`, save `Results.csv`, `New_Bonds.csv`, `Manager_Decisions.csv` and `Scenario.csv` up to this date (`save_results`) and raise `AssetsExhaustedError`: the outflows exceeded the whole portfolio, usually because the assets at the modelling date are too small for the liabilities. Otherwise advance `proj_period`

After the loop, `main.py` saves `Results.csv`, the newly issued bonds it bought as `New_Bonds.csv` (`new_bonds_to_frame`) and the manager's decisions as `Manager_Decisions.csv` (`decisions_to_frame`), the last two also when there are none, so that the list of an earlier run is never left behind. The scenario goes to `Scenario.csv` in the same way (`scenario_to_frame`). `save_results` writes these four files, also when a run has to stop early. Then `main.py` saves the bands it used as `Allocation_Bands.csv` (`AllocationBands.to_frame`) and `UL_Policy_History.csv` in `unit_linked` mode, and calls `create_report`.

## Coding conventions

Follow these patterns when adding or changing code. Prefer the style in `MainLoop.py` and `SettingsClasses.py` over older modules (`CurvesClass`, `EquityClasses`) where they differ.

### Portfolio and asset structure

- Build portfolios as a `dict[str, Asset]` keyed by `asset_id`, then pass to a portfolio wrapper:

  ```python
  eq_input = {equity_share.asset_id: equity_share for equity_share in get_equity_share(filename)}
  eq_ptf = EquitySharePortfolio(eq_input)
  ```

  For bonds, build the dict with `bonds_by_asset_id(...)` instead of a comprehension, and for indices with `indices_by_asset_id(...)`. A comprehension keeps the last of two positions with the same `asset_id` and drops the other without a warning; these helpers raise.

- Asset ids are strings for every asset type: `EquityShare`, `CorpBond`, `GovBond`, `TotalReturnIndex` and `Cash`, and so the index of every asset DataFrame. A bond's id, corporate or government, is its ISIN. The illustrative equities and indices have dummy ids in ISIN format: `XX` (a code no country holds, so no real security has it), an asset-class tag (`EQ`, `IX`), a number padded to 7 digits (the old integer id for equities, 2000001 to 2000010 for the ten equities added for sector variety, 1 to 15 for the indices), and the ISIN check digit, such as `XXEQ00011250` or `XXIX00000011`. Two equities in the live file have a real ISIN instead, `DE0008404005` and `DE0005190003`. The cash position is `XEUR00000014` in all three input sets. A newly issued bond is created during the run and never typed into a file, so its id says what was bought and when: type, sector or issuer country, and year of issue, without spaces, such as `NEW-Corporate_Bond-Health_Care-2031`. `EquityShare.__post_init__`, `FixedCouponBond._validate_bond_terms` and `TotalReturnIndex.__post_init__` reject an empty or non-string id. Two asset classes may not use the same id, as the sector of a position is looked up by its id alone: `main.py` checks this with `check_unique_asset_ids`. Policy, fund and liability ids are not asset ids and stay `int`.

- Portfolio wrappers expose a consistent API:

  | Method | Purpose |
  |--------|---------|
  | `is_empty()` / `add()` | Portfolio management |
  | `create_*_flows()` | Per-asset cash-flow dicts |
  | `unique_dates_profile()` | Unique payment dates |
  | `init_*_portfolio_to_dataframe()` | Initial price / units / (growth or z-spread) matrices |
  | `sectors()` | Sector of each position, keyed by `asset_id`, in the order of the rows of those matrices |

  `TotalReturnIndexPortfolio` has no `create_*_flows()` or `unique_dates_profile()`, as indices pay no cash flows. Its growth matrix holds each index's rate net of its own fee (`net_growth_rate`).

- `EquitySharePortfolio`, `BondPortfolio` and `TotalReturnIndexPortfolio` always hold a dict: passing `None` or nothing gives an empty one. Do not add `None` checks on `equity_share`, `bonds` or `indices`.

- Mirror this shape when adding a new asset class: dataclass for the instrument, with a `sector: Sector` field checked by `check_sector`, portfolio wrapper for aggregation, with a `sectors()` method, `get_*` loader in `ImportData.py` that reads the `Sector` column with `read_sector`. Its price and units tables then join the others as one more `Holdings` in the `portfolio_market_value`, `trade` and `sector_market_values` calls in `main.py`, its ids join the `check_unique_asset_ids` call, and its `sectors()` join `asset_sectors`; those functions need no change.

### Cash-flow pipeline

Standard flow:

```
instrument.create_single_cash_flows()
  → portfolio.create_*_flows()     # Dict[str, Dict[date, float]]
  → create_cashflow_dataframe()    # rows = asset_id, columns = dates
  → process_expired_cf() in loop   # per-unit flows × units
```

- **Assets:** cash flows are **per unit**; expiry multiplies by `units[expiration_date]`.
- **Liabilities:** cash flows are **absolute amounts**; `process_expired_liab` sums columns directly (no units).

### DataFrame layout

| DataFrame | Index | Columns |
|-----------|-------|---------|
| `eq_price_df`, `eq_units_df`, `bd_price_df`, `bd_units_df`, `ix_price_df`, `ix_units_df` | `asset_id` | modelling dates |
| `eq_growth_df`, `ix_growth_df`, `bd_zspread_df` | `asset_id` | the modelling date only: each equity's growth rate, each index's growth rate net of its fee, and each bond's z-spread calibrated at t0. A newly issued bond adds a row with the spread it was issued at, the average of its sector or of the government bonds |
| `div_df`, `cpn_df`, `not_df` | `asset_id` | cash-flow dates |
| `bank_account` / `company_account` | single row (`loc[0, date]`) | modelling dates |
| `liab_df` | `liability_id` | liability payment dates |
| `ul_mv_df`, `ul_gv_df`, `ul_premium_df` | `policy_id` | modelling dates |
| `nb_tables.mv`, `nb_tables.gv`, `nb_tables.premium` | `policy_id` of the policies sold during the run | modelling dates |

When adding a new date column in the loop, carry forward from `previous_date`, then update in place for `current_date`.

### CSV import (`ImportData.py`)

- Single-object loaders: `get_configuration()`, `get_settings()`, `get_cash()`, `get_liability()`, `get_unit_linked_fund()`, `get_society()`, `get_allocation_bands()`, `get_new_corporate_bonds()` (the terms by sector), `get_new_government_bonds()` (one set of terms, or `None`), `get_manager_settings()` (one `ManagerSettings` from two files: the settings and the text of the character), `get_manager_decisions()` (the decisions by date; it takes the dates on which the run needs one, and raises unless the file has exactly those), `get_cashflow_new_business()` (one `NewBusinessCashFlow`, with two zeros if the file has no row), `get_scenarios()` (the scenarios by name; it takes the projection dates, as a row may only be for one of them) and `get_unit_linked_new_business()` (a list with one `NewBusinessPolicy` per row).
- Row iterators: `get_equity_share()`, `get_corporate_bonds()`, `get_government_bonds()`, `get_total_return_indices()`, `get_unit_linked_policies()` → `Iterator` (one instance per CSV row).
- **Wrong inputs stop the run at the start.** `main()` reads `Parameters.csv` and the scenarios and then calls `check_inputs`, which reads every other file that the run's `liability_mode` and `manager_mode` use, before anything is calculated or saved. `check_policy_stresses` then compares the scenarios with the lapse rate. `run_model` reads them again. The checks themselves are in the loaders and in the `__post_init__` of the class that a row is loaded into. A new input file needs its loader in `check_inputs` too.
- **Every error names the file and the row.** A loader reads its file with `read_rows()`, which gives the place of each row (`Row 3 of Input/Equity_Portfolio.csv (Asset_ID XXEQ00032322)`, counting the first row below the header as 1), and loads the row inside `with name_place(place):`, which puts that place in front of any `ValueError`. So a check only has to say what is wrong. `read_rows()` also raises for a missing column, a file that is not UTF-8, an empty or repeated id, and a row with more cells than columns, which is what a decimal comma gives.
- Read a cell with `read_text()`, `read_number()` (rejects `nan` and `inf`), `read_whole_number()`, `read_date()`, `read_yes_no()` (0 or 1), `read_sector()` or `read_frequency()`, never with a bare `float()` or `int()`: they name the column, also of an empty cell.
- The loaders of the equities, the bonds, the liabilities and the policies take the modelling date as an optional argument, which `check_inputs` passes. A position must have been issued by then, a bond must mature after it, a payment cannot be before it, and a customer must be from 0 to 120 years old on it.
- The bond, new bond and index loaders call `check_asset_type()` on every row and raise if its `Asset_Type` is not `Corporate_Bond`, `Government_Bond` or `Total_Return_Index` respectively, so a row in the wrong file fails loudly.
- Every asset loader reads `Asset_ID` as text, stripped of spaces, never as `int`.
- Every asset loader, and `get_new_corporate_bonds()`, reads the `Sector` column with `read_sector()`. It accepts only the exact spelling of a `Sector` value, such as `Health Care` (spaces around it are ignored), and raises, naming the allowed values, for an empty or unknown value. There is no default sector.
- `read_rows()` uses `encoding="utf-8-sig"` and `csv.DictReader`. Dates are written as `'%d/%m/%Y'`.
- CSV column names are `Pascal_Case` (`Asset_ID`, `Market_Price`, etc.).
- Do not read CSVs inline in `main.py` — add a `get_*` function in `ImportData.py`.

### Configuration split

| Source | Class | Contents |
|--------|-------|----------|
| `ALM.ini` | `Configuration` (plain class) | File paths, logging, trace, intermediate output |
| `Input/Parameters.csv` | `Settings` (`@dataclass`) | Run parameters; `end_date` computed in `__post_init__` |

- No backward compatibility for input or output files. When an `ALM.ini` key, a `Parameters.csv` row or a CSV column is added, renamed or removed, update every committed copy (the live, fixture and notebook sets) in the same change, instead of adding code that still reads the old form. Every `[INPUT]` key and every `Parameters.csv` row is required, and the report reads only the `Results.csv` columns that `main.py` writes now.

### Dates and time

- Modelling timeline: `set_dates_of_interest()` returns annual anniversaries of the modelling date (`modelling_date + relativedelta(years=k)`), so projection date `k` lines up with the projected curve for year `k` and the last date equals `Settings.end_date` — exactly `n_proj_years` dates. `main.py` raises if there are more dates than projected curve years. Do not step with fixed day counts: 365-day steps drift a day every leap year and overshoot the horizon.
- Year fractions: use `days / 365.25`, in the main loop and in DCF discounting.
- Payment schedules: `relativedelta(months=(12 // frequency))` from `issue_date`, skipping dates before `modelling_date`. A bond's schedule runs to its maturity date, not to the end of the modelling window.
- `Frequency` is an `IntEnum` (`MONTHLY=12`, `QUARTERLY=4`, etc.) stored as int in CSV.
- **Coupon rate is per payment, not annualised.** `coupon_rate` on `CorpBond` and `GovBond` (CSV `Coupon_Rate`) is the rate paid on each coupon date whatever the `Frequency`: `coupon_amount() = coupon_rate × notional`. A quarterly bond with `Coupon_Rate 0.02` pays 8% a year. For a bond quoted with annual coupon `c` paid `f` times a year, enter `c / f`. This is intended behaviour — do not divide by the frequency in the code.
- **Dividend yield is per payment too.** `EquityShare.dividend_yield` (CSV `Dividend_Yield`) is the yield paid on each dividend date: `dividend_amount(price) = price × dividend_yield`. A quarterly share with `Dividend_Yield 0.01` pays about 4% a year; for an annual yield `y` paid `f` times a year, enter `y / f`. Same rule: do not divide by the frequency in the code.

### Pricing and curves

- Curve setup once in `main.py`; `curves` is read-only in the loop.
- In the Smith-Wilson code (`sw_extrapolate` and friends), apply a diagonal matrix as an element-wise product (`p_ufr * (H @ (d * b))`), not by building it with `np.diag`/`np.identity`: same result, much faster on long maturity vectors.
- Pricing calls `retrieve_rates(proj_period, maturities_numpy, "Discount", spread)`; `price_bond_portfolio` and `bisection_spread` ask for `"Yield"` with spread `0.0` instead, so a stand-in curve in the tests must honour `type`, and a change to the discounting in `price_bond` has to be made in both of them too. The projected curve for year `k` has maturities measured from projection year `k`, so the two must match: `maturities_numpy` are year fractions from the **valuation date**, and `proj_period` is that date's projection year. In the main loop `proj_period` counts completed periods, so repricing at `current_date` passes `proj_period + 1`; the t0 calibration uses `0` and the modelling date.
- **Equity spreads:** `spread_country + spread_sector + spread_stress`.
- **Bond spreads:** z-spread calibrated once at t0 via bisection into `bd_zspread_df`, then read from the DataFrame during repricing (not from the bond's `zspread` field in the loop). This is the only spread in bond pricing: the country, sector and stress spreads, recovery rate and default probability on `CorpBond` are loaded but not used yet.

### Main-loop orchestration

- `main.py` is procedural and logging-heavy: each major step gets a `logger.info(...)` call.
- Loop logic lives in `MainLoop.py` as **module-level functions** that return updated state — callers must **reassign**:

  ```python
  cash, div_df, unique_div_dates = process_expired_cf(...)
  ```

- Use `portfolio_market_value()` for combined MV; do not add new inline `sum(...)` in `main.py` or `trade()`. For other Series totals in `MainLoop.py`, use `sum_series()`.
- Pass `portfolio_market_value()` and `trade()` one `Holdings(price, units)` per asset class, built in the call from the current tables (`[Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)]`). Do not keep such a list from before the loop: a step that returns a new table instead of changing the old one would leave the list pointing at the old table. `trade()` returns the units in the order given, so unpack them in that order: `(eq_units_df, bd_units_df, ix_units_df), bank_account = trade(...)`.
- The unit-linked policy steps (`capitalize_policies`, `apply_premiums`, `grow_guarantees`, `apply_admin_fees`) work on whole columns. Do not go back to one `.loc[policy_id, date]` write per policy: with tens of thousands of policies that was about half of a run's time

### Class and file naming

| Pattern | Example |
|---------|---------|
| `*Class.py` files | `EquityClasses.py`, `BondClasses.py` |
| Asset dataclass | `EquityShare`, `CorpBond`, `GovBond` |
| Portfolio wrapper | `EquitySharePortfolio`, `BondPortfolio` |
| Loop / orchestration | `MainLoop.py`, `main.py` |
| Import loaders | `get_equity_share`, `import_SWEiopa` |

### Function and method naming

**All functions and methods are `snake_case`.** The only exception is `import_SWEiopa`, named after Smith-Wilson and EIOPA; do not add others. The rule includes free functions, module-level helpers, and every method on every class (`Curves`, `BondPortfolio`, `EquitySharePortfolio`, `UnitLinkedPortfolio`, etc.). Classes and dataclasses stay `PascalCase` — it governs callables only, not type names.

| Rule | Example |
|------|---------|
| Functions/methods: `snake_case` | `calc_fwd_rates`, `is_empty`, `price_bond_portfolio` |
| Classes/dataclasses: `PascalCase` | `Curves`, `BondPortfolio`, `EquityShare` |
| `ImportData.py` loaders: `get_<noun>()`, noun fully lowercase/underscored — never the returned class's own casing | `get_cash()` (returns `Cash`), `get_equity_share()` (returns `EquityShare`), `get_liability()` (returns `Liability`) |
| Private/internal helpers: leading underscore optional but casing rule still applies | `calculate_expired_dates` |
| Test functions: `test_<function_or_behaviour>`, mirroring the snake_case name of what they test | `test_calc_fwd_rates`, `test_is_empty` |

Do not introduce PascalCase or camelCase for a new function or method, even to visually match an embedded class name (e.g. do not write `get_CorpBond` because the class is `CorpBond` — it is `get_corporate_bonds`/`get_corp_bond`). This was previously inconsistent (`Curves` methods were PascalCase, `IsEmpty()` was PascalCase, and `get_Cash`/`get_EquityShare`/`get_Liability` embedded the class name) and has been normalized across the codebase, call sites, and tests — keep new code consistent with this rule rather than with any lingering PascalCase.

### Type hints and arrays

- Pass **NumPy arrays** to curve/term-structure APIs. Convert pandas at the call site:

  ```python
  curves.set_observed_term_structure(
      maturity_vec=np.asarray(curve_country.index, dtype=np.float64),
      yield_vec=np.asarray(curve_country, dtype=np.float64),
  )
  ```

- Do not pass a bare pandas `Index` or `Series` to `pd.DataFrame(data=...)` inside curve methods — pandas treats them as column labels, not row data.
- Annotate arrays with their element type, such as `npt.NDArray[np.float64]` (`import numpy.typing as npt`), not a bare `np.ndarray`.
- Give empty lists and dicts a type when you create them: `date_frac: List[float] = []`.
- A warning-free run under Pylance's `strict` mode is the target. Prefer these forms, because the bundled pandas stubs flag the alternatives:

  | Instead of | Use |
  |------------|-----|
  | `series.to_numpy()`, `series.values` | `np.asarray(series, dtype=np.float64)` |
  | `df.loc[row, date]` as a value to read | `df[date].loc[row]`, with `row` declared with the index's type before a loop over it (`row: str` for an asset table) |
  | `index=some_dict.keys()` in `pd.DataFrame(...)` | `index=list(some_dict.keys())` |

- The same target covers `unit_tests/`: annotate fixtures and test parameters (`curves_1: Curves`, `tmp_path: Path`, `-> None`), and make a test stand-in subclass the class it replaces (`class FlatCurve(Curves)`) so it type-checks where the real one is expected.
- `retrieve_rates` and `bisection_alpha` return `... | None`: narrow the result (`assert rates is not None` in tests) before indexing it.
- When a validator checks the runtime type of an annotated field (an `asset_id` that callers may still pass as an `int`), read it with `cast(object, self.asset_id)` so the check is not flagged as redundant.
- Iterate a dict directly (`for key in d`, `d.items()`), take its first key with `next(iter(d))`, and use `enumerate` instead of a hand-kept counter; not `d.keys()`, `list(d.keys())[0]` or `row += 1`.
- Fixing a type warning must not change results. Do not swap `sum_series` for `Series.sum` or `np.sum`: the first skips NaN, and the second can change the last digits of a total. Compare `Output/Results.csv` in both liability modes after such a change.

### State mutation

- Update DataFrames in the loop; never mutate `EquityShare` / `CorpBond` / `GovBond` instances after CSV import.
- `process_expired_cf` / `process_expired_liab` return updated DataFrames and date lists — callers must reassign (`div_df`, `unique_div_dates`, etc.).
- Expired cash-flow columns must be dropped via assignment (`cash_flows = cash_flows.drop(...)`) to avoid double-counting.

### Docstrings and logging

- Every function: short description, then `Parameters` and `Returns` sections.
- Write each parameter as `name: type` under `Parameters`, with its description on the next line, as most modules do. `EquityClasses.py` and some functions in `MainLoop.py` and `UnitLinkedClasses.py` still write `:type name: type`; keep that form only when editing one of their docstrings.
- Many modules set up a module-level `logger` with `get_file_logger` (`logging_utils.py`), each with a dedicated log file in UTF-8 (e.g. `EquityClasses.log`, `BondClass.log`, `ALM.log`). The files go in the `Logs` folder of the working directory, created if missing; pass only a file name, not a path. The logger name must be inside the `osem` package: `__name__` in a package module, and `"osem.main"` in `main.py`, whose `__name__` is `"__main__"` when run with `-m`. Do not give a module logger a level of its own: it takes the `[LOGGING]` level through the `osem` package logger.

### Validation and immutability

- `CorpBond` is `@dataclass(frozen=True)` with range checks in `__post_init__`.
- `EquityShare` is a mutable `@dataclass` with checks in `__post_init__`. Unlike a bond or an index, a share can have 0 units or a price of 0, as four rows of the live file do. `check_inputs` logs a warning for units with a price of 0.
- `EquityShare`, `CorpBond`, `GovBond` and `TotalReturnIndex` call `check_sector(sector, asset_id, government)` in `__post_init__`: the sector must be a `Sector` member (a plain string such as `"Financials"` is rejected), `Sector.GOVERNMENT` for a `GovBond` and any other member for the rest. The `sector` field comes right after `nace` (after `issuer_country` on `GovBond`), so a positional call passes it third.
- `TotalReturnIndex` is `@dataclass(frozen=True)` too, with its checks in `__post_init__`. They are written as `not units > 0` rather than `units <= 0`, so that a missing value (NaN), for which every comparison is false, fails as well. `index_fee` must be at least 0 and below 1.
- New bond-like instruments should follow the stricter `CorpBond` pattern: a frozen dataclass that inherits from `FixedCouponBond`, declares the attributes listed on it as its own fields, and calls `self._validate_bond_terms()` at the start of `__post_init__`. `FixedCouponBond` holds the shared cash-flow, pricing and calibration methods. Keep it a plain class: as a dataclass it would put its fields first and change the positional field order of `CorpBond`, which the tests rely on. All bond instruments go into one `BondPortfolio`, keyed by `asset_id`. `GovBond` follows this pattern with the shared fields plus `issuer_country`, and no credit-risk fields: the sovereign's risk enters only through the calibrated z-spread.

### Testing

- **pytest** with `@pytest.fixture` for instruments, curves, portfolios.
- Tests named `test_<behaviour>`; fixtures build objects inline with realistic dates and `Frequency` enums.
- Update `unit_tests/` when changing public behaviour.
- GitHub Actions (`.github/workflows/tests.yml`) runs `pytest` from the repository root on every push to `main` and every pull request: on Ubuntu with Python 3.10 and 3.13, and on Windows with Python 3.13, with the newest packages that `pyproject.toml` allows, and on Ubuntu with Python 3.12 with the versions of `requirements.txt`. Keep the code working at both ends of the Python and pandas ranges in `pyproject.toml`, and keep paths free of Windows-only separators and file-name case mismatches, which pass on Windows but fail on Linux.
- The tests never call Anthropic, so they need no account and no network. They use the real `anthropic` package with a stand-in for its server (`httpx2.MockTransport`), and are skipped where the package is not installed. A test of anything else around the manager must not need the package.
- `pytest` does not run the notebooks. When changing what a public function returns, also search `notebooks/` for its callers.
- Tests read the small fixture in `unit_tests/fixed_settings` (its `ALM.ini` and `Input` folder), never the project's `Input/` folder, so they do not change when the live inputs are retuned. The end-to-end runs in `test_Report.py` copy it into a temporary folder and take a few seconds each. Its 5 policies hold 720,000 and its assets about 816,000, so a unit-linked run lasts the 10 test years; keep them in that balance when editing either. Its `Index_Portfolio.csv` holds the 15 dummy indices at 10 units each, 22,310 in all. When `main.py` started loading indices, that amount was taken off the fixture cash, and so were the 30,000 of the three shares later added in sectors the others lacked (Financials, Health Care and Technology, 100 units at 100 each), so the assets stayed the same and the cash is now 647,690. The notebook cash in `notebooks/data/Input` paid for the same (now 47,690).
- A change to the live `Input/` files does not reach the notebooks or the tests. A change to an input format, such as a new column, does: make it in `notebooks/data/Input` and `unit_tests/fixed_settings/Input` too, then rerun `make_results.py` and the notebooks.

### Keeping every run

- `main` calls the model inside `with record_run(...) as run:`, after `check_inputs`, so a run with a wrong input leaves no folder. The model writes to `run.output_path`, never to `conf.output_path`. When the run ends, also with an error, `record_run` copies the results to `output_path`.
- `Output/` always holds one run: `_update_output` first removes every file in `RESULT_FILES` there and in `Scenarios/`, and nothing else, so a file of the user stays. Add a new result file to `RESULT_FILES`. A run that stops before its first `Results.csv` changes nothing in `Output/`. If a file there is locked, as by Excel on Windows, the run is still kept, and an error says where.
- `list_input_files` lists what `check_inputs` reads, for the same `liability_mode` and `manager_mode`. A new input file goes into both. `test_a_run_can_be_repeated_from_a_copy_of_its_folder` fails if one is missing.
- An input file in the working folder keeps its place in the run folder, so `osem` can run from a copy of it. A file outside goes to `Outside/`, and the log says that the paths have to be changed first.
- Git is only read, and OSEM must work without it. Only changes in the `osem` package count as uncommitted changes, because the inputs are copied anyway. The checksum of the code ignores the line endings, so it is the same on Windows and Linux.

### Run report

- `ReportClass.py` only reads `Results.csv`, `Allocation_Bands.csv`, `Manager_Decisions.csv`, `Scenario.csv`, `Run.csv` and `UL_Policy_History.csv` (or its zipped copy in the folder of a run), so a report can be rebuilt without running the model. Do not add model logic to it, or pass it live DataFrames from the main loop.
- A value the report needs goes into `summary_df` first. Add new columns at the end, so existing columns keep their order.
- For a run with a scenario, a line below the title names it and its years, from `Scenario.csv` (`Scenario.description`). The next line names the run, the version and the commit, from `Run.csv` (`describe_run`), and the comparison page has it too. The name of the user is only in `run_info.json`, because `Output/` is committed.
- The comparison page (`ComparisonClass.py`, `comparison_template.html`) follows the same rules: it only reads saved files, and it is one offline file. Its charts draw the normal run and the first 8 scenarios, one colour each in a fixed order that passes the dataviz palette validator, and its tables have every scenario. The shortfall and the guarantees paid are each left out if they are 0 in every run. The first table has the deaths, the lapses and the guarantees paid of the whole run, and the charts those of each year. The guarantees paid are the two guarantee columns of `Results.csv` added up, with the opposite sign. The company account on this page is always `Company account after guarantee shortfall`.
- `reconcile_results` checks that the displayed numbers add up. A failure logs a warning and shows a banner in the report; it does not stop the run. Add a check when adding a new balance.
- The report shows bonds as corporate (`Corporate bond market value`) and government (`Government bond market value`), and checks that the two add up to `Bond market value`. Indices are one more series (`Index market value`), and the report checks that equities, bonds and indices add up to `End market value`. In the assets chart, government bonds sit at the bottom of the stack because their yellow is too close to the corporate orange to sit next to it, and the violet indices sit between corporate bonds and cash because next to the blue equities they fail the validator's colour-blind check (run the dataviz palette validator before reordering or recolouring the series).
- Every asset is in exactly one sector, so the report checks that the `Sector market value: …` columns add up to `End market value`, and that `Sector market value: Government` equals `Government bond market value` (only a `GovBond` can be in `Government`). It shows each sector's weight in `End market value` (cash excluded) at the first and the last date in a table, largest at the end first, leaving out sectors that hold nothing on both dates. It is a table rather than a chart, as 14 series are too many to tell apart by colour.
- When the run has bands, the report shows a table of them: each band's limits, its group's weight at the start and the end, its lowest and highest weight after the start, and the years it was still breached after rebalancing, with a red banner naming any breached band, and the market value sold to rebalance. It finds the breaches from the weights in `Results.csv` and the saved bands, with the model's `BAND_TOLERANCE`, and checks that their number on each date equals `Allocation bands breached`. The modelling date is not listed as a breach, as it is not rebalanced. A breach is a fact about the portfolio, not a broken balance, so it does not fail a reconciliation check
- Below the market value sold to rebalance, the report shows how much of it went into newly issued corporate and government bonds over the run, leaving out a type that was not bought. It adds up the two purchase columns of `Results.csv` and does not read `New_Bonds.csv`. It also checks that new bonds never cost more than `Band rebalancing sales`, which pays for them. The scale of that check is `End market value`, because the two amounts agree up to the rounding of the portfolio's value and the sales can be small
- When a manager decided, the report shows a table of the decisions above the one of the bands: for each year the weight used for each asset class, with the weight asked for below it where the two differ, and the reason. A red banner names the years in which the portfolio could not be brought to the mix, but only back inside the bands, which the report finds from the weights in `Results.csv`. The market value sold and the amounts spent on new bonds are then shown there instead of with the bands. A reason is free text, so the page escapes it (`escapeHtml`)
- In `cashflow` mode the report shows the two amounts of new business as `New premiums` and `New payments` in the asset movements (a label there has 112px, so it must be short), and adds the payments to the total paid out. The dashed line shows only the remaining payments of `Input/Liability_Cashflow.csv`, as its label says.
- In `unit_linked` mode the report draws a lane for at most `POLICY_LANES` (50) policies, the largest at the modelling date, and says how many there were in all at that date and how many were sold during the run, which have no lanes; only the drawn policies' paths go into the page. It shows the initial premiums of new policies as `New business` in the asset movements, and as part of the net premiums in the reserve movements, because `Results.csv` has one entry fee column for yearly and initial premiums. It checks that new policies, deaths and lapses add up to the change in `UL policies in force`. The guarantees count in the total paid to policyholders and in the amount shown for a policy's exit, but not in the asset or reserve movements, as the fund does not pay them. Three checks cover them: fees less guarantees explain every change of `Company account`, and the `Guarantee_Paid` of all policies adds up to the two guarantee columns. A third confirms `Company account after guarantee shortfall`. A table shows the guarantees by year: their value, the shortfall, what was paid on death and on lapse, and the company account before and after the shortfall. It is hidden if the guaranteed value is 0 on every date. It is a table because the amounts differ too much in size for one chart. The reconciliation still uses every policy, from `UL_Policy_History.csv`. The year slider redraws on every tick, so keep that work small: never spread a whole data array into one call such as `Math.max(...values)`, which also fails outright beyond about 125,000 values.
- The report must stay a single file that opens offline: no external scripts, stylesheets or fonts. To upgrade Chart.js, replace `src/osem/chart.umd.js` and keep its licence header.

### Versions and releases

- The version is `__version__` in `src/osem/__init__.py` and nowhere else. An editable install keeps showing the old number in `pip list` until it is installed again, so the code reads `osem.__version__`.
- Raise the middle number (`0.2.0` to `0.3.0`) when the results or the input or output files change, and the last one (`0.2.1`) for anything else. `1.0.0` is for the first version that an insurer can rely on.
- Every change that a user can notice gets a line in `CHANGELOG.md` in the same commit, under `## Unreleased` until the release. It says whether the results move, and what to change in the input files.
- `requirements.txt` holds the exact versions of every package, for all supported versions of Python and for Windows and Linux. Do not edit it by hand. After a change of the packages in `pyproject.toml`, or to upgrade them all (`--upgrade`), write it again with [uv](https://docs.astral.sh/uv/) and compare `Output/Results.csv` before and after: `uv pip compile pyproject.toml --universal --python-version 3.10 --extra dev --no-annotate -o requirements.txt`
- **To release:** set the version and the heading in `CHANGELOG.md`, commit, run the model, commit `Output/`, push, wait for the tests on GitHub, then tag that commit (`v0.2.0`), push the tag and create the GitHub Release from it. A published tag is never moved: a mistake gets a new version.

### Checklist for new code

1. Dataclass + portfolio wrapper for a new asset type, with a `sector: Sector` field and a `sectors()` method on the wrapper.
2. `get_*` loader in `ImportData.py`.
3. `Dict[str, Dict[date, float]]` cash flows → matrix via `create_cashflow_dataframe` (none for an asset that pays no cash flows, such as `TotalReturnIndex`).
4. Simulation state in DataFrames (rows = `asset_id`, columns = dates).
5. Loop steps as `MainLoop.py` functions returning updated tuples.
6. NumPy arrays into `Curves` APIs.
7. `logger.info(...)` for major steps in `main.py`.
8. pytest coverage for the new public API.
9. Prefer minimal, focused diffs; do not commit secrets or machine-specific paths.

## Inputs and outputs

| Item | Source |
|------|--------|
| Configuration | `ALM.ini` → `Configuration` |
| Run parameters | `Input/Parameters.csv` → `Settings` |
| Portfolios | `Input/Cash_Portfolio.csv`, `Input/Equity_Portfolio.csv` (illustrative positions: the cash has the id `XEUR00000014`, and the equities have dummy ids `XXEQ…` except for two with real ISINs; each equity's `Sector` follows its NACE code). The last 10 equities are one position of 1,000,000 in each sector the others lacked, paid for out of cash (now 30,000,000) |
| Corporate bonds | `Input/Corporate_Bond_Portfolio.csv`: 201 real euro fixed-coupon bullet bonds from the iShares Core € Corp Bond UCITS ETF holdings of 30 Oct 2026. They were picked from the bonds issued by 29 April 2023, keeping the fund's sector mix with at most two bonds per issuer. Market prices are set on the t0 curve, the EIOPA EUR curve of 30 Sep 2026 in `Curves_no_VA.csv`, at each bond's z-spread observed on 30 Oct 2026 against that curve, so the calibration recovers those spreads (−39 bp to +164 bp); the market value is 31,706,535. The prices belong to that curve and to the modelling date (30 Sep 2026, the date of the curve): after changing either, reprice the bonds at their observed spreads, or the calibration returns different ones. `Z_Spread` is only a placeholder that the t0 calibration replaces, one value for each of 16 groups of issuers, which are finer than `Sector` (banks and insurers have their own, for example). `Default_Probability` is the risk-neutral rate z / (1 − `Recovery_Rate`), floored at 0 (it is 0 for the seven bonds with a negative spread), and `Issue_Date` is the start of the first coupon period. `Asset_ID` is the bond's ISIN. `Sector` follows the NACE code, except for Dassault Systèmes, filed under aircraft manufacturing (C30.3) but set to Technology. `Issuer` is for reference; the loader does not read it |
| Government bonds | `Input/Government_Bond_Portfolio.csv`: 376 real euro fixed-coupon bullet bonds of 17 euro-area governments, from the ECB list of eligible marketable assets of 3 Nov 2026. The file holds every nominal bond of those governments issued by 29 April 2023 and still outstanding. OpenFIGI tickers were used to leave out strips, inflation-linked, retail and EMTN issues, Greek PSI bonds and Portuguese perpetuals, as well as Malta and the domestic Croatian, Bulgarian, Lithuanian and Latvian lines, whose coupon frequency those sources do not give. Italian BTPs pay twice a year, so their `Coupon_Rate` is half the annual coupon; the others pay once a year. `Issue_Date` is the last coupon date on or before the first issue, so the coupon schedule lands on the maturity date. `Z_Spread` is 0 and `Market_Price` is the price on the t0 curve at a zero z-spread, so the calibration recovers spreads of 0. Each bond has the same market value, about 280,284, so 105.4 million in total. `Asset_ID` is the bond's ISIN. `Sector` is `Government` on every row |
| Allocation bands | `Input/Allocation_Bands.csv` (`allocation_bands` in `ALM.ini`; columns `Group_Type` (`Asset_Class` or `Sector`), `Group`, `Min_Weight`, `Max_Weight`). The live file sets equities 5% to 25%, corporate bonds 10% to 30%, government bonds 40% to 75%, indices 0% to 10%, and every sector but Government at most 15%. The last corporate bond matures in 2042, so from 2042 the corporate bond minimum is met only because newly issued bonds are bought; with a header-only `New_Corporate_Bonds.csv` the report flags it in every year from 2042. The fixture and notebook files hold only the header, so the tests and notebooks run without bands unless a test writes its own |
| Newly issued bonds | `Input/New_Corporate_Bonds.csv` (`new_corporate_bonds` in `ALM.ini`; columns `Asset_Type` (always `Corporate_Bond`), `Sector`, `Term_Years`, `Frequency`) and `Input/New_Government_Bonds.csv` (`new_government_bonds`; columns `Asset_Type` (always `Government_Bond`), `Issuer_Country`, `Term_Years`, `Frequency`). `Term_Years` is the whole number of years from issue to maturity, and `Frequency` the number of coupons a year. The live files set 10 years for each of the 12 sectors with corporate bonds at the modelling date and 15 years for government bonds, all with annual coupons. `Issuer_Country` is a label, `Generic` in the live file. The fixture and notebook files hold only the header |
| Manager who is an LLM | `Input/Manager.csv` (`manager_settings` in `ALM.ini`; one row with the columns `Model`, the name of a Claude model, `Past_Years`, how many earlier years of returns it sees, and `Past_Decisions`, how many of its own last decisions) and `Input/Manager_Character.txt` (`manager_character`; free text that says who the manager is). Read only when `manager_mode` is `llm` |
| Manager's decisions | `Input/Manager_Decisions.csv` (`manager_decisions` in `ALM.ini`; columns `Date`, one for the weight of each asset class (`Equity`, `Corporate_Bond`, `Government_Bond`, `Total_Return_Index`; 0.25 means 25%) and `Reason`, which can be empty). Read only when `manager_mode` is `replay`. The live file holds 29 invented decisions to try the replay with, for every 30 September from 2027 to 2055, so a replay of it needs `n_proj_years` 30. The one of 2032 asks for 35% equities, more than the band allows, to show what the check of the weights does. The fixture and notebook files hold only the header |
| Scenarios | `Input/Scenarios.csv` (`scenarios` in `ALM.ini`; columns `Scenario`, a name, `Date`, the projection date on which the year ends, `Equity` and `Total_Return_Index`, the change of the price in that year: -0.3 means −30%, `Interest_Rate` and `Corporate_Spread`, the change of the yields and of the corporate z-spreads from that date on: 0.01 means one percentage point, `Lapse_Stress`, the same for the yearly lapse rate from the year that ends on that date on, and `Mortality_Stress`, the change of every death rate from that year on: 0.15 means 15% more deaths. An empty cell changes nothing). A price change is above -1 and at most 1. The others are within `LASTING_LIMITS`: from -0.2 to 0.2 for the yields and the spreads, from -1 to 1 for the lapses and from -1 to 5 for the deaths, which catches a number typed in percent. Because these changes stay, they must also add up to a total within the same limits in every year of the run: below a yield of -100%, a bond would have no price. The lapse rate itself must stay from 0 to 1. A scenario has at most one row for a date. The live file holds five examples, `crash`, `crash and recovery`, `low rates`, `crash and lapses` and `more deaths`: which years are bad is an assumption of the user. The fixture and notebook files hold only the header |
| Total return indices | `Input/Index_Portfolio.csv` (`indices` in `ALM.ini`): 15 illustrative indices, one for each NACE section from A to N and Q, with dummy ids `XXIX…`, each worth about 400,000 at the modelling date (6.0 million in all), with total return rates of 4% to 8% a year. `Index_Fee` is each index's own annual fee as a share of the position's value, 0.25% to 0.6%. `Market_Price` is the index level at the modelling date. `Sector` follows the index's NACE section and name, such as Industrials for manufacturing (C). `Index_Name` is for reference; the loader does not read it |
| EIOPA curves | `Input/Param_no_VA.csv`, `Input/Curves_no_VA.csv` (paths in `Settings`) |
| Sector spreads | `Input/Sector_Spread.csv` (configured in `ALM.ini`; not yet used in main loop) |
| Liabilities | `Input/Liability_Cashflow.csv` (`cashflow` mode): 306 illustrative payments, about one a month from February 2027 to December 2052, up to 2 million each and 296.4 million in all. An amount cannot be negative. The original payments were multiplied by 20,000, so that a `cashflow` run pays out about as much as a `unit_linked` run pays for deaths and lapses (301.9 million over 30 years, or 314.4 million with the live new business). At the modelling date they are worth about 189 million on the risk-free curve, and the unit-linked policies 184.1 million |
| Cashflow new business | `Input/Cashflow_New_Business.csv` (`cashflow_new_business` in `ALM.ini`; columns `Premium` (received) and `Payment` (paid out), both 0 or more). It has at most one row, and its two amounts are booked on every projection date of a `cashflow` run. The live file holds two zeros; the fixture and notebook files hold only the header, which does the same |
| Unit-linked policies / fund | `Input/Unit_Linked_Policies.csv`, `Input/Unit_Linked_Fund.csv` (`unit_linked` mode). `Guaranteed_Rate` in the fund file is the yearly growth of the guaranteed values, from 0 to 1 (0.02 means 2%); the live file has 0.02, the notebook file 0. `Guarantee_On_Death` and `Guarantee_On_Lapse` are 1 if the insurer pays the guarantee on that event and 0 if not; both are 1. In the live policy file every fifth policy is guaranteed (rows 2, 7, 12 and so on, 7,141 in all), so that the example scenarios with a crash show guarantees being paid. Their `GV` is equal to their `MV`, except for policy 10022286, with a `GV` of 200,000 and an `MV` of 250,000. A policy with a `GV` above 0 and `Is_Guaranteed` 0 stops the run |
| Unit-linked new business | `Input/Unit_Linked_New_Business.csv` (`unit_linked_new_business` in `ALM.ini`; columns `Age` (whole years on joining), `Is_Female`, `Is_Guaranteed` (0 or 1), `Premium` (yearly, the first one paid a year after joining) and `MV` (the opening value, which the customer pays for with an initial premium of MV / (1 − entry fee))). Each row is one policy, and the same set is sold on every projection date. The live file holds 100 invented policies worth 497,500 in all, none of them guaranteed; the fixture and notebook files hold only the header, which sells none |
| Mortality | `Input/mortality.csv` (used in `unit_linked` mode via `Society`) |
| Output | `Output/Results.csv` (`summary_df`). The files in `Output/` are committed, with the results of a run on the live inputs |
| Kept runs | `Output/Runs/<start time>/` (`runs_path` in `ALM.ini`; not committed): `run_info.json`, `run.log`, copies of `ALM.ini` and the input files, the results in `Output/` with the policy history zipped, and `code.zip` if the code is not committed |
| Run of the results | `Output/Run.csv` (one row: `Run`, the name of its folder, `Started`, `OSEM_Version`, `Commit`, `Uncommitted_Changes`, 0 or 1, and `Code_Checksum`; the commit and the changes are empty if Git could not be asked) |
| Policy history | `Output/UL_Policy_History.csv` (`unit_linked` mode; one row per policy per date while in force, and one for its exit). `Amount_Paid` is everything the customer received, and `Guarantee_Paid` the part of it that the insurer paid |
| Saved bands | `Output/Allocation_Bands.csv` (the bands the run used, for the report) |
| Manager's decisions of the run | `Output/Manager_Decisions.csv` (one row per decision, with the columns of the input file and, before `Reason`, the weight that was used for each asset class, such as `Equity_Used`). Only the header if no manager decided. Its dates are written as in the input files, so a copy in `Input/`, followed with `replay`, gives the same run again. It starts with a byte order mark, so that Excel shows accents in the reasons correctly |
| Scenario of the run | `Output/Scenario.csv` (its rows, with the columns of the input file; only the header for a normal run) |
| Comparison of the scenarios | With `scenario` `all`: `Output/Scenario_Comparison.csv` (one row per run and date, with the total assets, the main columns of `Results.csv` with their names and signs (`COMPARED_COLUMNS`), and `Assets exhausted`, 1 on the date on which they ran out; the normal run is called `none`), `Output/Scenario_Comparison.html` and `Output/Scenarios/<name>/` (every output file of that scenario; not committed). The next run removes them from `Output/` |
| Run report | `Output/Report.html` (single offline page built from the files above) |
| Newly issued bonds bought | `Output/New_Bonds.csv` (one row per newly issued bond, in the order they were bought: `Asset_ID`, `Asset_Type`, `Sector`, `Issue_Date`, `Maturity_Date`, `Coupon_Rate` (per coupon, as in the bond input files), `Z_Spread`, `Frequency`, and the `Units`, `Market_Price` and `Amount` (units × price) on the issue date). Only the header if none were bought. For every date and type of bond the amounts add up to the purchase column in `Results.csv` |
| Notebook inputs | `notebooks/data/notebooks.ini`, `notebooks/data/Input/` (small, fixed input set the notebooks read instead of `Input/`) and `notebooks/data/Output/Results.csv` (a `cashflow` run on it); see `notebooks/README.md` |
| Logs | `Logs/ALM.log` (`main.py`, `ReportClass.py`), `Logs/EquityClasses.log`, `Logs/BondClass.log`, `Logs/IndexClasses.log`, `Logs/Manager.log` (`LLMManagerClass.py`: the instructions, every summary and every answer, at the level `INFO`). `run.log` in the folder of a run has the lines of all of them from `INFO` up, for that run alone. They are appended to on every run, and only `Logs/.gitkeep` is committed |

`summary_df` columns written per modelling date:

| Column | Meaning |
|--------|---------|
| `Start cash` / `End cash` | Bank account at period start/end |
| `Start market value` / `After growth market value` / `End market value` | Portfolio MV before flows, after growth, after trading |
| `Portfolio return` | Total return: (after-growth MV + dividends + coupons + bond notionals received in the period) / previous end MV − 1, via `portfolio_total_return` |
| `Dividend cash flow` / `Coupon cash flow` / `Notional cash flow` | Expired asset cash flows credited to bank account; coupons and notionals include corporate and government bonds. There is no terminal cash flow column: equities are not sold at the end of the run, they stay in market value |
| `Liability cash flow` | Expired liability outflow (cashflow mode; stored as negative of cash debited) |
| `UL gross premium cash flow` / `UL entry fee cash flow` / `UL admin fee cash flow` | Unit-linked yearly premiums and fees (UL mode). The entry fees include those on the initial premiums of new policies, which have their own premium column below |
| `UL mortality cash flow` / `UL lapse cash flow` | Liquidation outflows, the MV that the fund pays (negative; UL mode) |
| `UL reserve` / `Company account` | Active policy MV sum; fees paid out of the fund to the insurer so far, less the guarantees it paid; can be below 0, not invested and not part of `End cash` or `End market value` |
| `UL policies in force` / `UL deaths` / `UL lapses` | Policy counts (UL mode) |
| `Equity market value` / `Bond market value` | End-of-period MV by asset class; with `Index market value` they add up to `End market value`. `Bond market value` covers corporate and government bonds together |
| `Cash before trade` | Bank account just before `trade()`; negative means assets are sold, positive means they are bought (except on the last date, when a surplus stays as `End cash`) |
| `Remaining liability payments` | Undiscounted liability flows not yet expired (cashflow mode), without the payments of new business |
| `UL return credited` | Portfolio return credited to policy accounts (UL mode) |
| `Government bond market value` | End-of-period MV of the government bonds, which is part of `Bond market value` |
| `Corporate bond market value` | End-of-period MV of the corporate bonds; with `Government bond market value` it adds up to `Bond market value` |
| `Index market value` | End-of-period MV of the total return indices (units × index level); with `Equity market value` and `Bond market value` it adds up to `End market value` |
| `Sector market value: Basic Materials` … `Sector market value: Utilities` | End-of-period MV of each sector: 14 columns, one per `Sector` member in reporting order (named by `sector_column`), written also for a sector with no position. They add up to `End market value`, and `Sector market value: Government` equals `Government bond market value` |
| `Band rebalancing sales` | Market value sold by `rebalance_to_bands` (the same amount was bought, partly as newly issued bonds); empty at the modelling date, which is not rebalanced, and 0 when no band was breached. With a manager, it is what was sold to get to the mix |
| `Allocation bands breached` | Number of strategic bands whose group was still outside its band at the end of the period, after rebalancing; at the modelling date, the number the initial portfolio breaches |
| `New corporate bond purchases` / `New government bond purchases` | Amount spent on newly issued corporate and government bonds, paid for out of `Band rebalancing sales`; empty at the modelling date and 0 when none were bought |
| `UL new business premium cash flow` | Initial premiums of the policies sold on this date, before the entry fee (UL mode); empty at the modelling date, when none are sold, and 0 when the new business file has no rows |
| `UL new policies` | Number of policies sold on this date (UL mode); empty at the modelling date |
| `UL new business reserve` | The part of `UL reserve` that belongs to the policies sold during the run (UL mode) |
| `New business premium cash flow` / `New business payment cash flow` | The premium received for new business (positive) and the payment made for it (negative), the same on every projection date (cashflow mode); empty at the modelling date |
| `UL guaranteed value` | Sum of the `GV` of the policies in force, including those sold during the run (UL mode) |
| `UL guarantee shortfall` | Sum of `GV` − `MV` over the policies whose `GV` is above their `MV`: what the guarantees would cost if every customer claimed on that date (UL mode). It is not a cash flow |
| `UL mortality guarantee cash flow` / `UL lapse guarantee cash flow` | What the insurer paid from `Company account` because the `GV` of a customer who died or lapsed was above the `MV` (0 or negative; UL mode); empty at the modelling date |
| `Company account after guarantee shortfall` | `Company account` − `UL guarantee shortfall` (UL mode) |

## Deeper documentation

Do not duplicate full methodology here. Refer to:

- `Documentation/Unit_Linked_Methodology.md` / `Documentation/Unit_Linked_Methodology.html` — unit-linked MVP
- `Documentation/OSEM_Documentation_draft.ipynb` — draft of the methodology of the whole model; `OSEM_Documentation_draft.pdf` has the same content
- `notebooks/prototypes/` — maintained topic-specific deep dives and their rendered PDFs
- `notebooks/examples/` — maintained example-output notebooks and their rendered PDFs

## Maintenance

When architecture, conventions, or planned features change, update this file in the same PR as the code change.
