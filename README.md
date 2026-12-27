<div align="center">
  <a href="https://github.com/open-source-modelling" target="_blank">
    <picture>
      <img src="images/OSM_logo.jpeg" width=280 alt="Logo"/>
    </picture>
  </a>
</div>

<h1 align="center" style="border-bottom: none">
  <b>
    🐍 Open-Source Economic Model (OSEM) 🐍
  </b>
</h1>

<p align="center">
  <a href="https://github.com/open-source-modelling/Open_Source_Economic_Model/actions/workflows/tests.yml"><img src="https://github.com/open-source-modelling/Open_Source_Economic_Model/actions/workflows/tests.yml/badge.svg" alt="Tests"/></a>
</p>

OSEM is an open-source asset-liability model in Python for life insurers and pension funds. These companies collect premiums today and promise payments decades ahead, so they must manage their investments to honour those promises. OSEM uses agent-based modelling concepts to project, year by year:

- the value and performance of the investments
- the liabilities
- the effect of different trading strategies on the balance sheet

The project is still in development.

## Getting started

You need Python 3.10 or later. From the repository root:

```bash
pip install -e . -c requirements.txt
python -m osem.main   # or just: osem
```

`-c requirements.txt` installs the exact package versions that this version of OSEM was tested with, so two installations match. To install one numbered version, download it from the [releases](https://github.com/open-source-modelling/Open_Source_Economic_Model/releases). [CHANGELOG.md](CHANGELOG.md) says what changed in each version, and whether the results move.

The example runs the model six times, once without a scenario and once for each of its five [scenarios](#try-bad-market-years). This takes a few minutes. Then open these files in a browser:

- `Output/Report.html`: the results of the run without a scenario
- `Output/Scenario_Comparison.html`: a comparison of all six runs

The example in `Input/` is a fictional life insurer whose assets start at 107% of its liabilities:

| | What it holds | Value |
| --- | --- | --- |
| **Assets** | 376 government bonds, 201 corporate bonds, 417 equities, 15 total return indices and 30m in cash | about 197m |
| **Liabilities** | 35,703 unit-linked policies, one in five with a guarantee that grows by 2% a year | about 184m |
| **New business** | 100 new policies a year | about 0.5m a year |

## Settings

`Input/Parameters.csv` sets how the model runs. The main settings are:

| Setting | Value | Meaning |
| --- | --- | --- |
| `n_proj_years` | a number | Years to project |
| `liability_mode` | `unit_linked` | The liabilities are the unit-linked policies |
| | `cashflow` | The liabilities are the 306 payments in `Liability_Cashflow.csv`, about 296m in total |
| `manager_mode` | `rule` | No investment manager, only the allocation bands count |
| | `llm` | A large language model picks the asset mix, see [below](#let-a-language-model-play-the-manager) |
| | `replay` | The model follows the decisions in `Manager_Decisions.csv`. The ones in the example file are invented and need `n_proj_years` to be 30 |
| `scenario` | `none` | Every year is a normal one |
| | a name | The bad or good years of this scenario happen, see [below](#try-bad-market-years) |
| | `all` | Runs the model without a scenario and with each one in the file, and compares them |

After you replace the interest rate curves in `Curves_no_VA.csv` and `Param_no_VA.csv`, set both `EIOPA_curves_date` and `Modelling_Date` to the date of the new curves. The run stops if the two differ.

These files in `Input/` steer the markets, the trading and the new business:

| File | Contents |
| --- | --- |
| `Scenarios.csv` | Bad or good years for equities, indices, interest rates and corporate bond spreads, and years with more or fewer lapses and deaths, by scenario |
| `Allocation_Bands.csv` | Minimum and maximum weight of an asset class or sector, as a share of the invested assets |
| `New_Corporate_Bonds.csv`, `New_Government_Bonds.csv` | Term and coupons a year of the newly issued bonds that the model can buy |
| `Unit_Linked_Fund.csv` | Fees, lapse rate, premium growth and guaranteed rate of the unit-linked policies, and whether the insurer pays the guarantee on death and on lapse |
| `Unit_Linked_New_Business.csv` | Policies sold every year in `unit_linked` mode, and which of them have a guarantee |
| `Cashflow_New_Business.csv` | Premium and payment for new business every year in `cashflow` mode, both 0 for now |

A file with only its header row switches that feature off. [AGENTS.md](AGENTS.md#inputs-and-outputs) describes every input file.

### Wrong inputs

Before it calculates anything, the model checks every input file that the run uses. If something is wrong, such as an empty cell, a negative number of shares or a customer born after the modelling date, the run stops and says where:

```
Row 1 of Input/Equity_Portfolio.csv (Asset_ID XXEQ00011250): Units must be 0 or more, not -23.0
```

Row 1 is the first row below the header, so it is row 2 in Excel. The model stops at the first mistake it finds. It cannot recognise a value that is wrong but possible.

### How the model trades

Every year the model:

1. Invests spare cash, or sells assets to cover a shortfall. On the last date, spare cash stays in the bank account.
2. Asks the investment manager, if there is one, for a mix of asset classes (every year but the last). If the mix is outside the bands, the model uses the closest one inside them.
3. Trades to that mix. Without a manager, it trades as little as it can to bring every weight back inside its band.

When it needs more bonds to get there, the model buys bonds issued on that date, with the average credit spread of the starting bonds of the same sector.

## Results

`Output/` has the results of the latest run:

| File | Contents |
| --- | --- |
| `Report.html` | Charts and tables of the whole run, in a single file that works offline |
| `Results.csv` | Cash flows and market values at every date, also by sector |
| `New_Bonds.csv` | Newly issued bonds that were bought |
| `Allocation_Bands.csv` | Allocation bands that were used |
| `Manager_Decisions.csv` | The mix that the manager asked for, the mix that was used, and why |
| `Scenario.csv` | The years of the scenario that was used |
| `UL_Policy_History.csv` | Path of every policy (`unit_linked` mode only) |
| `Run.csv` | Which run and which version of the code gave these results, also shown at the top of the report |

To rebuild the report from the csv files without running the model again:

```bash
python -c "from osem.ReportClass import create_report; create_report('Output')"
```

### Every run is kept

Each run also gets a folder of its own, named after its start time, which the next run does not touch:

| In `Output/Runs/2026-12-27_210145/` | Contents |
| --- | --- |
| `run_info.json` | OSEM version, Git commit, Python and package versions, start and end time, the user, a checksum of every input file, and how the run ended |
| `ALM.ini`, `Input/` | Copies of the settings and of every input file that the run used |
| `Output/` | All results, with the policy history zipped |
| `run.log` | The log of the run |
| `code.zip` | A copy of the code, only if the commit does not say it all: the code had uncommitted changes, or Git could not be found |

- **To repeat a run**, copy its folder to another place, install the same version of OSEM and of the packages, and run `osem` in the copy. For a run with `manager_mode` `llm`, first [replay its decisions](#let-a-language-model-play-the-manager).
- **To keep the runs somewhere else**, change `runs_path` in `ALM.ini`. The runs hold copies of your inputs, so with real customer data choose a protected folder that is not synced to a cloud. Git ignores `Output/Runs/`, but not another folder in the repository.
- **To save space**, delete the folders of runs that you no longer need. OSEM never deletes them. The example takes about 5 MB, or 21 MB with `scenario` `all`.

## Try bad market years

Without a scenario, equities and indices grow at the same rate every year, and interest rates follow the forward rates of the starting curve. A scenario is a what-if story with bad (or good) years in it, for example for your own risk and solvency assessment (ORSA). Write it in `Input/Scenarios.csv`, one row for each year that is not normal:

```
Scenario,Date,Equity,Total_Return_Index,Interest_Rate,Corporate_Spread,Lapse_Stress,Mortality_Stress
crash,30/09/2031,-0.3,-0.3,,,,
crash and recovery,30/09/2031,-0.3,-0.3,,0.02,,
crash and recovery,30/09/2032,0.15,0.15,,-0.02,,
low rates,30/09/2027,,,-0.01,,,
crash and lapses,30/09/2031,-0.3,-0.3,,,0.36,
crash and lapses,30/09/2032,,,,,-0.36,
more deaths,30/09/2027,,,,,,0.15
```

Then set `scenario` in `Input/Parameters.csv` to a name from the file, such as `crash`, and run the model as usual. The report names the scenario and its years.

- **Date:** the projection date on which the year ends. With a modelling date of 30/09/2026, these are 30/09/2027, 30/09/2028 and so on.
- **Equities and indices:** -0.3 means that the price falls by 30% in that year, instead of its usual growth. Afterwards it grows at its usual rate again, from the lower level. The dividends follow the price of the share.
- **Interest rates and corporate spreads:** 0.01 means one percentage point more. The change stays until the end of the run, unless a later row changes it back, so write it only once. Interest rates change by the same amount for every maturity. The spread changes for all corporate bonds, also for those issued later. Government bond spreads stay the same.
- **Lapses (`Lapse_Stress`):** this is added to the `Lapse_Rate` in `Unit_Linked_Fund.csv`. With the 4% there, 0.36 means that 40% of the customers leave in that year. The change stays until a later row changes it back, so a single bad year needs two rows, as in `crash and lapses`. The lapse rate must stay from 0 to 1.
- **Deaths (`Mortality_Stress`):** 0.15 means 15% more deaths than `mortality.csv` says, at every age. This change stays too.
- **Lapses and deaths need policies:** with `liability_mode` `cashflow`, a scenario that changes them stops the run at the start. Empty these cells, or use `unit_linked`.
- **Empty cells:** nothing unusual happens.
- **Manager:** a scenario works with every `manager_mode`. The manager sees a bad year only when it is over, and nothing of what comes later.

These scenarios are in the file as examples. Replace them with your own, because which years are bad, and how bad, is your assumption. The same is true for the lapses: the model does not raise them by itself in a crash. The customers who leave in a year are paid the value after the market change of that year, and the insurer adds what a guarantee is above it.

The model does not revalue the liabilities when interest rates change. In `cashflow` mode, the payments stay the same, so lower rates first look like good news: the bonds gain value. The cost shows in later years, when the money is reinvested at lower rates.

To compare your scenarios, set `scenario` to `all`. The model then runs once without a scenario and once for each scenario in the file:

| Output | Contents |
| --- | --- |
| `Output/Scenario_Comparison.html` | A table and charts that compare the runs: the assets, the guarantee shortfall, the guarantees paid, the company account, the deaths and the lapses by year, the lowest point, the amounts at the end, and the year in which the assets run out. It links to the report of each run |
| `Output/Scenario_Comparison.csv` | The numbers behind it, one row for each run and year |
| `Output/Scenarios/` | All results of each scenario, in a folder with its name |
| `Output/` | The results of the run without a scenario, as usual |

If the assets run out in one scenario, the others still run. `all` works with `manager_mode` `rule` and `replay`. With `llm`, run one scenario at a time. The next run replaces all of these results in `Output/`, but they stay in the folder of their own run.

To see what extra lapses cost, look at the guarantees paid and at the company account at the end, not only at its lowest point. The lowest point can be the same with and without them, because the shortfall already counts the guarantees of everyone who could leave.

## Let a language model play the manager

A Claude model of Anthropic can play the investment manager. You need two more packages and an account on the [Claude Console](https://platform.claude.com), which pays for the calls:

```bash
pip install -e ".[llm]" -c requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

After you set `ANTHROPIC_API_KEY` in Windows, open a new terminal or restart your editor. Then set `manager_mode` to `llm` and run the model as usual.

| File | Purpose |
| --- | --- |
| `Input/Manager_Character.txt` | Says who the manager is, in plain words |
| `Input/Manager.csv` | Sets the Claude model, and how many past years and decisions the manager sees |
| `Logs/Manager.log` | Has every summary that was sent, every answer and the model that gave it |

Good to know:

- **Cost:** a run of 30 years makes 29 calls, an estimated $0.25 to $1 in all with Claude Opus 5.6. For a cheap first try, set `n_proj_years` to 3, which makes 2 calls.
- **Data:** the manager sees only what a person could know on that date, such as total values, yields, returns and its own last decisions. Only this and the instructions, with the text of the character, are sent to Anthropic, which keeps them for 30 days with Claude Opus 5.6. No customer, policy or single position is sent.
- **Other models:** if the chosen model declines to answer, Anthropic asks another of its models.
- **Repeating a run:** answers differ from run to run. To get the same run again, copy `Output/Manager_Decisions.csv` to `Input/`, set `manager_mode` to `replay` and keep the other inputs.
- **Failed calls:** the run stops and says why, and the years before it are saved.
- **Bad years:** without a scenario, every year is about the same. To see how the manager acts in a crisis, add [bad market years](#try-bad-market-years).

## Documentation

The methodology is described in a draft document ([PDF](Documentation/OSEM_Documentation_draft.pdf), [notebook](Documentation/OSEM_Documentation_draft.ipynb)). These notebooks go deeper into single topics:

| Topic | Read | Run |
| --- | --- | --- |
| Yield curve calibration and projection | [PDF](notebooks/prototypes/risk_free_curve_projection.pdf) | [notebook](notebooks/prototypes/risk_free_curve_projection.ipynb) |
| Equity pricing | [PDF](notebooks/prototypes/equity_pricing.pdf) | [notebook](notebooks/prototypes/equity_pricing.ipynb) |
| Corporate bond pricing | [PDF](notebooks/prototypes/bond_pricing.pdf) | [notebook](notebooks/prototypes/bond_pricing.ipynb) |
| Government bond pricing | [PDF](notebooks/prototypes/government_bond_pricing.pdf) | [notebook](notebooks/prototypes/government_bond_pricing.ipynb) |
| Total return indices | [PDF](notebooks/prototypes/total_return_index.pdf) | [notebook](notebooks/prototypes/total_return_index.ipynb) |
| Unit-linked liabilities | [PDF](notebooks/prototypes/unit_linked.pdf) | [notebook](notebooks/prototypes/unit_linked.ipynb) |
| Trading | [PDF](notebooks/prototypes/trading.pdf) | [notebook](notebooks/prototypes/trading.ipynb) |
| Charts of a smaller 50-year run in `cashflow` mode | [PDF](notebooks/examples/summary_charts.pdf) | [notebook](notebooks/examples/summary_charts.ipynb) |

The [notebooks README](notebooks/README.md) explains how to add a notebook. The code is in [`src/osem/`](src/osem/), and [AGENTS.md](AGENTS.md) describes its architecture and conventions, for coding agents and people alike.

## Contact

Send feedback, ideas or an offer to help to gregor@osmodelling.com.
