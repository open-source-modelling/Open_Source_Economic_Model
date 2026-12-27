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
pip install -e .
python -m osem.main   # or just: osem
```

Then open `Output/Report.html` in a browser to see the results.

The example in `Input/` is a fictional life insurer whose assets start at 107% of its liabilities:

| | What it holds | Value |
| --- | --- | --- |
| **Assets** | 376 government bonds, 201 corporate bonds, 417 equities, 15 total return indices and 30m in cash | about 197m |
| **Liabilities** | 35,703 unit-linked policies | about 184m |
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

These files in `Input/` steer the trading and the new business:

| File | Contents |
| --- | --- |
| `Allocation_Bands.csv` | Minimum and maximum weight of an asset class or sector, as a share of the invested assets |
| `New_Corporate_Bonds.csv`, `New_Government_Bonds.csv` | Term and coupons a year of the newly issued bonds that the model can buy |
| `Unit_Linked_Fund.csv` | Fees, lapse rate, premium growth and guaranteed rate of the unit-linked policies, and whether the insurer pays the guarantee on death and on lapse |
| `Unit_Linked_New_Business.csv` | Policies sold every year in `unit_linked` mode, and which of them have a guarantee |
| `Cashflow_New_Business.csv` | Premium and payment for new business every year in `cashflow` mode, both 0 for now |

A file with only its header row switches that feature off. [AGENTS.md](AGENTS.md#inputs-and-outputs) describes every input file.

### How the model trades

Every year the model:

1. Invests spare cash, or sells assets to cover a shortfall. On the last date, spare cash stays in the bank account.
2. Asks the investment manager, if there is one, for a mix of asset classes (every year but the last). If the mix is outside the bands, the model uses the closest one inside them.
3. Trades to that mix. Without a manager, it trades as little as it can to bring every weight back inside its band.

When it needs more bonds to get there, the model buys bonds issued on that date, with the average credit spread of the starting bonds of the same sector.

## Results

Every run writes these files to `Output/`:

| File | Contents |
| --- | --- |
| `Report.html` | Charts and tables of the whole run, in a single file that works offline |
| `Results.csv` | Cash flows and market values at every date, also by sector |
| `New_Bonds.csv` | Newly issued bonds that were bought |
| `Allocation_Bands.csv` | Allocation bands that were used |
| `Manager_Decisions.csv` | The mix that the manager asked for, the mix that was used, and why |
| `UL_Policy_History.csv` | Path of every policy (`unit_linked` mode only) |

To rebuild the report from the csv files without running the model again:

```bash
python -c "from osem.ReportClass import create_report; create_report('Output')"
```

## Let a language model play the manager

A Claude model of Anthropic can play the investment manager. You need two more packages and an account on the [Claude Console](https://platform.claude.com), which pays for the calls:

```bash
pip install -e ".[llm]"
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
- **Limits:** markets in the model are steady and no year is a bad one, so a run does not show how the manager would act in a crisis.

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
