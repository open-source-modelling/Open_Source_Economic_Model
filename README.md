<div align="center">
  <a href="https://github.com/open-source-modelling" target="_blank">
    <picture>
      <img src="images/OSM_logo.jpeg" width=280 alt="Logo"/>
    </picture>
  </a>
</div>


<h1 align="center" style="border-botom: none">
  <b>
    🐍 Open-Source Economic Model (OSEM) 🐍     
  </b>
</h1>

<p align="center">
  <a href="https://github.com/open-source-modelling/Open_Source_Economic_Model/actions/workflows/tests.yml"><img src="https://github.com/open-source-modelling/Open_Source_Economic_Model/actions/workflows/tests.yml/badge.svg" alt="Tests"/></a>
</p>

</br>

Financial institutions such as life insurers or pension funds have a fiduciary duty to manage long-term commitments to their customers. They initially collect premiums/contributions from their clients, and in exchange promise to provide a guarantee or a higher return at a further date. A large part of risk management in such companies is focused on making sure that the invested assets are managed in such a way as to guarantee the honouring of all commitments (pensions, annuities, insurance claims etc.). One such tool is an asset-liability model. Such models try to simulate three things simultaneously:
 - Evolution and performance of company's investments
 - Evolution of liabilities
 - The impact on profitability by different trading strategies in response to outflows and inflows throughout time  

## Description
The aim of this project is to write an Asset-Liability model that uses agent-based modelling concepts to generate insight on the company's portfolio. All technologies used are open-source and widely used (Python and specific packages such as Pandas, Numpy, Datetime etc.).

Ultimately, OSEM should be able to take as input:
 - Description and size of investments
 - Description of economic factors such as interest rates, credit spreads etc.
 - Description and size of outflows
 - Description of the factor influencing the size and timing of outflows
 - Description of planned new business that a company wishes to include into the projection

OSEM should be able to produce a projection of what would happen to the balance sheet of this company in 5, 10, 20, 50 years. 

## Methodology
The development of the OSEM model is still very much an ongoing project. However, a draft of the methodology document can be found in the [Documentation] folder as [OSEM pdf] or a [OSEM Jupyter notebook].

Specific deep dives into topics related to the methodology are available as Jupyter notebooks or PDFs in the [`notebooks/`](notebooks/) directory:
 - Yield-curve calibration/projection [Term structure example]
 - Equity pricing [Equity pricing example]
 - Corporate bond pricing [Bond pricing example]
 - Government bond pricing [Government bond pricing example]
 - Total return indices [Total return index example]
 - Unit-linked liabilities [Unit-linked example]
 - Proportional trading, which keeps the cash balance at zero [Trading example]
 - Summary charts [Summary charts example]

See the [`notebooks/README.md`](notebooks/README.md) index for the notebook categories and guidance on adding new exploratory work.

## Getting started
So far, we have produced a simple example that can be run using the `osem` package's entry point. It models a fictional life insurer: 376 government bonds, 201 corporate bonds, 417 equities, 15 total return indices and 30m in cash, about 197m in total, backing a book of 35,703 unit-linked policies worth about 184m. Every year it also sells 100 new policies, worth about 0.5m in all, listed in `Input/Unit_Linked_New_Business.csv`. The company starts with assets at 107% of liabilities. With `liability_mode` set to `cashflow` in `Input/Parameters.csv`, the liabilities are instead the 306 payments in `Input/Liability_Cashflow.csv`, about 296m in total. They are scaled so that both modes pay out about 300m over the 30 years of a run. New business is then a fixed premium and payment every year, set in `Input/Cashflow_New_Business.csv` and both 0 for now. See [Inputs and outputs](AGENTS.md#inputs-and-outputs) in `AGENTS.md` for a description of every input file. This example will grow as more development is committed to the main branch.

The production code lives under [`src/osem/`](src/osem/) as an installable package; `main.py` there (`src/osem/main.py`) is the orchestration entry point.

### Install and run

From the repository root (Python 3.10+):

```bash
pip install -e . && python -m osem.main
```

This installs `osem` in editable mode (from `pyproject.toml`, `src`-layout) alongside its dependencies, and runs the model as a module. Equivalently, once installed, the `osem` console script does the same thing:

```bash
osem
```

`Input/Parameters.csv` sets how the model runs, such as the number of years in `n_proj_years`. If `manager_mode` is `llm` in it, the run also needs an account with Anthropic, as described [below](#let-a-language-model-play-the-manager). Set it to `rule` to run the model without one.

Results are written to `Output/Results.csv`, including the market value of each sector at every date. The newly issued bonds that the model bought are listed in `Output/New_Bonds.csv`, the allocation bands that the run used in `Output/Allocation_Bands.csv`, and the decisions of the investment manager, if there is one, in `Output/Manager_Decisions.csv`. Unit-linked runs also write each policy's path to `Output/UL_Policy_History.csv`.

Strategic asset allocation bands go in `Input/Allocation_Bands.csv`: a minimum and maximum weight for any asset class (`Equity`, `Corporate_Bond`, `Government_Bond`, `Total_Return_Index`) or sector, as a share of the invested assets. Every year, after the cash is invested or raised, the model sells what is above its band and buys what is below it, back to the band edge, trading as little as it can. A file with only its header row sets no bands.

Existing bonds mature, so the model can also buy newly issued ones to stay inside the bands. When a band is breached and more bonds are needed, it buys bonds issued on that date, with the average credit spread of the starting bonds of the same sector. `Input/New_Corporate_Bonds.csv` sets the term in years and the number of coupons a year for each sector, and `Input/New_Government_Bonds.csv` does so for government bonds. A sector without a row gets no new bonds, and a file with only its header row switches that type of bond off.

An investment manager can choose the mix of asset classes every year but the last, instead of the model going back to the nearest band edge. `manager_mode` in `Input/Parameters.csv` sets who that is:

- `rule`: there is no manager and only the bands count.
- `llm`: a large language model plays the manager. See [below](#let-a-language-model-play-the-manager) how to set it up.
- `replay`: the model follows the decisions in `Input/Manager_Decisions.csv`. It has one row for every date but the last: a share for each of the four asset classes, and a reason. The decisions in the file are invented, to try this out. They are for a run of 30 years, so `n_proj_years` must be 30.

If a mix is not inside the bands, the model takes the closest one that is. `Output/Manager_Decisions.csv` has what was asked for, what was used and why. To get the same run again, copy it to `Input/`, set `manager_mode` to `replay` and keep the other inputs.

Every run also creates `Output/Report.html`. Open it in a browser to see how the assets compare with what they must cover, what moved the balance in any year, how the investments are split across sectors at the start and the end of the run, whether every allocation band was kept, how much was spent on newly issued bonds, what the investment manager decided and why, and in unit-linked runs the reserve movement and each policy's value. The report is a single file that works offline. It is rebuilt from the saved csv files, so you can recreate it without running the model again:

```bash
python -c "from osem.ReportClass import create_report; create_report('Output')"
```

Charts of the inputs and results of a smaller run can be found in the [Summary pdf]. It uses the small portfolio of the notebooks, over 50 years and in `cashflow` mode, so its figures differ from the example above.

[Summary pdf]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/examples/summary_charts.pdf

### Let a language model play the manager

The manager can be played by a Claude model of Anthropic. This needs two more packages and an account on the [Claude Console](https://platform.claude.com), which pays for the calls:

```bash
pip install -e ".[llm]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

If an older version of the `anthropic` package is installed, the first command upgrades it. After you set `ANTHROPIC_API_KEY` in Windows, open a new terminal, and restart your editor if you run the model from there.

Then set `manager_mode` to `llm` in `Input/Parameters.csv` and run the model as usual. Every year the manager gets a short summary of the fund, and answers with a share for each asset class and a reason.

- `Input/Manager_Character.txt` says who the manager is, in plain words. Change it to get another manager.
- `Input/Manager.csv` sets which model is asked, and how many past years and past decisions the manager sees.
- `Logs/Manager.log` has every summary that was sent, every answer and the model that gave it. If the model in `Input/Manager.csv` declines to answer, Anthropic asks another of its models.

The manager sees only what a person could know on that date: the value of the assets and the policies, the cash that was invested, the 10-year yield, the spread of new corporate bonds, the weight and the return of each asset class, and its own last decisions. Only this and the instructions, with the text of the character, are sent to Anthropic, which keeps them for 30 days with Claude Opus 5.6. No customer, policy or single position is sent.

A run of 30 years makes 29 calls, which cost an estimated $0.25 to $1 in all with Claude Opus 5.6. For a cheap first try, set `n_proj_years` to 3, which makes 2 calls. The answers differ from run to run, even with the same inputs, so use `replay` to repeat a run. If a call fails, the run stops and says why, and the years before it are saved.

The markets in the model are steady: equities earn almost the same return every year, and no year is a bad one. The manager therefore has little to react to, and a run does not show how it would act in a crisis.

## For coding agents

For coding agents, see [AGENTS.md](AGENTS.md) at the repository root. It describes the architecture, methodology, and coding conventions agents should follow when editing this project.

## Ask to the community
Send us an email at gregor@osmodelling.com with feedback, comments, ideas on what we could do better etc. Do you want to help us on this open source project?

[GitHub Wiki]: https://github.com/open-source-modelling/Open_Source_Economic_Model/wiki/Introduction
[Documentation]:https://github.com/open-source-modelling/Open_Source_Economic_Model/tree/main/Documentation
[OSEM pdf]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/Documentation/OSEM_Documentation_draft.pdf
[OSEM Jupyter notebook]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/Documentation/OSEM_Documentation_draft.ipynb
[Term structure example]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/risk_free_curve_projection.pdf
[Equity pricing example]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/equity_pricing.pdf
[Bond pricing example]: https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/bond_pricing.pdf
[Government bond pricing example]: https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/government_bond_pricing.pdf
[Total return index example]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/total_return_index.pdf
[Unit-linked example]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/unit_linked.pdf
[Trading example]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/prototypes/trading.pdf
[Summary charts example]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/examples/summary_charts.pdf
