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

Results are written to `Output/Results.csv`, including the market value of each sector at every date. The newly issued bonds that the model bought are listed in `Output/New_Bonds.csv`, and the allocation bands that the run used in `Output/Allocation_Bands.csv`. Unit-linked runs also write each policy's path to `Output/UL_Policy_History.csv`.

Strategic asset allocation bands go in `Input/Allocation_Bands.csv`: a minimum and maximum weight for any asset class (`Equity`, `Corporate_Bond`, `Government_Bond`, `Total_Return_Index`) or sector, as a share of the invested assets. Every year, after the cash is invested or raised, the model sells what is above its band and buys what is below it, back to the band edge, trading as little as it can. A file with only its header row sets no bands.

Existing bonds mature, so the model can also buy newly issued ones to stay inside the bands. When a band is breached and more bonds are needed, it buys bonds issued on that date, with the average credit spread of the starting bonds of the same sector. `Input/New_Corporate_Bonds.csv` sets the term in years and the number of coupons a year for each sector, and `Input/New_Government_Bonds.csv` does so for government bonds. A sector without a row gets no new bonds, and a file with only its header row switches that type of bond off.

Every run also creates `Output/Report.html`. Open it in a browser to see how the assets compare with what they must cover, what moved the balance in any year, how the investments are split across sectors at the start and the end of the run, whether every allocation band was kept, how much was spent on newly issued bonds, and in unit-linked runs the reserve movement and each policy's value. The report is a single file that works offline. It is rebuilt from the saved csv files, so you can recreate it without running the model again:

```bash
python -c "from osem.ReportClass import create_report; create_report('Output')"
```

Charts of the inputs and results of a smaller run can be found in the [Summary pdf]. It uses the small portfolio of the notebooks, over 50 years and in `cashflow` mode, so its figures differ from the example above.

[Summary pdf]:https://github.com/open-source-modelling/Open_Source_Economic_Model/blob/main/notebooks/examples/summary_charts.pdf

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
