# Jupyter notebooks

This directory contains maintained notebooks and their rendered PDFs. Keeping exploratory work outside the repository root makes the executable model files easier to find while preserving notebooks as reproducible technical references.

## Structure

| Directory | Purpose |
| --- | --- |
| [`prototypes/`](prototypes/) | Topic deep dives for pricing (equities, corporate bonds and, in `government_bond_pricing`, government bonds), total return indices, curves, unit-linked liabilities, and trading |
| [`examples/`](examples/) | Notebooks focused on presenting or summarizing model output |
| [`data/`](data/) | The inputs every notebook reads, and the results of a run on them |

The [`Documentation/`](../Documentation/) directory contains the maintained methodology documents, including the unit-linked methodology and its visual guide.

## Conventions

- Use lowercase `snake_case` names.
- Put a notebook and its rendered PDF in the same topic directory.
- Add a short entry here when introducing a maintained notebook.
- Notebooks locate the repository root by finding `ALM.ini`, so they can be opened and run from either their own directory or the repository root.
- Notebooks read their inputs from `data/`, never from the live `Input/` and `Output/` folders, so they give the same results whatever the model's own inputs hold. Load the configuration with `get_configuration(os.path.join(base_folder, "notebooks", "data", "notebooks.ini"), os)` and take every file path from it.
- Do not commit `.ipynb_checkpoints/`; these are generated automatically by Jupyter.

## Notebook inputs

[`data/notebooks.ini`](data/notebooks.ini) has the same sections and keys as `ALM.ini`, except for `[INTERMEDIATE]`, which a run does not use. It names the files in [`data/Input/`](data/Input/), a small input set built from the live `Input/` folder of 4 November 2026:

| File | Contents |
| --- | --- |
| `Parameters.csv` | The live run parameters, with 50 projection years, `cashflow` mode, and the EIOPA paths pointing at the copies below |
| `Param_no_VA.csv`, `Curves_no_VA.csv` | The EIOPA risk-free curve of September 2026 |
| `Sector_Spread.csv`, `mortality.csv` | Copies of the live files |
| `Unit_Linked_Fund.csv` | The live file, but with a guaranteed rate of 0 |
| `Liability_Cashflow.csv` | The payments of the live file before they were multiplied by 20,000 for the live portfolio, 14,820 in all |
| `Cash_Portfolio.csv` | 47,690 of cash: the 100,000 it held before the model loaded indices, less the 22,310 held in them and the 30,000 of the last three shares |
| `Equity_Portfolio.csv` | Eight illustrative shares with dummy ids, 100 units each, in six sectors. The last three (Financials, Health Care and Technology, at 100 each) mirror rows of the live file |
| `Corporate_Bond_Portfolio.csv` | Five corporate bonds from the live file: AB InBev 2028, BNP Paribas 2029, Sanofi 2030, Orange 2033 and Bouygues 2042, 100 units each, at their live prices, from which the calibration on the curve above recovers each bond's observed z-spread |
| `Government_Bond_Portfolio.csv` | Four government bonds from the live file: Germany 0% 2032, France 4% 2055, Italy 2.45% 2050 and Slovenia 0.6875% 2081, 100 units each |
| `Index_Portfolio.csv` | The 15 illustrative total return indices of the live file, 10 units each (22,310 in all) |
| `Unit_Linked_Policies.csv` | The first ten policies of the live file, but only the second one has a guarantee |
| `Allocation_Bands.csv` | The header row only, so the notebook runs set no allocation bands |
| `New_Corporate_Bonds.csv`, `New_Government_Bonds.csv` | The header row only, so the notebook runs buy no newly issued bonds |
| `Manager.csv`, `Manager_Character.txt` | Copies of the live files. They are not read, as `manager_mode` is `rule` |
| `Manager_Decisions.csv` | The header row only, as `manager_mode` is `rule`: no investment manager chooses the mix in the notebook runs |
| `Scenarios.csv` | The header row only, as `scenario` is `none`: every year of the notebook runs is a normal one |
| `Cashflow_New_Business.csv` | The header row only, so the notebook runs have no premium or payment for new business |
| `Unit_Linked_New_Business.csv` | The header row only, so the notebook runs sell no new unit-linked policies. `unit_linked` shows new business with two example policies of its own |

[`data/Output/Results.csv`](data/Output/Results.csv) is the result of a `cashflow` run on these inputs, read by `summary_charts.ipynb` and `total_return_index.ipynb`. After changing a file in `data/Input/`, rerun the model on them, then rerun the notebooks and their PDFs:

```
python notebooks/data/make_results.py
```
