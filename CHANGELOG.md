# Changelog

What changed in each version of OSEM, and whether the results move. The middle number goes up when the results or the input or output files change, and the last number for anything else.

## 0.2.0 (2026-12-28)

The first numbered version. The changes below are those since 25 December 2026, for everyone who used the code from GitHub before.

**Do the results move?** Yes, in `unit_linked` mode: other customers die or leave than before, because of the new random draws. In `cashflow` mode, the same inputs give the same results. The results in `Output/` move in both modes, because the example inputs changed too.

### New

- **Guarantees:** a unit-linked policy can have a guaranteed value that grows at a fixed rate. When the customer dies or leaves, the insurer pays what it is above the value of the policy.
- **Scenarios:** years in which equities, indices, interest rates, corporate bond spreads, lapses or deaths differ from normal, for what-if planning and the ORSA. One run can compare them all on one page.
- **Input checks:** a wrong input stops the run before it calculates anything, and the message names the file and the row.
- **Every run is kept** in a folder of its own, with its inputs, results, log, version and commit. The reports name the run, the version and the commit.
- **Exact package versions** in `requirements.txt`, so that two installations match.

### Changed

- **Random draws:** every policy now has its own, so two runs differ only by what was changed between them. This moves the unit-linked results once.
- **`Output/`** holds only the latest run. The next run also removes the scenario results of the one before, which stay in the folder of their own run.
- **Example inputs:** one policy in five has a guarantee that grows by 2% a year, the run is 35 years instead of 30 and compares five scenarios, and the equity `XXEQ10000621` has a price of 421 instead of 0.

### Fixed

- In `cashflow` mode, an LLM manager is now told the present value of the payments still due, which it can compare with the assets. Before, it was told their total without discounting.

### What to change in your own files

Files made for the earlier code stop the run until they have these:

| File | Add |
| --- | --- |
| `ALM.ini` | `scenarios` and `runs_path`, both under `[INPUT]` |
| `Parameters.csv` | `EIOPA_curves_date`, equal to `Modelling_Date`, and `scenario`, such as `none` |
| `Unit_Linked_Fund.csv` | The columns `Guaranteed_Rate`, `Guarantee_On_Death` and `Guarantee_On_Lapse` |
| `Unit_Linked_New_Business.csv` | The column `Is_Guaranteed` |
| `Scenarios.csv` | This new file. With only the header row, there are no scenarios |

A policy with `Is_Guaranteed` 0 in `Unit_Linked_Policies.csv` must have a `GV` of 0.
