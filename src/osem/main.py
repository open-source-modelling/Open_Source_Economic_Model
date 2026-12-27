# Main script for POC
import os
import logging
import pandas as pd
import numpy as np
from datetime import date
from typing import Callable, Dict, List, Optional, Tuple, Union, cast
from osem.CurvesClass import Curves
from osem.SocietyClass import Society
from osem.BondClasses import BondPortfolio, CorpBond, FixedCouponBond, GovBond, bonds_by_asset_id
from osem.ConfigurationClass import Configuration
from osem.EquityClasses import EquitySharePortfolio
from osem.IndexClasses import TotalReturnIndexPortfolio, indices_by_asset_id
from osem.NewBondClasses import create_new_bonds, derive_new_bond_assumptions, new_bonds_to_frame
from osem.AllocationClasses import AssetClass
from osem.ManagerClass import (
    AssetMix,
    AssetReturns,
    ManagerCallError,
    ManagerDecision,
    ManagerSummary,
    closest_mix,
    decisions_to_frame,
    manager_limits,
)
from osem.ScenarioClass import ALL_SCENARIOS, NORMAL_RUN, POLICY_COLUMNS, Scenario, ScenarioYear, scenario_to_frame
from osem.SectorClass import Sector, sector_column
from osem.SettingsClasses import Settings
from osem.LiabilityClasses import NewBusinessCashFlow
from osem.UnitLinkedClasses import (
    NewBusinessPolicy,
    UnitLinkedFund,
    UnitLinkedPolicy,
    UnitLinkedPortfolio,
    create_new_policies,
    new_business_premium,
)
from osem.ImportData import (
    get_configuration,
    get_settings,
    import_SWEiopa,
    get_cash,
    get_equity_share,
    get_corporate_bonds,
    get_government_bonds,
    get_total_return_indices,
    get_allocation_bands,
    get_new_corporate_bonds,
    get_new_government_bonds,
    get_manager_settings,
    get_manager_decisions,
    get_scenarios,
    get_liability,
    get_cashflow_new_business,
    get_unit_linked_policies,
    get_unit_linked_new_business,
    get_unit_linked_fund,
    get_society,
)
from osem.TraceClass import tracer
from osem.MainLoop import (
    rebalance_to_bands,
    rebalance_to_mix,
    tradable_cells,
    allocation_band_breaches,
    asset_class_market_values,
    asset_class_returns,
    add_new_bonds,
    BondTables,
    create_cashflow_dataframe,
    create_liabilities_df,
    check_unique_asset_ids,
    set_dates_of_interest,
    process_expired_cf,
    process_expired_liab,
    find_terminated_positions,
    liquidate_positions,
    grow_prices,
    set_price_change,
    scale_dividends,
    change_spreads,
    trade,
    Holdings,
    portfolio_market_value,
    holdings_market_value,
    sector_market_values,
    remaining_liability_payments,
    discounted_liability_payments,
    portfolio_total_return,
    AssetsExhaustedError,
    assets_exhausted,
    PolicyTables,
    add_new_policies,
    process_unit_linked_period,
    record_policy_history,
)
from osem.ComparisonClass import create_comparison, run_folder
from osem.ReportClass import create_report
from osem.RunRecordClass import RunRecord, record_run
from osem.logging_utils import get_file_logger, set_log_level

# Named explicitly: run as `python -m osem.main`, __name__ is "__main__", which is outside the osem
# package logger that set_log_level reaches
logger = get_file_logger("osem.main", "ALM.log")

def get_logging_level(logging_level: str) -> int:
    """
    Convert the logging level name from ALM.ini into the matching constant of the logging module.

    Parameters
    ----------
    logging_level: str
        Name of the logging level in capitals: DEBUG, INFO, WARNING, ERROR or CRITICAL

    Returns
    -------
    int
        The matching logging module constant. Ex. logging.INFO for "INFO"

    Raises
    ------
    ValueError
        If logging_level is not one of the names above
    """
    if logging_level not in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
        raise ValueError("logging level is invalid")

    if logging_level == "DEBUG":
        return logging.DEBUG
    if logging_level == "INFO":
        return logging.INFO
    if logging_level == "WARNING":
        return logging.WARNING
    if logging_level == "ERROR":
        return logging.ERROR
    if logging_level == "CRITICAL":
        return logging.CRITICAL
    return logging.CRITICAL


def save_results(
    output_path: str,
    summary_df: pd.DataFrame,
    issued_bonds: List[Union[CorpBond, GovBond]],
    manager_decisions: List[Tuple[ManagerDecision, AssetMix]],
    scenario: Optional[Scenario],
) -> None:
    """
    Save the files that hold a run up to the date it has reached, also when it has to stop before
    the end: Results.csv, New_Bonds.csv, Manager_Decisions.csv and Scenario.csv. The last three are
    only a header if there is nothing to list, so that the list of an earlier run is never left in
    the folder.

    Parameters
    ----------
    output_path: str
        The output folder
    summary_df: pd.DataFrame
        The results, one row per modelling date
    issued_bonds: List[Union[CorpBond, GovBond]]
        Every newly issued bond as it was bought
    manager_decisions: List[Tuple[ManagerDecision, AssetMix]]
        Every decision of the manager with the mix that was used
    scenario: Optional[Scenario]
        The scenario of the run, or None for the normal run

    Returns
    -------
    None
    """
    summary_df.to_csv(os.path.join(output_path, "Results.csv"))
    new_bonds_to_frame(issued_bonds).to_csv(os.path.join(output_path, "New_Bonds.csv"), index=False)
    # The byte order mark makes Excel show accents in the reasons correctly
    decisions_to_frame(manager_decisions).to_csv(
        os.path.join(output_path, "Manager_Decisions.csv"), index=False, encoding="utf-8-sig"
    )
    scenario_to_frame(scenario).to_csv(
        os.path.join(output_path, "Scenario.csv"), index=False, encoding="utf-8-sig"
    )


def check_inputs(conf: Configuration, settings: Settings, dates_of_interest: pd.Series) -> None:
    """
    Read every other input file that the run uses, so that a wrong input stops it before anything
    is calculated or saved. Input/Parameters.csv and the scenarios are read before. The files of
    the other liability_mode and manager_mode are not read, as they can belong to another run.

    Parameters
    ----------
    conf: Configuration
        The names of the input files
    settings: Settings
        The run parameters
    dates_of_interest: pd.Series
        Every projection date, the first one first

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If an input is missing, cannot be read or is not allowed. The message names the file and,
        for a mistake in a row, the row
    ImportError
        If an LLM is the manager and the anthropic package is not installed
    """
    modelling_date = settings.modelling_date
    import_SWEiopa(settings.EIOPA_param_file, settings.EIOPA_curves_file, settings.country)

    get_cash(conf.input_cash_portfolio)
    equities = list(get_equity_share(conf.input_equity_portfolio, modelling_date))
    for equity_share in equities:
        if equity_share.market_price == 0 and equity_share.units > 0:
            logger.warning(
                f"Asset {equity_share.asset_id} in {conf.input_equity_portfolio} has {equity_share.units:g} units "
                "but a Market_Price of 0, so it counts as worth nothing"
            )
    bonds: List[FixedCouponBond] = list(get_corporate_bonds(conf.input_corporate_bond_portfolio, modelling_date))
    bonds += get_government_bonds(conf.input_government_bond_portfolio, modelling_date)
    check_unique_asset_ids({
        "equity": [equity_share.asset_id for equity_share in equities],
        "bond": bonds_by_asset_id(bonds),
        "index": indices_by_asset_id(get_total_return_indices(conf.input_index_portfolio)),
    })

    get_allocation_bands(conf.input_allocation_bands)
    get_new_corporate_bonds(conf.input_new_corporate_bonds)
    get_new_government_bonds(conf.input_new_government_bonds)
    if settings.manager_mode == "llm":
        import osem.LLMManagerClass  # noqa: F401  Raises if the anthropic package is not installed
        get_manager_settings(conf.input_manager_settings, conf.input_manager_character)
    elif settings.manager_mode == "replay":
        get_manager_decisions(conf.input_manager_decisions, dates_of_interest.tolist()[:-1])

    if settings.liability_mode == "unit_linked":
        for _ in get_unit_linked_policies(conf.input_unit_linked_policies, modelling_date):
            pass  # Reading a policy checks it
        get_unit_linked_fund(conf.input_unit_linked_fund)
        get_unit_linked_new_business(conf.input_unit_linked_new_business)
        get_society(conf.input_mortality)
    else:
        get_liability(conf.input_liability_cashflow, modelling_date)
        get_cashflow_new_business(conf.input_cashflow_new_business)


def check_policy_stresses(conf: Configuration, settings: Settings, scenarios: Dict[str, Scenario]) -> None:
    """
    Check the lapse and mortality changes of the scenarios against the other inputs, so that a wrong
    one stops the run before anything is calculated or saved. In unit_linked mode this covers every
    scenario in the file, and in cashflow mode, which has no policies, only those that will be run.

    Parameters
    ----------
    conf: Configuration
        The names of the input files
    settings: Settings
        The run parameters
    scenarios: Dict[str, Scenario]
        The scenarios by name

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If a scenario brings the lapse rate below 0 or above 1, or changes the lapses or deaths of
        a run without policies
    """
    if settings.liability_mode != "unit_linked":
        for name, scenario in scenarios.items():
            changed = [
                column for column in POLICY_COLUMNS if any(year.changes()[column] for year in scenario.years.values())
            ]
            if changed and settings.scenario in (name, ALL_SCENARIOS):
                raise ValueError(
                    f"The scenario {name} in {conf.input_scenarios} has a {' and a '.join(changed)}, but with "
                    f"liability_mode {settings.liability_mode!r} there are no policies to lapse or die. Use "
                    "'unit_linked', or empty these cells"
                )
        return

    fund = get_unit_linked_fund(conf.input_unit_linked_fund)
    for name, scenario in scenarios.items():
        for year_end in sorted(scenario.years):
            change = scenario.lasting_change("Lapse_Stress", year_end)
            if not 0.0 <= round(fund.lapse_rate + change, 10) <= 1.0:
                raise ValueError(
                    f"The scenario {name} in {conf.input_scenarios} brings the lapse rate to "
                    f"{fund.lapse_rate + change:.4g} on {year_end:%d/%m/%Y}: the Lapse_Rate of {fund.lapse_rate:g} in "
                    f"{conf.input_unit_linked_fund} and every Lapse_Stress up to that date. It must be from 0 to 1"
                )


def list_input_files(conf: Configuration, settings: Settings, ini_file: str) -> List[str]:
    """
    List every file that the run reads, so that a copy of each can be kept with its results. Like
    check_inputs, without the files of the other liability_mode and manager_mode.

    Parameters
    ----------
    conf: Configuration
        The names of the input files
    settings: Settings
        The run parameters
    ini_file: str
        The path of ALM.ini

    Returns
    -------
    List[str]
        The paths of the files
    """
    files = [
        ini_file, conf.input_parameters, settings.EIOPA_param_file, settings.EIOPA_curves_file, conf.input_scenarios,
        conf.input_cash_portfolio, conf.input_equity_portfolio, conf.input_corporate_bond_portfolio,
        conf.input_government_bond_portfolio, conf.input_index_portfolio, conf.input_allocation_bands,
        conf.input_new_corporate_bonds, conf.input_new_government_bonds,
    ]
    if settings.manager_mode == "llm":
        files += [conf.input_manager_settings, conf.input_manager_character]
    elif settings.manager_mode == "replay":
        files += [conf.input_manager_decisions]
    if settings.liability_mode == "unit_linked":
        files += [
            conf.input_unit_linked_policies, conf.input_unit_linked_fund, conf.input_unit_linked_new_business,
            conf.input_mortality,
        ]
    else:
        files += [conf.input_liability_cashflow, conf.input_cashflow_new_business]
    return files


def run_model(
    conf: Configuration,
    settings: Settings,
    dates_of_interest: pd.Series,
    scenario: Optional[Scenario],
    output_path: str,
) -> None:
    """
    Run the asset-liability model once and save the results. Reads the input files again on every
    call, so that a run never depends on the one before it.

    Calibrates the risk free curve and the bond z-spreads at the modelling date. For each
    projection date, the main loop:

    1. Carries forward units and cash from the previous date
    2. Credits expired asset cash flows to the bank account. In cashflow mode, also debits expired
       liabilities, and adds the premium and takes out the payment of new business
    3. Grows equity prices and index levels, or changes them as the scenario says for this year,
       reprices bonds and calculates the period total return
    4. In unit_linked mode, processes the policies in force and then adds the policies of the new
       business file, which are sold on every projection date
    5. Closes matured bonds, then trades proportionally to drive the bank account toward zero.
       On the last date it only sells to cover a shortfall and never invests a surplus, so the
       run ends with the assets still held at market value and the cash left as cash
    6. Rebalances to the strategic asset allocation bands or, if a manager decides, to the mix of
       asset classes that the manager chose for this date. The manager is an LLM that is asked on
       this date, or a file with decisions. Where bonds have to be bought and the new bond files
       have their terms, it buys newly issued bonds

    Results are written to Results.csv in the output folder, along with New_Bonds.csv (the newly
    issued bonds that were bought), Allocation_Bands.csv (the bands the run used),
    Manager_Decisions.csv (what the manager decided), Scenario.csv (the bad or good years of the
    run), UL_Policy_History.csv in unit_linked mode and the Report.html run report.

    Parameters
    ----------
    conf: Configuration
        The names of the input files
    settings: Settings
        The run parameters
    dates_of_interest: pd.Series
        Every projection date, the first one first
    scenario: Optional[Scenario]
        The bad and good years of the markets, or None for a normal run
    output_path: str
        The folder for the results. It must exist, with the Run.csv that the report reads

    Returns
    -------
    None

    Raises
    ------
    ImportError
        If an LLM is the manager and the anthropic package is not installed or too old
    ManagerCallError
        If an LLM is the manager and no Anthropic account is set up
    AssetsExhaustedError
        If the assets run out: every position is sold and the bank account is still overdrawn.
        Results.csv, New_Bonds.csv, Manager_Decisions.csv and Scenario.csv then hold the periods up
        to that date, and the other files are not written
    RuntimeError
        If an LLM is the manager and a call fails. The four files then hold the periods before
        that date
    """
    cash_portfolio_file = conf.input_cash_portfolio
    equity_portfolio_file = conf.input_equity_portfolio
    liability_cashflow_file = conf.input_liability_cashflow
    corporate_bond_portfolio_file = conf.input_corporate_bond_portfolio
    government_bond_portfolio_file = conf.input_government_bond_portfolio
    index_portfolio_file = conf.input_index_portfolio
    allocation_bands_file = conf.input_allocation_bands
    new_corporate_bonds_file = conf.input_new_corporate_bonds
    new_government_bonds_file = conf.input_new_government_bonds
    use_unit_linked = settings.liability_mode == "unit_linked"

    # Import risk free rate curve
    logger.info("Importing risk free rate curve")
    _, curve_country, extra_param, _ = import_SWEiopa(
        param_file=settings.EIOPA_param_file,
        curves_file=settings.EIOPA_curves_file,
        country=settings.country,
    )
    
    # Curves object with information about term structure
    curves = Curves(float(extra_param["UFR"])/100, settings.precision, settings.tau, settings.modelling_date,
                    settings.country)
    logger.info("Process risk free rate curve")
    curves.set_observed_term_structure(
    maturity_vec=np.asarray(curve_country.index, dtype=np.float64),
    yield_vec=np.asarray(curve_country, dtype=np.float64))
 
    logger.info("Calculate 1-year forward rate")
    curves.calc_fwd_rates()
    logger.info("Calculate projected spot rates")
    curves.project_forward_rate(settings.n_proj_years+1)
    logger.info("Calculate calibration parameter alpha")
    curves.calibrate_projected(settings.n_proj_years+1, 0.05, 0.5, 1000)
    # Here and not in the main loop, in which the curves are never changed
    for proj_year, projection_date in enumerate(dates_of_interest.tolist(), start=1):
        year = scenario.years.get(projection_date) if scenario is not None else None
        if year is not None and year.interest_rate is not None:
            logger.info(f"Change the yields by {year.interest_rate} from {projection_date} on")
            curves.change_yields(proj_year, year.interest_rate)
 
    logger.info("Import cash portfolio")
    cash = get_cash(cash_portfolio_file)
    
    logger.info("Import equities")
    equity_input_generator = get_equity_share(equity_portfolio_file) # Create generator that contains all equity positions
    eq_input = {equity_share.asset_id: equity_share for equity_share in equity_input_generator}

    logger.info("Import corporate bonds")
    bonds: List[FixedCouponBond] = list(get_corporate_bonds(corporate_bond_portfolio_file))
    logger.info("Import government bonds")
    bonds += get_government_bonds(government_bond_portfolio_file)
    # Both bond types share the bond DataFrames, so this raises if an asset id is used twice
    bond_input = bonds_by_asset_id(bonds)

    logger.info("Create equity portfolio")
    eq_ptf = EquitySharePortfolio(eq_input)

    logger.info("Create bond portfolio")
    bd_ptf = BondPortfolio(bond_input)
    # Rows of each bond type in the bond DataFrames, for the market value of each type
    corp_ids = bd_ptf.asset_ids_of(CorpBond)
    gov_ids = bd_ptf.asset_ids_of(GovBond)

    logger.info("Import total return indices")
    # indices_by_asset_id raises if two indices share an asset id
    ix_ptf = TotalReturnIndexPortfolio(indices_by_asset_id(get_total_return_indices(index_portfolio_file)))
    # Each asset class has its own DataFrames, but an asset id names one position across the
    # whole portfolio, so no two asset classes may use the same id
    check_unique_asset_ids({"equity": eq_input, "bond": bond_input, "index": ix_ptf.indices})
    # The sector of every position, looked up by asset id. Newly issued bonds are added when bought
    asset_sectors: Dict[str, Sector] = {**eq_ptf.sectors(), **bd_ptf.sectors(), **ix_ptf.sectors()}
    # The asset class of every position, for the allocation bands. Kept up to date like the sectors
    position_asset_classes: Dict[str, AssetClass] = {
        **{asset_id: AssetClass.EQUITY for asset_id in eq_input},
        **{asset_id: AssetClass.CORPORATE_BOND for asset_id in corp_ids},
        **{asset_id: AssetClass.GOVERNMENT_BOND for asset_id in gov_ids},
        **{asset_id: AssetClass.TOTAL_RETURN_INDEX for asset_id in ix_ptf.indices},
    }

    logger.info("Import strategic asset allocation bands")
    # Raises if the bands are invalid or could never be met together
    bands = get_allocation_bands(allocation_bands_file)
    logger.info(f"{len(bands.bands())} allocation bands set")

    logger.info("Import terms of newly issued corporate bonds")
    new_corporate_terms = get_new_corporate_bonds(new_corporate_bonds_file)
    logger.info("Import terms of newly issued government bonds")
    new_government_terms = get_new_government_bonds(new_government_bonds_file)

    logger.info("Create dictionary of cash flows and dates for equities")
    div_dict = eq_ptf.create_dividend_flows(modelling_date = settings.modelling_date, end_date = settings.end_date)
    # No terminal flows: equities are not sold at the end of the run but held at market value

    logger.info("Create dictionary of cash flows and dates for corporate and government bonds")
    cpn_flows = bd_ptf.create_coupon_flows(modelling_date=settings.modelling_date)
    not_flows = bd_ptf.create_maturity_flows()

    logger.info("Find all asset cash flow dates for equities")
    unique_div_dates = eq_ptf.unique_dates_profile(div_dict)

    logger.info("Find all asset cash flow dates for corporate and government bonds")
    unique_cpn_dates = bd_ptf.unique_dates_profile(cpn_flows)
    unique_not_dates = bd_ptf.unique_dates_profile(not_flows)

    ul_ptf: Optional[UnitLinkedPortfolio] = None
    ul_fund: Optional[UnitLinkedFund] = None
    society: Optional[Society] = None
    ul_policies: Dict[int, UnitLinkedPolicy] = {}
    company_account = pd.DataFrame()

    ul_mv_df = ul_gv_df = ul_premium_df = pd.DataFrame([])
    # The policies sold during the run have their own tables, as the results also show their reserve
    nb_profile: List[NewBusinessPolicy] = []
    nb_policies: Dict[int, UnitLinkedPolicy] = {}
    nb_tables = PolicyTables(mv=pd.DataFrame(), gv=pd.DataFrame(), premium=pd.DataFrame())
    next_policy_id = 1
    unique_liabilities_dates: List[date] = []
    liab_df = pd.DataFrame()
    nb_cash_flow = NewBusinessCashFlow(premium=0.0, payment=0.0)

    if use_unit_linked:
        logger.info("Load unit-linked policies, fund parameters, and mortality")
        ul_policies = {
            p.policy_id: p for p in get_unit_linked_policies(conf.input_unit_linked_policies)
        }
        ul_ptf = UnitLinkedPortfolio(ul_policies)
        ul_fund = get_unit_linked_fund(conf.input_unit_linked_fund)
        society = get_society(conf.input_mortality)
        ul_mv_df, ul_gv_df, ul_premium_df = ul_ptf.init_policy_state_to_dataframe(
            modelling_date=settings.modelling_date
        )
        logger.info("Load the unit-linked policies sold on every projection date")
        nb_profile = get_unit_linked_new_business(conf.input_unit_linked_new_business)
        logger.info(f"{len(nb_profile)} new unit-linked policies on every projection date")
        nb_mv_df, nb_gv_df, nb_premium_df = UnitLinkedPortfolio(nb_policies).init_policy_state_to_dataframe(
            modelling_date=settings.modelling_date
        )
        nb_tables = PolicyTables(mv=nb_mv_df, gv=nb_gv_df, premium=nb_premium_df)
        next_policy_id = max(ul_policies, default=0) + 1
        company_account = pd.DataFrame(data=[0.0], columns=[settings.modelling_date])
    else:
        logger.info("Load all liability cash flows")
        liabilities = get_liability(liability_cashflow_file)
        logger.info("Load all liability cash flow dates")
        unique_liabilities_dates = liabilities.unique_dates_profile()
        liab_df = create_liabilities_df(liabilities)
        logger.info("Load the cash flows of new business")
        nb_cash_flow = get_cashflow_new_business(conf.input_cashflow_new_business)
        logger.info(
            f"New business on every projection date: premium {nb_cash_flow.premium:,.2f}, "
            f"payment {nb_cash_flow.payment:,.2f}"
        )

    ### -------- PREPARE INITIAL DATA FRAMES --------###
    logger.info("Initialize market dataframes")
    eq_price_df, eq_growth_df, eq_units_df = eq_ptf.init_equity_portfolio_to_dataframe(
        modelling_date=settings.modelling_date
    )
    bd_price_df, bd_zspread_df, bd_units_df = bd_ptf.init_bond_portfolio_to_dataframe(
        modelling_date=settings.modelling_date
    )
    # The growth rate of each index is already net of its own index fee
    ix_price_df, ix_growth_df, ix_units_df = ix_ptf.init_index_portfolio_to_dataframe(
        modelling_date=settings.modelling_date
    )

    bank_account = pd.DataFrame(data=[cash.bank_account], columns=[settings.modelling_date])

    # Note that it is assumed liabilities not paid at modelling date

    ### -------- PREPARE DATA STRUCTURES WITH CASH FLOWS -------- ###
    # Dataframe with equity dividend cash flows
    div_df = create_cashflow_dataframe(cf_dict = div_dict, unique_dates = unique_div_dates)

    # Dataframe with bond coupon cash flows
    cpn_df = create_cashflow_dataframe(cf_dict = cpn_flows, unique_dates = unique_cpn_dates)

    # Dataframe with bond notional cash flows
    not_df = create_cashflow_dataframe(cf_dict = not_flows, unique_dates = unique_not_dates)

    ### -------- PREPARE OUTPUT DATA FRAMES --------###
    prev_mkt_value = portfolio_market_value(
        [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
        settings.modelling_date,
    )

    ul_reserve_t0 = None
    policy_history: List[Dict[str, object]] = []
    if use_unit_linked and ul_ptf is not None:
        ul_reserve_t0 = ul_ptf.total_reserve(ul_mv_df, settings.modelling_date)
        policy_history += record_policy_history(settings.modelling_date, ul_mv_df, [], ul_policies)

    ini_out: Dict[str, List[Optional[float]]] = {
        "Start cash": [None], 
        "End cash":[cash.bank_account], 
        "Start market value":[None], 
        "After growth market value":[None],
        "End market value":[prev_mkt_value], 
        "Portfolio return":[None],
        "Dividend cash flow":[None],
        "Coupon cash flow":[None],
        "Notional cash flow":[None],
        "Liability cash flow":[None],
        "UL gross premium cash flow": [None],
        "UL entry fee cash flow": [None],
        "UL admin fee cash flow": [None],
        "UL mortality cash flow": [None],
        "UL lapse cash flow": [None],
        "UL reserve": [ul_reserve_t0],
        "Company account": [0.0 if use_unit_linked else None],
        "UL policies in force": [
            ul_mv_df[settings.modelling_date].shape[0] if use_unit_linked else 0
        ],
        "UL deaths": [None],
        "UL lapses": [None],
        "Equity market value": [holdings_market_value(eq_price_df, eq_units_df, settings.modelling_date)],
        "Bond market value": [holdings_market_value(bd_price_df, bd_units_df, settings.modelling_date)],
        "Cash before trade": [None],
        "Remaining liability payments": [
            None if use_unit_linked else remaining_liability_payments(liab_df)
        ],
        "UL return credited": [None],
        "Government bond market value": [
            holdings_market_value(bd_price_df.loc[gov_ids], bd_units_df.loc[gov_ids], settings.modelling_date)
        ],
        "Corporate bond market value": [
            holdings_market_value(bd_price_df.loc[corp_ids], bd_units_df.loc[corp_ids], settings.modelling_date)
        ],
        "Index market value": [holdings_market_value(ix_price_df, ix_units_df, settings.modelling_date)],
        }
    # One column per sector, after all the others and in reporting order, also for an empty sector
    for sector, market_value in sector_market_values(
        [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
        asset_sectors,
        settings.modelling_date,
    ).items():
        ini_out[sector_column(sector)] = [market_value]
    # No rebalancing at the modelling date: the portfolio is as given, and may start outside its bands
    ini_out["Band rebalancing sales"] = [None]
    ini_out["Allocation bands breached"] = [
        len(
            allocation_band_breaches(
                [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
                position_asset_classes,
                asset_sectors,
                bands,
                settings.modelling_date,
            )
        )
    ]
    ini_out["New corporate bond purchases"] = [None]
    ini_out["New government bond purchases"] = [None]
    # No policies are sold at the modelling date, only on the projection dates
    ini_out["UL new business premium cash flow"] = [None]
    ini_out["UL new policies"] = [None]
    ini_out["UL new business reserve"] = [0.0 if use_unit_linked else None]
    ini_out["New business premium cash flow"] = [None]
    ini_out["New business payment cash flow"] = [None]
    ini_out["UL guaranteed value"] = [
        ul_ptf.total_guaranteed_value(ul_gv_df, settings.modelling_date) if ul_ptf is not None else None
    ]
    ini_out["UL guarantee shortfall"] = [
        ul_ptf.guarantee_shortfall(ul_mv_df, ul_gv_df, settings.modelling_date) if ul_ptf is not None else None
    ]
    # Nobody dies or lapses at the modelling date, and the company account starts at 0
    ini_out["UL mortality guarantee cash flow"] = [None]
    ini_out["UL lapse guarantee cash flow"] = [None]
    ini_out["Company account after guarantee shortfall"] = [
        0.0 - ul_ptf.guarantee_shortfall(ul_mv_df, ul_gv_df, settings.modelling_date) if ul_ptf is not None else None
    ]

    summary_df = pd.DataFrame(data = ini_out, index=[settings.modelling_date]) 

    # Asks an LLM for a decision, if manager_mode is "llm"
    ask_manager: Optional[Callable[[ManagerSummary], ManagerDecision]] = None
    if settings.manager_mode == "llm":
        logger.info("Set up the LLM that plays the manager")
        # Imported here, because only this mode needs the anthropic package
        from osem.LLMManagerClass import LLMManager
        ask_manager = LLMManager(get_manager_settings(conf.input_manager_settings, conf.input_manager_character)).decide
    # The return of every asset class in each period so far, to show to the LLM
    returns_by_date: Dict[date, AssetReturns] = {}
    # The decisions to follow, by date, if manager_mode is "replay"
    replayed_decisions: Dict[date, ManagerDecision] = {}
    if settings.manager_mode == "replay":
        logger.info("Import the manager's decisions")
        # The run ends on the last date, so there is nothing left to decide on it
        replayed_decisions = get_manager_decisions(conf.input_manager_decisions, dates_of_interest.tolist()[:-1])
    # Every decision with the mix that was used, for Manager_Decisions.csv
    manager_decisions: List[Tuple[ManagerDecision, AssetMix]] = []

    previous_date: date = settings.modelling_date

    # --------- TIME 0 PREPARATIONS TO START THE MAIN LOOP --------

    proj_period = 0

    logger.info("Calibrate corporate and government bond z-spreads")
    bd_zspread_df=bd_ptf.calibrate_bond_portfolio(zspread_df=bd_zspread_df, settings=settings, proj_period=proj_period, curves=curves)

    logger.info("Take the spreads of newly issued bonds from the starting portfolio")
    # Stops the run if a row of the new bond files has no starting bonds to take its spread from
    new_bond_assumptions = derive_new_bond_assumptions(
        bond_portfolio=bd_ptf,
        zspreads=bd_zspread_df[settings.modelling_date],
        market_values=bd_price_df[settings.modelling_date] * bd_units_df[settings.modelling_date],
        corporate_terms=new_corporate_terms,
        government_terms=new_government_terms,
    )
    for sector, spread in new_bond_assumptions.corporate_spreads.items():
        share = new_bond_assumptions.corporate_shares[sector]
        logger.info(f"New {sector} corporate bonds: spread {spread:.6f}, share {share:.4f}")
    if new_bond_assumptions.government_spread is not None:
        logger.info(f"New government bonds: spread {new_bond_assumptions.government_spread:.6f}")
    # Every new bond as it was bought, for New_Bonds.csv
    issued_bonds: List[Union[CorpBond, GovBond]] = []

    # --------- START MAIN LOOP THAT MOVES FORWARD IN TIME --------
    logger.info("Start main loop")
    current_date: date
    for current_date in dates_of_interest.values:
        logger.info("Set last period's values as initial point for this period")
        init_mkt_value = portfolio_market_value(
            [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
            previous_date,
        )
        # Units held at the end of the last period, until this period's trades change them
        eq_units_df[current_date] = eq_units_df[previous_date]
        bd_units_df[current_date] = bd_units_df[previous_date]
        ix_units_df[current_date] = ix_units_df[previous_date]
    
        bank_account[current_date] = bank_account[previous_date]
        if use_unit_linked:
            company_account[current_date] = company_account[previous_date]
        
        summary_df.loc[current_date, "Start cash"] = float(bank_account[previous_date].iloc[0])
        summary_df.loc[current_date, "Start market value"] = float(init_mkt_value)

        logger.info("Calculate the fraction of time to move forward")
        time_frac = (current_date - previous_date).days / 365.25

        # What the scenario changes in this period; nothing in a normal year
        changes = ScenarioYear()
        if scenario is not None:
            changes = scenario.years.get(current_date, changes)
        if changes.equity is not None:
            logger.info("Adjust the dividends to the price change of the scenario")
            div_df = scale_dividends(
                dividends=div_df,
                price_change=changes.equity,
                growth_rate=eq_growth_df[settings.modelling_date],
                previous_date=previous_date,
                current_date=current_date,
                time_frac=time_frac,
            )

        # -------- WHICH ASSET/LIABILITY FLOWS EXIRED IN THIS PERIOD AND ADD TO BANK ACCOUNT --------
        # The flows of equities, bonds and indices before those of this period are removed below
        asset_cash_flows = [[div_df], [cpn_df, not_df], []]
        # Asset cash flows paid out this period; added back to market value for the total return
        asset_income = 0.0

        logger.info("Calculate expired dividends, remove them from cash flows and add to bank account")
        cash, div_df, unique_div_dates = process_expired_cf(unique_dates = unique_div_dates, expiration_date = current_date, cash_flows = div_df, units = eq_units_df)
        summary_df.loc[current_date, "Dividend cash flow"] = float(cash)
        bank_account[current_date] += cash
        asset_income += cash

        logger.info("Calculate expired coupons, remove them from cash flows and add to bank account")
        cash, cpn_df, unique_cpn_dates = process_expired_cf(unique_dates = unique_cpn_dates, expiration_date = current_date, cash_flows = cpn_df, units = bd_units_df)
        summary_df.loc[current_date, "Coupon cash flow"] = float(cash)
        bank_account[current_date] += cash
        asset_income += cash

        logger.info("Calculate expired notional flows, remove them from cash flows and add to bank account")
        matured_bd_ids = find_terminated_positions(unique_dates = unique_not_dates, expiration_date = current_date, cash_flows = not_df)
        cash, not_df, unique_not_dates = process_expired_cf(unique_dates = unique_not_dates, expiration_date = current_date, cash_flows = not_df, units = bd_units_df)
        summary_df.loc[current_date, "Notional cash flow"] = float(cash)
        bank_account[current_date] += cash
        asset_income += cash

        if not use_unit_linked:
            logger.info("Calculate expired liability flows, remove them from cash flows and take them out of bank account")
            cash, liab_df, unique_liabilities_dates = process_expired_liab(unique_liabilities_dates, current_date, liab_df)
            
            summary_df.loc[current_date, "Liability cash flow"] = -float(cash)
            summary_df.loc[current_date, "Remaining liability payments"] = remaining_liability_payments(liab_df)
            bank_account[current_date] -= cash

            logger.info("Add the premium of new business to bank account and take out its payment")
            summary_df.loc[current_date, "New business premium cash flow"] = nb_cash_flow.premium
            # Subtracted from 0.0, because -payment would be saved as -0.0 when there is no payment
            summary_df.loc[current_date, "New business payment cash flow"] = 0.0 - nb_cash_flow.payment
            bank_account[current_date] += nb_cash_flow.premium - nb_cash_flow.payment

        # ------- CALCULATE GROWTH OF ASSET VALUE IN THIS PERIOD --------
        logger.info("Calculate market value of portfolio after stock growth")
        if changes.equity is None:
            eq_price_df = grow_prices(
                price=eq_price_df,
                growth_rate=eq_growth_df[settings.modelling_date],
                previous_date=previous_date,
                current_date=current_date,
                time_frac=time_frac,
            )
        else:
            eq_price_df = set_price_change(eq_price_df, changes.equity, previous_date, current_date)

        logger.info("Calculate index levels in new period")
        if changes.total_return_index is None:
            ix_price_df = grow_prices(
                price=ix_price_df,
                growth_rate=ix_growth_df[settings.modelling_date],
                previous_date=previous_date,
                current_date=current_date,
                time_frac=time_frac,
            )
        else:
            ix_price_df = set_price_change(ix_price_df, changes.total_return_index, previous_date, current_date)

        if changes.corporate_spread is not None:
            logger.info("Change the spreads of the corporate bonds, also of those issued from now on")
            bd_zspread_df = change_spreads(bd_zspread_df, corp_ids, changes.corporate_spread)
            new_bond_assumptions = new_bond_assumptions.with_corporate_spread_change(changes.corporate_spread)

        logger.info("Calculate market value of fixed income portfolio in new period")
        bd_price_df[current_date] = bd_price_df[previous_date]
        
        # proj_period counts completed periods, so current_date is projection year proj_period + 1.
        # The projected curve for that year has maturities measured from current_date.
        bd_price_df = bd_ptf.price_bond_portfolio(coupon_df = cpn_df,
                                                  notional_df = not_df,
                                                  proj_period = proj_period + 1,
                                                  curves = curves, 
                                                  bond_zspread_df = bd_zspread_df, 
                                                  bond_price_df = bd_price_df, 
                                                  date_of_interest = current_date)

        total_market_value: float = portfolio_market_value(
            [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
            current_date,
        )
        
        portfolio_return: float = portfolio_total_return(
            start_market_value=prev_mkt_value,
            end_market_value=total_market_value,
            asset_income=asset_income,
        )
        summary_df.loc[current_date, "After growth market value"] = float(total_market_value)
        summary_df.loc[current_date, "Portfolio return"] = portfolio_return
        if ask_manager is not None:
            returns_by_date[current_date] = asset_class_returns(
                asset_classes=[
                    Holdings(eq_price_df, eq_units_df),
                    Holdings(bd_price_df, bd_units_df),
                    Holdings(ix_price_df, ix_units_df),
                ],
                cash_flows=asset_cash_flows,
                position_asset_classes=position_asset_classes,
                previous_date=previous_date,
                current_date=current_date,
            )

        if use_unit_linked:
            assert ul_ptf is not None and ul_fund is not None and society is not None
            # The lapse rate and the death rates of this period, for the opening and the sold policies.
            # New objects, as the usual rates have to come back when the scenario changes them back
            period_fund, period_society = ul_fund, society
            if scenario is not None:
                period_fund = ul_fund.with_lapse_stress(scenario.lasting_change("Lapse_Stress", current_date))
                period_society = society.with_mortality_stress(scenario.lasting_change("Mortality_Stress", current_date))
            logger.info("Process unit-linked period (capitalize, premiums, guarantees, fees, mortality, lapse)")
            ul_mv_df, ul_gv_df, ul_premium_df, ul_cfs, ul_exits = process_unit_linked_period(
                current_date=current_date,
                previous_date=previous_date,
                portfolio_return=portfolio_return,
                time=time_frac,
                mv_df=ul_mv_df,
                gv_df=ul_gv_df,
                premium_df=ul_premium_df,
                policies=ul_policies,
                fund=period_fund,
                society=period_society,
                random_seed=settings.random_seed,
                proj_period=proj_period
            )
            logger.info("Process the unit-linked policies sold in earlier periods")
            nb_mv_df, nb_gv_df, nb_premium_df, nb_cfs, nb_exits = process_unit_linked_period(
                current_date=current_date,
                previous_date=previous_date,
                portfolio_return=portfolio_return,
                time=time_frac,
                mv_df=nb_tables.mv,
                gv_df=nb_tables.gv,
                premium_df=nb_tables.premium,
                policies=nb_policies,
                fund=period_fund,
                society=period_society,
                random_seed=settings.random_seed,
                proj_period=proj_period,
            )
            # The results cover both groups of policies
            ul_cfs = {name: amount + nb_cfs[name] for name, amount in ul_cfs.items()}

            logger.info("Sell this period's new unit-linked policies")
            # They join at the end of the period, so their first return, yearly premium, admin fee
            # and chance of death or lapse come in the next one
            new_policies = create_new_policies(nb_profile, current_date, next_policy_id)
            next_policy_id += len(new_policies)
            nb_tables, nb_policies = add_new_policies(
                current_date=current_date,
                policy_tables=PolicyTables(mv=nb_mv_df, gv=nb_gv_df, premium=nb_premium_df),
                policies=nb_policies,
                new_policies=new_policies,
            )
            initial_premium, initial_entry_fee = new_business_premium(new_policies, ul_fund)
            ul_cfs["entry_fee"] += initial_entry_fee
            ul_cfs["in_force"] += len(new_policies)

            bank_account[current_date] += ul_cfs["gross_premium"] + initial_premium
            bank_account[current_date] -= ul_cfs["death"] + ul_cfs["surrender"]
            # The fees leave the fund: they move to the company account, which trade() never invests
            fees = ul_cfs["entry_fee"] + ul_cfs["admin_fee"]
            bank_account[current_date] -= fees
            company_account[current_date] += fees
            # The insurer pays what the guarantees are above the policies' MV. This never passes through
            # the bank account, so it changes nothing in the fund. The company account may go below zero
            company_account[current_date] -= ul_cfs["death_guarantee"] + ul_cfs["lapse_guarantee"]
            company_balance = float(company_account[current_date].iloc[0])
            if company_balance < 0 <= float(company_account[previous_date].iloc[0]):
                logger.warning(
                    f"The company account fell below zero on {current_date}: "
                    "the guarantees have cost more than all the fees so far"
                )

            policy_history += record_policy_history(current_date, ul_mv_df, ul_exits, ul_policies)
            policy_history += record_policy_history(current_date, nb_tables.mv, nb_exits, nb_policies)

            summary_df.loc[current_date, "UL return credited"] = ul_cfs["return_credited"]
            summary_df.loc[current_date, "UL gross premium cash flow"] = ul_cfs["gross_premium"]
            summary_df.loc[current_date, "UL entry fee cash flow"] = ul_cfs["entry_fee"]
            summary_df.loc[current_date, "UL admin fee cash flow"] = ul_cfs["admin_fee"]
            summary_df.loc[current_date, "UL mortality cash flow"] = -ul_cfs["death"]
            summary_df.loc[current_date, "UL lapse cash flow"] = -ul_cfs["surrender"]
            nb_reserve = ul_ptf.total_reserve(nb_tables.mv, current_date)
            summary_df.loc[current_date, "UL reserve"] = ul_ptf.total_reserve(ul_mv_df, current_date) + nb_reserve
            summary_df.loc[current_date, "Company account"] = company_balance

            summary_df.loc[current_date, "UL policies in force"] = ul_cfs["in_force"]
            summary_df.loc[current_date, "UL deaths"] = ul_cfs["deaths"]
            summary_df.loc[current_date, "UL lapses"] = ul_cfs["lapses"]
            summary_df.loc[current_date, "UL new business premium cash flow"] = initial_premium
            summary_df.loc[current_date, "UL new policies"] = len(new_policies)
            summary_df.loc[current_date, "UL new business reserve"] = nb_reserve
            # What the guarantees of the policies still in force promise, and how far that is above their MV
            summary_df.loc[current_date, "UL guaranteed value"] = ul_ptf.total_guaranteed_value(
                ul_gv_df, current_date
            ) + ul_ptf.total_guaranteed_value(nb_tables.gv, current_date)
            shortfall = ul_ptf.guarantee_shortfall(
                ul_mv_df, ul_gv_df, current_date
            ) + ul_ptf.guarantee_shortfall(nb_tables.mv, nb_tables.gv, current_date)
            summary_df.loc[current_date, "UL guarantee shortfall"] = shortfall
            summary_df.loc[current_date, "UL mortality guarantee cash flow"] = -ul_cfs["death_guarantee"]
            summary_df.loc[current_date, "UL lapse guarantee cash flow"] = -ul_cfs["lapse_guarantee"]
            # What the insurer would have left if it set the shortfall aside. No money moves for this
            summary_df.loc[current_date, "Company account after guarantee shortfall"] = company_balance - shortfall

        # Matured bonds have no remaining flows and reprice to zero; close them so trade()
        # does not keep scaling units of positions that no longer exist.
        logger.info("Close bond positions whose notional was repaid")
        bd_units_df = liquidate_positions(units = bd_units_df, asset_ids = matured_bd_ids, current_date = current_date)

        logger.info("Trading of excess/deficit liquidity, rebalancing")
        summary_df.loc[current_date, "Cash before trade"] = float(bank_account[current_date].iloc[0])
        # Proportional trading without factors. On the last date the run ends with the portfolio
        # as held: a shortfall is still covered by selling, but surplus cash is not invested.
        (eq_units_df, bd_units_df, ix_units_df), bank_account = trade(
            current_date=current_date,
            bank_account=bank_account,
            asset_classes=[
                Holdings(eq_price_df, eq_units_df),
                Holdings(bd_price_df, bd_units_df),
                Holdings(ix_price_df, ix_units_df),
            ],
            invest_surplus=current_date != settings.end_date,
        )

        holdings = [
            Holdings(eq_price_df, eq_units_df),
            Holdings(bd_price_df, bd_units_df),
            Holdings(ix_price_df, ix_units_df),
        ]
        issuable_shares = new_bond_assumptions.issuable_shares()
        tradable = tradable_cells(holdings, position_asset_classes, asset_sectors, issuable_shares, current_date)
        limits = manager_limits(bands, tradable)
        decision = replayed_decisions.get(current_date)  # None on the last date, and without a replay
        invested = portfolio_market_value(holdings, current_date)
        # Nothing is left to decide on the last date, or after every asset had to be sold
        if ask_manager is not None and current_date != settings.end_date and invested > 0:
            logger.info("Ask the manager for the mix of asset classes")
            ten_year_yield = curves.retrieve_rates(proj_period + 1, np.array([10.0]), "Yield", 0.0)
            assert ten_year_yield is not None
            summary = ManagerSummary(
                summary_date=current_date,
                assets=invested + float(bank_account[current_date].iloc[0]),
                liability_name=(
                    "Value of the policies" if use_unit_linked else "Present value of the payments still due to customers"
                ),
                liability_value=(
                    float(summary_df["UL reserve"].loc[current_date])
                    if use_unit_linked
                    else discounted_liability_payments(liab_df, current_date, proj_period + 1, curves)
                ),
                cash_invested=float(summary_df["Cash before trade"].loc[current_date]),
                risk_free_yield=float(ten_year_yield["Yield"].iloc[0]),
                new_bond_spread=new_bond_assumptions.average_corporate_spread(),
                weights={
                    asset_class: value / invested
                    for asset_class, value in asset_class_market_values(
                        holdings, position_asset_classes, current_date
                    ).items()
                },
                limits=limits,
                returns=dict(returns_by_date),
                decisions=list(manager_decisions),
            )
            try:
                decision = ask_manager(summary)
            except ManagerCallError as error:
                # Keep the periods before this one, and the decisions that were already paid for
                save_results(output_path, summary_df.drop(index=[current_date]), issued_bonds, manager_decisions, scenario)
                logger.error(f"The manager gave no decision on {current_date}; the run stops")
                raise RuntimeError(
                    f"The manager gave no decision on {current_date}. {error}. Results.csv and "
                    f"Manager_Decisions.csv hold the periods up to {previous_date}."
                ) from error
        if decision is None:
            logger.info("Rebalance to the strategic asset allocation bands")
            # Cash-neutral, so also on the last date: sells what is above its band to buy what is below
            band_rebalance = rebalance_to_bands(
                current_date=current_date,
                bank_account=bank_account,
                asset_classes=holdings,
                position_asset_classes=position_asset_classes,
                asset_sectors=asset_sectors,
                bands=bands,
                issuable_shares=issuable_shares,
            )
        else:
            logger.info("Rebalance to the mix of asset classes that the manager chose")
            mix = closest_mix(decision.weights, limits)
            manager_decisions.append((decision, mix))
            logger.info(", ".join(f"{asset_class} {weight:.2%}" for asset_class, weight in mix.items()))
            band_rebalance, mix_reached = rebalance_to_mix(
                current_date=current_date,
                bank_account=bank_account,
                asset_classes=holdings,
                position_asset_classes=position_asset_classes,
                asset_sectors=asset_sectors,
                bands=bands,
                mix=mix,
                issuable_shares=issuable_shares,
            )
            if not mix_reached:
                logger.warning(
                    f"On {current_date} the portfolio could not be brought to the manager's mix, because of the "
                    "sector bands. It was only brought back inside the bands"
                )
        eq_units_df, bd_units_df, ix_units_df = band_rebalance.units
        bank_account = band_rebalance.bank_account
        for band in band_rebalance.breaches:
            logger.warning(
                f"On {current_date} the {band.group} weight could not be brought inside its band "
                f"({band.min_weight} to {band.max_weight})"
            )

        logger.info("Buy newly issued bonds where rebalancing has to buy bonds")
        # The money for them is still in the bank account. Nothing is bought, and nothing changes
        # here, on a date when no bonds are needed or when the new bond files hold only a header
        new_bonds = create_new_bonds(
            purchases=band_rebalance.purchases,
            corporate_terms=new_corporate_terms,
            government_terms=new_government_terms,
            assumptions=new_bond_assumptions,
            issue_date=current_date,
            proj_period=proj_period + 1,  # The projection year of current_date, as for the repricing
            curves=curves,
        )
        bond_tables, bank_account = add_new_bonds(
            current_date=current_date,
            bank_account=bank_account,
            bond_tables=BondTables(
                price=bd_price_df, zspread=bd_zspread_df, units=bd_units_df, coupons=cpn_df, notionals=not_df
            ),
            new_bonds=new_bonds,
        )
        bd_price_df = bond_tables.price
        bd_zspread_df = bond_tables.zspread
        bd_units_df = bond_tables.units
        cpn_df = bond_tables.coupons
        not_df = bond_tables.notionals
        unique_cpn_dates = cast(List[date], cpn_df.columns.tolist())
        unique_not_dates = cast(List[date], not_df.columns.tolist())
        issued_bonds += new_bonds
        # Every lookup by asset id that was made before the loop needs the new bonds too
        for new_bond in new_bonds:
            bd_ptf.add(new_bond)
        corp_ids = bd_ptf.asset_ids_of(CorpBond)
        gov_ids = bd_ptf.asset_ids_of(GovBond)
        asset_sectors.update(bd_ptf.sectors())
        position_asset_classes.update({asset_id: AssetClass.CORPORATE_BOND for asset_id in corp_ids})
        position_asset_classes.update({asset_id: AssetClass.GOVERNMENT_BOND for asset_id in gov_ids})
        logger.info(f"Bought {len(new_bonds)} newly issued bonds for {sum(band_rebalance.purchases.values()):,.2f}")

        logger.info("Log final positions and prepare for entering next modelling period")
        summary_df.loc[current_date, "End cash"] = float(bank_account[current_date].iloc[0])
        summary_df.loc[current_date, "End market value"] = portfolio_market_value(
            [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
            current_date,
        )
        summary_df.loc[current_date, "Equity market value"] = holdings_market_value(eq_price_df, eq_units_df, current_date)
        summary_df.loc[current_date, "Bond market value"] = holdings_market_value(bd_price_df, bd_units_df, current_date)
        summary_df.loc[current_date, "Government bond market value"] = holdings_market_value(
            bd_price_df.loc[gov_ids], bd_units_df.loc[gov_ids], current_date
        )
        summary_df.loc[current_date, "Corporate bond market value"] = holdings_market_value(
            bd_price_df.loc[corp_ids], bd_units_df.loc[corp_ids], current_date
        )
        summary_df.loc[current_date, "Index market value"] = holdings_market_value(ix_price_df, ix_units_df, current_date)
        for sector, market_value in sector_market_values(
            [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
            asset_sectors,
            current_date,
        ).items():
            summary_df.loc[current_date, sector_column(sector)] = market_value
        summary_df.loc[current_date, "Band rebalancing sales"] = band_rebalance.sales
        summary_df.loc[current_date, "Allocation bands breached"] = len(band_rebalance.breaches)
        summary_df.loc[current_date, "New corporate bond purchases"] = band_rebalance.purchases_of(AssetClass.CORPORATE_BOND)
        summary_df.loc[current_date, "New government bond purchases"] = band_rebalance.purchases_of(AssetClass.GOVERNMENT_BOND)

        previous_date = current_date
        prev_mkt_value = portfolio_market_value(
            [Holdings(eq_price_df, eq_units_df), Holdings(bd_price_df, bd_units_df), Holdings(ix_price_df, ix_units_df)],
            current_date,
        )

        end_cash = float(bank_account[current_date].iloc[0])
        if assets_exhausted(market_value=prev_mkt_value, cash=end_cash):
            # Keep the periods run so far, so the path to the shortfall can be traced
            save_results(output_path, summary_df, issued_bonds, manager_decisions, scenario)
            logger.error(f"The assets ran out on {current_date}; Results.csv holds the periods up to then")
            raise AssetsExhaustedError(
                f"The assets ran out on {current_date}: every position was sold to pay this period's "
                f"outflows and the bank account is still {end_cash:,.2f}. The model cannot continue "
                f"without assets. Check that the assets at the modelling date cover the liabilities "
                f"(in unit_linked mode, the policies' MV). Results.csv holds the periods up to {current_date}."
            )

        proj_period+=1

    logger.info("Main loop finished, saving results")
    save_results(output_path, summary_df, issued_bonds, manager_decisions, scenario)
    # The bands the run used, for the report's breach check
    bands.to_frame().to_csv(os.path.join(output_path, "Allocation_Bands.csv"), index=False)
    if use_unit_linked:
        # Listed so that the file keeps its header even when there are no policies
        pd.DataFrame(
            policy_history,
            columns=["Date", "Policy_ID", "Is_Guaranteed", "Closing_MV", "Exit_Type", "Amount_Paid", "Guarantee_Paid"],
        ).to_csv(os.path.join(output_path, "UL_Policy_History.csv"), index=False)
    # After the csv files are saved, so a problem with the report cannot lose the results
    logger.info("Create run report")
    create_report(output_path)
    logger.info("Run completed")


def run_all_scenarios(
    conf: Configuration,
    settings: Settings,
    dates_of_interest: pd.Series,
    scenarios: Dict[str, Scenario],
    run: RunRecord,
) -> None:
    """
    Run the model without a scenario and then once for every scenario, and compare the runs. The
    normal run is saved in the results folder of the record, like any other run, and each scenario
    in its own folder below it. A run whose assets run out does not stop the others.

    Parameters
    ----------
    conf: Configuration
        The names of the input files
    settings: Settings
        The run parameters
    dates_of_interest: pd.Series
        Every projection date, the first one first
    scenarios: Dict[str, Scenario]
        The scenarios by name
    run: RunRecord
        The record that keeps all of these runs together

    Returns
    -------
    None
    """
    scenario: Optional[Scenario]
    for scenario in (None, *scenarios.values()):
        name = scenario.name if scenario is not None else NORMAL_RUN
        logger.info(f"Start the run of scenario {name}")
        output_path = run_folder(str(run.output_path), name)
        output_path.mkdir(parents=True, exist_ok=True)
        run.save_run_file(output_path)
        try:
            run_model(conf, settings, dates_of_interest, scenario, str(output_path))
        except AssetsExhaustedError:
            logger.warning(f"Scenario {name} ends early, because its assets ran out. The other runs go on")
    logger.info("Compare the scenarios")
    create_comparison(str(run.output_path), list(scenarios.values()))


def main() -> None:
    """
    Run the asset-liability model from the current working directory and save the results.

    Reads ALM.ini from the current working directory and the input files it and
    Input/Parameters.csv point to. Runs the model once, with the scenario that Input/Parameters.csv
    names, or once for every scenario. The run is kept in a folder of its own, with copies of its
    inputs, and its results are also copied to the output folder.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If an input file has a mistake (see check_inputs), there are more projection dates than
        projected curve years, or the scenario of the run is not in the scenario file
    ImportError, ManagerCallError, RuntimeError
        If the run cannot start or has to stop early, see run_model, or if the output folder cannot
        be updated, see record_run
    """
    #logging.basicConfig(filename="ALM.log", level=logging.DEBUG)

    ####### PREPARATION OF ENVIRONMENT #######
    base_folder = os.getcwd()  # Get current working directory
    conf: Configuration
    ini_file = os.path.join(base_folder, "ALM.ini")
    conf = get_configuration(ini_file, os)
    # Switches tracing on or off
    tracer.enabled = conf.trace_enabled
    # set the logging level
    logging_level: int = get_logging_level(conf.logging_level)
    logging.basicConfig(
            format="%(levelname)s:%(name)s:(%(asctime)s):%(message)s (Line: %(lineno)d [%(filename)s])",
            # Only for other packages. The anthropic package writes many DEBUG lines for each call
            level=max(logging_level, logging.INFO),
        )
    set_log_level(logging_level)  # Every module's log file, and the console
    logger.info("Configuration loaded")

    # Import run parameters
    logger.info("Importing run parameters")
    settings = get_settings(conf.input_parameters)

    # -------- GENERATE VECTOR OF NEXT PERIODS -------
    logger.info("Generate vector of future modelling periods")
    dates_of_interest: pd.Series = set_dates_of_interest(modelling_date = settings.modelling_date, end_date = settings.end_date)
    # Projection date k is priced on the projected curve for year k; curves exist for years 0..n_proj_years
    if len(dates_of_interest) > settings.n_proj_years:
        raise ValueError(
            f"{len(dates_of_interest)} projection dates but curves are only projected for "
            f"{settings.n_proj_years} years"
        )

    # Read also for the normal run, so that a mistake in the file never waits until it is used
    logger.info("Import the scenarios")
    scenarios = get_scenarios(conf.input_scenarios, dates_of_interest.tolist())
    logger.info("Check the other input files")
    check_inputs(conf, settings, dates_of_interest)
    check_policy_stresses(conf, settings, scenarios)
    scenario: Optional[Scenario] = None
    if settings.scenario == ALL_SCENARIOS:
        if not scenarios:
            raise ValueError(f"scenario is {ALL_SCENARIOS!r}, but {conf.input_scenarios} has no scenarios")
    elif settings.scenario != NORMAL_RUN:
        if settings.scenario not in scenarios:
            raise ValueError(
                f"scenario must be {NORMAL_RUN!r}, {ALL_SCENARIOS!r} or a scenario in {conf.input_scenarios} "
                f"({', '.join(scenarios) or 'which has none'}), not {settings.scenario!r}"
            )
        scenario = scenarios[settings.scenario]
        logger.info(f"Scenario {scenario.name}: {scenario.description()}")

    with record_run(list_input_files(conf, settings, ini_file), conf.output_path, conf.runs_path) as run:
        if settings.scenario == ALL_SCENARIOS:
            run_all_scenarios(conf, settings, dates_of_interest, scenarios, run)
        else:
            run_model(conf, settings, dates_of_interest, scenario, str(run.output_path))

if __name__ == "__main__":
    main()
