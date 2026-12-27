
class Configuration:
    base_folder: str
    trace_enabled: bool
    logging_level: str
    intermediate_path: str
    intermediate_enabled: bool
    intermediate_cash_portfolio: str
    intermediate_equity_portfolio: str
    intermediate_equity_portfolio_file: str
    input_path: str
    input_cash_portfolio: str
    input_equity_portfolio: str
    input_corporate_bond_portfolio: str
    input_government_bond_portfolio: str
    input_index_portfolio: str
    input_allocation_bands: str
    input_new_corporate_bonds: str
    input_new_government_bonds: str
    input_manager_settings: str
    input_manager_character: str
    input_manager_decisions: str
    input_scenarios: str
    input_param_no_VA: str
    input_spread: str
    input_parameters: str
    input_liability_cashflow: str
    input_cashflow_new_business: str
    input_mortality: str
    input_unit_linked_policies: str
    input_unit_linked_new_business: str
    input_unit_linked_fund: str
    output_path: str
    runs_path: str

    def __init__(self) -> None:
        self.base_folder: str = ""
        self.trace_enabled: bool = False
        self.logging_level: str = ""
        self.intermediate_path: str = ""
        self.intermediate_enabled: bool = False
        self.intermediate_cash_portfolio: str = ""
        self.intermediate_equity_portfolio: str = ""
        self.intermediate_equity_portfolio_file: str = ""
        self.input_path: str = ""
        self.input_cash_portfolio: str = ""
        self.input_equity_portfolio: str = ""
        self.input_corporate_bond_portfolio: str = ""
        self.input_government_bond_portfolio: str = ""
        self.input_index_portfolio: str = ""
        self.input_allocation_bands: str = ""
        self.input_new_corporate_bonds: str = ""
        self.input_new_government_bonds: str = ""
        self.input_manager_settings: str = ""
        self.input_manager_character: str = ""
        self.input_manager_decisions: str = ""
        self.input_scenarios: str = ""
        self.input_param_no_VA: str = ""
        self.input_spread: str = ""
        self.input_parameters: str = ""
        self.input_liability_cashflow: str = ""
        self.input_cashflow_new_business: str = ""
        self.input_mortality: str = ""
        self.input_unit_linked_policies: str = ""
        self.input_unit_linked_new_business: str = ""
        self.input_unit_linked_fund: str = ""
        self.output_path: str = ""
        self.runs_path: str = ""
