from dataclasses import dataclass, field
from datetime import date

from dateutil.relativedelta import relativedelta

from osem.ScenarioClass import ALL_SCENARIOS, NORMAL_RUN


@dataclass
class Settings:
    EIOPA_param_file: str
    EIOPA_curves_file: str
    country: str
    n_proj_years: int
    precision: float
    tau: float
    modelling_date: date
    liability_mode: str = "cashflow"
    random_seed: int = 42
    manager_mode: str = "rule"
    scenario: str = NORMAL_RUN  # The name of a scenario in Scenarios.csv, NORMAL_RUN or ALL_SCENARIOS
    # Declared here and populated in __post_init__ so static analyzers know the attribute exists
    end_date: date = field(init=False)

    def __post_init__(self) -> None:
        self.end_date = self.modelling_date + relativedelta(years=self.n_proj_years)
        if self.liability_mode not in ("cashflow", "unit_linked"):
            raise ValueError("liability_mode must be 'cashflow' or 'unit_linked'")
        if self.manager_mode not in ("rule", "llm", "replay"):
            raise ValueError("manager_mode must be 'rule', 'llm' or 'replay'")
        if self.scenario == ALL_SCENARIOS and self.manager_mode == "llm":
            # An LLM answers differently every time, so the runs would differ by more than the scenario
            raise ValueError(
                "scenario 'all' needs manager_mode 'rule' or 'replay'. With 'llm', run one scenario at a time"
            )
