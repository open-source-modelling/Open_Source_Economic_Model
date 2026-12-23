from typing import Optional

from osem.AllocationClasses import AssetClass
from osem.ManagerClass import ManagerCallError, ManagerDecision, ManagerSettings, ManagerSummary
from osem.logging_utils import get_file_logger

try:
    import anthropic
    from pydantic import BaseModel, Field, ValidationError
except ImportError as error:
    raise ImportError(
        "manager_mode 'llm' needs the anthropic package. Install it with: pip install -e \".[llm]\""
    ) from error

# An older package does not know every option of the call in LLMManager. As in pyproject.toml
OLDEST_ANTHROPIC = (2, 25)

if tuple(int(part) for part in anthropic.__version__.split(".")[:2]) < OLDEST_ANTHROPIC:
    raise ImportError(
        f"manager_mode 'llm' needs version {OLDEST_ANTHROPIC[0]}.{OLDEST_ANTHROPIC[1]} or later of the anthropic "
        f"package, but {anthropic.__version__} is installed. Upgrade it with: pip install -e \".[llm]\""
    )

# What the manager was told and answered in every year, to read after the run
logger = get_file_logger(__name__, "Manager.log")

# Follows the text of the character, which the user can change, and is the same for every character
TASK = """\
You play this person in a simulation of a life insurer. Once a year you get a summary of the fund \
and decide how its investments are split between four asset classes: equities, corporate bonds, \
government bonds and indices. The indices are funds that follow the shares of one industry.

Decide as this person would, from the summary and from what a person could know on that date.

- Give the weight of each asset class in percent of the investments. The four weights add up to 100.
- Every weight is from the lowest to the highest weight in the summary. If one is not, the fund \
uses the closest weights that are.
- Give your reason in one to three short sentences, as this person would tell a colleague.

The fund then trades to your weights. You decide again a year later."""

# How much the model thinks before it answers: low, medium, high, xhigh or max
EFFORT = "medium"

# Room for the thinking and the answer together, in tokens. Only the tokens that are used cost money
MAX_TOKENS = 16000

# How often the anthropic package repeats a call that failed for a reason that can pass, such as a
# busy service. It waits longer every time. Its own default of 2 could end a run after 20 paid calls
MAX_RETRIES = 5

# If the model declines to answer, Anthropic asks another of its models within the same call
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SIGN_IN = (
    "Sign in with `ant auth login` or set the environment variable ANTHROPIC_API_KEY. "
    "README.md describes both"
)


class ManagerAnswer(BaseModel):
    """The mix of asset classes that the manager decides on, and why."""
    equities: float = Field(ge=0, le=100, description="Weight of equities in percent. Ex. 22.5 for 22.5%")
    corporate_bonds: float = Field(ge=0, le=100, description="Weight of corporate bonds in percent")
    government_bonds: float = Field(ge=0, le=100, description="Weight of government bonds in percent")
    indices: float = Field(ge=0, le=100, description="Weight of indices in percent")
    reason: str = Field(description="The reason, in one to three short sentences")


def sign_in() -> anthropic.Anthropic:
    """
    Connect to the Claude API with the account that is set up on this computer. No request is
    sent yet, so an account that is no longer valid is only noticed in the first call.

    Returns
    -------
    anthropic.Anthropic
        The connection

    Raises
    ------
    ManagerCallError
        If no account is set up, or its sign-in cannot be read
    """
    try:
        client = anthropic.Anthropic(max_retries=MAX_RETRIES)
    except anthropic.AnthropicError as error:  # Such as a sign-in file that is damaged
        raise ManagerCallError(f"The Anthropic account of this computer cannot be read. {SIGN_IN}. Details: {error}") from error
    if client.api_key is None and client.auth_token is None and client.credentials is None:
        raise ManagerCallError(f"No Anthropic account is set up on this computer. {SIGN_IN}")
    return client


class LLMManager:
    """
    An investment manager played by a Claude model of Anthropic. Every year it gets a summary of
    the fund, and answers with a weight for each asset class and a reason.

    Each call stands on its own. The manager only remembers earlier years because the summary
    repeats their returns and its own last decisions. The same summary can get another answer in
    another run. To repeat a run, follow its saved decisions with manager_mode "replay".

    Parameters
    ----------
    settings: ManagerSettings
        The model, the character and how much of the past the manager sees
    client: Optional[anthropic.Anthropic]
        The connection to the Claude API. None for the one from sign_in
    """

    def __init__(self, settings: ManagerSettings, client: Optional[anthropic.Anthropic] = None) -> None:
        self.settings = settings
        self.client = sign_in() if client is None else client
        self.instructions = f"{settings.character.strip()}\n\n{TASK}"
        logger.info(f"The manager is played by {settings.model}, with these instructions:\n{self.instructions}")

    def decide(self, summary: ManagerSummary) -> ManagerDecision:
        """
        Ask the manager for the mix of asset classes on one projection date.

        Parameters
        ----------
        self: LLMManager
        summary: ManagerSummary
            What the manager knows on that date

        Returns
        -------
        ManagerDecision
            The weights that the manager asks for, which may be outside the limits, and the reason

        Raises
        ------
        ManagerCallError
            If the model cannot be reached or gives no answer that can be used
        """
        summary_text = summary.to_text(self.settings.past_years, self.settings.past_decisions)
        logger.info(f"The manager is asked:\n{summary_text}")
        answer = self._ask(summary_text)
        return ManagerDecision(
            decision_date=summary.summary_date,
            weights={
                AssetClass.EQUITY: answer.equities / 100.0,
                AssetClass.CORPORATE_BOND: answer.corporate_bonds / 100.0,
                AssetClass.GOVERNMENT_BOND: answer.government_bonds / 100.0,
                AssetClass.TOTAL_RETURN_INDEX: answer.indices / 100.0,
            },
            reason=" ".join(answer.reason.split()),  # On one line, for Manager_Decisions.csv
        )

    def _ask(self, summary_text: str) -> ManagerAnswer:
        """
        Send one summary to the model and read its answer.

        Parameters
        ----------
        self: LLMManager
        summary_text: str
            The summary, from ManagerSummary.to_text

        Returns
        -------
        ManagerAnswer
            The answer, with every weight from 0 to 100

        Raises
        ------
        ManagerCallError
            If the call fails, or the answer is not complete or not in this form
        """
        model = self.settings.model
        try:
            response = self.client.beta.messages.parse(
                model=model,
                max_tokens=MAX_TOKENS,
                system=self.instructions,
                messages=[{"role": "user", "content": summary_text}],
                output_format=ManagerAnswer,
                output_config={"effort": EFFORT},
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as error:
            raise ManagerCallError(f"The Anthropic account was not accepted. {SIGN_IN}. Details: {error}") from error
        except anthropic.NotFoundError as error:
            raise ManagerCallError(f"{model} is not a model that this account can use: {error}") from error
        except anthropic.AnthropicError as error:  # Such as no connection, or no credit left
            raise ManagerCallError(f"The call to {model} failed: {error}") from error
        except ValidationError as error:
            raise ManagerCallError(f"The answer of {model} cannot be used: {error}") from error
        answer = response.parsed_output
        if response.stop_reason != "end_turn" or answer is None:
            raise ManagerCallError(f"{model} gave no complete answer. It stopped because of: {response.stop_reason}")
        logger.info(
            f"{response.model} answered, for {response.usage.input_tokens} input and "
            f"{response.usage.output_tokens} output tokens:\n{answer.model_dump_json(indent=2)}"
        )
        return answer
