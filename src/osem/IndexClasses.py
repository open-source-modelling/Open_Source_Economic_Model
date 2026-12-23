import pandas as pd
from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, List, Optional, Tuple, cast
from osem.SectorClass import Sector, check_sector
from osem.logging_utils import get_file_logger

logger = get_file_logger(__name__, "IndexClasses.log")


@dataclass(frozen=True)
class TotalReturnIndex:
    """
    A position in a total return index: an index that reinvests the income of its constituents,
    so the position pays no cash flows and its whole return shows in the index level. The index
    level is the position's price. It grows every period at the index's fixed annual total
    return, less the index's own annual fee (see net_growth_rate).

    The NACE sector code is a label for now: like spread_sector on equities and corporate bonds,
    it does not change the valuation yet. Nor does the sector, the coarser grouping whose weight
    the strategic asset allocation bands can limit.
    """
    asset_id: str  # Any unique text, such as XXIX00000011 for an illustrative index
    nace: str  # NACE sector code of the index, such as K for financials; a label for now
    sector: Sector  # Economic sector of the index, such as Sector.FINANCIALS; never Sector.GOVERNMENT
    units: float  # Number of index units held in the position, greater than 0
    market_price: float  # Index level at the modelling date
    total_return_rate: float  # Expected annual total return of the index, before the index fee
    index_fee: float  # Annual fee on the position as a share of its value, such as 0.005 for 0.5% a year

    def __post_init__(self) -> None:
        """
        Check that the index position's input values are valid.

        Parameters
        ----------
        self: TotalReturnIndex instance

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If asset_id or nace is not a non-empty string, sector is not a Sector or is
            Government, units or market_price is not greater than 0, total_return_rate is not
            greater than -1 (a loss of 100% or more), or index_fee is not at least 0 and below 1.
            A missing value (NaN) fails these checks too.
        """
        # Cast to object so the type checks below are not dismissed as redundant: a caller may
        # still pass a number, such as an id read from a file as an integer.
        asset_id = cast(object, self.asset_id)
        if not isinstance(asset_id, str) or not asset_id.strip():
            raise ValueError(f"Asset ID must be a non-empty string, such as XXIX00000011, not {asset_id!r}")
        nace = cast(object, self.nace)
        if not isinstance(nace, str) or not nace.strip():
            raise ValueError(
                f"NACE sector code of index {self.asset_id} must be a non-empty string, such as K, not {nace!r}"
            )
        check_sector(self.sector, self.asset_id, government=False)
        # Each check below is written as "not <valid>" so that a missing value (NaN), for which
        # every comparison is False, is rejected as well
        if not self.units > 0:
            raise ValueError(f"Units of index {self.asset_id} must be greater than 0, not {self.units}")
        if not self.market_price > 0:
            raise ValueError(f"Market price of index {self.asset_id} must be greater than 0, not {self.market_price}")
        if not self.total_return_rate > -1:
            raise ValueError(
                f"Total return rate of index {self.asset_id} must be greater than -1, not {self.total_return_rate}"
            )
        if not 0 <= self.index_fee < 1:
            raise ValueError(
                f"Index fee of index {self.asset_id} must be at least 0 and below 1, such as 0.005 for 0.5% "
                f"a year, not {self.index_fee}"
            )

    def net_growth_rate(self) -> float:
        """
        Calculate the annual growth rate of the index level after the index's fee. The fee is a
        share of the position's value taken each year, so it scales the year's growth factor
        instead of being subtracted from the rate: a 6% total return with a 0.5% fee grows 1 to
        1.06 x 0.995 = 1.0547, a net rate of 5.47%, not 5.5%.

        Parameters
        ----------
        self: TotalReturnIndex instance

        Returns
        -------
        float
            The net annual growth rate, (1 + total_return_rate) * (1 - index_fee) - 1
        """
        return (1 + self.total_return_rate) * (1 - self.index_fee) - 1


def indices_by_asset_id(indices: Iterable[TotalReturnIndex]) -> Dict[str, TotalReturnIndex]:
    """
    Key index positions by asset_id, ready for TotalReturnIndexPortfolio. The index DataFrames are
    indexed by asset_id, so an id can be used only once. A plain dict comprehension would keep
    the last index with a repeated id and silently drop the others.

    Parameters
    ----------
    indices: Iterable[TotalReturnIndex]
        The index positions. Ex. the output of get_total_return_indices

    Returns
    -------
    Dict[str, TotalReturnIndex]
        The indices keyed by asset_id, in the order given

    Raises
    ------
    ValueError
        If two indices have the same asset_id
    """
    by_id: Dict[str, TotalReturnIndex] = {}
    for total_return_index in indices:
        if total_return_index.asset_id in by_id:
            raise ValueError(
                f"Asset ID {total_return_index.asset_id} is used by two indices. Index asset IDs "
                f"must be unique in the index input file."
            )
        by_id[total_return_index.asset_id] = total_return_index
    return by_id


class TotalReturnIndexPortfolio():
    def __init__(self, indices: Optional[Dict[str, TotalReturnIndex]] = None):
        """
        Initialize the TotalReturnIndexPortfolio instance with the given index positions.

        Parameters
        ----------
        indices: Optional[Dict[str, TotalReturnIndex]]
            The TotalReturnIndex instances, keyed by asset_id. If None, the portfolio starts empty.

        Returns
        -------
        None
        """
        self.indices: Dict[str, TotalReturnIndex] = indices if indices is not None else {}

    def is_empty(self) -> bool:
        """
        Check whether the portfolio holds any indices.

        Parameters
        ----------
        self: TotalReturnIndexPortfolio instance

        Returns
        -------
        bool
            True if the portfolio has no indices
        """
        return len(self.indices) == 0

    def add(self, total_return_index: TotalReturnIndex) -> None:
        """
        Add an index position to the portfolio.

        Parameters
        ----------
        total_return_index: TotalReturnIndex
            The index position to add, keyed by asset_id in the portfolio dict.

        Returns
        -------
        None
        """
        self.indices[total_return_index.asset_id] = total_return_index

    def sectors(self) -> Dict[str, Sector]:
        """
        List the sector of each index in the portfolio.

        Parameters
        ----------
        self: TotalReturnIndexPortfolio instance

        Returns
        -------
        Dict[str, Sector]
            The sector of each index, keyed by asset_id, in portfolio order. These are the ids of
            the rows in the DataFrames of init_index_portfolio_to_dataframe. Empty if the
            portfolio holds no indices.
        """
        return {asset_id: total_return_index.sector for asset_id, total_return_index in self.indices.items()}

    def init_index_portfolio_to_dataframe(self, modelling_date: date) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create the initial market price, growth rate and units DataFrames of the portfolio. The
        growth rate is each index's total return net of its own index fee (net_growth_rate), the
        rate at which the index level grows. Indices pay no cash flows, so there are no cash-flow
        DataFrames to build.

        Parameters
        ----------
        self: TotalReturnIndexPortfolio instance
        modelling_date: datetime.date
            The date used as the name of the single column in each DataFrame

        Returns
        -------
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
            The market price (index level), net growth rate and units DataFrames, each with
            asset_id as the index and values stored as floats. Empty, with the one date column,
            if the portfolio holds no indices.
        """
        asset_ids: List[str] = []
        market_prices: List[float] = []
        growth_rates: List[float] = []
        units: List[float] = []

        for asset_id, total_return_index in self.indices.items():
            asset_ids.append(asset_id)
            market_prices.append(total_return_index.market_price)
            growth_rates.append(total_return_index.net_growth_rate())
            units.append(total_return_index.units)

        logger.info(f"{len(asset_ids)} total return indices, each growing net of its own index fee")

        # dtype=float explicitly: these frames are written back to with grown prices and traded
        # units. Inputs that happen to be whole numbers would otherwise give int64 columns, and
        # pandas 3 refuses to store a float into one.
        market_price_df = pd.DataFrame(data=market_prices, index=asset_ids, columns=[modelling_date], dtype=float)
        growth_rate_df = pd.DataFrame(data=growth_rates, index=asset_ids, columns=[modelling_date], dtype=float)
        units_df = pd.DataFrame(data=units, index=asset_ids, columns=[modelling_date], dtype=float)

        return market_price_df, growth_rate_df, units_df
