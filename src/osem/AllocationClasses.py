import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Tuple, Union, cast

import pandas as pd

from osem.SectorClass import Sector


class AssetClass(str, Enum):
    """
    The asset class of a position, as the allocation bands see it. The value of each member is
    its Asset_Type spelling in the input files, such as Corporate_Bond, and the Group column of
    an Asset_Class row in the allocation band file must hold one of these values exactly. The
    members are listed in the order in which asset classes are reported.

    Corporate and government bonds share one BondPortfolio and one set of bd_* tables, but they
    are separate asset classes here, as an allocation policy usually sets them separate limits.
    """
    EQUITY = "Equity"
    CORPORATE_BOND = "Corporate_Bond"
    GOVERNMENT_BOND = "Government_Bond"
    TOTAL_RETURN_INDEX = "Total_Return_Index"

    def __str__(self) -> str:
        """
        Show the asset class as it is spelled in the input files, such as Corporate_Bond.

        Parameters
        ----------
        self: AssetClass member

        Returns
        -------
        str
            The asset class's value, such as Corporate_Bond
        """
        return self.value


# A band is set on one asset class or on one sector
AllocationGroup = Union[AssetClass, Sector]

# Every position is in one asset class and one sector, such as the corporate bonds in Financials
AllocationCell = Tuple[AssetClass, Sector]


@dataclass(frozen=True)
class AllocationBand:
    """
    The range that the weight of one asset class or one sector must stay in: its market value as
    a share of the market value of all invested assets, cash excluded. 0.25 means 25%.

    Parameters
    ----------
    group: AssetClass | Sector
        The asset class or sector the band applies to. Ex. group = Sector.FINANCIALS
    min_weight: float
        Lowest allowed weight, from 0 to max_weight. Ex. min_weight = 0.05
    max_weight: float
        Highest allowed weight, from min_weight to 1. Ex. max_weight = 0.2
    """
    group: AllocationGroup
    min_weight: float
    max_weight: float

    def __post_init__(self) -> None:
        group = self.group
        # Read as object: a caller may still pass a plain string, such as "Financials"
        if not isinstance(cast(object, group), (AssetClass, Sector)):
            raise ValueError(f"An allocation band must be set on an AssetClass or a Sector, not {group!r}")
        # Written as "not ... <= ..." so that a NaN, for which every comparison is false, fails too
        if not 0.0 <= self.min_weight <= 1.0:
            raise ValueError(f"Min_Weight of the {group} band must be from 0 to 1, not {self.min_weight}")
        if not 0.0 <= self.max_weight <= 1.0:
            raise ValueError(f"Max_Weight of the {group} band must be from 0 to 1, not {self.max_weight}")
        if not self.min_weight <= self.max_weight:
            raise ValueError(
                f"Min_Weight of the {group} band ({self.min_weight}) is above its Max_Weight ({self.max_weight})"
            )

    def contains(self, weight: float, tolerance: float = 1e-9) -> bool:
        """
        Check whether a weight is inside the band, allowing for rounding noise.

        Parameters
        ----------
        weight: float
            The weight to check. Ex. weight = 0.31
        tolerance: float
            How far outside the band a weight may be and still count as inside. Ex. 1e-9

        Returns
        -------
        bool
            True if min_weight - tolerance <= weight <= max_weight + tolerance
        """
        return self.min_weight - tolerance <= weight <= self.max_weight + tolerance


class AllocationBands:
    """
    The strategic asset allocation bands of a run: at most one band per asset class and one per
    sector, read from the allocation band file with get_allocation_bands. A group without a band
    may hold any weight from 0 to 1. With no bands at all, the run trades as it did before bands
    existed.

    The bands are checked when they are created, so that a set no portfolio could meet stops the
    run before it starts:

    - no group has two bands;
    - within the asset class bands, and within the sector bands, the minimum weights add up to
      at most 1 and the maximum weights (1 for a group without a band) to at least 1;
    - the Government sector and the Government_Bond asset class hold exactly the same positions
      (only a government bond can be in Government), so their two bands must overlap.

    Bands that can be met in general may still be out of reach on a date, such as a minimum on
    corporate bonds after every corporate bond has matured, when no newly issued ones can be
    bought. The rebalancing then gets as close as it can, and the report flags the breach.

    Parameters
    ----------
    bands: Iterable[AllocationBand]
        The bands, in any order. Ex. bands = [AllocationBand(AssetClass.EQUITY, 0.05, 0.25)]
    """

    def __init__(self, bands: Iterable[AllocationBand] = ()) -> None:
        self.asset_class_bands: Dict[AssetClass, AllocationBand] = {}
        self.sector_bands: Dict[Sector, AllocationBand] = {}
        for band in bands:
            if isinstance(band.group, AssetClass):
                if band.group in self.asset_class_bands:
                    raise ValueError(f"Asset class {band.group} has more than one allocation band")
                self.asset_class_bands[band.group] = band
            else:
                if band.group in self.sector_bands:
                    raise ValueError(f"Sector {band.group} has more than one allocation band")
                self.sector_bands[band.group] = band

        self._check_sums("asset class", list(AssetClass), list(self.asset_class_bands.values()))
        self._check_sums("sector", list(Sector), list(self.sector_bands.values()))

        government_sector = self.band_of(Sector.GOVERNMENT)
        government_bonds = self.band_of(AssetClass.GOVERNMENT_BOND)
        if max(government_sector.min_weight, government_bonds.min_weight) > min(
            government_sector.max_weight, government_bonds.max_weight
        ):
            raise ValueError(
                f"The Government sector band ({government_sector.min_weight} to {government_sector.max_weight}) "
                f"and the Government_Bond asset class band ({government_bonds.min_weight} to "
                f"{government_bonds.max_weight}) do not overlap, but both hold exactly the government bonds"
            )

    @staticmethod
    def _check_sums(kind: str, groups: List[AssetClass] | List[Sector], bands: List[AllocationBand]) -> None:
        """
        Check that the bands of one kind of group could all be met at once: the minimum weights
        add up to at most 1, and the maximum weights, counting 1 for a group without a band, to
        at least 1.

        Parameters
        ----------
        kind: str
            "asset class" or "sector", used in the error message
        groups: List[AssetClass] | List[Sector]
            Every group of that kind, with or without a band
        bands: List[AllocationBand]
            The bands set on groups of that kind

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If the minimum weights add up to more than 1, or the maximum weights to less than 1
        """
        tolerance = 1e-9
        min_total = math.fsum(band.min_weight for band in bands)
        if min_total > 1.0 + tolerance:
            raise ValueError(f"The minimum weights of the {kind} bands add up to {min_total}, more than 1")
        max_total = math.fsum(band.max_weight for band in bands) + (len(groups) - len(bands))
        if max_total < 1.0 - tolerance:
            raise ValueError(
                f"The maximum weights of the {kind} bands add up to {max_total}, less than 1, and every "
                f"{kind} has a band"
            )

    def is_empty(self) -> bool:
        """
        Check whether no band is set at all.

        Parameters
        ----------
        self: AllocationBands

        Returns
        -------
        bool
            True if there is neither an asset class band nor a sector band
        """
        return not self.asset_class_bands and not self.sector_bands

    def band_of(self, group: AllocationGroup) -> AllocationBand:
        """
        Give the band of an asset class or a sector, or the band from 0 to 1 if none is set.

        Parameters
        ----------
        group: AssetClass | Sector
            The asset class or the sector. Ex. group = Sector.FINANCIALS

        Returns
        -------
        AllocationBand
            The band set on the group, or AllocationBand(group, 0.0, 1.0)
        """
        if isinstance(group, AssetClass):
            band = self.asset_class_bands.get(group)
        else:
            band = self.sector_bands.get(group)
        return band if band is not None else AllocationBand(group, 0.0, 1.0)

    def bands(self) -> List[AllocationBand]:
        """
        List the bands that are set, asset classes first and then sectors, each in reporting
        order.

        Parameters
        ----------
        self: AllocationBands

        Returns
        -------
        List[AllocationBand]
            The bands that are set
        """
        return [self.asset_class_bands[group] for group in AssetClass if group in self.asset_class_bands] + [
            self.sector_bands[group] for group in Sector if group in self.sector_bands
        ]

    def to_frame(self) -> pd.DataFrame:
        """
        Arrange the bands as rows of the allocation band file, so that they can be saved next to
        the results and read back with get_allocation_bands.

        Parameters
        ----------
        self: AllocationBands

        Returns
        -------
        pd.DataFrame
            One row per band, in the order of bands(), with the columns Group_Type, Group,
            Min_Weight and Max_Weight
        """
        return pd.DataFrame(
            [
                {
                    "Group_Type": "Asset_Class" if isinstance(band.group, AssetClass) else "Sector",
                    "Group": band.group.value,
                    "Min_Weight": band.min_weight,
                    "Max_Weight": band.max_weight,
                }
                for band in self.bands()
            ],
            columns=["Group_Type", "Group", "Min_Weight", "Max_Weight"],
        )
