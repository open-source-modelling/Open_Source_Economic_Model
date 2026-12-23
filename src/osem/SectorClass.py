from enum import Enum


class Sector(str, Enum):
    """
    The economic sector of an asset, such as Financials or Retail. Every equity, corporate bond,
    government bond and total return index has one, read from the Sector column of its input
    file. The strategic asset allocation bands can limit the weight of a sector, and newly issued
    corporate bonds have their terms per sector.

    The value of each member is its spelling in the input files: the Sector column must hold one
    of these values exactly, such as Health Care. The members are listed in the order in which
    sectors are reported.

    Government is for government bonds only (supranational and agency bonds count as government
    bonds for now). The NACE code of an asset is a separate, finer label: the model does not
    derive the sector from it and does not check that the two agree.

    Results.csv holds the market value of each sector at every date, in a column named by
    sector_column.
    """
    BASIC_MATERIALS = "Basic Materials"
    CONSUMER_GOODS = "Consumer Goods"
    CONSUMER_SERVICES = "Consumer Services"
    ENERGY = "Energy"
    FINANCIALS = "Financials"
    GOVERNMENT = "Government"
    HEALTH_CARE = "Health Care"
    INDUSTRIALS = "Industrials"
    REAL_ESTATE = "Real Estate"
    RETAIL = "Retail"
    TECHNOLOGY = "Technology"
    TELECOMMUNICATIONS = "Telecommunications"
    TRANSPORT = "Transport"
    UTILITIES = "Utilities"

    def __str__(self) -> str:
        """
        Show the sector as it is spelled in the input files, such as Health Care. Without this,
        str() shows Sector.HEALTH_CARE, and an f-string shows Health Care before Python 3.12 but
        Sector.HEALTH_CARE from 3.12 on.

        Parameters
        ----------
        self: Sector member

        Returns
        -------
        str
            The sector's value, such as Health Care
        """
        return self.value


def check_sector(sector: object, asset_id: str, government: bool) -> None:
    """
    Check the sector of an asset when the asset is created: it must be a Sector member, and it
    must be Government for a government bond and something else for every other asset.

    Parameters
    ----------
    sector: object
        The sector to check. Typed object so that a plain string, such as "Financials", is
        reported instead of being accepted. Ex. sector = Sector.FINANCIALS
    asset_id: str
        Asset id of the asset, used in the error message
    government: bool
        True for a government bond, False for any other asset

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If sector is not a Sector member, or a government bond's sector is not Government, or
        another asset's sector is Government
    """
    if not isinstance(sector, Sector):
        raise ValueError(f"Sector of asset {asset_id} must be a Sector, such as Sector.FINANCIALS, not {sector!r}")
    if government and sector is not Sector.GOVERNMENT:
        raise ValueError(f"Sector of government bond {asset_id} must be Government, not {sector}")
    if not government and sector is Sector.GOVERNMENT:
        raise ValueError(f"Sector of asset {asset_id} is Government, which only a government bond can have")


def sector_column(sector: Sector) -> str:
    """
    Name the Results.csv column that holds the market value of one sector. main.py writes one
    such column for every Sector member, and the report reads them back by the same names.

    Parameters
    ----------
    sector: Sector
        The sector. Ex. sector = Sector.HEALTH_CARE

    Returns
    -------
    str
        The column name, such as Sector market value: Health Care
    """
    return f"Sector market value: {sector.value}"
