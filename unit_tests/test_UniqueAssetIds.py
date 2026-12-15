"""Tests for check_unique_asset_ids."""
import pytest

from osem.MainLoop import check_unique_asset_ids


def test_different_ids_in_every_asset_class_pass() -> None:
    check_unique_asset_ids({"equity": ["XXEQ1", "XXEQ2"], "bond": ["XXBD1"], "index": ["XXIX1"]})


def test_an_equity_and_a_bond_with_the_same_id_are_rejected() -> None:
    with pytest.raises(ValueError, match=r"^Asset ids used by more than one asset class: XX1 \(equity, bond\)$"):
        check_unique_asset_ids({"equity": ["XXEQ1", "XX1"], "bond": ["XX1"], "index": ["XXIX1"]})


def test_an_index_with_the_id_of_an_equity_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"XX1 \(equity, index\)"):
        check_unique_asset_ids({"equity": ["XX1"], "bond": ["XXBD1"], "index": ["XX1"]})


def test_every_shared_id_is_listed_once_in_sorted_order() -> None:
    with pytest.raises(ValueError, match=r": XX1 \(equity, bond, index\); XX2 \(bond, index\)$"):
        check_unique_asset_ids({"equity": ["XX1"], "bond": ["XX2", "XX1"], "index": ["XX2", "XX1"]})


def test_a_repeated_id_within_one_asset_class_is_left_to_its_loader() -> None:
    check_unique_asset_ids({"equity": ["XXEQ1", "XXEQ1"], "bond": [], "index": []})


def test_the_portfolio_dicts_can_be_passed_as_they_are() -> None:
    # main.py passes the dicts of assets keyed by asset id: their keys are the ids
    with pytest.raises(ValueError, match=r"XX1 \(equity, bond\)"):
        check_unique_asset_ids({"equity": {"XX1": object()}, "bond": {"XX1": object()}})
