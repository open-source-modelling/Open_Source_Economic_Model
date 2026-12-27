"""Tests that the version number, the changelog and the pinned packages of a release belong together."""
import re
from pathlib import Path

import osem

REPOSITORY = Path(__file__).resolve().parents[1]


def test_the_changelog_starts_with_this_version() -> None:
    changelog = (REPOSITORY / "CHANGELOG.md").read_text(encoding="utf-8")

    # Changes since the last release can stand above it, under "Unreleased"
    versions = [heading for heading in re.findall(r"(?m)^## (\S+)", changelog) if heading != "Unreleased"]
    assert versions[0] == osem.__version__


def test_every_package_of_pyproject_has_an_exact_version() -> None:
    needed = re.findall(r'(?m)^    "([a-z-]+)>=', (REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))
    lines = (REPOSITORY / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pinned = {line.split("==")[0] for line in lines if "==" in line}

    assert {"numpy", "pandas", "anthropic", "pytest"} <= set(needed)
    assert set(needed) <= pinned
