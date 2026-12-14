"""The app's version is the same in every place that states it."""

import tomllib
from pathlib import Path

import sample_ai_api_unified

ROOT = Path(__file__).resolve().parent.parent


def _project_version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def test_package_version_matches_pyproject():
    assert sample_ai_api_unified.__version__ == _project_version()


def test_changelog_has_an_entry_for_the_version():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{_project_version()}]" in changelog
