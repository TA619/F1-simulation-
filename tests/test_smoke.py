"""Smoke tests verifying project package layout and core runtime imports."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    ["ingestion", "features", "ml", "api"],
)
def test_project_packages_importable(module_name: str) -> None:
    """Ensure all top-level project packages can be imported."""
    module = importlib.import_module(module_name)
    assert module is not None


@pytest.mark.parametrize(
    "dependency",
    [
        "fastf1",
        "pandas",
        "numpy",
        "sklearn",
        "xgboost",
        "sqlalchemy",
        "psycopg2",
        "fastapi",
        "uvicorn",
        "redis",
    ],
)
def test_core_dependencies_installed(dependency: str) -> None:
    """Ensure required Phase 0 Python dependencies are installed."""
    module = importlib.import_module(dependency)
    assert module is not None
