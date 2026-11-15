"""Helpers and fixtures shared by test modules."""
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
FIXTURES = TESTS / "fixtures"
REPOSITORY = TESTS.parent
