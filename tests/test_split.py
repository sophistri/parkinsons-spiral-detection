"""Run: pytest tests/test_split.py"""
from src.split import check_split, load_split


def test_saved_split_has_no_leakage():
    assert check_split(load_split())