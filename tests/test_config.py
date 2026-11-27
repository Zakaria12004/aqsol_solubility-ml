import pytest

from src.config import DataConfig


def test_unknown_split_strategy():
    with pytest.raises(ValueError):
        DataConfig(split_strategy="random")


def test_empty_seed():
    with pytest.raises(ValueError):
        DataConfig(seeds=())
