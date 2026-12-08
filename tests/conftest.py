import pytest

from ptml.data import synthetic_dataset


@pytest.fixture(scope="session")
def df():
    return synthetic_dataset(days=200, seed=1)
