import pytest

from geosdk.catalog import Catalog
from geosdk.demo import create_demo


@pytest.fixture
def catalog(tmp_path):
    return Catalog.from_file(create_demo(tmp_path / "data"))
