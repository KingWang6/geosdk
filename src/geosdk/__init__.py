"""Graph-building core; GIS execution dependencies are loaded only when requested."""

from .errors import GeoError
from .models import Graph
from .sdk import GeoProgram, RasterExpr, TableExpr, VectorExpr

__version__ = "0.1.0"
__all__ = [
    "GeoError",
    "EagerGeoProgram",
    "GeoProgram",
    "Graph",
    "RasterExpr",
    "VectorExpr",
    "TableExpr",
]


def __getattr__(name):
    if name == "EagerGeoProgram":
        from .eager import EagerGeoProgram

        return EagerGeoProgram
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
