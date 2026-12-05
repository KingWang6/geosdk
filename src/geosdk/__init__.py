"""GeoSDK core package; GIS execution dependencies are loaded on demand."""

from .errors import GeoError
from .models import Graph
from .sdk import GeoProgram, RasterExpr, TableExpr, VectorExpr

__version__ = "0.1.0"
__all__ = [
    "GeoError",
    "FunctionalGIS",
    "GeoProgram",
    "Graph",
    "RasterExpr",
    "VectorExpr",
    "TableExpr",
]


def __getattr__(name):
    if name == "FunctionalGIS":
        from .eager import FunctionalGIS

        return FunctionalGIS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
