"""构图核心不导入 GIS 执行库，也不执行生成的源代码。"""

from .errors import GeoError
from .eager import EagerGeoProgram
from .models import Graph
from .sdk import GeoProgram, RasterExpr, TableExpr, VectorExpr

__version__ = "0.1.0"
__all__ = ["GeoError", "EagerGeoProgram", "GeoProgram", "Graph", "RasterExpr", "VectorExpr", "TableExpr"]
