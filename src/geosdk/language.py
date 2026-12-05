"""只解释已定义的声明式调用(LLM生成的代码文本)；不执行 Python 源文本。"""

import ast
import inspect
from typing import Any, Callable, NoReturn

from .errors import GeoError
from .sdk import Expression, GeoProgram, RasterExpr, TableExpr, VectorExpr

# 注册的是可信类函数，生成文本无法指定任意属性或 Python 可调用对象。
CALLS: dict[type, dict[str, Callable[..., Any]]] = {
    GeoProgram: {
        "raster": GeoProgram.raster,
        "vector": GeoProgram.vector,
        "zonal_statistics": GeoProgram.zonal_statistics,
        "zonal_statistics_centers": GeoProgram.zonal_statistics_centers,
    },
    RasterExpr: {
        "select": RasterExpr.select,
        "rename": RasterExpr.rename,
        "add": RasterExpr.add,
        "subtract": RasterExpr.subtract,
        "multiply": RasterExpr.multiply,
        "divide": RasterExpr.divide,
        "normalized_difference": RasterExpr.normalized_difference,
        "clip": RasterExpr.clip,
        "abs": RasterExpr.abs,
        "compare": RasterExpr.compare,
        "mask": RasterExpr.mask,
        "where": RasterExpr.where,
        "reclassify": RasterExpr.reclassify,
        "terrain": RasterExpr.terrain,
        "polygonize": RasterExpr.polygonize,
    },
    VectorExpr: {
        "select_properties": VectorExpr.select_properties,
        "reproject": VectorExpr.reproject,
        "buffer": VectorExpr.buffer,
        "spatial_filter": VectorExpr.spatial_filter,
        "clip": VectorExpr.clip,
        "rings": VectorExpr.rings,
        "rename_properties": VectorExpr.rename_properties,
    },
}

PROPERTY_CALLS = (
    "set_property",
    "calculate",
    "filter",
    "row_id",
    "concat",
    "join",
    "lag_difference",
)
for cls, names in (
    (GeoProgram, ("outputs",)),
    (RasterExpr, ("stack", "focal", "aggregate", "components", "statistics", "sample")),
    (
        VectorExpr,
        PROPERTY_CALLS
        + (
            "dissolve",
            "difference",
            "measure",
            "explode",
            "sort_geometry",
            "geometry_parts",
            "spatial_count",
            "nearest",
            "overlap_area",
            "grid",
            "complete",
            "sample_lines",
        ),
    ),
    (TableExpr, PROPERTY_CALLS + ("select_properties", "rename_properties")),
):
    CALLS.setdefault(cls, {}).update({name: getattr(cls, name) for name in names})


def language_description():
    description: dict[str, Any] = {
        "syntax": "Python-like straight-line assignments evaluated in order. Ordinary variables, including result, may be reassigned; the right-hand side uses the current bindings before the target is updated. Predefined geo: GeoProgram is reserved. Assign final expression to result. No imports, loops, functions, callbacks, Python operators or arbitrary attributes.",
        "GeoProgram": [
            "geo.raster(resource_id: str)",
            "geo.vector(resource_id: str)",
            "geo.zonal_statistics(image, zones, band: str, statistics: list[str], prefix='stat', all_touched=False)",
            "geo.zonal_statistics_centers(image, zones, band: str, statistics: list[str], prefix='stat', exclusive_by=None) # pixel centers including boundary; optional first-row ownership within each exclusive_by group",
        ],
        "Raster": [
            "image.select(*band_names)",
            "image.rename(*new_names)",
            "image.add(other_raster_or_number)",
            "image.subtract(other_raster_or_number)",
            "image.multiply(other_raster_or_number)",
            "image.divide(other_raster_or_number)",
            "image.normalized_difference(positive_band, negative_band, name='index')",
            "image.clip(zones, all_touched=False)",
            "image.abs()",
            "image.compare(predicate, other_raster_or_number) # lt,le,eq,ne,ge,gt; output 0/1 with masks",
            "image.mask(condition_raster) # keep valid, nonzero condition cells",
            "image.where(condition_raster, value: float) # scalar replacement; masks propagate",
            "image.reclassify(breaks: list[float], values: list[float]) # strictly increasing breaks; equality goes to upper bin; values count = breaks count + 1",
            "image.terrain(metric, band='Elevation', z_factor=1.0) # metric slope/aspect; Horn 3x3; result band named slope/aspect; coordinate units, degrees, no edge interpolation",
            "image.polygonize(band, values=None, code_field='code', mean_field='mean_value', area_field='area') # dissolve integer labels, 4-connectivity; pixel_count, area_field in coordinate square units, optional mean from values first band",
        ],
        "Vector": [
            "zones.select_properties(*field_names)",
            "zones.reproject(crs)",
            "zones.buffer(distance) # planar distance in source coordinate units; signed finite number",
            "features.spatial_filter(zones, predicate='intersects') # also covered_by, within; union of zones",
            "features.clip(zones) # intersection with union, preserving rows including empties",
            "features.rings(radii: list[float]) # increasing positive distances, per-object inner-to-outer rows; ring_id, inner_distance, outer_distance in source coordinate units",
            "features.rename_properties(old: list[str], new: list[str])",
        ],
    }
    for cls, key in (
        (GeoProgram, "GeoProgram"),
        (RasterExpr, "Raster"),
        (VectorExpr, "Vector"),
        (TableExpr, "Table"),
    ):
        documented = {s.split("(")[0].split(".")[-1] for s in description.get(key, [])}
        for name, method in CALLS[cls].items():
            if name not in documented:
                sig = inspect.signature(method)
                sig = sig.replace(parameters=[p for n, p in sig.parameters.items() if n != "self"])
                description.setdefault(key, []).append(f"{key.lower()}.{name}{sig}")
    description["property_operands"] = (
        "calculate(field, operation, left, right): strings are column references; numbers are literals. set_property uses literal values. Join rejects right duplicate keys/field collisions; on=[] broadcasts one row."
    )
    description["multiple_outputs"] = (
        "result = geo.outputs(['name1', 'name2'], [expression1, expression2]); JSON tables are Table expressions. Ordinary dict literals remain unsupported."
    )
    return description


def _reject(node: ast.AST, message: str) -> NoReturn:
    raise GeoError(
        "LANGUAGE",
        message,
        line=getattr(node, "lineno", None),
        column=getattr(node, "col_offset", None),
    )


def _check_expr(node):
    if isinstance(node, ast.Constant):
        if type(node.value) not in (str, int, float, bool, type(None)):
            _reject(node, "Unsupported literal")
    elif isinstance(node, ast.Name):
        if node.id.startswith("_"):
            _reject(node, "Private names are forbidden")
    elif isinstance(node, ast.List):
        for item in node.elts:
            _check_expr(item)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if not isinstance(node.operand, ast.Constant) or type(node.operand.value) not in (
            int,
            float,
        ):
            _reject(node, "Only signed numeric literals are supported")
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Attribute) or node.func.attr.startswith("_"):
            _reject(node, "Only registered SDK methods may be called")
        _check_expr(node.func.value)
        for arg in node.args:
            _check_expr(arg)
        names = set()
        for kw in node.keywords:
            if kw.arg is None or kw.arg in names:
                _reject(node, "Duplicate keywords and argument expansion are forbidden")
            names.add(kw.arg)
            _check_expr(kw.value)
    else:
        _reject(node, f"Unsupported expression: {type(node).__name__}")


# Python 的 ast.parse 会把LLM生成的代码文本解析成一棵 AST 树
def compile_source(source: str):
    if len(source.encode("utf-8")) > 32768:
        raise GeoError("SOURCE_LIMIT", "Source exceeds 32 KiB")
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise GeoError("SYNTAX", "Cannot parse program", line=getattr(exc, "lineno", None)) from exc
    if sum(1 for _ in ast.walk(tree)) > 2000 or len(tree.body) > 200:
        raise GeoError("SOURCE_LIMIT", "Program contains too many syntax nodes or statements")
    statements: list[tuple[str, ast.expr]] = []
    # 先检查整个文本结构，遇到非法语句时还没有创建任何 SDK 节点。
    for stmt in tree.body:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            _reject(stmt, "Only single-variable assignments are allowed")
        name = stmt.targets[0].id
        if name.startswith("_") or name == "geo":
            _reject(stmt, "Variables cannot be private or overwrite the reserved geo entry point")
        _check_expr(stmt.value)
        statements.append((name, stmt.value))

    program = GeoProgram()
    symbols: dict[str, object] = {"geo": program}

    def value(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in symbols:
                _reject(node, "Variable must be defined before use")
            return symbols[node.id]
        if isinstance(node, ast.List):
            return [value(item) for item in node.elts]
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.operand, ast.Constant) or not isinstance(
                node.operand.value, (int, float)
            ):
                _reject(node, "Only signed numeric literals are supported")
            return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Attribute):
                _reject(node, "Only registered SDK methods may be called")
            receiver = value(node.func.value)
            method = CALLS.get(type(receiver), {}).get(node.func.attr)
            if method is None:
                _reject(node, "Method is not registered for this SDK object")
            args = [value(a) for a in node.args]
            kwargs = {}
            for keyword in node.keywords:
                if keyword.arg is None:
                    _reject(node, "Argument expansion is forbidden")
                kwargs[keyword.arg] = value(keyword.value)
            try:
                return method(receiver, *args, **kwargs)
            except GeoError as exc:
                exc.details.setdefault("line", node.lineno)
                raise
            except (TypeError, ValueError) as exc:
                raise GeoError(
                    "CALL_ARGUMENTS",
                    "Invalid SDK call arguments",
                    method=node.func.attr,
                    line=node.lineno,
                    reason=str(exc),
                ) from exc
        _reject(node, "Unsupported expression")

    for name, expr in statements:
        result = value(expr)
        if isinstance(result, GeoProgram):
            _reject(expr, "The geo entry point cannot be aliased")
        symbols[name] = result
    output = symbols.get("result")
    if not isinstance(output, (Expression, dict)):
        raise GeoError("OUTPUT", "Assign an expression or geo.outputs(...) to result")
    return program.compile(output)
