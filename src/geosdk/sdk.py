from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import ValidationError

from .errors import GeoError
from .models import DataType, Graph, Node, NodeRef, ResourceUse
from .registry import operation_for_name


@dataclass(frozen=True)
class Expression:
    program: GeoProgram
    node_id: str

    @property
    def type(self) -> DataType:
        return self.program._nodes[self.node_id].output_type


class PropertyExpression(Expression):
    def _property_op(self, name, params, other=None):
        inputs = {"collection": self}
        if other is not None:
            inputs["other"] = other
        return self.program._add(f"{self.type.lower()}.{name}", inputs, params)

    def set_property(self, field, value):
        return self._property_op("set_property", {"field": field, "value": value})

    def calculate(self, field, operation, left, right):
        return self._property_op(
            "calculate", {"field": field, "operation": operation, "left": left, "right": right}
        )

    def filter(self, field, predicate, value):
        return self._property_op("filter", {"field": field, "predicate": predicate, "value": value})

    def row_id(self, field="row_id", start=1):
        return self._property_op("row_id", {"field": field, "start": start})

    def concat(self, other):
        return self._property_op("concat", {}, other)

    def join(self, other, on, fields):
        return self._property_op("join", {"on": on, "fields": fields}, other)

    def lag_difference(self, field, output, by, order):
        return self._property_op(
            "lag_difference", {"field": field, "output": output, "by": by, "order": order}
        )


class TableExpr(PropertyExpression):
    def select_properties(self, *names):
        return self._property_op("select", {"by": list(names)})

    def rename_properties(self, old, new):
        return self._property_op("rename_properties", {"old": old, "new": new})


class RasterExpr(Expression):
    def stack(self, other):
        return self.program._add("raster.stack", {"image": self, "other": other}, {})

    def focal(self, statistic, size):
        return self.program._add(
            "raster.focal", {"image": self}, {"statistic": statistic, "size": size}
        )

    def aggregate(self, factor, min_valid):
        return self.program._add(
            "raster.aggregate", {"image": self}, {"factor": factor, "min_valid": min_valid}
        )

    def components(self, band, min_cells=1, values=None):
        inputs = {"image": self}
        if values is not None:
            inputs["values"] = values
        return self.program._add(
            "raster.components", inputs, {"band": band, "min_cells": min_cells}
        )

    def statistics(self, band, statistics, prefix="stat"):
        return self.program._add(
            "raster.statistics",
            {"image": self},
            {"band": band, "statistics": statistics, "prefix": prefix},
        )

    def sample(self, points, band, field="value"):
        return self.program._add(
            "raster.sample", {"image": self, "points": points}, {"band": band, "field": field}
        )

    def select(self, *names: str) -> RasterExpr:
        return self.program._add("raster.select", {"image": self}, {"names": list(names)})

    def rename(self, *names: str) -> RasterExpr:
        return self.program._add("raster.rename", {"image": self}, {"names": list(names)})

    def _binary(self, method, other):
        inputs: dict[str, Expression] = {"image": self}
        params = {}
        if isinstance(other, RasterExpr):
            inputs["other"] = other
        else:
            params["scalar"] = other
        return self.program._add(f"raster.{method}", inputs, params)

    def add(self, other):
        return self._binary("add", other)

    def subtract(self, other):
        return self._binary("subtract", other)

    def multiply(self, other):
        return self._binary("multiply", other)

    def divide(self, other):
        return self._binary("divide", other)

    def abs(self):
        return self.program._add("raster.abs", {"image": self}, {})

    def compare(self, predicate: str, other):
        inputs: dict[str, Expression] = {"image": self}
        params = {"predicate": predicate}
        if isinstance(other, RasterExpr):
            inputs["other"] = other
        else:
            params["scalar"] = other
        return self.program._add("raster.compare", inputs, params)

    def mask(self, condition: RasterExpr):
        return self.program._add("raster.mask", {"image": self, "condition": condition}, {})

    def where(self, condition: RasterExpr, value: float):
        return self.program._add(
            "raster.where", {"image": self, "condition": condition}, {"value": value}
        )

    def reclassify(self, breaks: list[float], values: list[float]):
        return self.program._add(
            "raster.reclassify", {"image": self}, {"breaks": breaks, "values": values}
        )

    def terrain(self, metric: str, band="Elevation", z_factor=1.0):
        return self.program._add(
            "raster.terrain",
            {"image": self},
            {"metric": metric, "band": band, "z_factor": z_factor},
        )

    def polygonize(
        self,
        band: str,
        values: RasterExpr | None = None,
        code_field="code",
        mean_field="mean_value",
        area_field="area",
    ):
        inputs: dict[str, Expression] = {"image": self}
        if values is not None:
            inputs["values"] = values
        return self.program._add(
            "raster.polygonize",
            inputs,
            {
                "band": band,
                "code_field": code_field,
                "mean_field": mean_field,
                "area_field": area_field,
            },
        )

    def normalized_difference(self, positive_band: str, negative_band: str, name="index"):
        # 组合 API 仍由普通 SDK 方法惰性构图，不读取源码或实际像元。
        a, b = self.select(positive_band), self.select(negative_band)
        return a.subtract(b).divide(a.add(b)).rename(name)

    def clip(self, zones: VectorExpr, all_touched: bool = False):
        return self.program._add(
            "raster.clip", {"image": self, "zones": zones}, {"all_touched": all_touched}
        )


class VectorExpr(PropertyExpression):
    def dissolve(self, by=None):
        return self._property_op("dissolve", {"by": [] if by is None else by})

    def difference(self, zones):
        return self.program._add("vector.difference", {"collection": self, "zones": zones}, {})

    def measure(self, field, metric):
        return self._property_op("measure", {"field": field, "metric": metric})

    def explode(self):
        return self._property_op("explode", {})

    def sort_geometry(self):
        return self._property_op("sort_geometry", {})

    def geometry_parts(self, dimension):
        return self._property_op("geometry_parts", {"dimension": dimension})

    def spatial_count(self, points, field, unique_by=None, distance=None):
        return self.program._add(
            "vector.spatial_count",
            {"collection": self, "points": points},
            {"field": field, "unique_by": unique_by, "distance": distance},
        )

    def nearest(
        self,
        other,
        k=1,
        id_field="source_id",
        exclude_self=False,
        prefix="nearest",
        connections=False,
    ):
        return self._property_op(
            "nearest",
            {
                "k": k,
                "id_field": id_field,
                "exclude_self": exclude_self,
                "prefix": prefix,
                "connections": connections,
            },
            other,
        )

    def overlap_area(self, other, field, exclude_matching=None):
        return self._property_op(
            "overlap_area", {"field": field, "exclude_matching": exclude_matching}, other
        )

    def grid(self, columns, rows, field="grid_id"):
        return self._property_op("grid", {"columns": columns, "rows": rows, "field": field})

    def complete(self, field, values, zero_fields=None):
        return self._property_op(
            "complete",
            {
                "field": field,
                "values": values,
                "zero_fields": [] if zero_fields is None else zero_fields,
            },
        )

    def sample_lines(self, zones, distance, id_field="source_id"):
        return self.program._add(
            "vector.sample_lines",
            {"collection": self, "zones": zones},
            {"distance": distance, "id_field": id_field},
        )

    def spatial_filter(self, zones: VectorExpr, predicate="intersects"):
        return self.program._add(
            "vector.spatial_filter", {"collection": self, "zones": zones}, {"predicate": predicate}
        )

    def clip(self, zones: VectorExpr):
        return self.program._add("vector.clip", {"collection": self, "zones": zones}, {})

    def rings(self, radii: list[float]):
        return self.program._add("vector.rings", {"collection": self}, {"radii": radii})

    def rename_properties(self, old: list[str], new: list[str]):
        return self.program._add(
            "vector.rename_properties", {"collection": self}, {"old": old, "new": new}
        )

    def select_properties(self, *names: str):
        return self.program._add("vector.select", {"collection": self}, {"names": list(names)})

    def reproject(self, crs: str):
        return self.program._add("vector.reproject", {"collection": self}, {"crs": crs})

    def buffer(self, distance: float):
        return self.program._add("vector.buffer", {"collection": self}, {"distance": distance})


class GeoProgram:
    def __init__(self):
        self._nodes: dict[str, Node] = {}

    def _add(self, name: str, inputs: Mapping[str, Expression], params: dict):
        # 把"操作 名字"变成"操作 ID"(在registry.py中注册)
        op = operation_for_name(name)
        for key, value in inputs.items():
            if not isinstance(value, Expression) or value.program is not self:
                raise GeoError(
                    "GRAPH_OWNERSHIP", "Inputs must belong to this GeoProgram", input=key
                )
            if op.inputs.get(key) != value.type:
                raise GeoError("INPUT_TYPE", "Input has the wrong data type", input=key)
        try:
            normalized = op.params.model_validate(params).model_dump(mode="json")
        except ValidationError as exc:
            raise GeoError(
                "PARAMETER",
                "Invalid operation parameters",
                errors=exc.errors(include_url=False, include_input=False, include_context=False),
            ) from exc
        node_id = f"n{len(self._nodes) + 1}"
        if len(self._nodes) >= 512:
            raise GeoError("GRAPH_LIMIT", "A program may contain at most 512 nodes")
        self._nodes[node_id] = Node(
            id=node_id,
            operator=op.id,
            inputs={k: NodeRef(ref=v.node_id) for k, v in inputs.items()},
            params=normalized,
            output_type=op.output,
        )
        return {"Raster": RasterExpr, "Vector": VectorExpr, "Table": TableExpr}[op.output](
            self, node_id
        )

    def raster(self, resource_id: str) -> RasterExpr:
        return self._add("raster.load", {}, {"resource_id": resource_id})

    def vector(self, resource_id: str) -> VectorExpr:
        return self._add("vector.load", {}, {"resource_id": resource_id})

    def outputs(self, names, values):
        if not names or len(names) != len(values) or len(set(names)) != len(names):
            raise GeoError("OUTPUT", "Provide matching unique output names and expressions")
        if any(not isinstance(n, str) or not n.strip() for n in names):
            raise GeoError("OUTPUT", "Output names must be nonempty strings")
        if any(not isinstance(v, Expression) or v.program is not self for v in values):
            raise GeoError("GRAPH_OWNERSHIP", "Named outputs must belong to this program")
        return dict(zip(names, values))

    def zonal_statistics(
        self,
        image: RasterExpr,
        zones: VectorExpr,
        band: str,
        statistics: list[str],
        prefix="stat",
        all_touched=False,
    ) -> VectorExpr:
        return self._add(
            "statistics.zonal",
            {"image": image, "zones": zones},
            {"band": band, "statistics": statistics, "prefix": prefix, "all_touched": all_touched},
        )

    def zonal_statistics_centers(
        self,
        image: RasterExpr,
        zones: VectorExpr,
        band: str,
        statistics: list[str],
        prefix="stat",
        exclusive_by: str | None = None,
    ) -> VectorExpr:
        return self._add(
            "statistics.zonal_centers",
            {"image": image, "zones": zones},
            {
                "band": band,
                "statistics": statistics,
                "prefix": prefix,
                "exclusive_by": exclusive_by,
            },
        )

    def compile(self, result: Expression | dict[str, Expression]) -> Graph:
        outputs = result if isinstance(result, dict) else {"result": result}
        if not outputs:
            raise GeoError("OUTPUT", "At least one output is required")
        required = set()

        def include(node_id):
            if node_id in required:
                return
            required.add(node_id)
            for ref in self._nodes[node_id].inputs.values():
                include(ref.ref)

        for expr in outputs.values():
            if not isinstance(expr, Expression) or expr.program is not self:
                raise GeoError("GRAPH_OWNERSHIP", "Output belongs to another program")
            include(expr.node_id)
        nodes = [n.model_copy(deep=True) for n in self._nodes.values() if n.id in required]
        resources: dict[str, ResourceUse] = {}
        for n in nodes:
            if n.operator in ("geo:raster.load:v1", "geo:vector.load:v1"):
                rid = str(n.params["resource_id"])
                if rid in resources and resources[rid].type != n.output_type:
                    raise GeoError(
                        "RESOURCE_TYPE", "Resource used with conflicting types", resource_id=rid
                    )
                resources[rid] = ResourceUse(id=rid, type=n.output_type)
        return Graph(
            resources=list(resources.values()),
            nodes=nodes,
            outputs={k: NodeRef(ref=v.node_id) for k, v in outputs.items()},
        )
