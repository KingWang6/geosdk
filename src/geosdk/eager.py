"""Immediate-execution Python interface backed by the GeoSDK operation kernels.

This module reuses the declarative SDK's operation registry and runtime
implementations while executing each operation as soon as it is called. It does not
construct or validate a computational graph.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pydantic import ValidationError

from .catalog import file_sha256
from .errors import GeoError
from .registry import operation_for_name
from .runtime import Executor, describe_raster, describe_vector
from .sdk import Expression, GeoProgram, RasterExpr, TableExpr, VectorExpr
from .values import RasterValue

_OUTPUT_SUFFIX = {"Raster": ".tif", "Vector": ".gpkg", "Table": ".json"}
class _EagerExpressionMixin:
    @property
    def type(self):
        return self.program._types[self.node_id]


class EagerRasterExpr(_EagerExpressionMixin, RasterExpr):
    pass


class EagerVectorExpr(_EagerExpressionMixin, VectorExpr):
    pass


class EagerTableExpr(_EagerExpressionMixin, TableExpr):
    pass


_OUTPUT_EXPRESSION = {
    "Raster": EagerRasterExpr,
    "Vector": EagerVectorExpr,
    "Table": EagerTableExpr,
}


class EagerGeoProgram(GeoProgram):
    """High-level Python SDK that evaluates every GIS operation immediately.

    Public raster/vector/table methods and operation signatures are inherited from
    GeoProgram. Unlike GeoProgram, this class stores materialized values rather
    than graph nodes. Per-operation parameter and input type contracts are retained,
    but AST parsing and graph construction/validation are not used.
    """

    def __init__(self, catalog, max_cells: int = 10_000_000, max_operations: int = 512):
        super().__init__()
        self.catalog = catalog
        self._executor = Executor(catalog, max_cells=max_cells)
        self._values: dict[str, Any] = {}
        self._types: dict[str, str] = {}
        self._trace: list[dict[str, Any]] = []
        self._started = time.perf_counter()
        self._max_operations = max_operations

    def _add(self, name: str, inputs: dict[str, Expression], params: dict):
        try:
            operation = operation_for_name(name)
        except KeyError as exc:
            raise GeoError(
                "UNKNOWN_OPERATION", "Operation is not registered", operation=name
            ) from exc

        required = set(operation.inputs) - set(operation.optional_inputs)
        supplied = set(inputs)
        if not required <= supplied or supplied - set(operation.inputs):
            raise GeoError(
                "INPUT_SLOTS",
                "Unexpected or missing operation inputs",
                operation=name,
                required=sorted(required),
                supplied=sorted(supplied),
            )

        for key, expression in inputs.items():
            if not isinstance(expression, Expression) or expression.program is not self:
                raise GeoError(
                    "GRAPH_OWNERSHIP",
                    "Inputs must belong to this EagerGeoProgram",
                    operation=name,
                    input=key,
                )
            if operation.inputs.get(key) != expression.type:
                raise GeoError(
                    "INPUT_TYPE",
                    "Input has the wrong data type",
                    operation=name,
                    input=key,
                    expected=operation.inputs.get(key),
                    actual=expression.type,
                )

        try:
            normalized = operation.params.model_validate(params).model_dump(mode="json")
        except ValidationError as exc:
            raise GeoError(
                "PARAMETER",
                "Invalid operation parameters",
                operation=name,
                errors=exc.errors(
                    include_url=False, include_input=False, include_context=False
                ),
            ) from exc

        if name in {
            "raster.add",
            "raster.subtract",
            "raster.multiply",
            "raster.divide",
            "raster.compare",
        }:
            if ("other" in inputs) == (normalized.get("scalar") is not None):
                raise GeoError(
                    "PARAMETER",
                    "Provide exactly one other raster or scalar",
                    operation=name,
                )
        if "names" in normalized:
            names = normalized["names"]
            if any(not item.strip() for item in names) or len(names) != len(set(names)):
                raise GeoError("PARAMETER", "Names must be nonempty and unique", operation=name)
        if "statistics" in normalized and len(normalized["statistics"]) != len(
            set(normalized["statistics"])
        ):
            raise GeoError("PARAMETER", "Statistics must be unique", operation=name)

        if len(self._values) >= self._max_operations:
            raise GeoError(
                "OPERATION_LIMIT",
                "An eager program may contain at most the configured number of operations",
                max_operations=self._max_operations,
            )

        operation_id = f"e{len(self._values) + 1}"
        operation_record = SimpleNamespace(
            id=operation_id, operator=operation.id, params=normalized
        )
        materialized_inputs = {
            key: self._values[value.node_id] for key, value in inputs.items()
        }
        started = time.perf_counter()
        try:
            value = self._executor._operation(operation_record, materialized_inputs)
            if isinstance(value, RasterValue) and value.data.size > self._executor.max_cells:
                raise GeoError(
                    "CELL_LIMIT",
                    "Intermediate raster exceeds this prototype's cell limit",
                    max_cells=self._executor.max_cells,
                )
        except GeoError as exc:
            exc.details.setdefault("operation_id", operation_id)
            exc.details.setdefault("operator", operation.id)
            raise
        except Exception as exc:
            raise GeoError(
                "EXECUTION",
                "GIS operation failed during eager execution",
                operation_id=operation_id,
                operator=operation.id,
                reason=str(exc),
            ) from exc

        # The handle stores only a type tag and a materialized value. No graph
        # node, dependency edge, or deferred expression is retained.
        self._types[operation_id] = operation.output
        self._values[operation_id] = value
        self._trace.append(
            {
                "operation_id": operation_id,
                "operator": operation.id,
                "elapsed_s": time.perf_counter() - started,
            }
        )
        return _OUTPUT_EXPRESSION[operation.output](self, operation_id)

    def compile(self, result):
        raise GeoError(
            "EAGER_MODE",
            "EagerGeoProgram executes operations immediately and does not construct a graph",
        )

    @staticmethod
    def _write_artifact(value: Any, path: Path) -> dict[str, Any]:
        if isinstance(value, RasterValue):
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=value.data.shape[2],
                height=value.data.shape[1],
                count=value.data.shape[0],
                dtype="float64",
                crs=value.crs,
                transform=value.transform,
                nodata=float("nan"),
            ) as dataset:
                dataset.write(value.data.filled(np.nan))
                dataset.descriptions = tuple(value.bands)
            metadata = describe_raster(path)
            output_type = "Raster"
        elif isinstance(value, gpd.GeoDataFrame):
            value.to_file(
                path,
                layer="result",
                driver="GPKG",
                engine="pyogrio",
                index=False,
            )
            metadata = describe_vector(path)
            output_type = "Vector"
        elif isinstance(value, pd.DataFrame):
            records = json.loads(value.to_json(orient="records", double_precision=15))
            path.write_text(
                json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            metadata = {"fields": list(value.columns), "rows": len(value)}
            output_type = "Table"
        else:
            raise GeoError(
                "OUTPUT_TYPE",
                "Unsupported eager execution output",
                actual_type=type(value).__name__,
            )

        return {
            "type": output_type,
            "path": path.name,
            "sha256": file_sha256(path),
            "metadata": metadata,
        }

    def execute(self, result: Expression | dict[str, Expression], output_path: str | Path):
        """Write an already-computed result to the benchmark's standard output target.

        A single expression is written directly to output_path. A named output
        dictionary is written as numbered artifacts plus a JSON manifest at
        output_path.
        """
        named_outputs = isinstance(result, dict)
        outputs = result if named_outputs else {"result": result}
        if not outputs:
            raise GeoError("OUTPUT", "At least one output is required")
        for name, expression in outputs.items():
            if not isinstance(name, str) or not name.strip():
                raise GeoError("OUTPUT", "Output names must be nonempty strings")
            if not isinstance(expression, Expression) or expression.program is not self:
                raise GeoError(
                    "GRAPH_OWNERSHIP",
                    "Every output must belong to this EagerGeoProgram",
                    output=name,
                )

        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise GeoError("OUTPUT_EXISTS", "Output target already exists", path=str(target))

        report_outputs: dict[str, dict[str, Any]] = {}
        if named_outputs:
            if target.suffix.lower() != ".json":
                raise GeoError(
                    "OUTPUT_TYPE",
                    "Named outputs require a JSON manifest target",
                    path=str(target),
                )
            manifest: dict[str, str] = {}
            for index, (name, expression) in enumerate(outputs.items()):
                value = self._values[expression.node_id]
                suffix = _OUTPUT_SUFFIX.get(expression.type)
                if suffix is None:
                    raise GeoError("OUTPUT_TYPE", "Unsupported named output type", output=name)
                artifact = target.parent / f"artifact_{index:02d}{suffix}"
                if artifact.exists():
                    raise GeoError(
                        "OUTPUT_EXISTS", "Named output artifact already exists", path=str(artifact)
                    )
                report_outputs[name] = self._write_artifact(value, artifact)
                manifest[name] = artifact.name
            target.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            name, expression = next(iter(outputs.items()))
            expected_suffix = _OUTPUT_SUFFIX.get(expression.type)
            if expected_suffix is None or target.suffix.lower() != expected_suffix:
                raise GeoError(
                    "OUTPUT_TYPE",
                    "Output path suffix does not match the result data type",
                    expected_suffix=expected_suffix,
                    actual_suffix=target.suffix.lower(),
                )
            report_outputs[name] = self._write_artifact(
                self._values[expression.node_id], target
            )

        return {
            "execution_mode": "eager",
            "catalog_sha256": self.catalog.snapshot(),
            "outputs": report_outputs,
            "trace": list(self._trace),
            "validation_scope": "operation_input_and_parameter_contracts",
            "elapsed_s": time.perf_counter() - self._started,
        }
