"""Function-oriented, immediate-execution GIS API for the Python baseline.

The API exposes ordinary functions over materialized RasterValue, GeoDataFrame and
DataFrame objects. It shares GeoSDK's operation contracts and GIS kernels, but does
not expose GeoSDK expression objects, a fluent expression API, or a computational
graph.
"""

from __future__ import annotations

import inspect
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
from .registry import OPERATIONS_BY_NAME, operation_for_name
from .runtime import Executor, describe_raster, describe_vector
from .values import RasterValue

_OUTPUT_SUFFIX = {"Raster": ".tif", "Vector": ".gpkg", "Table": ".json"}

_FUNCTION_NAMES = {
    "raster.load": "read_raster",
    "vector.load": "read_vector",
    "raster.select": "select_bands",
    "raster.rename": "rename_bands",
    "raster.add": "add_rasters",
    "raster.subtract": "subtract_rasters",
    "raster.multiply": "multiply_rasters",
    "raster.divide": "divide_rasters",
    "raster.clip": "clip_raster",
    "raster.abs": "absolute_raster",
    "raster.compare": "compare_raster",
    "raster.mask": "mask_raster",
    "raster.where": "replace_raster_where",
    "raster.reclassify": "reclassify_raster",
    "raster.terrain": "derive_terrain",
    "raster.polygonize": "polygonize_raster",
    "vector.select": "select_fields",
    "vector.reproject": "reproject_vector",
    "vector.buffer": "buffer_vector",
    "vector.spatial_filter": "filter_features",
    "vector.clip": "clip_vector",
    "vector.rings": "create_buffer_rings",
    "vector.rename_properties": "rename_vector_fields",
    "vector.sort_geometry": "sort_by_geometry",
    "statistics.zonal": "zonal_statistics",
    "statistics.zonal_centers": "zonal_statistics_centers",
}


def _function_name(operation_name: str) -> str:
    return _FUNCTION_NAMES.get(operation_name, operation_name.replace(".", "_"))


def _field_default(field):
    if field.is_required():
        return inspect.Parameter.empty
    if field.default_factory is not None:
        return field.default_factory()
    return field.default


def _function_signature(spec, operation_name):
    parameters = []
    input_names = list(spec.inputs)
    optional_inputs = set(spec.optional_inputs)
    required_inputs = [name for name in input_names if name not in optional_inputs]
    optional_input_names = [name for name in input_names if name in optional_inputs]

    for name in required_inputs:
        parameters.append(
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
    for name in optional_input_names:
        parameters.append(
            inspect.Parameter(
                name, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
            )
        )

    for name, field in spec.params.model_fields.items():
        kind = inspect.Parameter.POSITIONAL_OR_KEYWORD if operation_name in {
            "raster.load", "vector.load"
        } else inspect.Parameter.KEYWORD_ONLY
        parameters.append(
            inspect.Parameter(name, kind, default=_field_default(field))
        )
    return inspect.Signature(parameters)


def _value_type(value):
    if isinstance(value, RasterValue):
        return "Raster"
    if isinstance(value, gpd.GeoDataFrame):
        return "Vector"
    if isinstance(value, pd.DataFrame):
        return "Table"
    return None


def functional_api_description():
    """Return the callable API specification supplied to the LLM."""
    functions = []
    for operation_name, spec in sorted(OPERATIONS_BY_NAME.items()):
        name = _function_name(operation_name)
        signature = _function_signature(spec, operation_name)
        functions.append(
            {
                "function": name,
                "signature": f"{name}{signature}",
                "inputs": spec.inputs,
                "optional_inputs": list(spec.optional_inputs),
                "summary": spec.summary,
            }
        )
    functions.extend(
        [
            {
                "function": "normalized_difference",
                "signature": "normalized_difference(image, positive_band, negative_band, name='index')",
                "summary": "Calculate a normalized difference index from two existing raster bands.",
            },
            {
                "function": "outputs",
                "signature": "outputs(names, values)",
                "summary": "Return a named dictionary of materialized output objects.",
            },
        ]
    )
    return {
        "style": "ordinary Python function calls over materialized data objects",
        "functions": functions,
        "data_objects": {
            "Raster": "RasterValue containing a masked array, transform, CRS and band names",
            "Vector": "GeoPandas GeoDataFrame",
            "Table": "Pandas DataFrame",
        },
        "execution": "Each function performs its GIS operation immediately and returns the actual result object.",
        "restrictions": [
            "Do not use GeoSDK expression objects or chained data-object methods.",
            "Do not import geosdk or access arbitrary input/output paths.",
            "Read inputs only with read_raster(resource_id) and read_vector(resource_id).",
            "Assign the final data object or outputs(...) result to result.",
        ],
    }


class FunctionalGIS:
    """Provides ordinary function-style GIS operations over materialized data.

    Example:
        image = read_raster("D1")
        zones = read_vector("D2")
        selected = select_bands(image, names=["B8", "B4"])
        ndvi = normalized_difference(selected, "B8", "B4", name="NDVI")
        result = zonal_statistics(ndvi, zones, band="NDVI",
                                  statistics=["count", "mean"])

    Functions are exposed through :meth:\`namespace\` and injected into the
    generated program's global namespace by the trusted experiment worker.
    """

    def __init__(self, catalog, max_cells: int = 10_000_000, max_operations: int = 512):
        self.catalog = catalog
        self._executor = Executor(catalog, max_cells=max_cells)
        self._max_operations = max_operations
        self._operation_count = 0
        self._trace: list[dict[str, Any]] = []
        self._started = time.perf_counter()
        function_names = [_function_name(name) for name in OPERATIONS_BY_NAME]
        if len(function_names) != len(set(function_names)):
            raise RuntimeError("Operation aliases must map to unique Python function names.")
        self._functions = {
            _function_name(name): self._make_function(name, spec)
            for name, spec in OPERATIONS_BY_NAME.items()
        }
        self._functions["normalized_difference"] = self.normalized_difference
        self._functions["outputs"] = self.outputs

    def _make_function(self, operation_name, spec):
        function_name = _function_name(operation_name)
        signature = _function_signature(spec, operation_name)
        input_names = list(spec.inputs)
        parameter_names = list(spec.params.model_fields)

        def operation_function(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = bound.arguments
            inputs = {
                name: arguments[name]
                for name in input_names
                if arguments.get(name) is not None
            }
            params = {name: arguments[name] for name in parameter_names}
            return self._apply(operation_name, inputs, params)

        operation_function.__name__ = function_name
        operation_function.__qualname__ = function_name
        operation_function.__signature__ = signature
        operation_function.__doc__ = (
            f"{spec.summary}\n"
            f"Inputs: {spec.inputs}. Optional inputs: {list(spec.optional_inputs)}."
        )
        return operation_function

    def namespace(self):
        """Return the bare function names available to a generated Python script."""
        return dict(self._functions)

    def _apply(self, operation_name, inputs, params):
        spec = operation_for_name(operation_name)
        required = set(spec.inputs) - set(spec.optional_inputs)
        supplied = set(inputs)
        if not required <= supplied or supplied - set(spec.inputs):
            raise GeoError(
                "INPUT_SLOTS",
                "Unexpected or missing operation inputs",
                operation=operation_name,
                required=sorted(required),
                supplied=sorted(supplied),
            )

        for key, value in inputs.items():
            expected = spec.inputs[key]
            actual = _value_type(value)
            if actual != expected:
                raise GeoError(
                    "INPUT_TYPE",
                    "Input has the wrong data type",
                    operation=operation_name,
                    input=key,
                    expected=expected,
                    actual=actual,
                )

        try:
            normalized = spec.params.model_validate(params).model_dump(mode="json")
        except ValidationError as exc:
            raise GeoError(
                "PARAMETER",
                "Invalid operation parameters",
                operation=operation_name,
                errors=exc.errors(
                    include_url=False, include_input=False, include_context=False
                ),
            ) from exc

        if operation_name in {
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
                    operation=operation_name,
                )

        if self._operation_count >= self._max_operations:
            raise GeoError(
                "OPERATION_LIMIT",
                "A functional Python program may contain at most the configured number of GIS operations",
                max_operations=self._max_operations,
            )

        self._operation_count += 1
        operation_id = f"e{self._operation_count}"
        node = SimpleNamespace(id=operation_id, operator=spec.id, params=normalized)
        started = time.perf_counter()
        try:
            value = self._executor._operation(node, inputs)
            if _value_type(value) != spec.output:
                raise GeoError(
                    "OUTPUT_TYPE",
                    "GIS operation returned an unexpected data type",
                    operation=operation_name,
                    expected=spec.output,
                    actual=_value_type(value),
                )
            if isinstance(value, RasterValue) and value.data.size > self._executor.max_cells:
                raise GeoError(
                    "CELL_LIMIT",
                    "Intermediate raster exceeds this prototype's cell limit",
                    max_cells=self._executor.max_cells,
                )
        except GeoError as exc:
            exc.details.setdefault("operation_id", operation_id)
            exc.details.setdefault("operator", spec.id)
            raise
        except Exception as exc:
            raise GeoError(
                "EXECUTION",
                "GIS operation failed during immediate execution",
                operation_id=operation_id,
                operator=spec.id,
                reason=str(exc),
            ) from exc

        self._trace.append(
            {
                "operation_id": operation_id,
                "operation": operation_name,
                "elapsed_s": time.perf_counter() - started,
            }
        )
        return value

    def normalized_difference(
        self, image: RasterValue, positive_band: str, negative_band: str, name: str = "index"
    ):
        """Calculate (positive-negative)/(positive+negative) as immediate function calls."""
        select = self._functions["select_bands"]
        subtract = self._functions["subtract_rasters"]
        add = self._functions["add_rasters"]
        divide = self._functions["divide_rasters"]
        rename = self._functions["rename_bands"]
        positive = select(image, names=[positive_band])
        negative = select(image, names=[negative_band])
        numerator = subtract(positive, negative)
        denominator = add(positive, negative)
        return rename(divide(numerator, denominator), names=[name])

    @staticmethod
    def outputs(names, values):
        if (
            not names
            or len(names) != len(values)
            or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name.strip() for name in names)
        ):
            raise GeoError("OUTPUT", "Provide matching unique nonempty output names and values")
        if any(_value_type(value) is None for value in values):
            raise GeoError("OUTPUT_TYPE", "Every output must be a Raster, Vector or Table value")
        return dict(zip(names, values))

    @staticmethod
    def output_suffix(result):
        if isinstance(result, dict):
            return ".json"
        suffix = _OUTPUT_SUFFIX.get(_value_type(result))
        if suffix is None:
            raise GeoError(
                "OUTPUT_TYPE",
                "Unsupported result object",
                actual_type=type(result).__name__,
            )
        return suffix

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
                "Unsupported output value",
                actual_type=type(value).__name__,
            )

        return {
            "type": output_type,
            "path": path.name,
            "sha256": file_sha256(path),
            "metadata": metadata,
        }

    def write_result(self, result, output_path: str | Path):
        """Serialize one materialized result or a named output dictionary."""
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise GeoError("OUTPUT_EXISTS", "Output target already exists", path=str(target))

        named_outputs = isinstance(result, dict)
        outputs = result if named_outputs else {"result": result}
        if not outputs:
            raise GeoError("OUTPUT", "At least one output is required")
        for name, value in outputs.items():
            if not isinstance(name, str) or not name.strip() or _value_type(value) is None:
                raise GeoError("OUTPUT", "Output names and materialized values must be valid")

        report_outputs = {}
        if named_outputs:
            if target.suffix.lower() != ".json":
                raise GeoError(
                    "OUTPUT_TYPE",
                    "Named outputs require a JSON manifest target",
                    path=str(target),
                )
            manifest = {}
            for index, (name, value) in enumerate(outputs.items()):
                suffix = _OUTPUT_SUFFIX[_value_type(value)]
                artifact = target.parent / f"artifact_{index:02d}{suffix}"
                if artifact.exists():
                    raise GeoError(
                        "OUTPUT_EXISTS",
                        "Named output artifact already exists",
                        path=str(artifact),
                    )
                report_outputs[name] = self._write_artifact(value, artifact)
                manifest[name] = artifact.name
            target.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            name, value = next(iter(outputs.items()))
            expected_suffix = _OUTPUT_SUFFIX[_value_type(value)]
            if target.suffix.lower() != expected_suffix:
                raise GeoError(
                    "OUTPUT_TYPE",
                    "Output path suffix does not match the result data type",
                    expected_suffix=expected_suffix,
                    actual_suffix=target.suffix.lower(),
                )
            report_outputs[name] = self._write_artifact(value, target)

        return {
            "execution_mode": "functional_python",
            "catalog_sha256": self.catalog.snapshot(),
            "outputs": report_outputs,
            "trace": list(self._trace),
            "validation_scope": "per_operation_input_and_parameter_contracts",
            "elapsed_s": time.perf_counter() - self._started,
        }
