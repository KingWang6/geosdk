"""Function signatures and documentation for the function-oriented Python baseline.

This module intentionally depends only on the operation registry, not on optional GIS
runtime packages. It can therefore be used by the experiment controller when preparing
prompts for Docker-based execution.
"""

import inspect

from .registry import OPERATIONS_BY_NAME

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


def function_name(operation_name: str) -> str:
    return _FUNCTION_NAMES.get(operation_name, operation_name.replace(".", "_"))


def field_default(field):
    if field.is_required():
        return inspect.Parameter.empty
    if field.default_factory is not None:
        return field.default_factory()
    return field.default


def function_signature(spec, operation_name):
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
        kind = (
            inspect.Parameter.POSITIONAL_OR_KEYWORD
            if operation_name in {"raster.load", "vector.load"}
            else inspect.Parameter.KEYWORD_ONLY
        )
        parameters.append(
            inspect.Parameter(name, kind, default=field_default(field))
        )
    return inspect.Signature(parameters)


def functional_api_description():
    """Return the callable API specification supplied to the LLM."""
    functions = []
    for operation_name, spec in sorted(OPERATIONS_BY_NAME.items()):
        name = function_name(operation_name)
        signature = function_signature(spec, operation_name)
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
