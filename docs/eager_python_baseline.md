# Function-oriented eager Python baseline

## Purpose

The eager Python arm exposes ordinary Python functions that operate on materialized geospatial data objects. It deliberately does not reuse the declarative GeoSDK expression syntax.

The functions share the GeoSDK operation registry, parameter schemas, resource catalog, and GIS execution kernels. Each function executes immediately and returns an actual `RasterValue`, `GeoDataFrame`, or `DataFrame`. No expression objects or computational graph are constructed.

## Example

The trusted worker injects the listed functions into the generated program's global namespace. The model writes ordinary Python code:

```python
image = read_raster("D1")
zones = read_vector("D2")

selected = select_bands(image, names=["B8", "B4"])
ndvi = normalized_difference(selected, "B8", "B4", name="NDVI")

result = zonal_statistics(
    ndvi,
    zones,
    band="NDVI",
    statistics=["count", "mean", "min", "max"],
    prefix="ndvi",
)
```

Here, `image`, `selected`, and `ndvi` are materialized raster values; `zones` and `result` are GeoPandas data frames. Functions accept data objects explicitly rather than being chained as methods on GeoSDK expression objects.

## Function API

The experiment prompt includes the complete function list, signatures, input data types, and operation summaries generated from the shared operation registry. Common aliases include:

- `read_raster`, `read_vector`;
- `select_bands`, `rename_bands`;
- `add_rasters`, `subtract_rasters`, `multiply_rasters`, `divide_rasters`;
- `clip_raster`, `reclassify_raster`, `derive_terrain`;
- `select_fields`, `reproject_vector`, `buffer_vector`;
- `zonal_statistics`, `zonal_statistics_centers`;
- `normalized_difference`, `outputs`.

Other registered operations are exposed as function names derived from their operation identifiers.

## What is shared and what differs

Shared between eager Python and declarative GeoSDK:

- registered GIS operations and parameter schemas;
- raster, vector, and table processing kernels;
- resource catalog and resource fingerprint checks;
- operation semantics and output serialization contracts.

Specific to the eager Python arm:

- ordinary Python function-call syntax;
- materialized data objects passed explicitly between functions;
- immediate operation execution;
- per-operation input-type and parameter-contract checks.

Specific to the declarative GeoSDK arm:

- restricted AST interpretation;
- lazy expression construction;
- computational graph construction and pruning;
- global graph validation and graph execution.

The eager Python arm is therefore a high-level functional wrapper baseline, not a raw Python baseline and not an unconstrained GIS execution environment.

## Experimental interpretation

The direct Python versus eager Python comparison examines the effect of providing high-level GIS operation wrappers rather than requiring the model to implement more processing details using general-purpose libraries.

The eager Python versus declarative GeoSDK comparison examines the additional effect of declarative expression construction, graph representation, global validation, and graph-based execution when the underlying GIS operations are shared.

The second comparison does not isolate graph validation alone. Differences must be interpreted as the combined effect of the declarative execution pipeline.
