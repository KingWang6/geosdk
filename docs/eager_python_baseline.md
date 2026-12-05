# Eager Python baseline

## Purpose

`EagerGeoProgram` is an immediate-execution high-level Python interface for the controlled comparison with the declarative GeoSDK arm.

It reuses the same operation registry, parameter models, and GIS operation implementations as the declarative SDK. Each operation is evaluated when called and returns a lightweight typed handle to its materialized result. It does not parse generated source with the restricted GeoSDK AST interpreter, construct a computational graph, or perform global graph validation.

## Minimal use

```python
# The trusted experiment worker provides `geo` as an EagerGeoProgram.
image = geo.raster("image_resource")
zones = geo.vector("zones_resource")

ndvi = image.normalized_difference("B8", "B4", name="NDVI")
result = geo.zonal_statistics(
    ndvi,
    zones,
    band="NDVI",
    statistics=["count", "mean", "min", "max"],
    prefix="ndvi",
)
```


The experiment worker writes the final `result` to the same output contract used by the Python and declarative SDK arms. For multiple outputs, use `geo.outputs(names, values)`.

## What is shared and what differs

Shared between eager and declarative modes:

- registered GIS operation names and parameter schemas;
- per-operation input/output data types;
- raster, vector, and table operation kernels;
- resource catalog, resource fingerprint checks, and raster cell limits;
- output serialization formats and benchmark output contracts.

Specific to declarative mode:

- restricted AST interpretation;
- lazy expression construction;
- computational graph construction and pruning;
- global graph validation and graph execution.

The eager mode retains per-operation parameter and input-type checks because these are part of the public operation contract. It does not claim to be an unconstrained raw Python baseline; it is the high-level Python-wrapper baseline requested for the reviewer comparison.

## Experiment configuration

The experiment runner accepts three arms:

- `python`: direct Python GIS implementation using general-purpose GIS libraries;
- `eager`: ordinary Python syntax using the high-level eager GeoSDK operations;
- `sdk`: restricted declarative GeoSDK program compiled to a graph and validated before execution.

Use the same task bundle, model configuration, input resources, and output contracts across the three arms. Record the exact source commit and environment for every run.

## Scope and limitation

This baseline isolates the additional effect of the declarative execution pipeline relative to a high-level Python interface, but it does not isolate graph validation from all other declarative components. Differences between the eager and declarative arms include expression language restrictions, graph construction, execution scheduling, and global validation. Do not attribute the entire eager-to-declarative difference to validation alone.
