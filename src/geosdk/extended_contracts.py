"""Typed parameters for composable analysis operations; no analysis suitability rules."""

from typing import Literal

from pydantic import Field, model_validator

from .models import Contract


class DissolveParams(Contract):
    by: list[str] = Field(default_factory=list)


class MeasureParams(Contract):
    field: str = Field(min_length=1)
    metric: Literal["area", "length"]


class PropertyParams(Contract):
    field: str = Field(min_length=1)
    value: str | int | float | bool | None


class CalculateParams(Contract):
    field: str = Field(min_length=1)
    operation: Literal["add", "subtract", "multiply", "divide"]
    left: str | int | float
    right: str | int | float


class FilterParams(Contract):
    field: str = Field(min_length=1)
    predicate: Literal["lt", "le", "eq", "ne", "ge", "gt"]
    value: str | int | float | bool | None


class JoinParams(Contract):
    on: list[str]
    fields: list[str] = Field(min_length=1)


class IdParams(Contract):
    field: str = "row_id"
    start: int = 1


class SpatialCountParams(Contract):
    field: str = Field(min_length=1)
    unique_by: str | None = None
    distance: float | None = Field(default=None, ge=0)


class NearestParams(Contract):
    k: int = Field(default=1, ge=1, le=100)
    id_field: str = "source_id"
    exclude_self: bool = False
    prefix: str = "nearest"
    connections: bool = False


class OverlapParams(Contract):
    field: str = Field(min_length=1)
    exclude_matching: str | None = None


class GridParams(Contract):
    columns: int = Field(ge=1, le=100)
    rows: int = Field(ge=1, le=100)
    field: str = "grid_id"


class FocalParams(Contract):
    statistic: Literal["min", "max", "mean"]
    size: int = Field(ge=1, le=101)

    @model_validator(mode="after")
    def odd_window(self):
        if self.size % 2 == 0:
            raise ValueError("Window size must be odd")
        return self


class AggregateParams(Contract):
    factor: int = Field(ge=1, le=100)
    min_valid: int = Field(ge=1)

    @model_validator(mode="after")
    def possible_count(self):
        if self.min_valid > self.factor**2:
            raise ValueError("min_valid exceeds block cell count")
        return self


class ComponentsParams(Contract):
    band: str
    min_cells: int = Field(default=1, ge=1)


class CompleteParams(Contract):
    field: str
    values: list[str | int | float] = Field(min_length=1)
    zero_fields: list[str] = Field(default_factory=list)


class RasterStatisticsParams(Contract):
    band: str
    statistics: list[Literal["count", "mean", "p5", "p50", "p95"]] = Field(min_length=1)
    prefix: str = "stat"


class SampleParams(Contract):
    band: str
    field: str = "value"


class SampleLinesParams(Contract):
    distance: float = Field(gt=0)
    id_field: str = "source_id"


class LagParams(Contract):
    field: str
    output: str
    by: list[str] = Field(min_length=1)
    order: str


class GeometryPartsParams(Contract):
    dimension: Literal["point", "line", "polygon"]


class RenameParams(Contract):
    old: list[str] = Field(min_length=1)
    new: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def matching(self):
        if (
            len(self.old) != len(self.new)
            or len(set(self.old)) != len(self.old)
            or len(set(self.new)) != len(self.new)
        ):
            raise ValueError("Rename lists must have equal length and unique entries")
        return self


def specifications(spec):
    result = []
    for kind in ("Vector", "Table"):
        stem = kind.lower()
        for name, params, summary in (
            ("set_property", PropertyParams, "Set a literal property, preserving rows."),
            (
                "calculate",
                CalculateParams,
                "Column arithmetic; strings reference fields; zero division and nonfinite values become null.",
            ),
            (
                "filter",
                FilterParams,
                "Compare a property to a literal; null comparisons never match.",
            ),
            (
                "row_id",
                IdParams,
                "Stable sequential IDs in current row order; reject existing field.",
            ),
            (
                "lag_difference",
                LagParams,
                "Sort by group/order; current minus previous; first or missing pair gives null.",
            ),
        ):
            result.append(spec(f"{stem}.{name}", kind, {"collection": kind}, params, summary))
        result.extend(
            [
                spec(
                    f"{stem}.concat",
                    kind,
                    {"collection": kind, "other": kind},
                    Contract,
                    "Append rows in order; union property columns; no implicit coordinate conversion.",
                ),
                spec(
                    f"{stem}.join",
                    kind,
                    {"collection": kind, "other": kind},
                    JoinParams,
                    "Left many-to-one property join on keys; preserve left geometry/order. Empty keys broadcast exactly one right row; reject collisions or duplicate right keys.",
                ),
            ]
        )
    result.extend(
        [
            spec(
                "vector.dissolve",
                "Vector",
                {"collection": "Vector"},
                DissolveParams,
                "Union geometries per key in first-occurrence order; retain only keys and geometry. Without keys return one row including EMPTY for no input.",
            ),
            spec(
                "vector.difference",
                "Vector",
                {"collection": "Vector", "zones": "Vector"},
                Contract,
                "Subtract union of zones from each row, keeping attributes and empties.",
            ),
            spec(
                "vector.measure",
                "Vector",
                {"collection": "Vector"},
                MeasureParams,
                "Add planar geometry area or length in coordinate units; no CRS policy.",
            ),
            spec(
                "vector.explode",
                "Vector",
                {"collection": "Vector"},
                Contract,
                "Split multipart geometries in library order; retain properties; omit empty parts.",
            ),
            spec(
                "vector.geometry_parts",
                "Vector",
                {"collection": "Vector"},
                GeometryPartsParams,
                "Extract specified dimension recursively from collections, preserving one row including empty result per input.",
            ),
            spec(
                "vector.spatial_count",
                "Vector",
                {"collection": "Vector", "points": "Vector"},
                SpatialCountParams,
                "Per query geometry count intersecting input rows including boundary, or rows within explicit distance. Optional unique_by distinct non-null property. No cross-query deduplication.",
            ),
            spec(
                "vector.nearest",
                "Vector",
                {"collection": "Vector", "other": "Vector"},
                NearestParams,
                "Rank planar geometry distances then candidate ID; optional self exclusion by id_field; retain query geometry or shortest connecting lines. Add prefix_id, prefix_distance, prefix_rank; no matches retain query with null fields.",
            ),
            spec(
                "vector.overlap_area",
                "Vector",
                {"collection": "Vector", "other": "Vector"},
                OverlapParams,
                "Area intersecting union of other geometries, optionally excluding rows with equal specified key; preserve query geometry.",
            ),
            spec(
                "vector.grid",
                "Vector",
                {"collection": "Vector"},
                GridParams,
                "Split union bounding box into columns*rows rectangles; north-to-south, west-to-east IDs starting at 1. Does not clip to union.",
            ),
            spec(
                "vector.complete",
                "Vector",
                {"collection": "Vector"},
                CompleteParams,
                "Order and complete unique category values with EMPTY geometries; specified numeric fields fill zero, other fields null; reject duplicate keys or unlisted values.",
            ),
            spec(
                "vector.sample_lines",
                "Vector",
                {"collection": "Vector", "zones": "Vector"},
                SampleLinesParams,
                "Clip original line traversals to union of zones without merging retraced segments or splitting at self intersections. Sample each contiguous in-zone traversal every distance plus endpoints once. Original direction retained. Sort by oriented endpoint tuples then original part/chainage for zero-based part_id; chainage_m resets per clipped traversal.",
            ),
            spec(
                "raster.stack",
                "Raster",
                {"image": "Raster", "other": "Raster"},
                Contract,
                "Append bands; explicit identical grid required by operation; no resampling; unique band names.",
            ),
            spec(
                "raster.focal",
                "Raster",
                {"image": "Raster"},
                FocalParams,
                "Per-band complete odd square window reduction including center; any missing neighbor and outer half-window border invalid.",
            ),
            spec(
                "raster.aggregate",
                "Raster",
                {"image": "Raster"},
                AggregateParams,
                "Nonoverlapping factor*factor per-band mean; min_valid gate; dimensions must divide exactly; affine scaled, no shifting or resampling.",
            ),
            spec(
                "raster.components",
                "Vector",
                {"image": "Raster", "values": "Raster"},
                ComponentsParams,
                "Four-connected nonzero valid cells, stable IDs by top-left pixel; omit components below min_cells, preserve holes; patch_id,pixel_count,area_m2 and optional mean_value from first values band.",
                ("values",),
            ),
            spec(
                "raster.statistics",
                "Table",
                {"image": "Raster"},
                RasterStatisticsParams,
                "One-row JSON-compatible table: count=0 and other stats=null on empty support; linear quantiles, prefixed columns.",
            ),
            spec(
                "raster.sample",
                "Vector",
                {"image": "Raster", "points": "Vector"},
                SampleParams,
                "Read containing raster pixel at each point; outside/masked value=null; no coordinate transformation.",
            ),
            spec(
                "table.rename_properties",
                "Table",
                {"collection": "Table"},
                RenameParams,
                "Rename property columns; reject missing fields and duplicate target columns.",
            ),
            spec(
                "table.select",
                "Table",
                {"collection": "Table"},
                DissolveParams,
                "Select columns specified by by; preserve row order.",
            ),
        ]
    )
    return result
