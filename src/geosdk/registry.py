from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from .errors import GeoError
from .extended_contracts import specifications
from .models import Contract, DataType


class LoadParams(Contract):
    resource_id: str = Field(min_length=1)


class NamesParams(Contract):
    names: list[str] = Field(min_length=1)


class BinaryParams(Contract):
    scalar: int | float | None = None


class ClipParams(Contract):
    all_touched: bool = False


class ZonalParams(Contract):
    band: str = Field(min_length=1)
    statistics: list[Literal["count", "sum", "mean", "min", "max"]] = Field(min_length=1)
    prefix: str = Field(default="stat", min_length=1, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    all_touched: bool = False


class BufferParams(Contract):
    distance: float


class ReprojectParams(Contract):
    crs: str = Field(min_length=1)


class EmptyParams(Contract):
    pass


class CompareParams(BinaryParams):
    predicate: Literal["lt", "le", "eq", "ne", "ge", "gt"]


class ReclassifyParams(Contract):
    breaks: list[float]
    values: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_bins(self):
        if self.breaks != sorted(set(self.breaks)) or len(self.values) != len(self.breaks) + 1:
            raise ValueError("breaks must increase strictly; values must have len(breaks)+1 items")
        return self


class WhereParams(Contract):
    value: float


class TerrainParams(Contract):
    metric: Literal["slope", "aspect"]
    band: str = "Elevation"
    z_factor: float = 1.0


class PolygonizeParams(Contract):
    band: str
    code_field: str = "code"
    mean_field: str = "mean_value"
    area_field: str = "area"

    @model_validator(mode="after")
    def distinct_fields(self):
        fields = [self.code_field, self.mean_field, self.area_field, "pixel_count", "geometry"]
        if len(set(fields)) != len(fields) or any(not s.strip() for s in fields):
            raise ValueError("Output property names must be nonempty and distinct")
        return self


class SpatialFilterParams(Contract):
    predicate: Literal["intersects", "covered_by", "within", "disjoint"] = "intersects"


class RingsParams(Contract):
    radii: list[float] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def valid_radii(self):
        if self.radii[0] <= 0 or self.radii != sorted(set(self.radii)):
            raise ValueError("radii must be strictly increasing positive distances")
        return self


class RenamePropertiesParams(Contract):
    old: list[str] = Field(min_length=1)
    new: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_mapping(self):
        if (
            len(self.old) != len(self.new)
            or len(set(self.new)) != len(self.new)
            or len(set(self.old)) != len(self.old)
            or any(not s.strip() for s in self.old + self.new)
        ):
            raise ValueError("old and new must have equal lengths; new names must be unique")
        return self


class CenterZonalParams(ZonalParams):
    exclusive_by: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def centers_only(self):
        if self.all_touched:
            raise ValueError("zonal_centers does not support all_touched=True")
        return self


@dataclass(frozen=True)
class OperationSpec:
    id: str
    output: DataType
    inputs: dict[str, DataType]
    params: type[Contract]
    summary: str
    optional_inputs: tuple[str, ...] = ()


def spec(name, output, inputs, params, summary, optional=(), version=1):
    return OperationSpec(f"geo:{name}:v{version}", output, inputs, params, summary, optional)


_SPECS = [
    spec("raster.load", "Raster", {}, LoadParams, "Load a registered raster; no arbitrary path."),
    spec("vector.load", "Vector", {}, LoadParams, "Load a registered vector; no arbitrary path."),
    spec(
        "raster.select",
        "Raster",
        {"image": "Raster"},
        NamesParams,
        "Select existing bands by name.",
    ),
    spec(
        "raster.rename", "Raster", {"image": "Raster"}, NamesParams, "Rename every band in order."
    ),
    *[
        spec(
            f"raster.{name}",
            "Raster",
            {"image": "Raster", "other": "Raster"},
            BinaryParams,
            f"Element-wise raster {name}, or finite scalar. No automatic alignment or reprojection.",
            ("other",),
        )
        for name in ("add", "subtract", "multiply", "divide")
    ],
    spec(
        "raster.clip",
        "Raster",
        {"image": "Raster", "zones": "Vector"},
        ClipParams,
        "Mask and crop with supplied geometry coordinates. No automatic coordinate transformation.",
    ),
    spec(
        "vector.select",
        "Vector",
        {"collection": "Vector"},
        NamesParams,
        "Select existing properties; preserve geometry.",
    ),
    spec(
        "vector.reproject",
        "Vector",
        {"collection": "Vector"},
        ReprojectParams,
        "Explicitly reproject vector geometries.",
    ),
    spec(
        "vector.buffer",
        "Vector",
        {"collection": "Vector"},
        BufferParams,
        "Planar buffer in input coordinate units, including degrees. Signed finite distance; no CRS policy or implicit reprojection.",
        version=2,
    ),
    spec(
        "statistics.zonal",
        "Vector",
        {"image": "Raster", "zones": "Vector"},
        ZonalParams,
        "Zonal statistics using supplied geometry coordinates; no automatic transformation. Omit masked/nonfinite cells. Empty zones: count=0, other stats=null; preserve zones.",
    ),
]
_SPECS += [
    spec(
        "raster.abs", "Raster", {"image": "Raster"}, EmptyParams, "Absolute values; preserve masks."
    ),
    spec(
        "raster.compare",
        "Raster",
        {"image": "Raster", "other": "Raster"},
        CompareParams,
        "Compare to scalar or raster; output 0/1, propagate both input masks; no alignment.",
        ("other",),
    ),
    spec(
        "raster.mask",
        "Raster",
        {"image": "Raster", "condition": "Raster"},
        EmptyParams,
        "Keep image cells where condition is valid and nonzero. No alignment or reprojection.",
    ),
    spec(
        "raster.where",
        "Raster",
        {"image": "Raster", "condition": "Raster"},
        WhereParams,
        "Replace with scalar where condition is nonzero; propagate image and condition masks.",
    ),
    spec(
        "raster.reclassify",
        "Raster",
        {"image": "Raster"},
        ReclassifyParams,
        "Bins [-inf,b0), [b0,b1), ..., [bn,inf]; equality enters upper bin. Preserve masks.",
    ),
    spec(
        "raster.terrain",
        "Raster",
        {"image": "Raster"},
        TerrainParams,
        "3x3 Horn gradient in supplied affine coordinate units, multiplied by z_factor; degrees. "
        "Any missing neighbor or outer border invalid. Aspect downslope clockwise from north, flat=0. No CRS policy.",
    ),
    spec(
        "raster.polygonize",
        "Vector",
        {"image": "Raster", "values": "Raster"},
        PolygonizeParams,
        "Integer single-band labels, 4-connected shapes dissolved per code. Omit masked cells; "
        "pixel_count, configurable area_field=abs(affine determinant)*count (coordinate square units), optional mean from values band 1. "
        "No class means if values is absent; no geometry repair.",
        ("values",),
    ),
    spec(
        "vector.spatial_filter",
        "Vector",
        {"collection": "Vector", "zones": "Vector"},
        SpatialFilterParams,
        "Filter by predicate against union of zones; preserve input attributes/order; no transformation.",
    ),
    spec(
        "vector.clip",
        "Vector",
        {"collection": "Vector", "zones": "Vector"},
        EmptyParams,
        "Intersect each geometry with union of zones; preserve rows including empty geometries. No repair or transformation.",
    ),
    spec(
        "vector.rings",
        "Vector",
        {"collection": "Vector"},
        RingsParams,
        "Per feature, ordered concentric buffer differences in input units; quad_segs=16, round joins; "
        "add ring_id=1..N, inner_distance, outer_distance (input coordinate units); preserve source properties.",
    ),
    spec(
        "vector.rename_properties",
        "Vector",
        {"collection": "Vector"},
        RenamePropertiesParams,
        "Rename existing property columns in old/new lists, preserving geometry and other properties.",
    ),
    spec(
        "statistics.zonal_centers",
        "Vector",
        {"image": "Raster", "zones": "Vector"},
        CenterZonalParams,
        "Explicit pixel-center coverage including boundary; all_touched must be false. Preserve zones; empty count=0, "
        "other stats=null. exclusive_by optionally assigns overlap to first row within each group, before data masking; "
        "independent groups may overlap. No coordinate transformation.",
    ),
]
_SPECS.extend(specifications(spec))
_SPECS.append(
    spec(
        "vector.sort_geometry",
        "Vector",
        {"collection": "Vector"},
        EmptyParams,
        "Sort by geometry bounds then normalized WKB, ascending; empty geometries last. Useful before stable patch numbering.",
    )
)
OPERATIONS = {s.id: s for s in _SPECS}
OPERATIONS_BY_NAME = {s.id.split(":")[1]: s for s in _SPECS}


def operation_for_name(name: str) -> OperationSpec:
    return operation(OPERATIONS_BY_NAME[name].id)


def operation(operator: str) -> OperationSpec:
    if operator == "geo:vector.buffer:v1":
        raise GeoError(
            "OPERATION_VERSION",
            "Buffer v1 used the retired metre-only contract; recompile SDK source for buffer v2 using distance in coordinate units",
        )
    if operator not in OPERATIONS:
        raise GeoError("UNKNOWN_OPERATION", "Operation is not registered", operator=operator)
    return OPERATIONS[operator]


def capabilities():
    return [
        {
            "id": s.id,
            "inputs": s.inputs,
            "optional_inputs": list(s.optional_inputs),
            "output": s.output,
            "parameters": s.params.model_json_schema(),
            "summary": s.summary,
        }
        for s in _SPECS
    ]
