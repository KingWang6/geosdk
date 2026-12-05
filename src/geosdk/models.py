from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

DataType = Literal["Raster", "Vector", "Table"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class NodeRef(Contract):
    kind: Literal["node"] = "node"
    ref: str = Field(min_length=1)


class ResourceUse(Contract):
    id: str = Field(min_length=1)
    type: DataType
    revision: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Node(Contract):
    id: str = Field(min_length=1)
    operator: str = Field(min_length=1)
    inputs: dict[str, NodeRef] = Field(default_factory=dict)
    params: dict[str, JsonValue] = Field(default_factory=dict)
    output_type: DataType


class Graph(Contract):
    schema_version: Literal["geosdk.graph/1"] = "geosdk.graph/1"
    operator_set: Literal["geosdk.ops/1"] = "geosdk.ops/1"
    resources: list[ResourceUse]
    nodes: list[Node] = Field(min_length=1, max_length=512)
    outputs: dict[str, NodeRef] = Field(min_length=1)

    def canonical_json(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class RasterMetadata(Contract):
    bands: list[str] = Field(min_length=1)
    crs: str | None = None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    transform: list[float] = Field(min_length=6, max_length=6)


class VectorMetadata(Contract):
    crs: str | None = None
    geometry_types: list[str]
    fields: list[str]


class Resource(Contract):
    id: str = Field(min_length=1)
    type: Literal["Raster", "Vector"]
    revision: str = Field(min_length=1)
    path: str = Field(min_length=1)
    title: str = ""
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raster: RasterMetadata | None = None
    vector: VectorMetadata | None = None


class CatalogDocument(Contract):
    schema_version: Literal["geosdk.catalog/1"] = "geosdk.catalog/1"
    resources: list[Resource]
