from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import transform as window_transform
from shapely import buffer as planar_buffer
from shapely.geometry import mapping

from .catalog import file_sha256
from .errors import GeoError
from .extended_operations import execute_extended
from .operations import execute_extension
from .validation import validate_graph
from .values import RasterValue


def source_fingerprint():
    digest = hashlib.sha256()
    package = Path(__file__).parent
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def describe_raster(path):
    with rasterio.open(path) as ds:
        return {
            "bands": [v or f"band_{i}" for i, v in enumerate(ds.descriptions, 1)],
            "crs": ds.crs.to_string() if ds.crs else None,
            "width": ds.width,
            "height": ds.height,
            "transform": list(ds.transform)[:6],
        }


def describe_vector(path):
    frame = gpd.read_file(path, engine="pyogrio")
    return {
        "crs": frame.crs.to_string() if frame.crs else None,
        "geometry_types": sorted(set(frame.geom_type.dropna())),
        "fields": [c for c in frame.columns if c != frame.geometry.name],
    }


class Executor:
    def __init__(self, catalog, max_cells=10_000_000):
        self.catalog = catalog
        self.max_cells = max_cells

    def _load(self, node):
        resource = self.catalog.get(node.params["resource_id"])
        path = self.catalog.path(resource.id)
        if resource.type == "Raster":
            actual = describe_raster(path)
            expected = resource.raster.model_dump(mode="json")
            if actual != expected:
                raise GeoError(
                    "METADATA_MISMATCH",
                    "Raster metadata differs from catalog",
                    resource_id=resource.id,
                )
            with rasterio.open(path) as ds:
                if ds.width * ds.height * ds.count > self.max_cells:
                    raise GeoError(
                        "CELL_LIMIT",
                        "Raster exceeds this prototype's cell limit",
                        max_cells=self.max_cells,
                    )
                data = np.ma.masked_invalid(ds.read(masked=True).astype("float64"))
                return RasterValue(data, ds.transform, ds.crs, resource.raster.bands)
        frame = gpd.read_file(path, engine="pyogrio")
        expected = resource.vector
        if (
            (frame.crs.to_string() if frame.crs else None) != expected.crs
            or sorted(set(frame.geom_type.dropna())) != sorted(expected.geometry_types)
            or [c for c in frame.columns if c != frame.geometry.name] != expected.fields
        ):
            raise GeoError(
                "METADATA_MISMATCH", "Vector metadata differs from catalog", resource_id=resource.id
            )
        return frame

    @staticmethod
    def _binary(name, image, other):
        if isinstance(other, RasterValue):
            other = other.data
        with np.errstate(all="ignore"):
            funcs = {
                "add": np.ma.add,
                "subtract": np.ma.subtract,
                "multiply": np.ma.multiply,
                "divide": np.ma.divide,
            }
            data = np.ma.masked_invalid(funcs[name](image.data, other))
        return RasterValue(data, image.transform, image.crs, image.bands)

    @staticmethod
    def _clip(image, zones, all_touched):
        shapes = [mapping(g) for g in zones.geometry if not g.is_empty]
        if not shapes:
            raise GeoError("SPATIAL_OVERLAP", "Clip has no nonempty zones")
        height, width = image.data.shape[1:]
        try:
            window = geometry_window(
                SimpleNamespace(transform=image.transform, width=width, height=height), shapes
            )
        except rasterio.errors.WindowError as exc:
            raise GeoError("SPATIAL_OVERLAP", "Clip geometries do not overlap the raster") from exc
        rows, cols = window.toslices()
        transform = window_transform(window, image.transform)
        data = image.data[:, rows, cols].copy()
        outside = geometry_mask(
            shapes, out_shape=data.shape[1:], transform=transform, all_touched=all_touched
        )
        data.mask = np.ma.getmaskarray(data) | outside[np.newaxis, :, :]
        return RasterValue(data, transform, image.crs, image.bands)

    @staticmethod
    def _zonal(image, zones, params):
        band = image.data[image.bands.index(params["band"])]
        result = zones.copy()
        stats = {name: [] for name in params["statistics"]}
        for geom in zones.geometry:
            if geom.is_empty:
                values = np.array([], dtype="float64")
            else:
                inside = geometry_mask(
                    [mapping(geom)],
                    out_shape=band.shape,
                    transform=image.transform,
                    all_touched=params["all_touched"],
                    invert=True,
                )
                values = band.data[inside & ~np.ma.getmaskarray(band)]
            for name in stats:
                if name == "count":
                    number = int(values.size)
                elif values.size == 0:
                    number = None
                else:
                    number = float(
                        {"sum": np.sum, "mean": np.mean, "min": np.min, "max": np.max}[name](values)
                    )
                stats[name].append(number)
        for name, values in stats.items():
            result[f"{params['prefix']}_{name}"] = values
        return result

    def _operation(self, node, inputs):
        name = node.operator.split(":")[1]
        p = node.params
        if name.endswith(".load"):
            return self._load(node)
        if name in ("raster.select", "raster.rename"):
            image = inputs["image"]
            data = (
                image.data
                if name.endswith("rename")
                else image.data[[image.bands.index(n) for n in p["names"]]]
            )
            return RasterValue(data, image.transform, image.crs, p["names"])
        if name in ("raster.add", "raster.subtract", "raster.multiply", "raster.divide"):
            return self._binary(
                name.split(".")[1], inputs["image"], inputs.get("other", p["scalar"])
            )
        if name == "raster.clip":
            return self._clip(inputs["image"], inputs["zones"], p["all_touched"])
        if name == "statistics.zonal":
            return self._zonal(inputs["image"], inputs["zones"], p)
        extended = execute_extended(name, inputs, p)
        if extended is not NotImplemented:
            return extended
        extended = execute_extension(name, inputs, p)
        if extended is not NotImplemented:
            return extended
        collection = inputs["collection"]
        if name == "vector.select":
            return collection[p["names"] + [collection.geometry.name]].copy()
        if name == "vector.reproject":
            return collection.to_crs(p["crs"])
        if name == "vector.buffer":
            result = collection.copy()
            # 使用输入坐标原值进行平面缓冲，不判断 CRS 是否适合分析。
            result.geometry = planar_buffer(result.geometry.array, p["distance"], quad_segs=16)
            return result
        raise GeoError("UNKNOWN_OPERATION", "No executor registered for operation")

    def execute(self, graph, output_dir):
        graph = validate_graph(graph, self.catalog)
        root = Path(output_dir).resolve()
        if root.exists() and any(root.iterdir()):
            raise GeoError("OUTPUT_EXISTS", "Output directory must be empty")
        root.mkdir(parents=True, exist_ok=True)
        values, trace = {}, []
        started = time.perf_counter()
        for node in graph.nodes:
            tick = time.perf_counter()
            try:
                value = self._operation(node, {k: values[v.ref] for k, v in node.inputs.items()})
                if isinstance(value, RasterValue) and value.data.size > self.max_cells:
                    raise GeoError("CELL_LIMIT", "Intermediate raster exceeds cell limit")
                values[node.id] = value
            except GeoError as exc:
                exc.details.setdefault("node_id", node.id)
                raise
            except Exception as exc:
                raise GeoError(
                    "EXECUTION",
                    "GIS operation failed",
                    node_id=node.id,
                    operator=node.operator,
                    reason=str(exc),
                ) from exc
            trace.append(
                {
                    "node_id": node.id,
                    "operator": node.operator,
                    "elapsed_s": time.perf_counter() - tick,
                }
            )
        outputs = {}
        # 输出文件名使用内部序号，外部输出名称不会进入物理路径。
        for index, (name, ref) in enumerate(graph.outputs.items()):
            value = values[ref.ref]
            if isinstance(value, RasterValue):
                path = root / f"output_{index}.tif"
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
                ) as ds:
                    ds.write(value.data.filled(np.nan))
                    ds.descriptions = tuple(value.bands)
                metadata = describe_raster(path)
                output_type = "Raster"
            elif isinstance(value, gpd.GeoDataFrame):
                path = root / f"output_{index}.gpkg"
                value.to_file(path, layer="result", driver="GPKG", engine="pyogrio", index=False)
                metadata = describe_vector(path)
                output_type = "Vector"
            elif isinstance(value, pd.DataFrame):
                path = root / f"output_{index}.json"
                records = json.loads(value.to_json(orient="records", double_precision=15))
                path.write_text(
                    json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8",
                )
                metadata = {"fields": list(value.columns), "rows": len(value)}
                output_type = "Table"
            else:
                raise GeoError("OUTPUT_TYPE", "Unsupported execution value")
            outputs[name] = {
                "type": output_type,
                "path": path.name,
                "sha256": file_sha256(path),
                "metadata": metadata,
            }
        report = {
            "graph_sha256": graph.digest(),
            "catalog_sha256": self.catalog.snapshot(),
            "outputs": outputs,
            "trace": trace,
            "validation_scope": "program_contract_and_graph",
            "elapsed_s": time.perf_counter() - started,
            "environment": {
                "source_sha256": source_fingerprint(),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "packages": {
                    p: version(p)
                    for p in (
                        "geosdk-research",
                        "rasterio",
                        "numpy",
                        "geopandas",
                        "shapely",
                        "pyproj",
                        "pyogrio",
                    )
                },
                "gdal": rasterio.__gdal_version__,
            },
        }
        (root / "graph.json").write_text(graph.model_dump_json(indent=2), encoding="utf-8")
        pending = root / "manifest.partial"
        pending.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        pending.replace(root / "manifest.json")
        return report
