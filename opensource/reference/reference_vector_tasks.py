"""Independent GeoPandas/Shapely workflows for 21–26; no GeoSDK imports."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union


def load(resources: dict[str, Path], name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(resources[name]).to_crs("EPSG:32650")


def frame(rows: list[dict]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32650")


def line_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == "LineString":
        return [geometry]
    return [part for sub in geometry.geoms for part in line_parts(sub)] if hasattr(geometry, "geoms") else []


def reference(task_id: str, resources: dict[str, Path]) -> gpd.GeoDataFrame:
    if task_id == "21":
        campus = unary_union(load(resources, "campus").geometry)
        sports = load(resources, "sports")
        zone = unary_union(sports.geometry.buffer(50, quad_segs=16))
        rows = []
        for green in load(resources, "green").itertuples():
            geometry = green.geometry.intersection(campus)
            if geometry.area <= 0:
                continue
            near_area = geometry.intersection(zone).area
            rows.append({
                "source_id": green.source_id,
                "green_area_m2": geometry.area,
                "near_sport_area_m2": near_area,
                "near_ratio": near_area / geometry.area,
                "nearest_sport_m": min(geometry.distance(s.geometry) for s in sports.itertuples()),
                "geometry": geometry,
            })
        return frame(rows)
    if task_id == "22":
        campus = unary_union(load(resources, "campus").geometry)
        sports = load(resources, "sports")
        zone = unary_union(sports.geometry.buffer(100, quad_segs=16))
        rows = []
        for road in load(resources, "campus_roads").itertuples():
            pieces = line_parts(road.geometry.intersection(campus))
            geometry = unary_union(pieces)
            if geometry.length <= 0:
                continue
            near = geometry.intersection(zone).length
            rows.append({
                "source_id": road.source_id,
                "inside_length_m": geometry.length,
                "near_sport_length_m": near,
                "near_ratio": near / geometry.length,
                "geometry": geometry,
            })
        return frame(rows)
    if task_id == "23":
        boundary = unary_union(load(resources, "aoi_nj").geometry)
        metro = load(resources, "metro")
        buses = load(resources, "bus_stops")
        rows = []
        for station in metro.itertuples():
            if not station.geometry.intersects(boundary):
                continue
            inner_circle = station.geometry.buffer(300, quad_segs=16)
            outer_circle = station.geometry.buffer(600, quad_segs=16)
            inner = inner_circle.intersection(boundary)
            full = outer_circle.intersection(boundary)
            outer = outer_circle.difference(inner_circle).intersection(boundary)
            for ring_id, a, b, geometry in ((1, 0, 300, inner), (2, 300, 600, outer)):
                if ring_id == 1:
                    selected = buses[buses.geometry.intersects(inner)]
                else:
                    within_full = buses.geometry.intersects(full)
                    within_inner = buses.geometry.intersects(inner)
                    selected = buses[within_full & ~within_inner]
                rows.append({
                    "source_id": station.source_id,
                    "ring_id": ring_id,
                    "inner_m": a,
                    "outer_m": b,
                    "record_count": len(selected),
                    "unique_xy_count": selected.xy_id.nunique(),
                    "geometry": geometry,
                })
        return frame(rows)
    if task_id == "24":
        district = unary_union(load(resources, "district").geometry)
        metro = load(resources, "metro")
        rows = []
        for route in load(resources, "bus_routes").itertuples():
            geometry = unary_union(line_parts(route.geometry.intersection(district)))
            if geometry.length <= 0:
                continue
            rows.append({
                "source_id": route.source_id,
                "inside_length_m": geometry.length,
                "near_metro_count": sum(geometry.distance(point) <= 400 for point in metro.geometry),
                "geometry": geometry,
            })
        return frame(rows)
    if task_id == "25":
        routes = load(resources, "bus_routes")
        reach = {minute: unary_union(load(resources, f"reach{minute}").geometry) for minute in (15, 30, 45)}
        bands = {
            15: reach[15],
            30: reach[30].difference(reach[15]),
            45: reach[45].difference(reach[15].union(reach[30])),
        }
        rows = []
        for minute, band in bands.items():
            for route in routes.itertuples():
                geometry = route.geometry.intersection(band)
                if geometry.length > 0:
                    rows.append({
                        "band_id": minute,
                        "source_id": route.source_id,
                        "inside_length_m": geometry.length,
                        "geometry": geometry,
                    })
        return frame(rows)
    if task_id == "26":
        campus = unary_union(load(resources, "campus").geometry)
        sports = unary_union(load(resources, "sports").geometry)
        green = unary_union(load(resources, "green").geometry)
        xmin, ymin, xmax, ymax = campus.bounds
        dx, dy = (xmax - xmin) / 2, (ymax - ymin) / 2
        rows = []
        for row in range(2):
            for col in range(2):
                geometry = box(xmin + col * dx, ymax - (row + 1) * dy,
                               xmin + (col + 1) * dx, ymax - row * dy).intersection(campus)
                rows.append({
                    "grid_id": row * 2 + col + 1,
                    "campus_area_m2": geometry.area,
                    "sport_area_m2": geometry.intersection(sports).area,
                    "green_area_m2": geometry.intersection(green).area,
                    "geometry": geometry,
                })
        return frame(rows)
    raise ValueError(task_id)
