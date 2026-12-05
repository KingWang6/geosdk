"""Author-written SDK programs for four engineering pilot tasks, not model completions."""

INDEX = """may_image = geo.raster("img_may")
nov_image = geo.raster("img_nov")
support = geo.raster("mask_pair")
may_denominator = may_image.select("B8").add(may_image.select("B4"))
nov_denominator = nov_image.select("B8").add(nov_image.select("B4"))
may_index = may_image.normalized_difference("B8", "B4", "ndvi").mask(may_denominator.abs().compare("gt", 0.000001))
nov_index = nov_image.normalized_difference("B8", "B4", "ndvi").mask(nov_denominator.abs().compare("gt", 0.000001))
common = may_index.compare("eq", may_index).mask(nov_index.compare("eq", nov_index)).mask(support)
may_pair = may_index.mask(common)
nov_pair = nov_index.mask(common)
"""

STATIONS = """aoi = geo.vector("aoi_nj").reproject("EPSG:32650")
stations = geo.vector("metro").reproject("EPSG:32650").spatial_filter(aoi, "covered_by").select_properties("source_id")
"""

PROGRAMS = {
    "R01": INDEX
    + """may_class = may_pair.reclassify([0.2, 0.5], [1.0, 2.0, 3.0])
nov_class = nov_pair.reclassify([0.2, 0.5], [1.0, 2.0, 3.0])
result = may_class.multiply(10).add(nov_class).rename("ndvi_transition")
""",
    "R03": INDEX
    + STATIONS
    + """zones = stations.buffer(500.0).clip(aoi)
delta = nov_pair.subtract(may_pair).rename("delta")
increase = delta.compare("ge", 0.2).rename("increase")
decrease = delta.compare("le", -0.2).rename("decrease")
with_may = geo.zonal_statistics_centers(may_pair, zones, "ndvi", ["mean"], "may")
with_nov = geo.zonal_statistics_centers(nov_pair, with_may, "ndvi", ["mean"], "nov")
with_delta = geo.zonal_statistics_centers(delta, with_nov, "delta", ["count", "mean"], "delta")
with_increase = geo.zonal_statistics_centers(increase, with_delta, "increase", ["mean"], "increase")
with_decrease = geo.zonal_statistics_centers(decrease, with_increase, "decrease", ["mean"], "decrease")
result = with_decrease.rename_properties(["delta_count", "increase_mean", "decrease_mean"], ["n_pair", "increase_ratio", "decrease_ratio"]).select_properties("source_id", "n_pair", "may_mean", "nov_mean", "delta_mean", "increase_ratio", "decrease_ratio")
""",
    "R07": """dsm = geo.raster("dsm_hs")
slope = dsm.terrain("slope")
aspect = dsm.terrain("aspect")
slope_class = slope.reclassify([5.0, 15.0, 30.0], [1.0, 2.0, 3.0, 4.0])
directions = aspect.reclassify([22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1.0])
flat_directions = directions.where(slope.compare("le", 0.5), 0.0)
code = slope_class.multiply(10).add(flat_directions).rename("terrain_code")
result = code.polygonize("terrain_code", values=slope, code_field="terrain_code", mean_field="mean_slope_deg", area_field="area_m2")
""",
    "R12": INDEX
    + STATIONS
    + """rings = stations.rings([100.0, 300.0, 500.0]).clip(aoi)
delta = nov_pair.subtract(may_pair).rename("delta")
dsm = geo.raster("dsm_nj")
slope = dsm.terrain("slope")
with_delta = geo.zonal_statistics_centers(delta, rings, "delta", ["count", "mean"], "ndvi", exclusive_by="source_id")
with_elevation = geo.zonal_statistics_centers(dsm, with_delta, "Elevation", ["count", "mean"], "elev", exclusive_by="source_id")
with_slope = geo.zonal_statistics_centers(slope, with_elevation, "slope", ["count", "mean"], "slope", exclusive_by="source_id")
result = with_slope.rename_properties(["inner_distance", "outer_distance", "ndvi_count", "ndvi_mean", "elev_count", "slope_count"], ["inner_m", "outer_m", "n_ndvi10", "delta_ndvi_mean", "n_elev30", "n_slope30"]).select_properties("source_id", "ring_id", "inner_m", "outer_m", "n_ndvi10", "delta_ndvi_mean", "n_elev30", "elev_mean", "n_slope30", "slope_mean")
""",
}
