"""原生调用 SDK，仅构图；这个路径不解析源码、不访问实际数据。"""

from geosdk import GeoProgram

geo = GeoProgram()
image = geo.raster("demo:image")
zones = geo.vector("demo:zones")
index = image.normalized_difference("B8", "B4", "NDVI")
result = geo.zonal_statistics(index, zones, "NDVI", ["count", "mean", "min", "max"], "ndvi")
print(geo.compile(result).model_dump_json(indent=2))
