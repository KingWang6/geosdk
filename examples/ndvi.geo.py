# 这是受限接入层接收的文本，geo 由宿主提供。
image = geo.raster("demo:image")
zones = geo.vector("demo:zones")
ndvi = image.normalized_difference("B8", "B4", "NDVI")
result = geo.zonal_statistics(
    ndvi, zones, band="NDVI", statistics=["count", "mean", "min", "max"], prefix="ndvi"
)
