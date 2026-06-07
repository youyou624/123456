import rasterio

# 读取生成好的NDVI影像
with rasterio.open("ndvi.tif") as src:
    points = [(50, 50), (20, 20), (70, 70)]
    ndvi_data = src.read(1)

    print("===== 代码生成 NDVI 数值 =====")
    for row, col in points:
        val = ndvi_data[row, col]
        print(f"像素({row},{col})  NDVI={val:.6f}")