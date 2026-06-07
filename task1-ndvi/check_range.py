import rasterio
import numpy as np

with rasterio.open("ndvi.tif") as src:
    ndvi = src.read(1)
    nodata = src.nodata  # 自动读取影像的NoData值（这里是-9999）

    # 过滤掉NoData，只统计有效像素
    valid_mask = ndvi != nodata
    valid_ndvi = ndvi[valid_mask]

    print("=== NDVI 范围检查（已过滤NoData） ===")
    print(f"NoData值: {nodata}")
    print(f"有效像素最小值: {valid_ndvi.min():.6f}")
    print(f"有效像素最大值: {valid_ndvi.max():.6f}")
    print(f"是否全部在 [-1, 1] 内: {(valid_ndvi >= -1).all() and (valid_ndvi <= 1).all()}")