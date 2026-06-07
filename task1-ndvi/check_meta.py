import rasterio

def check_metadata(a_path, b_path, name):
    with rasterio.open(a_path) as a, rasterio.open(b_path) as b:
        print(f"=== {name} 元数据检查 ===")
        print(f"CRS一致: {a.crs == b.crs}")
        print(f"Transform一致: {a.transform == b.transform}")
        print(f"宽高一致: {a.width == b.width}x{a.height == b.height}")
        print(f"NoData值（输入）: {a.nodata}")
        print(f"NoData值（输出）: {b.nodata}")
        print("-" * 30)

# 检查NDVI影像
check_metadata("input.tif", "ndvi.tif", "NDVI影像")

# 检查植被掩膜
check_metadata("input.tif", "veg_mask.tif", "植被掩膜")