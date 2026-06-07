import rasterio
import numpy as np
import csv

# 1. 检查分母为0的像素数
with rasterio.open("input.tif") as src:
    red = src.read(1)
    nir = src.read(2)
    denominator = red + nir
    zero_count = np.sum(denominator == 0)
    print(f"分母为0的像素数: {zero_count}")

# 2. 检查NDVI影像中的无效值
with rasterio.open("ndvi.tif") as src:
    ndvi = src.read(1)
    nodata = src.nodata
    nan_count = np.sum(np.isnan(ndvi))
    inf_count = np.sum(np.isinf(ndvi))
    nodata_count = np.sum(ndvi == nodata)
    print(f"NoData值: {nodata}")
    print(f"NoData像素数: {nodata_count}")
    print(f"NaN值数量: {nan_count}")
    print(f"Inf值数量: {inf_count}")

# 3. 对比stats.csv的有效像素数（修正编码问题）
try:
    with open("stats.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        stats = {row["指标"]: int(row["数值"]) for row in reader}
        print(f"统计文件中的有效像素数: {stats['有效像素数']}")
        print(f"影像实际有效像素数: {np.sum(ndvi != nodata)}")
        print(f"是否一致: {stats['有效像素数'] == np.sum(ndvi != nodata)}")
except Exception as e:
    print(f"读取stats.csv时出错（不影响核心检查）: {e}")