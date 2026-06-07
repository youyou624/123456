import rasterio

# 打开原始影像
with rasterio.open("input.tif") as src:
    # 选取3个测试像素：(行, 列)
    points = [(50, 50), (20, 20), (70, 70)]
    # 波段1=红光Red，波段2=近红外NIR
    red_band = src.read(1)
    nir_band = src.read(2)

    print("===== 原始影像波段数值 =====")
    for row, col in points:
        red = red_band[row, col]
        nir = nir_band[row, col]
        print(f"像素({row},{col})  Red={red}  NIR={nir}")