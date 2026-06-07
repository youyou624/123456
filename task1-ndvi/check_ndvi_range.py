#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse

import numpy as np
import rasterio


def parse_args():
    parser = argparse.ArgumentParser(
        description="检查 NDVI GeoTIFF 的有效像素是否位于 [-1, 1]，自动过滤 NoData。"
    )
    parser.add_argument(
        "ndvi_tif",
        nargs="?",
        default="ndvi.tif",
        help="待检查的 NDVI GeoTIFF，默认检查当前目录 ndvi.tif",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    with rasterio.open(args.ndvi_tif) as src:
        data = src.read(1).astype(np.float64)
        nodata = src.nodata

    if nodata is None:
        raise ValueError("检查失败: 影像 profile 中没有写 nodata，无法可靠过滤无效像素。")

    # 为什么先过滤 NoData：-9999 是无效标记，不是 NDVI 数值，不能参与 [-1, 1] 范围检查。
    if np.isnan(nodata):
        valid = ~np.isnan(data)
    else:
        valid = data != nodata

    # 为什么再过滤非有限值：NaN/Inf 也不是有效 NDVI，若出现说明影像生成存在问题。
    if np.any(valid & ~np.isfinite(data)):
        raise AssertionError("检查失败: 有效区域中存在 NaN 或 Inf。")

    valid_values = data[valid]
    if valid_values.size == 0:
        print("检查通过: 没有有效 NDVI 像素，NoData 已正确过滤。")
        return

    # 为什么只检查过滤后的有效像素：NoData 已由 profile.nodata 标明，不能当作普通像素判定越界。
    out_of_range = (valid_values < -1.0) | (valid_values > 1.0)
    if np.any(out_of_range):
        raise AssertionError(
            "检查失败: 过滤 NoData 后仍有有效 NDVI 超出 [-1, 1]。"
        )

    print("检查通过: 已按 profile.nodata 过滤 NoData。")
    print(f"NoData = {nodata}")
    print(f"有效像素数 = {valid_values.size}")
    print(f"NDVI_min = {float(np.min(valid_values))}")
    print(f"NDVI_max = {float(np.max(valid_values))}")


if __name__ == "__main__":
    main()
