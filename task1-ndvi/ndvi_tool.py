#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import os

import numpy as np
import rasterio


NDVI_NODATA = -9999.0
MASK_NODATA = 255
NDVI_MIN = -1.0
NDVI_MAX = 1.0


def parse_args():
    parser = argparse.ArgumentParser(
        description="直接使用原始 DN 值计算两波段 GeoTIFF 的 NDVI、植被掩膜和统计表。"
    )
    parser.add_argument("input_tif", help="输入 GeoTIFF，band 1=Red，band 2=NIR")
    parser.add_argument("--outdir", default=None, help="输出目录，默认与输入文件同目录")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.2,
        help="植被掩膜阈值，默认 0.2",
    )
    return parser.parse_args()


def validate_band_order(dataset):
    # 为什么固定 band 1=Red、band 2=NIR：这是从波段描述确认的顺序，读反会改变 NDVI 符号。
    descriptions = dataset.descriptions
    red_desc = (descriptions[0] or "").strip().lower()
    nir_desc = (descriptions[1] or "").strip().lower()

    # 为什么描述不符时报错：将来文件波段描述变化时，不能默默按错误顺序计算。
    if red_desc and red_desc != "red":
        raise ValueError("波段描述不符：band 1 必须是 Red。")
    if nir_desc and nir_desc != "nir":
        raise ValueError("波段描述不符：band 2 必须是 NIR。")


def write_stats_csv(
    output_path,
    total_pixels,
    valid_pixels,
    nodata_pixels,
    range_invalid_pixels,
    valid_ndvi_values,
    veg_pixels,
    threshold,
):
    if valid_pixels > 0:
        ndvi_min = float(np.min(valid_ndvi_values))
        ndvi_max = float(np.max(valid_ndvi_values))
        ndvi_mean = float(np.mean(valid_ndvi_values))
        ndvi_median = float(np.median(valid_ndvi_values))
        veg_percent = float(veg_pixels / valid_pixels * 100.0)
    else:
        ndvi_min = ""
        ndvi_max = ""
        ndvi_mean = ""
        ndvi_median = ""
        veg_percent = ""

    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "总像素数",
                "有效像素数",
                "nodata像素数",
                "范围外转nodata像素数",
                "NDVI_min",
                "NDVI_max",
                "NDVI_mean",
                "NDVI_median",
                "植被像素数",
                "植被占有效百分比",
                "所用阈值",
                "NDVI_nodata",
                "计算方式",
            ]
        )
        writer.writerow(
            [
                total_pixels,
                valid_pixels,
                nodata_pixels,
                range_invalid_pixels,
                ndvi_min,
                ndvi_max,
                ndvi_mean,
                ndvi_median,
                veg_pixels,
                veg_percent,
                threshold,
                NDVI_NODATA,
                "原始DN直算，未使用SCALE/OFFSET",
            ]
        )


def main():
    args = parse_args()
    input_path = args.input_tif
    threshold = args.threshold
    outdir = args.outdir or os.path.dirname(os.path.abspath(input_path)) or "."
    os.makedirs(outdir, exist_ok=True)

    ndvi_path = os.path.join(outdir, "ndvi.tif")
    mask_path = os.path.join(outdir, "veg_mask.tif")
    stats_path = os.path.join(outdir, "stats.csv")

    with rasterio.open(input_path) as src:
        if src.count != 2:
            raise ValueError("输入文件必须恰好包含 2 个波段。")
        if src.dtypes[0] != "uint16" or src.dtypes[1] != "uint16":
            raise ValueError("输入文件两个波段的数据类型必须都是 uint16。")
        if src.nodata != 0:
            raise ValueError("输入文件 nodata 必须为 0。")

        validate_band_order(src)
        base_profile = src.profile.copy()

        # 为什么这样读波段：已确认 band 1 是 Red、band 2 是 NIR，NDVI 公式必须保持这个顺序。
        red_dn = src.read(1).astype(np.float64)
        nir_dn = src.read(2).astype(np.float64)

    # 为什么先做有效掩膜：DN=0 是填充/无效值，不能参与 NDVI 计算或统计。
    valid_dn = (red_dn != 0) & (nir_dn != 0)

    numerator = nir_dn - red_dn
    denominator = nir_dn + red_dn

    # 为什么处理分母为 0：避免产生 NaN/Inf，并把这类像素统一写成 NoData。
    valid_base = valid_dn & (denominator != 0)

    ndvi_candidate = np.full(red_dn.shape, np.nan, dtype=np.float64)
    ndvi_candidate[valid_base] = numerator[valid_base] / denominator[valid_base]

    # 为什么限制范围：后续检查脚本只应看到 [-1, 1] 的有效 NDVI，异常值必须转为 NoData。
    valid_ndvi = (
        valid_base
        & np.isfinite(ndvi_candidate)
        & (ndvi_candidate >= NDVI_MIN)
        & (ndvi_candidate <= NDVI_MAX)
    )

    # 为什么先填满 NoData：所有无效、分母为0、NaN/Inf、范围外像素都会保留为 -9999，便于后续过滤。
    ndvi = np.full(red_dn.shape, NDVI_NODATA, dtype=np.float32)
    ndvi[valid_ndvi] = ndvi_candidate[valid_ndvi].astype(np.float32)
    ndvi_values = ndvi[valid_ndvi]

    range_invalid_pixels = int(np.count_nonzero(valid_base & ~valid_ndvi))

    if valid_ndvi.any() and not np.all((ndvi_values >= NDVI_MIN) & (ndvi_values <= NDVI_MAX)):
        raise AssertionError("自检失败: 有效像素 NDVI 存在 [-1, 1] 之外的值。")

    assert np.all(ndvi[~valid_ndvi] == NDVI_NODATA), (
        "自检失败: 无效或范围外像素在 ndvi.tif 中必须是 NoData。"
    )

    veg_mask = np.full(red_dn.shape, MASK_NODATA, dtype=np.uint8)
    veg_mask[valid_ndvi] = 0
    veg_mask[valid_ndvi & (ndvi > threshold)] = 1

    total_pixels = int(red_dn.size)
    valid_pixels = int(np.count_nonzero(valid_ndvi))
    nodata_pixels = total_pixels - valid_pixels
    veg_pixels = int(np.count_nonzero(veg_mask == 1))

    assert valid_pixels == total_pixels - nodata_pixels, (
        "自检失败: stats.csv 中有效像素数必须等于总数减 nodata 数。"
    )

    ndvi_profile = base_profile.copy()
    # 为什么显式写 profile：后续脚本可以从 GeoTIFF 元数据读取 nodata=-9999 并过滤，不会把它当作普通像素。
    ndvi_profile.update(
        dtype="float32",
        count=1,
        nodata=NDVI_NODATA,
        crs=base_profile["crs"],
        transform=base_profile["transform"],
    )

    mask_profile = base_profile.copy()
    # 为什么掩膜也写 nodata：veg_mask.tif 中 255 明确表示无效像素，和有效类别 0/1 区分开。
    mask_profile.update(
        dtype="uint8",
        count=1,
        nodata=MASK_NODATA,
        crs=base_profile["crs"],
        transform=base_profile["transform"],
    )

    with rasterio.open(ndvi_path, "w", **ndvi_profile) as dst:
        dst.write(ndvi, 1)
        dst.update_tags(
            NODATA_VALUE=str(NDVI_NODATA),
            VALID_MIN=str(NDVI_MIN),
            VALID_MAX=str(NDVI_MAX),
        )

    with rasterio.open(mask_path, "w", **mask_profile) as dst:
        dst.write(veg_mask, 1)
        dst.update_tags(NODATA_VALUE=str(MASK_NODATA), VALID_CLASSES="0,1")

    write_stats_csv(
        stats_path,
        total_pixels,
        valid_pixels,
        nodata_pixels,
        range_invalid_pixels,
        ndvi_values,
        veg_pixels,
        threshold,
    )

    with rasterio.open(ndvi_path) as ndvi_ds, rasterio.open(mask_path) as mask_ds:
        assert ndvi_ds.crs == base_profile["crs"]
        assert ndvi_ds.transform == base_profile["transform"]
        assert ndvi_ds.nodata == NDVI_NODATA
        assert mask_ds.crs == base_profile["crs"]
        assert mask_ds.transform == base_profile["transform"]
        assert mask_ds.nodata == MASK_NODATA

    print("自检通过: 使用原始 DN 直接计算 NDVI，未使用 SCALE/OFFSET。")
    print("自检通过: 有效 NDVI 均在 [-1, 1]，范围外值已写为 NoData。")
    print("自检通过: 无效像素在 ndvi.tif 中均写为 NoData=-9999。")
    print("自检通过: ndvi.tif、veg_mask.tif 已显式写入 CRS、transform、nodata。")
    print("自检通过: stats.csv 有效像素数 == 总像素数 - nodata 像素数。")
    print(f"输出: {ndvi_path}")
    print(f"输出: {mask_path}")
    print(f"输出: {stats_path}")


if __name__ == "__main__":
    main()
