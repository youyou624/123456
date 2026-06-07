import argparse
from pathlib import Path

import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42
CLASS_LABELS = [0, 1, 2]
CLASS_NAMES = ["其他", "植被", "水体"]
EXPECTED_DESCRIPTIONS = ["Red", "NIR", "Green", "SWIR"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="训练随机森林，将单景四波段反射率影像分类为其他/植被/水体。"
    )
    parser.add_argument("--scene", required=True, help="输入四波段 scene.tif")
    parser.add_argument("--labels", required=True, help="输入单波段 labels.tif")
    parser.add_argument("--outdir", required=True, help="输出目录")
    return parser.parse_args()


def normalize_description(description):
    if description is None:
        return ""
    return description.strip().lower()


def validate_scene(src):
    if src.width != 200 or src.height != 200:
        raise ValueError(f"scene 尺寸必须为 200x200，实际为 {src.width}x{src.height}")
    if src.count != 4:
        raise ValueError(f"scene 必须是 4 波段，实际为 {src.count} 波段")
    if src.dtypes[0] != "float32" or any(dtype != "float32" for dtype in src.dtypes):
        raise ValueError(f"scene 每个波段 dtype 必须为 float32，实际为 {src.dtypes}")
    if src.crs is None:
        raise ValueError("scene 必须带 CRS")

    # 波段顺序是特征含义的基础：若 Red/NIR/Green/SWIR 顺序错，NDVI/NDWI 和模型输入都会错。
    actual = [normalize_description(desc) for desc in src.descriptions]
    expected = [desc.lower() for desc in EXPECTED_DESCRIPTIONS]
    if actual != expected:
        raise ValueError(
            "scene 波段描述必须依次为 Red, NIR, Green, SWIR；"
            f"实际为 {src.descriptions}"
        )


def validate_labels(label_src, scene_src):
    if label_src.width != scene_src.width or label_src.height != scene_src.height:
        raise ValueError(
            "labels 尺寸必须与 scene 一致，"
            f"labels={label_src.width}x{label_src.height}, "
            f"scene={scene_src.width}x{scene_src.height}"
        )
    if label_src.count != 1:
        raise ValueError(f"labels 必须是单波段，实际为 {label_src.count} 波段")
    if label_src.dtypes[0] != "uint8":
        raise ValueError(f"labels dtype 必须为 uint8，实际为 {label_src.dtypes[0]}")
    if label_src.crs != scene_src.crs:
        raise ValueError(f"labels CRS 必须与 scene 一致，labels={label_src.crs}, scene={scene_src.crs}")
    if label_src.transform != scene_src.transform:
        raise ValueError("labels transform 必须与 scene 一致")


def build_features(scene_data):
    red = scene_data[0]
    nir = scene_data[1]
    green = scene_data[2]
    swir = scene_data[3]

    # NDVI 强调植被的红光吸收和近红外反射差异，能补充原始波段对植被的表达。
    ndvi_den = nir + red
    ndvi_safe_den = np.where(ndvi_den != 0, ndvi_den, 1.0)
    ndvi = np.where(ndvi_den != 0, (nir - red) / ndvi_safe_den, 0.0)

    # NDWI 强调水体在绿光和近红外上的差异，帮助把水体从植被和其他地物中分出来。
    ndwi_den = green + nir
    ndwi_safe_den = np.where(ndwi_den != 0, ndwi_den, 1.0)
    ndwi = np.where(ndwi_den != 0, (green - nir) / ndwi_safe_den, 0.0)

    feature_stack = np.stack([red, nir, green, swir, ndvi, ndwi], axis=0).astype(np.float32)
    features = feature_stack.reshape(6, -1).T

    if not np.isfinite(features).all():
        raise ValueError("派生指数或特征中出现 NaN/Inf")
    return features


def majority_baseline_accuracy(y_train):
    values, counts = np.unique(y_train, return_counts=True)
    return counts.max() / counts.sum()


def fit_random_forest(x_train, y_train):
    # 水体类很少时，普通随机森林容易偏向多数类；balanced 用类别频率自动加权缓解这个问题。
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)
    return model


def evaluate_split(name, x_train, y_train, x_test, y_test):
    model = fit_random_forest(x_train, y_train)
    y_pred = model.predict(x_test)

    baseline = majority_baseline_accuracy(y_train)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    lines = [
        f"=== {name} ===",
        f"多数类基线准确率（按训练集最大类占比）: {baseline:.6f}",
        f"整体 accuracy: {accuracy:.6f}",
        "混淆矩阵（行=真值，列=预测，类别顺序=0其他/1植被/2水体）:",
        str(matrix),
        "每类 precision/recall/f1:",
        report,
    ]
    return model, accuracy, matrix, report, "\n".join(lines)


def write_prediction(path, prediction, scene_profile):
    profile = scene_profile.copy()
    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        nodata=None,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(prediction.astype(np.uint8), 1)


def validate_prediction_georeference(pred_path, scene_crs, scene_transform):
    with rasterio.open(pred_path) as pred_src:
        if pred_src.crs != scene_crs:
            raise ValueError(f"{pred_path} 的 CRS 与 scene 不一致")
        if pred_src.transform != scene_transform:
            raise ValueError(f"{pred_path} 的 transform 与 scene 不一致")


def main():
    args = parse_args()
    scene_path = Path(args.scene)
    labels_path = Path(args.labels)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(scene_path) as scene_src, rasterio.open(labels_path) as label_src:
        validate_scene(scene_src)
        validate_labels(label_src, scene_src)

        scene_data = scene_src.read()
        labels = label_src.read(1)
        scene_profile = scene_src.profile.copy()
        scene_crs = scene_src.crs
        scene_transform = scene_src.transform
        height = scene_src.height
        width = scene_src.width

    if not np.isin(labels, CLASS_LABELS).all():
        raise ValueError("labels 只能包含 0=其他、1=植被、2=水体")

    features = build_features(scene_data)
    y = labels.reshape(-1)

    if features.shape != (40000, 6) or y.shape != (40000,):
        raise ValueError(f"特征/标签形状错误：features={features.shape}, labels={y.shape}")

    # 切法 A：随机像素切分。它常用于机器学习评估，但遥感像素成片相关，邻近像素会泄漏到训练/测试两边。
    x_train_random, x_test_random, y_train_random, y_test_random = train_test_split(
        features,
        y,
        train_size=0.7,
        test_size=0.3,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # 切法 B：空间区块切分。左半训练、右半测试，测试区像素及其邻域不进入训练集，可减少空间自相关泄漏。
    col_indices = np.tile(np.arange(width), height)
    train_mask_spatial = col_indices < 100
    test_mask_spatial = col_indices >= 100
    x_train_spatial = features[train_mask_spatial]
    y_train_spatial = y[train_mask_spatial]
    x_test_spatial = features[test_mask_spatial]
    y_test_spatial = y[test_mask_spatial]

    random_model, random_accuracy, _, random_report, random_text = evaluate_split(
        "切法 A：随机像素切分",
        x_train_random,
        y_train_random,
        x_test_random,
        y_test_random,
    )
    spatial_model, spatial_accuracy, _, spatial_report, spatial_text = evaluate_split(
        "切法 B：空间区块切分",
        x_train_spatial,
        y_train_spatial,
        x_test_spatial,
        y_test_spatial,
    )

    comparison_text = "\n".join(
        [
            "=== 随机切分 vs 空间切分 accuracy 对比 ===",
            "切分方式\taccuracy",
            f"随机像素切分\t{random_accuracy:.6f}",
            f"空间区块切分\t{spatial_accuracy:.6f}",
        ]
    )
    report_text = "\n\n".join([random_text, spatial_text, comparison_text])

    print(report_text)
    report_path = outdir / "eval_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    pred_random = random_model.predict(features).reshape(height, width)
    pred_spatial = spatial_model.predict(features).reshape(height, width)
    pred_random_path = outdir / "pred_random.tif"
    pred_spatial_path = outdir / "pred_spatial.tif"
    write_prediction(pred_random_path, pred_random, scene_profile)
    write_prediction(pred_spatial_path, pred_spatial, scene_profile)

    validate_prediction_georeference(pred_random_path, scene_crs, scene_transform)
    validate_prediction_georeference(pred_spatial_path, scene_crs, scene_transform)

    if "水体" not in random_report or "水体" not in spatial_report:
        raise ValueError("评估报告缺少水体类指标")

    print("\n=== 运行后自检 ===")
    print("两种切分的 accuracy、混淆矩阵、每类 precision/recall 已输出并写入 eval_report.txt。")
    print("水体类（类2）的 recall 已在 classification_report 中单独可见。")
    print("两个预测 tif 的 CRS、transform 与 scene 一致。")
    print("派生指数和特征矩阵无 NaN/Inf。")


if __name__ == "__main__":
    main()
