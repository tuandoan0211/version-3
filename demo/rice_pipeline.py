"""Các hàm xử lý ảnh dùng cho app. Mỗi notebook cũng có sẵn các hàm này để chạy riêng được."""

# SECTION config
from pathlib import Path
import hashlib
import json
import re
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

# whole_min và broken_max được nhóm chọn từ biểu đồ ảnh mẫu. Các số khác là giá trị tạm, đổi bộ ảnh thì có thể phải chỉnh lại.
# Tìm thư mục gốc để chạy được từ thư mục dự án, demo hoặc notebooks.
PROJECT_ROOT = next((path for path in (Path("."), Path(".."), Path("../.."))
                     if (path / "batch_dataset").is_dir()
                     and (path / "raw_dataset").is_dir()), Path("."))
CONFIG = {
    "root": PROJECT_ROOT,
    # Ảnh có tên bắt đầu bằng test_ chỉ để kiểm thử, không dùng để chọn ngưỡng.
    "test_prefix": "test_",
    "sorted_shape_labels": {"Tot": "Nguyên", "Vo": "Vỡ"},  # Nhóm nhặt riêng từng loại trước khi chụp.
    # Tiền xử lý. Ảnh lớn thì thu nhỏ, ảnh nhỏ giữ nguyên.
    "target_size": (2400, 2400),
    "blur_kernel": 11,  # Thử trên ảnh mẫu, số nhỏ hơn thì dễ nhầm sợi vải thành hạt khi ảnh sáng lên.
    "use_clahe": False,
    "clahe_clip": 2.0,
    "clahe_grid": (8, 8),
    # Tách hạt, đơn vị là pixel trên ảnh đã thu nhỏ.
    "use_top_hat": True,  # Vì nền có chỗ bị loang sáng.
    "top_hat_kernel": 41,
    "foreground": "bright",
    "morphology_kernel": 3,
    "opening_iterations": 1,
    "closing_iterations": 1,
    "min_area": 100.0,
    "max_area": 3000.0,
    "use_watershed": True,
    "split_solidity": 0.90,
    "peak_prominence_ratio": 0.28,
    "min_peak_height": 0.5,
    "distance_mask_size": 5,  # Dùng 5 để kết quả giống nhau mỗi lần chạy.
    # Đồng xu là vùng sáng to và tròn, không tính vào số hạt.
    "coin_gray_min": 90,
    "coin_min_diameter": 120.0,
    "coin_min_fill": 0.80,
    "coin_close_kernel": 15,
    "coin_margin": 6,
    # Chiều dài chuẩn là trung vị chiều dài các hạt trong ảnh hạt nguyên mẫu.
    "standard_image": "nguyen_1",
    "same_scale_images": ("nguyen_1", "vo_1", "test_nguyen", "test_vo", "test_tron",
                          "test_tron2", "test_tron3", "test_tron4", "test_tron5", "test_tron6", "test_tron7", "test_tron8"),
    "standard_length_by_image": {},  # Có thể nhập tay, ví dụ {"image_id": chiều_dài_chuẩn_px}.
    "whole_min": 0.85,
    "broken_max": 0.80,
    "thresholds_confirmed": True,  # Nhóm đã xem biểu đồ và chọn. Nếu đổi ngưỡng thì phải xem lại.
    # Phần hiển thị.
    "preview_images": ("test_tron", "picCacloaigao (1)"),
    "roi_preview_count": 4,
    "view_margin": 40,
    # Số hạt nhóm tự đếm trên ảnh.
    "manual_counts": {"nguyen_1": 42, "vo_1": 39, "test_nguyen": 38, "test_vo": 36, "test_tron": 53,
                      "test_tron2": 96, "test_tron3": 129, "test_tron4": 114, "test_tron5": 125, "test_tron6": 124, "test_tron7": 128, "test_tron8": 111},
    "manual_shape_counts": {
        "test_tron": {"Nguyên": 36, "Vỡ": 17},
        "test_tron2": {"Nguyên": 73, "Vỡ": 23},
        "test_tron3": {"Nguyên": 91, "Vỡ": 38},
        "test_tron4": {"Nguyên": 85, "Vỡ": 29},
        "test_tron5": {"Nguyên": 102, "Vỡ": 23},
        "test_tron6": {"Nguyên": 95, "Vỡ": 29},
        "test_tron7": {"Nguyên": 80, "Vỡ": 48},
        "test_tron8": {"Nguyên": 83, "Vỡ": 28},
    },
    "manual_labels": [],  # [{"image_id": ..., "grain_id": ..., "shape_label": ...}]
    "ground_truth_masks": {},  # {"image_id": "mask_chuan.png"}, cùng kích thước với ảnh đã thu nhỏ.
    "brightness_factors": (0.75, 1.25),  # Thử làm ảnh tối đi và sáng lên 25%.
    "app_test_timeout": 60,
    # Nơi lưu kết quả.
    "features_path": PROJECT_ROOT / "demo/results/features.csv",
    "statistics_path": PROJECT_ROOT / "demo/results/statistics.csv",
    "evaluation_path": PROJECT_ROOT / "demo/results/evaluation.csv",
    "report_path": PROJECT_ROOT / "demo/results/BAO_CAO.md",
    "application_path": PROJECT_ROOT / "demo/app.py",
    "overwrite_outputs": True,  # Mỗi lần chạy sẽ ghi lại kết quả mới.
}
SHAPE_LABELS = ("Nguyên", "Vỡ", "Không xác định")
QUALITY_LABELS = ("Tốt", "Vỡ", "Không xác định")
QUALITY_COLORS = {"Tốt": "lime", "Vỡ": "red", "Không xác định": "cyan"}
EXTENSIONS = (".jpg", ".jpeg", ".png")
# ENDSECTION config

# SECTION data
def validate_config(config):
    """Kiểm tra các tham số trong CONFIG có hợp lệ không, trả về True hoặc False."""
    valid = (
        len(config["target_size"]) == 2
        and all(isinstance(v, int) and v > 0 for v in config["target_size"])
        and all(config[k] > 0 and config[k] % 2 == 1 for k in
                ("blur_kernel", "morphology_kernel", "top_hat_kernel", "coin_close_kernel"))
        and config["distance_mask_size"] in (3, 5)
        and 0 < config["min_area"] < config["max_area"]
        and 0 < config["broken_max"] <= config["whole_min"]
        and 0 < config["peak_prominence_ratio"] < 1
        and 0 < config["split_solidity"] <= 1
        and 0 < config["coin_min_fill"] <= 1 and config["coin_min_diameter"] > 0
        and config["foreground"] in ("bright", "dark", "auto")
        and not (config["use_top_hat"] and config["foreground"] == "auto")
        and all(0 <= config[k] <= 255 for k in ("coin_gray_min",))
    )
    if not valid:
        print("DỪNG: tham số chưa đúng, hãy xem lại kích thước, kernel và ngưỡng.")
    return bool(valid)


def relative_path(root, value):
    """Ghép đường dẫn với thư mục gốc. Đường dẫn tuyệt đối hoặc có '..' thì trả về None."""
    path = Path(str(value))
    if not str(value) or path.is_absolute() or path.drive or ".." in path.parts:
        print("DỪNG: đường dẫn phải nằm trong thư mục dự án:", value)
        return None
    return root / path


def read_image(path, grayscale=False):
    """Đọc ảnh JPG/PNG, kể cả khi đường dẫn có dấu tiếng Việt. Không đọc được thì trả về None."""
    if path is None or not Path(path).is_file():
        print("DỪNG bước đọc ảnh: không tìm thấy", path)
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        image = cv2.imdecode(data, flag) if data.size else None
    except (OSError, cv2.error) as error:
        print("DỪNG bước đọc ảnh:", path, str(error))
        return None
    if image is None:
        print("DỪNG bước đọc ảnh: không giải mã được", path)
    return image


def select_records(config):
    """Tìm ảnh trong raw_dataset và batch_dataset, bỏ ảnh trùng rồi trả về danh sách ảnh."""
    if not validate_config(config):
        return []
    root, records, seen = config["root"], [], {}
    for folder in ("raw_dataset", "batch_dataset"):
        base = root / folder
        if not base.is_dir():
            print("DỪNG bước đọc dữ liệu: thiếu thư mục", folder)
            continue
        paths = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS]
        for path in sorted(paths, key=lambda p: [int(t) if t.isdigit() else t.lower()
                                                 for t in re.split(r"(\d+)", p.as_posix())]):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            code = path.relative_to(base).parts[0] if folder == "raw_dataset" else ""
            if digest in seen:
                print("Bỏ ảnh trùng:", path.name, "=", seen[digest])
                continue
            if folder == "raw_dataset" and code not in config["sorted_shape_labels"]:
                print("Bỏ ảnh chưa nằm trong thư mục nhãn", tuple(config["sorted_shape_labels"]), ":", path.name)
                continue
            if any(r["image_id"] == path.stem for r in records):
                print("Bỏ ảnh trùng tên, cần đổi tên file:", path.name)
                continue
            seen[digest] = path.name
            dataset = ("test" if path.stem.startswith(config["test_prefix"])
                       else "reference" if folder == "raw_dataset" else "batch")
            records.append({
                "image_id": path.stem, "dataset": dataset, "true_label": code,
                "true_shape": config["sorted_shape_labels"].get(code, ""),
                "original_file": path.name, "source_path": path.relative_to(root).as_posix(),
            })
    counts = {name: sum(r["dataset"] == name for r in records) for name in ("reference", "test", "batch")}
    print("Số ảnh:", counts["reference"], "reference;", counts["test"], "test;", counts["batch"], "batch.")
    return records


def preprocess_image(image, config):
    """Thu nhỏ ảnh nếu quá lớn, chuyển sang ảnh xám và làm mờ. Trả về cả ảnh màu và ảnh xám."""
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        print("DỪNG tiền xử lý: ảnh rỗng hoặc không phải ảnh màu.")
        return None
    h, w = image.shape[:2]
    scale = min(config["target_size"][0] / w, config["target_size"][1] / h, 1.0)
    color = image.copy()
    if scale < 1:
        color = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (config["blur_kernel"], config["blur_kernel"]), 0)
    if config["use_clahe"]:
        gray = cv2.createCLAHE(config["clahe_clip"], config["clahe_grid"]).apply(gray)
    return {"color": color, "gray": gray, "scale": scale}


def load_pair(record, config):
    """Đọc một ảnh trong danh sách rồi tiền xử lý. Trả về None nếu không đọc được."""
    image = read_image(relative_path(config["root"], record["source_path"]))
    return None if image is None else preprocess_image(image, config)
# ENDSECTION data

# SECTION segmentation
def contour_solidity(mask):
    """Tính độ đặc của một vùng. Số này thấp nghĩa là vùng bị lõm, có thể do hạt dính nhau."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1.0
    contour = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    return float(cv2.contourArea(contour) / hull_area) if hull_area else 1.0


def find_coins(gray, config):
    """Tìm đồng xu, tức là vùng sáng vừa to vừa tròn. Trả về tâm và bán kính."""
    bright = (gray > config["coin_gray_min"]).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config["coin_close_kernel"],) * 2)
    contours, _ = cv2.findContours(cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    coins = []
    for contour in contours:
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if (2*radius >= config["coin_min_diameter"]
                and cv2.contourArea(contour) >= config["coin_min_fill"] * np.pi * radius**2):
            coins.append((float(x), float(y), float(radius)))
    return coins


def segment_image(pair, config):
    """Tách từng hạt gạo khỏi nền và đánh số. Trả về ảnh của các bước và danh sách hạt."""
    gray, color = pair["gray"], pair["color"]
    source = gray
    if config["use_top_hat"]:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config["top_hat_kernel"],) * 2)
        operation = cv2.MORPH_BLACKHAT if config["foreground"] == "dark" else cv2.MORPH_TOPHAT
        source = cv2.morphologyEx(gray, operation, kernel)
    threshold, otsu = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if not config["use_top_hat"]:
        invert = config["foreground"] == "dark"
        if config["foreground"] == "auto":
            border = np.concatenate((otsu[0], otsu[-1], otsu[:, 0], otsu[:, -1]))
            invert = np.count_nonzero(border) > border.size / 2
        if invert:
            otsu = cv2.bitwise_not(otsu)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config["morphology_kernel"],) * 2)
    opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=config["opening_iterations"])
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=config["closing_iterations"])
    coins = find_coins(gray, config)
    for x, y, radius in coins:
        cv2.circle(closing, (round(x), round(y)), round(radius) + config["coin_margin"], 0, -1)
    count, components, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(closing, 8, cv2.CV_32S, cv2.CCL_WU)
    candidates, watershed_splits, rejected = [], 0, 0
    for component_id in range(1, count):
        x, y, w, h, pixel_area = map(int, stats[component_id])
        if pixel_area < config["min_area"]:
            rejected += 1
            continue
        local = components[y:y+h, x:x+w] == component_id
        parts = local.astype(np.int32)
        if config["use_watershed"] and contour_solidity(local.astype(np.uint8)) < config["split_solidity"]:
            padded = np.pad(local.astype(np.uint8), 1)
            distance = cv2.distanceTransform(padded, cv2.DIST_L2, config["distance_mask_size"])
            prominence = max(config["min_peak_height"], float(distance.max()) * config["peak_prominence_ratio"])
            peaks = h_maxima(distance, prominence).astype(np.uint8) * padded
            seed_count, markers = cv2.connectedComponentsWithAlgorithm(peaks, 8, cv2.CV_32S, cv2.CCL_WU)
            if seed_count > 2:
                proposed = watershed(-distance, markers, mask=padded.astype(bool))[1:-1, 1:-1]
                sizes = [np.count_nonzero(proposed == i) for i in range(1, seed_count)]
                if all(size >= config["min_area"] for size in sizes):
                    parts = proposed
                    watershed_splits += seed_count - 2
        for part_id in range(1, int(parts.max()) + 1):
            local_mask = (parts == part_id).astype(np.uint8) * 255
            contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(contour))
            if not config["min_area"] <= area <= config["max_area"]:
                rejected += 1
                continue
            px, py, pw, ph = cv2.boundingRect(contour)
            gx, gy = x+px, y+py
            candidates.append({
                "bbox": (gx, gy, pw, ph), "area": area,
                "roi_mask": local_mask[py:py+ph, px:px+pw],
                "contour": contour + np.array([[[x, y]]], dtype=np.int32),
                "touches_border": gx == 0 or gy == 0 or gx+pw == gray.shape[1] or gy+ph == gray.shape[0],
            })
    candidates.sort(key=lambda grain: (grain["bbox"][1], grain["bbox"][0]))
    labels = np.zeros(gray.shape, np.int32)
    numbered = color.copy()
    for x, y, radius in coins:
        cv2.circle(numbered, (round(x), round(y)), round(radius), (255, 0, 0), 3)
    grains = []
    for grain_id, grain in enumerate(candidates, start=1):
        x, y, w, h = grain["bbox"]
        labels[y:y+h, x:x+w][grain["roi_mask"] != 0] = grain_id
        grains.append({**grain, "grain_id": grain_id, "roi_color": color[y:y+h, x:x+w].copy()})
        cv2.drawContours(numbered, [grain["contour"]], -1, (0, 255, 0), 1)
        cv2.putText(numbered, f"#{grain_id}", (x, max(12, y-3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return {"source": source, "otsu": otsu, "opening": opening, "closing": closing,
            "labels": labels, "grains": grains, "numbered": numbered, "coins": coins,
            "threshold": float(threshold), "watershed_splits": watershed_splits,
            "rejected_regions": rejected}


def process_records(records, config):
    """Tách hạt cho tất cả ảnh trong danh sách. Ảnh gốc không bị thay đổi."""
    results = []
    for record in records:
        pair = load_pair(record, config)
        if pair is None:
            continue
        result = segment_image(pair, config)
        results.append({"record": record, "pair": pair, "segmentation": result})
        print(record["dataset"], record["image_id"], "->", len(result["grains"]), "vùng hạt;",
              len(result["coins"]), "đồng xu bị loại;", result["watershed_splits"], "lần tách watershed.")
    return results


def show_steps(result):
    """Hiện ảnh của từng bước xử lý."""
    pair, seg, record = result["pair"], result["segmentation"], result["record"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 10))
    images = (cv2.cvtColor(pair["color"], cv2.COLOR_BGR2RGB), pair["gray"],
              seg["otsu"], seg["closing"], (seg["labels"] > 0).astype(np.uint8) * 255,
              cv2.cvtColor(seg["numbered"], cv2.COLOR_BGR2RGB))
    titles = ("Ảnh màu giữ lại", "Ảnh xám đã lọc nhiễu", "Otsu", "Opening + Closing",
              "Mask các vùng được giữ", f"Đánh số: {len(seg['grains'])} vùng hạt")
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(record["original_file"] + " | " + record["dataset"])
    plt.tight_layout()
    plt.show()


def show_rois(results, config):
    """Hiện ảnh phóng to và mask của vài hạt đầu tiên."""
    ordered = sorted(results, key=lambda result: result["record"]["dataset"] != "test")
    grains = [(r["record"]["image_id"], g) for r in ordered for g in r["segmentation"]["grains"]]
    grains = grains[:config["roi_preview_count"]]
    if not grains:
        print("Chưa có hạt nào để hiển thị.")
        return
    fig, axes = plt.subplots(len(grains), 2, figsize=(6, 2*len(grains)), squeeze=False)
    for row, (image_id, grain) in enumerate(grains):
        axes[row, 0].imshow(cv2.cvtColor(grain["roi_color"], cv2.COLOR_BGR2RGB))
        axes[row, 1].imshow(grain["roi_mask"], cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{image_id} / #{grain['grain_id']}")
        axes[row, 1].set_title("Mask ROI 0/255")
        for axis in axes[row]:
            axis.axis("off")
    plt.tight_layout()
    plt.show()
# ENDSECTION segmentation

# SECTION features
FEATURE_COLUMNS = [
    "dataset", "image_id", "grain_id", "true_label", "true_shape", "source_path", "bbox",
    "touches_border", "area", "pixel_area", "perimeter", "length", "width", "aspect_ratio",
    "circularity", "solidity", "mean_r", "mean_g", "mean_b", "mean_h", "mean_s", "mean_v",
    "standard_length", "length_ratio", "shape_label",
    "quality_label", "shape_status",
]


def extract_features(grain, config):
    """Đo hình dạng và màu trung bình của một hạt."""
    contour, mask, color = grain["contour"], grain["roi_mask"], grain["roi_color"]
    selected = mask != 0
    if color.shape[:2] != mask.shape or not np.any(selected) or not np.isin(mask, [0, 255]).all():
        print("DỪNG trích xuất hạt", grain["grain_id"], ": ROI/mask không hợp lệ.")
        return None
    area, perimeter = float(cv2.contourArea(contour)), float(cv2.arcLength(contour, True))
    sides = cv2.minAreaRect(contour)[1]
    length, width = float(max(sides)), float(min(sides))
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    if width <= 0 or perimeter <= 0 or hull_area <= 0:
        print("Bỏ vùng không đo được:", grain["grain_id"])
        return None
    mean_b, mean_g, mean_r = color[selected].astype(float).mean(axis=0)
    pixels = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)[selected]
    h, s, v = pixels.T
    angle = h.astype(float) * 2*np.pi/180
    mean_h = float((np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) % (2*np.pi)) * 180/(2*np.pi))
    return {
        "grain_id": grain["grain_id"], "bbox": json.dumps(list(grain["bbox"])),
        "touches_border": grain["touches_border"], "area": area,
        "pixel_area": int(selected.sum()), "perimeter": perimeter, "length": length,
        "width": width, "aspect_ratio": length/width,
        "circularity": float(4*np.pi*area/perimeter**2), "solidity": area/hull_area,
        "mean_r": float(mean_r), "mean_g": float(mean_g), "mean_b": float(mean_b),
        "mean_h": mean_h, "mean_s": float(s.mean()), "mean_v": float(v.mean()),
    }


def apply_standard_length(results, config):
    """Tính chiều dài chuẩn từ ảnh hạt nguyên mẫu rồi gán cho các ảnh chụp cùng độ cao."""
    source = next((r for r in results if r["record"]["image_id"] == config["standard_image"]), None)
    lengths = [] if source is None else [max(cv2.minAreaRect(g["contour"])[1])
                                         for g in source["segmentation"]["grains"] if not g["touches_border"]]
    if not lengths:
        print("Chưa có ảnh hạt nguyên mẫu", config["standard_image"], "- hình dạng sẽ là Không xác định.")
        return config
    standard = float(np.median(lengths))
    print(f"Chiều dài chuẩn = trung vị {len(lengths)} hạt trong {config['standard_image']}: {standard:.1f} px")
    by_image = {image_id: standard for image_id in config["same_scale_images"]}
    return {**config, "standard_length_by_image": {**by_image, **config["standard_length_by_image"]}}


def classify_shape(features, config):
    """Xếp hạt vào Nguyên, Vỡ hoặc Không xác định dựa vào length_ratio."""
    ratio = features.get("length_ratio", np.nan)
    if features.get("touches_border", False) or not np.isfinite(ratio) or ratio <= 0:
        return "Không xác định"
    if ratio >= config["whole_min"]:
        return "Nguyên"
    if ratio < config["broken_max"]:
        return "Vỡ"
    return "Không xác định"


def classify_quality(shape_label):
    """Đổi nhãn hình dạng sang nhãn chất lượng."""
    return {"Nguyên": "Tốt", "Vỡ": "Vỡ"}.get(shape_label, "Không xác định")


def build_features(results, config):
    """Tạo bảng số đo, mỗi dòng là một hạt."""
    rows = []
    for result in results:
        record = result["record"]
        standard = float(config["standard_length_by_image"].get(record["image_id"], np.nan))
        for grain in result["segmentation"]["grains"]:
            features = extract_features(grain, config)
            if features is None:
                continue
            features["standard_length"] = standard
            features["length_ratio"] = features["length"]/standard
            features["shape_label"] = classify_shape(features, config)
            features["quality_label"] = classify_quality(features["shape_label"])
            features["shape_status"] = (
                "border_object" if grain["touches_border"] else
                "missing_standard_length" if not np.isfinite(standard) else "classified_by_rules")
            rows.append({**features, **{key: record[key] for key in
                         ("dataset", "image_id", "true_label", "true_shape", "source_path")}})
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def reference_distributions(features, config):
    """Vẽ biểu đồ của ảnh mẫu để nhóm nhìn và chọn ngưỡng. Không dùng ảnh test."""
    reference = features[(features["dataset"] == "reference") & features["length_ratio"].notna()]
    if reference.empty:
        print("DỪNG chọn ngưỡng: chưa có đặc trưng reference kèm chiều dài chuẩn.")
        return
    groups = list(reference.groupby("true_shape", sort=True))
    print("Tỷ lệ chiều dài so với hạt chuẩn của từng loại hạt:")
    print(reference.groupby("true_shape")["length_ratio"].describe().round(3).to_string())
    fig, axis = plt.subplots(figsize=(8, 4))
    bins = np.linspace(reference["length_ratio"].min(), reference["length_ratio"].max(), 30)
    for label, table in groups:
        axis.hist(table["length_ratio"], bins=bins, alpha=0.6, label=f"{label} ({len(table)} hạt)")
    axis.axvline(config["broken_max"], color="red", linestyle="--", label=f"broken_max = {config['broken_max']}")
    axis.axvline(config["whole_min"], color="green", linestyle="--", label=f"whole_min = {config['whole_min']}")
    axis.set_title("Tỷ lệ chiều dài so với hạt nguyên chuẩn")
    axis.set_xlabel("length_ratio")
    axis.set_ylabel("Số hạt")
    axis.legend()
    plt.tight_layout()
    plt.show()


def classification_figure(result, features, config):
    """Vẽ viền từng hạt theo màu của nhãn. Cả notebook và app đều dùng hàm này."""
    table = features[features["image_id"] == result["record"]["image_id"]].set_index("grain_id")
    fig, axis = plt.subplots(figsize=(10, 10))
    axis.imshow(cv2.cvtColor(result["pair"]["color"], cv2.COLOR_BGR2RGB))
    points = []
    for grain in result["segmentation"]["grains"]:
        if grain["grain_id"] not in table.index:
            continue
        outline = np.vstack((grain["contour"], grain["contour"][:1])).reshape(-1, 2)
        color = QUALITY_COLORS[table.loc[grain["grain_id"], "quality_label"]]
        axis.plot(outline[:, 0], outline[:, 1], color=color, linewidth=1)
        axis.text(*outline.min(axis=0), str(grain["grain_id"]), color=color, fontsize=6)
        points.append(outline)
    if points:
        # Phóng vào chỗ có hạt cho dễ nhìn.
        margin, (h, w) = config["view_margin"], result["pair"]["gray"].shape
        low, high = np.vstack(points).min(axis=0) - margin, np.vstack(points).max(axis=0) + margin
        axis.set_xlim(max(0, low[0]), min(w, high[0]))
        axis.set_ylim(min(h, high[1]), max(0, low[1]))
    counts = table["quality_label"].value_counts()
    for label in QUALITY_LABELS:
        if counts.get(label, 0):
            axis.plot([], [], color=QUALITY_COLORS[label], linewidth=3, label=f"{label}: {counts[label]}")
    axis.set_title(f"{result['record']['original_file']} | {len(table)} hạt")
    axis.axis("off")
    if points:
        axis.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    return fig


def show_classification(result, features, config):
    """Hiện ảnh đã gán nhãn trong notebook."""
    classification_figure(result, features, config)
    plt.show()


def save_csv_new(table, path, config):
    """Lưu bảng ra file CSV. Chỉ ghi đè file cũ khi overwrite_outputs = True."""
    if path.exists() and not config["overwrite_outputs"]:
        print("Giữ nguyên file đã có:", path, "(không ghi đè)")
        return False
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print("Đã xuất", path, ":", len(table), "dòng.")
    return True
# ENDSECTION features

# SECTION statistics
def summarize_features(features, results):
    """Đếm số hạt và tính tỷ lệ từng loại cho mỗi ảnh và mỗi tập ảnh."""
    rows = []
    groups = [(r["record"]["dataset"], r["record"]["image_id"]) for r in results]
    groups += [(dataset, "__ALL__") for dataset in features["dataset"].unique()]
    columns = (("quality_label", (("Tốt", "quality_good"), ("Vỡ", "quality_broken"),
                                  ("Không xác định", "quality_unknown"))),
               ("shape_label", (("Nguyên", "whole"), ("Vỡ", "broken"), ("Không xác định", "unknown_shape"))))
    for dataset, image_id in groups:
        table = features[features["dataset"] == dataset]
        if image_id != "__ALL__":
            table = table[table["image_id"] == image_id]
        total = len(table)
        row = {"dataset": dataset, "image_id": image_id, "total_count": total,
               "mean_area": float(table["area"].mean()) if total else np.nan,
               "mean_length": float(table["length"].mean()) if total else np.nan}
        for column, pairs in columns:
            for label, key in pairs:
                count = int((table[column] == label).sum())
                row[key + "_count"] = count
                row[key + "_percent"] = count/total*100 if total else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def check_pipeline(features, results):
    """Kiểm tra dữ liệu có khớp nhau không, ví dụ số thứ tự hạt và kích thước ảnh cắt."""
    rows = []
    numeric = ["area", "perimeter", "length", "width", "aspect_ratio", "circularity", "solidity",
               "mean_r", "mean_g", "mean_b", "mean_h", "mean_s", "mean_v"]
    for result in results:
        image_id, seg, pair = result["record"]["image_id"], result["segmentation"], result["pair"]
        table = features[features["image_id"] == image_id]
        ids = [g["grain_id"] for g in seg["grains"]]
        color_matches = all(np.array_equal(g["roi_color"],
                            pair["color"][g["bbox"][1]:g["bbox"][1]+g["bbox"][3],
                                          g["bbox"][0]:g["bbox"][0]+g["bbox"][2]])
                            for g in seg["grains"])
        checks = {
            "contiguous_unique_ids": ids == list(range(1, len(ids)+1)),
            "instance_mask_ids": set(np.unique(seg["labels"])) == set([0] + ids),
            "roi_mask_alignment": all(g["roi_color"].shape[:2] == g["roi_mask"].shape for g in seg["grains"]),
            "binary_roi_masks": all(np.isin(g["roi_mask"], [0, 255]).all() for g in seg["grains"]),
            "roi_matches_color_image": color_matches,
            "one_feature_row_per_grain": len(table) == len(ids) and not table["grain_id"].duplicated().any(),
            "finite_shape_color_features": bool(np.isfinite(table[numeric].to_numpy(dtype=float)).all()),
            "valid_labels": bool(table["shape_label"].isin(SHAPE_LABELS).all()
                                 and table["quality_label"].isin(QUALITY_LABELS).all()),
        }
        for metric, passed in checks.items():
            rows.append({"section": "functional", "image_id": image_id, "axis": "", "label": "",
                         "metric": metric, "value": int(passed), "n": len(ids),
                         "status": "pass" if passed else "fail", "note": "Chỉ kiểm tra dữ liệu, không đo độ chính xác."})
    return pd.DataFrame(rows)


def classification_metrics(truth, prediction, labels):
    """Tính Accuracy, Precision, Recall và F1 từ nhãn thật và nhãn máy đoán."""
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if len(truth) == 0:
        return []
    metrics = [{"metric": "accuracy", "label": "__ALL__", "value": float(np.mean(truth == prediction)),
                "n": len(truth), "note": "Tính trên các hạt test đã biết nhãn."}]
    scores = []
    for label in labels:
        if label == "Không xác định" and label not in truth:
            continue  # Không có hạt nào thật sự thuộc loại này, đoán vậy thì đã bị trừ vào Recall.
        tp = int(((truth == label) & (prediction == label)).sum())
        fp = int(((truth != label) & (prediction == label)).sum())
        fn = int(((truth == label) & (prediction != label)).sum())
        support = int((truth == label).sum())
        precision = tp/(tp+fp) if tp+fp else 0.0
        recall = tp/(tp+fn) if tp+fn else 0.0
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
        if support:
            scores.append((precision, recall, f1))
        for metric, value in (("precision", precision), ("recall", recall), ("f1", f1)):
            metrics.append({"metric": metric, "label": label, "value": value, "n": support,
                            "note": f"TP={tp}; FP={fp}; FN={fn}. Nếu mẫu số bằng 0 thì ghi 0."})
    if scores:
        for metric, value in zip(("macro_precision", "macro_recall", "macro_f1"), np.mean(scores, axis=0)):
            metrics.append({"metric": metric, "label": "__ALL__", "value": float(value), "n": len(truth),
                            "note": "Trung bình của các loại có trong ảnh test."})
    return metrics


def evaluate_counts(features, results, config):
    """So số hạt máy đếm với số hạt nhóm đếm."""
    rows, errors = [], []
    datasets = {r["record"]["image_id"]: r["record"]["dataset"] for r in results}
    base = {"section": "manual_count", "axis": "", "status": "evaluated"}
    for image_id, expected in config["manual_counts"].items():
        if image_id not in datasets:
            print("Bỏ số đếm của ảnh không có trong dữ liệu:", image_id)
            continue
        actual = int((features["image_id"] == image_id).sum())
        if datasets[image_id] == "test":
            errors.append(abs(actual - expected))
        rows.append({**base, "image_id": image_id, "label": "", "metric": "signed_count_error",
                     "value": actual - expected, "n": expected,
                     "note": f"Ảnh {datasets[image_id]}, máy đếm {actual}, nhóm đếm {expected}."})
    rows.append({**base, "image_id": "__TEST__", "label": "", "metric": "count_mae",
                 "value": float(np.mean(errors)) if errors else np.nan, "n": len(errors),
                 "status": "evaluated" if errors else "not_evaluated",
                 "note": "Độ lệch trung bình, chỉ tính ảnh test."})
    for image_id, expected in config["manual_shape_counts"].items():
        table = features[features["image_id"] == image_id]
        if image_id not in datasets:
            continue
        for label, count in expected.items():
            actual = int((table["shape_label"] == label).sum())
            rows.append({**base, "image_id": image_id, "axis": "shape", "label": label,
                         "metric": "signed_class_count_error", "value": actual - count, "n": count,
                         "note": f"Máy đếm {actual}, nhóm đếm {count}. Chỉ so tổng số, không so từng hạt."})
    return rows


def evaluate_manual(features, results, config):
    """Đánh giá trên ảnh test bằng số đếm và nhãn của nhóm. Phần nào thiếu thì ghi not_evaluated."""
    rows = evaluate_counts(features, results, config)
    test = features[features["dataset"] == "test"]
    annotations = pd.DataFrame(config["manual_labels"], columns=["image_id", "grain_id", "shape_label"])
    if annotations.duplicated(["image_id", "grain_id"]).any():
        print("DỪNG đánh giá nhãn: trùng khóa hạt trong manual_labels.")
        annotations = annotations.iloc[:0]
    for axis, labels in (("shape", SHAPE_LABELS),):
        column = axis + "_label"
        manual = annotations.loc[annotations[column].isin(labels), ["image_id", "grain_id", column]]
        matched = manual.merge(test[["image_id", "grain_id", column]], on=["image_id", "grain_id"],
                               suffixes=("_true", "_pred"))
        truth, prediction = list(matched[column + "_true"]), list(matched[column + "_pred"])
        if axis == "shape":
            # Ảnh chỉ có một loại hạt nên biết chắc nhãn của từng hạt.
            pure = test[test["true_shape"] != ""]
            truth, prediction = truth + list(pure["true_shape"]), prediction + list(pure["shape_label"])
        if truth:
            for metric in classification_metrics(truth, prediction, labels):
                rows.append({"section": "manual_classification", "image_id": "__TEST__", "axis": axis,
                             "status": "evaluated", **metric})
        else:
            for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
                rows.append({"section": "manual_classification", "image_id": "__TEST__", "axis": axis, "label": "",
                             "metric": metric, "value": np.nan, "n": 0, "status": "not_evaluated",
                             "note": "Chưa có nhãn của từng hạt."})
    by_id = {r["record"]["image_id"]: r for r in results}
    evaluated = False
    for image_id, value in config["ground_truth_masks"].items():
        truth = read_image(relative_path(config["root"], value), True) if image_id in by_id else None
        if truth is None or truth.shape != by_id[image_id]["pair"]["gray"].shape or not np.isin(truth, [0, 255]).all():
            print("Bỏ mask", image_id, ": cần mask 0/255 cùng kích thước ảnh chuẩn hóa.")
            continue
        truth, predicted = truth > 0, by_id[image_id]["segmentation"]["labels"] > 0
        intersection, union = int((truth & predicted).sum()), int((truth | predicted).sum())
        total = int(truth.sum() + predicted.sum())
        for metric, score in (("iou", intersection/union if union else 1.0),
                              ("dice", 2*intersection/total if total else 1.0)):
            rows.append({"section": "manual_segmentation", "image_id": image_id, "axis": "", "label": "",
                         "metric": metric, "value": score, "n": int(truth.sum()), "status": "evaluated",
                         "note": "So mask của cả ảnh, không so từng hạt."})
        evaluated = True
    if not evaluated:
        for metric in ("iou", "dice"):
            rows.append({"section": "manual_segmentation", "image_id": "__TEST__", "axis": "", "label": "",
                         "metric": metric, "value": np.nan, "n": 0, "status": "not_evaluated",
                         "note": "Chưa có mask chuẩn để so."})
    return pd.DataFrame(rows)


def confusion_table(features):
    """Lập bảng nhầm lẫn cho các ảnh test chỉ có một loại hạt."""
    pure = features[(features["dataset"] == "test") & (features["true_shape"] != "")]
    table = pd.crosstab(pure["true_shape"], pure["shape_label"])
    return table.reindex(columns=SHAPE_LABELS, fill_value=0).rename_axis(index="Thật", columns="Máy đoán")


def sensitivity_checks(results, config):
    """Thử đổi độ sáng và tắt Watershed để xem số hạt có thay đổi không."""
    rows = []
    base = {"section": "sensitivity", "axis": "", "label": "", "status": "observed"}
    for result in (r for r in results if r["record"]["dataset"] == "test"):
        image_id, detected = result["record"]["image_id"], len(result["segmentation"]["grains"])
        original = read_image(relative_path(config["root"], result["record"]["source_path"]))
        for factor in config["brightness_factors"]:
            altered = np.clip(original.astype(np.float32)*factor, 0, 255).astype(np.uint8)
            count = len(segment_image(preprocess_image(altered, config), config)["grains"])
            rows.append({**base, "image_id": image_id, "metric": f"brightness_{factor}_count", "value": count,
                         "n": detected, "note": f"Chênh {count-detected} hạt so với ảnh gốc."})
        off = len(segment_image(result["pair"], {**config, "use_watershed": False})["grains"])
        rows.append({**base, "image_id": image_id, "metric": "watershed_count_difference", "value": detected-off,
                     "n": off, "note": "Số hạt tăng thêm nhờ Watershed."})
    return pd.DataFrame(rows)


# Mỗi lần chỉ bỏ một bước, các tham số khác giữ nguyên. Phần này không dùng để chỉnh tham số.
STEP_VARIANTS = {"Đủ các bước": {}, "Bỏ Top-Hat": {"use_top_hat": False},
                 "Bỏ Watershed": {"use_watershed": False}, "Bỏ Gaussian": {"blur_kernel": 1}}
STEP_FIGURE_IMAGE = "test_nguyen"
STEP_FIGURE_VARIANTS = ("Đủ các bước", "Bỏ Top-Hat", "Bỏ Gaussian")
STEP_MIN_OVERLAP = 0.3  # Trùng từ 30% trở lên với hạt ở bản đủ bước thì tô xanh.


def segment_variant(result, variant, config):
    """Tách hạt lại từ ảnh gốc khi bỏ đi một bước xử lý."""
    changed = {**config, **STEP_VARIANTS[variant]}
    original = read_image(relative_path(config["root"], result["record"]["source_path"]))
    return segment_image(preprocess_image(original, changed), changed)


def compare_steps(results, config):
    """Đếm hạt trên các ảnh test khi chạy đủ và khi bỏ từng bước."""
    rows = []
    for result in results:
        image_id = result["record"]["image_id"]
        if result["record"]["dataset"] != "test" or image_id not in config["manual_counts"]:
            continue
        expected = config["manual_counts"][image_id]
        for variant in STEP_VARIANTS:
            count = len(segment_variant(result, variant, config)["grains"])
            rows.append({"section": "step_comparison", "image_id": image_id, "axis": "", "label": variant,
                         "metric": "variant_count", "value": count, "n": expected, "status": "evaluated",
                         "note": f"Máy đếm {count}, nhóm đếm {expected}, lệch {count-expected}."})
    return pd.DataFrame(rows)


def step_comparison_table(evaluation):
    """Xếp kết quả so sánh thành bảng. Dòng cuối là độ lệch trung bình."""
    rows = evaluation[evaluation["section"] == "step_comparison"]
    if rows.empty:
        return []
    table = [(image_id, int(group["n"].iloc[0]), *(int(group.loc[group["label"] == v, "value"].iloc[0]) for v in STEP_VARIANTS))
             for image_id, group in rows.groupby("image_id", sort=False)]
    errors = (rows["value"] - rows["n"]).abs().groupby(rows["label"]).mean()
    return table + [("**Lệch trung bình (hạt/ảnh)**", "", *(f"**{errors[v]:.1f}**" for v in STEP_VARIANTS))]


def step_comparison_figure(results, config):
    """Vẽ một ảnh test với từng cách chạy, khung đỏ là chỗ máy đếm nhầm."""
    result = next((r for r in results if r["record"]["image_id"] == STEP_FIGURE_IMAGE), None)
    if result is None:
        print("Không có ảnh để vẽ so sánh:", STEP_FIGURE_IMAGE)
        return None
    grains_mask = result["segmentation"]["labels"] > 0
    fig, axes = plt.subplots(1, len(STEP_FIGURE_VARIANTS), figsize=(16, 8))
    for axis, variant in zip(axes, STEP_FIGURE_VARIANTS):
        seg = segment_variant(result, variant, config)
        image = cv2.cvtColor(result["pair"]["color"], cv2.COLOR_BGR2RGB)
        for grain in seg["grains"]:
            x, y, w, h = grain["bbox"]
            overlap = grains_mask[y:y+h, x:x+w][grain["roi_mask"] != 0].mean()
            color = (0, 255, 0) if overlap >= STEP_MIN_OVERLAP else (255, 0, 0)
            cv2.rectangle(image, (x-6, y-6), (x+w+6, y+h+6), color, 4)
        axis.imshow(image)
        axis.set_title(f"{variant}: máy đếm {len(seg['grains'])} (thật {config['manual_counts'][STEP_FIGURE_IMAGE]})", fontsize=14)
        axis.axis("off")
    fig.text(0.5, 0.03, "Khung xanh: hạt gạo.   Khung đỏ: máy đếm nhầm, không phải hạt.", ha="center", fontsize=13)
    plt.tight_layout(rect=(0, 0.06, 1, 0.98))
    return fig


def check_application(config):
    """Chạy thử app để xem có báo lỗi không."""
    rows = []
    path = config["application_path"]
    if not path.is_file():
        print("DỪNG kiểm tra ứng dụng: thiếu app.py.")
        return pd.DataFrame(rows)
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        print("DỪNG kiểm tra ứng dụng: chưa cài Streamlit.")
        return pd.DataFrame(rows)
    # AppTest cần đường dẫn đầy đủ mới tìm được file app.
    app = AppTest.from_file(str(path.resolve()), default_timeout=config["app_test_timeout"]).run()
    table_ok = not list(app.exception) and len(app.metric) > 0 and len(app.dataframe) == 2
    if table_ok:
        table_ok = int(app.metric[0].value) == len(app.dataframe[0].value)
    rows.append({"section": "application", "image_id": "", "axis": "", "label": "",
                 "metric": "streamlit_image_table_consistency", "value": int(table_ok), "n": 1,
                 "status": "pass" if table_ok else "fail",
                 "note": "Chạy app với ảnh trộn, số hạt trên màn hình khớp với bảng."})
    if not list(app.exception):
        app.radio[0].set_value("Tải ảnh lên").run()
        upload_ok = not list(app.exception) and len(app.get("file_uploader")) == 1
        rows.append({"section": "application", "image_id": "", "axis": "", "label": "",
                     "metric": "streamlit_upload_screen", "value": int(upload_ok), "n": 1,
                     "status": "pass" if upload_ok else "fail",
                     "note": "Mở được màn hình tải ảnh, chưa thử chọn file trong trình duyệt."})
    return pd.DataFrame(rows)


def make_report(features, results, statistics, evaluation, config):
    """Viết báo cáo từ các bảng kết quả."""
    def markdown_table(header, rows):
        lines = ["| " + " | ".join(header) + " |", "|" + "---|"*len(header)]
        return lines + ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]

    def score(axis, metric, label="__ALL__"):
        found = evaluation[(evaluation["section"] == "manual_classification") & (evaluation["axis"] == axis)
                           & (evaluation["metric"] == metric) & (evaluation["label"] == label)
                           & (evaluation["status"] == "evaluated")]
        return "chưa đánh giá" if found.empty else f"{found.iloc[0]['value']*100:.1f}%"

    functional = evaluation[evaluation["section"] == "functional"]
    application = evaluation[evaluation["section"] == "application"]
    counts = evaluation[(evaluation["section"] == "manual_count") & (evaluation["metric"] == "signed_count_error")]
    classes = evaluation[evaluation["metric"] == "signed_class_count_error"]
    mae = evaluation[evaluation["metric"] == "count_mae"].iloc[0]
    standard = config["standard_length_by_image"].get(config["standard_image"], np.nan)
    datasets = {name: sum(r["record"]["dataset"] == name for r in results) for name in ("reference", "test", "batch")}
    per_image = statistics[statistics["image_id"] != "__ALL__"]
    confusion = confusion_table(features)
    pure_images = sum(r["record"]["dataset"] == "test" and bool(r["record"]["true_shape"]) for r in results)
    lines = [
        "# Báo cáo đánh giá chất lượng gạo bằng xử lý ảnh", "",
        "## 1. Dữ liệu", "",
        f"Nhóm em dùng tất cả {len(results)} ảnh. Trong đó có {datasets['reference']} ảnh mẫu (reference) để chọn ngưỡng, "
        f"{datasets['test']} ảnh để kiểm thử (test) và {datasets['batch']} ảnh chỉ để chạy minh họa (batch). "
        f"Chương trình tìm được tổng cộng {len(features)} hạt trên các ảnh này.", "",
        "Ảnh mẫu và ảnh kiểm thử do nhóm em tự chụp trên nền đen. Trước khi chụp, nhóm em nhặt riêng hạt nguyên và hạt vỡ "
        "để có những ảnh chỉ chứa một loại hạt. Với ảnh trộn, nhóm em tự đếm số hạt mỗi loại để so với kết quả của máy. "
        "Khi tính toán, nhóm em coi các ảnh này được chụp cùng một độ cao chứ không đo lại từng ảnh.", "",
        "Ảnh kiểm thử không được dùng để chọn ngưỡng. Nếu có hai ảnh giống hệt nhau thì chương trình chỉ lấy một ảnh.", "",
        "## 2. Cách làm", "",
        "1. Ảnh lớn được thu nhỏ nhưng vẫn giữ đúng tỷ lệ, sau đó chuyển sang ảnh xám và làm mờ bằng Gaussian. Ảnh màu được giữ lại để đo màu.",
        "2. Nhóm em dùng Top-Hat để giảm ảnh hưởng của nền loang sáng, rồi dùng Otsu để tách hạt khỏi nền. "
        "Kết quả được làm sạch bằng Opening và Closing, nếu trong ảnh có đồng xu thì bỏ đồng xu đi.",
        "3. Connected Components tìm ra từng vùng sáng. Vùng nào bị lõm thì có thể là các hạt dính nhau nên được tách tiếp bằng Watershed.",
        "4. Với mỗi hạt, chương trình đo hình dạng theo đường viền và tính màu trung bình. Màu chỉ để tham khảo, không dùng để xếp loại.",
        f"5. Chiều dài chuẩn là trung vị chiều dài các hạt trong ảnh `{config['standard_image']}`, bằng {standard:.1f} px. "
        "Lấy chiều dài của một hạt chia cho số này thì được tỷ lệ `length_ratio`.",
        f"6. Hạt có `length_ratio` từ {config['whole_min']:.2f} trở lên là hạt nguyên và được xếp loại Tốt. Hạt dưới {config['broken_max']:.2f} là hạt vỡ. "
        "Hạt nằm giữa hai mốc, hạt chạm mép ảnh và hạt trong ảnh không có chiều dài chuẩn thì để là Không xác định.", "",
        "Hai mốc này được nhóm em chọn sau khi xem biểu đồ của ảnh mẫu." if config["thresholds_confirmed"]
        else "**Hai mốc này mới là giá trị tạm, nhóm em chưa chốt.**", "",
        "## 3. Kết quả đếm hạt", "",
        *markdown_table(("Ảnh", "Nhóm đếm", "Máy đếm", "Lệch"),
                        [(r["image_id"], int(r["n"]), int(r["n"]+r["value"]), int(r["value"]))
                         for r in counts.to_dict("records")]), "",
        f"Tính trên {int(mae['n'])} ảnh kiểm thử, máy đếm lệch trung bình {mae['value']:.2f} hạt mỗi ảnh.", "",
        "## 4. Kết quả phân loại nguyên, vỡ", "",
        f"Các chỉ số dưới đây tính trên {pure_images} ảnh kiểm thử chỉ có một loại hạt, gồm {int(confusion.to_numpy().sum())} hạt. "
        f"Accuracy là {score('shape', 'accuracy')}, macro Precision là {score('shape', 'macro_precision')}, "
        f"macro Recall là {score('shape', 'macro_recall')} và macro F1 là {score('shape', 'macro_f1')}. "
        "Hạt nào máy trả về Không xác định thì nhóm em tính là sai.", "",
        "Trong bảng nhầm lẫn, mỗi hàng là loại thật và mỗi cột là loại máy đoán.", "",
        *markdown_table(("Thật", *SHAPE_LABELS), [(index, *row) for index, row in zip(confusion.index, confusion.to_numpy())]), "",
        "Với ảnh trộn, nhóm em chỉ có tổng số hạt mỗi loại nên chỉ so được tổng số, không biết từng hạt đúng hay sai.", "",
        *markdown_table(("Ảnh", "Loại", "Nhóm đếm", "Máy đếm"),
                        [(r["image_id"], r["label"], int(r["n"]), int(r["n"]+r["value"]))
                         for r in classes.to_dict("records")]), "",
        "## 5. Tỷ lệ từng loại trong mỗi ảnh (%)", "",
        *markdown_table(("Tập", "Ảnh", "Số hạt", *QUALITY_LABELS),
                        [(r["dataset"], r["image_id"], r["total_count"],
                          *(f"{r[f'quality_{key}_percent']:.1f}" for key in ("good", "broken", "unknown")))
                         for r in per_image.to_dict("records")]), "",
        "## 6. Thử bỏ từng bước xử lý", "",
        "Để biết mỗi bước có cần thiết không, nhóm em thử bỏ lần lượt từng bước, các tham số khác giữ nguyên. "
        "Số trong bảng là số hạt máy đếm được trên các ảnh kiểm thử.", "",
        *markdown_table(("Ảnh", "Nhóm đếm", *STEP_VARIANTS), step_comparison_table(evaluation)), "",
        "## 7. Các kiểm tra khác", "",
        f"Kiểm tra dữ liệu đạt {int((functional['status'] == 'pass').sum())}/{len(functional)}, "
        f"kiểm tra app đạt {int((application['status'] == 'pass').sum())}/{len(application)}. "
        "Các kiểm tra này chỉ cho thấy chương trình chạy không lỗi, chưa nói lên độ chính xác.", "",
        "Nhóm em cũng thử làm ảnh tối đi, sáng lên và so số hạt khi có và không có Watershed.", "",
        *markdown_table(("Ảnh", "Phép thử", "Giá trị", "Ghi chú"),
                        [(r["image_id"], r["metric"], int(r["value"]), r["note"])
                         for r in evaluation[evaluation["section"] == "sensitivity"].to_dict("records")]), "",
        "## 8. Hạn chế", "",
        "- Nhóm em mới thử với ít ảnh, một loại gạo và một nền, nên kết quả chưa đại diện cho thực tế.",
        "- Các chỉ số ở mục 4 chỉ tính trên ảnh có một loại hạt. Với ảnh trộn, số hạt từng loại vẫn còn lệch so với số nhóm em đếm.",
        "- Phần lệch này có thể do độ cao chụp không đều, làm hạt trông ngắn hơn ảnh mẫu. Cũng có thể do một số hạt bị mẻ, chiều dài nằm gần hai mốc. "
        "Nếu làm tiếp, nhóm em sẽ cố định máy khi chụp, đặt thêm một vật đã biết kích thước vào ảnh và chụp thêm ảnh mẫu.",
        "- Số hạt để so sánh là do nhóm em tự đếm, chưa có người ngoài kiểm tra lại.",
        "- Chương trình chỉ dựa vào chiều dài, nên hạt mẻ nhẹ mà vẫn dài gần bằng hạt nguyên có thể bị nhận là hạt nguyên.",
        "- Chiều dài chuẩn tính bằng pixel nên chỉ đúng khi chụp cùng độ cao. Các ảnh minh họa không có chiều dài chuẩn nên chỉ đếm được số hạt.",
        "- Nhóm em chưa đánh giá màu hạt và hạt lép. Do chưa có mask chuẩn nên cũng chưa tính IoU và Dice.", ""]
    return "\n".join(lines)


def save_report_new(text, path, config):
    """Lưu báo cáo ra file. Chỉ ghi đè file cũ khi overwrite_outputs = True."""
    if path.exists() and not config["overwrite_outputs"]:
        print("Giữ nguyên báo cáo đã có:", path)
        return False
    path.write_text(text, encoding="utf-8")
    print("Đã xuất báo cáo:", path)
    return True
# ENDSECTION statistics
