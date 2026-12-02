from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import directed_hausdorff


# ==============================================================================
# CẤU HÌNH
# ==============================================================================

BASE_DIR: Path = Path(__file__).resolve().parent
IMAGES_DIR: Path = BASE_DIR / "images"
GT_DIR: Path = BASE_DIR / "ground_truth"
OUTPUT_DIR: Path = BASE_DIR / "output"

SEG_DIR: Path = OUTPUT_DIR / "segmented"
CONTOUR_DIR: Path = OUTPUT_DIR / "contours"
COMP_DIR: Path = OUTPUT_DIR / "comparison"
TABLES_DIR: Path = OUTPUT_DIR / "tables"
CHARTS_DIR: Path = OUTPUT_DIR / "charts"

# Tham số ngưỡng cục bộ & tiền xử lý mặc định
DEFAULT_BLOCK_SIZE: int = 31        # Phải là số lẻ >= 3
DEFAULT_C: float = 7.0              # Hằng số trừ ngưỡng cục bộ: T(x, y) = mean - C
DEFAULT_FILTER_KERNEL: int = 5      # Kích thước kernel lọc Gaussian / Median (số lẻ >= 3)
MORPH_KERNEL_SIZE: int = 3          # Kích thước phần tử cấu trúc lọc nhiễu hình thái học
MIN_CONTOUR_AREA: float = 30.0      # Diện tích tối thiểu (px^2) để không tính là contour nhiễu
BOUNDARY_TOLERANCE: float = 3.0     # Dung sai khoảng cách (pixel) khi tính Boundary F1

# Ngưỡng chấp nhận cho đánh giá ĐƯỜNG BAO (có thể chỉnh)
BOUNDARY_F1_MIN: float = 0.80
HAUSDORFF_MAX: float = 10.0
NOISE_CONTOUR_RATIO_MAX: float = 0.20

# Ngưỡng chấp nhận cho đánh giá ĐỘ CHÍNH XÁC (có thể chỉnh)
IOU_MIN: float = 0.75
F1_MIN: float = 0.85
ACCURACY_MIN: float = 0.90

# Cấu hình tham số cho phần khảo sát (mục 6)
SWEEP_IMAGES: list[str] = ["anh1.jpg", "anh4.jpg", "anh5.jpg"]
SWEEP_BLOCK_SIZES: list[int] = [11, 21, 31, 51, 101]
SWEEP_C_VALUES: list[float] = [2.0, 5.0, 10.0]

# Danh sách 7 ảnh đầu vào:
# - filename: tên file ảnh
# - description: mô tả điều kiện chiếu sáng / nhiễu
# - suggested_filter: "none" | "gaussian" | "median"
# - invert_binary: True nếu đối tượng quan tâm tối hơn nền (cần đảo nhị phân để foreground = 255)
DATASET_CONFIG: list[dict[str, Any]] = [
    {
        "filename": "anh1.jpg",
        "description": "Gradient chiếu sáng lệch mạnh + vật thể đa kích thước",
        "suggested_filter": "gaussian",
        "invert_binary": True,
    },
    {
        "filename": "anh2.jpg",
        "description": "Chiếu sáng lệch + nhiễu muối tiêu (Salt & Pepper)",
        "suggested_filter": "median",
        "invert_binary": True,
    },
    {
        "filename": "anh3.jpg",
        "description": "Chiếu sáng lệch + nhiễu Gauss",
        "suggested_filter": "gaussian",
        "invert_binary": True,
    },
    {
        "filename": "anh4.jpg",
        "description": "Bóng đổ cục bộ / vầng sáng lệch tâm (Vignetting / Spotlight)",
        "suggested_filter": "gaussian",
        "invert_binary": True,
    },
    {
        "filename": "anh5.jpg",
        "description": "Giấy trắng có chữ đen, một nửa trang bị bóng đèn chói sáng",
        "suggested_filter": "gaussian",
        "invert_binary": True,
    },
    {
        "filename": "anh6.jpg",
        "description": "Đồng xu trên mặt bàn, ánh sáng xiên",
        "suggested_filter": "gaussian",
        "invert_binary": True,
    },
    {
        "filename": "anh7.jpg",
        "description": "Bàn vẽ kỹ thuật",
        "suggested_filter": "gaussian",
        "invert_binary": True,
    },
]

METHODS: list[str] = ["otsu", "localmean", "localgauss"]
METHOD_LABELS: dict[str, str] = {
    "otsu": "Otsu",
    "localmean": "Local Mean",
    "localgauss": "Local Gaussian",
}
FILTERS: list[str] = ["none", "gaussian", "median"]


def validate_odd_kernel(ksize: int, name: str = "kernel") -> int:
    """Kiểm tra và ép kích thước kernel/block_size về số lẻ hợp lệ >= 3."""
    if not isinstance(ksize, (int, np.integer)):
        raise ValueError(f"{name} phải là số nguyên, nhận được: {ksize}")
    val = int(ksize)
    if val < 3:
        val = 3
    if val % 2 == 0:
        val += 1
        print(f"[Cảnh báo] {name} là số chẵn -> tự động điều chỉnh thành số lẻ: {val}")
    return val


def ensure_directories() -> None:
    """Tạo đầy đủ cấu trúc thư mục output nếu chưa tồn tại."""
    for folder in [SEG_DIR, CONTOUR_DIR, COMP_DIR, TABLES_DIR, CHARTS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def resolve_image_path(filename: str) -> Path | None:
    """Tìm file ảnh trong images/ hoặc cùng thư mục với main.py."""
    candidate_in_images = IMAGES_DIR / filename
    if candidate_in_images.exists():
        return candidate_in_images
    candidate_in_root = BASE_DIR / filename
    if candidate_in_root.exists():
        return candidate_in_root
    return None


def load_grayscale_image(filename: str) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """
    Đọc ảnh (xám hoặc màu) và chuyển sang ảnh xám uint8.
    Trả về (bgr_image, gray_image, status_message).
    """
    img_path = resolve_image_path(filename)
    if img_path is None:
        return None, None, f"Thiếu file ảnh: {filename}"

    bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.size == 0:
        return None, None, f"Lỗi đọc ảnh (file hỏng/không hợp lệ): {img_path}"

    if bgr.ndim == 2:
        gray = bgr.astype(np.uint8)
        bgr_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr_vis = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(bgr_vis, cv2.COLOR_BGR2GRAY)
    elif bgr.ndim == 3 and bgr.shape[2] == 3:
        bgr_vis = bgr
        gray = cv2.cvtColor(bgr_vis, cv2.COLOR_BGR2GRAY)
    else:
        return None, None, f"Định dạng kênh ảnh không hỗ trợ ({bgr.shape}): {img_path}"

    return bgr_vis, gray, "OK"


def load_ground_truth(filename: str, target_shape: tuple[int, int]) -> np.ndarray | None:
    """
    Đọc ảnh ground truth tương ứng (ví dụ anh1.jpg -> ground_truth/anh1_gt.png).
    Trả về mặt nạ nhị phân bool (True = đối tượng foreground) hoặc None nếu không có.
    """
    stem = Path(filename).stem
    gt_path = GT_DIR / f"{stem}_gt.png"
    if not gt_path.exists():
        return None

    gt_img = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt_img is None or gt_img.size == 0:
        print(f"[Cảnh báo] Không đọc được ground truth: {gt_path} -> bỏ qua metric GT.")
        return None

    if gt_img.shape != target_shape:
        gt_img = cv2.resize(gt_img, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)

    return gt_img > 127


# ==============================================================================
# TIỀN XỬ LÝ
# ==============================================================================

def preprocess_image(gray: np.ndarray, filter_type: str, ksize: int) -> np.ndarray:
    """
    Tiền xử lý ảnh xám trước khi phân đoạn:
    - 'none': giữ nguyên
    - 'gaussian': lọc Gaussian blur
    - 'median': lọc Median blur
    """
    k = validate_odd_kernel(ksize, "kernel lọc")
    mode = filter_type.lower().strip()

    if mode == "none":
        return gray.copy()
    if mode == "gaussian":
        return cv2.GaussianBlur(gray, (k, k), sigmaX=0)
    if mode == "median":
        return cv2.medianBlur(gray, k)

    raise ValueError(f"Kiểu lọc không hợp lệ: '{filter_type}'. Chọn: none, gaussian, median.")


def postprocess_binary(binary_mask: np.ndarray, morph_ksize: int = MORPH_KERNEL_SIZE) -> np.ndarray:
    """
    Làm sạch nhiễu hình thái học nhẹ trên ảnh nhị phân (0 hoặc 255)
    trước khi trích xuất đường bao (contour).
    """
    k = validate_odd_kernel(morph_ksize, "morph_ksize")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return np.where(cleaned > 0, 255, 0).astype(np.uint8)


# ==============================================================================
# NGƯỠNG CỤC BỘ
# ==============================================================================

def local_mean_threshold(
    gray: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    c: float = DEFAULT_C,
    invert: bool = True,
) -> np.ndarray:
    """
    Ngưỡng thích nghi cục bộ theo trung bình cửa sổ trượt (Local Mean):
    T(x, y) = mean(window block_size x block_size) - c
    Sử dụng cv2.boxFilter (không lặp từng pixel).
    """
    b = validate_odd_kernel(block_size, "block_size")
    gray_f32 = gray.astype(np.float32)
    local_mean = cv2.boxFilter(
        gray_f32,
        ddepth=cv2.CV_32F,
        ksize=(b, b),
        normalize=True,
        borderType=cv2.BORDER_REFLECT_101,
    )
    thresh_map = local_mean - float(c)

    if invert:
        fg = gray_f32 < thresh_map
    else:
        fg = gray_f32 > thresh_map

    return np.where(fg, 255, 0).astype(np.uint8)


def local_gaussian_threshold(
    gray: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    c: float = DEFAULT_C,
    invert: bool = True,
) -> np.ndarray:
    """
    Ngưỡng thích nghi cục bộ có trọng số Gaussian (Local Gaussian):
    T(x, y) = weighted_mean_gaussian(window block_size x block_size) - c
    Sử dụng cv2.GaussianBlur (không lặp từng pixel).
    """
    b = validate_odd_kernel(block_size, "block_size")
    gray_f32 = gray.astype(np.float32)
    local_gauss = cv2.GaussianBlur(
        gray_f32,
        ksize=(b, b),
        sigmaX=0,
        borderType=cv2.BORDER_REFLECT_101,
    )
    thresh_map = local_gauss - float(c)

    if invert:
        fg = gray_f32 < thresh_map
    else:
        fg = gray_f32 > thresh_map

    return np.where(fg, 255, 0).astype(np.uint8)


def sauvola_threshold(
    gray: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    k: float = 0.2,
    r_dynamic: float = 128.0,
    invert: bool = True,
) -> np.ndarray:
    """
    Ngưỡng thích nghi cục bộ Sauvola (tùy chọn bổ sung):
    T(x, y) = m(x, y) * [1 + k * (s(x, y) / R - 1)]
    Tính nhanh bằng cv2.boxFilter trên ảnh gốc và ảnh bình phương.
    """
    b = validate_odd_kernel(block_size, "block_size")
    gray_f32 = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f32, cv2.CV_32F, (b, b), normalize=True, borderType=cv2.BORDER_REFLECT_101)
    sq_mean = cv2.boxFilter(
        gray_f32 * gray_f32, cv2.CV_32F, (b, b), normalize=True, borderType=cv2.BORDER_REFLECT_101
    )
    variance = np.maximum(sq_mean - mean * mean, 0.0)
    std = np.sqrt(variance)

    thresh_map = mean * (1.0 + float(k) * ((std / float(r_dynamic)) - 1.0))
    fg = (gray_f32 < thresh_map) if invert else (gray_f32 > thresh_map)
    return np.where(fg, 255, 0).astype(np.uint8)


def verify_custom_adaptive_threshold(
    sample_gray: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    c: float = DEFAULT_C,
) -> None:
    """
    Kiểm chứng bản tự cài đặt Local Mean và Local Gaussian bằng cách so sánh
    với cv2.adaptiveThreshold (ADAPTIVE_THRESH_MEAN_C và ADAPTIVE_THRESH_GAUSSIAN_C).
    """
    b = validate_odd_kernel(block_size, "block_size")

    custom_mean = local_mean_threshold(sample_gray, block_size=b, c=c, invert=True)
    cv_mean = cv2.adaptiveThreshold(
        sample_gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=b,
        C=c,
    )
    mean_match_ratio = float(np.mean(custom_mean == cv_mean))

    custom_gauss = local_gaussian_threshold(sample_gray, block_size=b, c=c, invert=True)
    cv_gauss = cv2.adaptiveThreshold(
        sample_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=b,
        C=c,
    )
    gauss_match_ratio = float(np.mean(custom_gauss == cv_gauss))

    print("=== KIỂM CHỨNG NGƯỠNG CỤC BỘ TỰ CÀI ĐẶT VS cv2.adaptiveThreshold ===")
    print(f"  - Tỉ lệ pixel trùng nhau (Local Mean vs ADAPTIVE_THRESH_MEAN_C)    : {mean_match_ratio * 100:.2f}%")
    print(f"  - Tỉ lệ pixel trùng nhau (Local Gaussian vs ADAPTIVE_THRESH_GAUSSIAN_C): {gauss_match_ratio * 100:.2f}%")
    print("======================================================================\n")


# ==============================================================================
# OTSU
# ==============================================================================

def otsu_threshold(gray: np.ndarray, invert: bool = True) -> tuple[np.ndarray, float]:
    """
    Phân đoạn ngưỡng toàn cục Otsu bằng cv2.threshold với THRESH_OTSU.
    Trả về (binary_mask, otsu_thresh_value).
    """
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    otsu_val, binary = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)
    return np.where(binary > 0, 255, 0).astype(np.uint8), float(otsu_val)


# ==============================================================================
# ĐƯỜNG BAO
# ==============================================================================

def extract_contours(binary_mask: np.ndarray) -> list[np.ndarray]:
    """Trích xuất danh sách các contour ngoài cùng từ ảnh nhị phân (0/255)."""
    mask_u8 = np.where(binary_mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def contours_to_edge_points(contours: list[np.ndarray]) -> np.ndarray:
    """Chuyển danh sách contour thành mảng điểm (N, 2) tọa độ (x, y) để tính khoảng cách."""
    pts_list: list[np.ndarray] = []
    for cnt in contours:
        if cnt is not None and len(cnt) > 0:
            pts_list.append(cnt.reshape(-1, 2).astype(np.float64))
    if not pts_list:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack(pts_list)


def compute_boundary_f1(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance: float = BOUNDARY_TOLERANCE,
) -> float:
    """
    Tính Boundary F1 giữa đường bao của pred_mask và gt_mask với dung sai `tolerance` (pixel)
    bằng cKDTree để tiết kiệm bộ nhớ khi số lượng điểm đường bao lớn.
    """
    pred_contours = extract_contours(pred_mask)
    gt_contours = extract_contours(gt_mask.astype(np.uint8) * 255)

    pred_pts = contours_to_edge_points(pred_contours)
    gt_pts = contours_to_edge_points(gt_contours)

    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return 1.0
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return 0.0

    gt_tree = cKDTree(gt_pts)
    pred_tree = cKDTree(pred_pts)

    min_dist_p_to_g, _ = gt_tree.query(pred_pts, k=1, workers=-1)
    min_dist_g_to_p, _ = pred_tree.query(gt_pts, k=1, workers=-1)

    precision_b = float(np.mean(np.asarray(min_dist_p_to_g) <= tolerance))
    recall_b = float(np.mean(np.asarray(min_dist_g_to_p) <= tolerance))

    if (precision_b + recall_b) == 0.0:
        return 0.0
    return 2.0 * precision_b * recall_b / (precision_b + recall_b)


def compute_hausdorff_distance(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Tính khoảng cách Hausdorff đối xứng giữa tập điểm đường bao dự đoán và ground truth."""
    pred_pts = contours_to_edge_points(extract_contours(pred_mask))
    gt_pts = contours_to_edge_points(extract_contours(gt_mask.astype(np.uint8) * 255))

    if len(pred_pts) == 0 and len(gt_pts) == 0:
        return 0.0
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return float("inf")

    d1 = float(directed_hausdorff(pred_pts, gt_pts)[0])
    d2 = float(directed_hausdorff(gt_pts, pred_pts)[0])
    return max(d1, d2)


def evaluate_contours(
    cleaned_mask: np.ndarray,
    gt_mask: np.ndarray | None = None,
    min_area: float = MIN_CONTOUR_AREA,
) -> dict[str, Any]:
    """
    Đánh giá nhóm tiêu chí ĐƯỜNG BAO trên ảnh nhị phân đã lọc nhiễu hình thái học.
    """
    contours = extract_contours(cleaned_mask)
    num_contours = len(contours)

    areas = [float(cv2.contourArea(c)) for c in contours]
    perimeters = [float(cv2.arcLength(c, closed=True)) for c in contours]

    total_area = float(sum(areas))
    total_perimeter = float(sum(perimeters))
    max_area = float(max(areas)) if areas else 0.0
    noise_count = int(sum(1 for a in areas if a < min_area))
    noise_ratio = float(noise_count / num_contours) if num_contours > 0 else 0.0

    # Kết luận từng giới hạn đường bao
    noise_status = "ĐẠT" if noise_ratio <= NOISE_CONTOUR_RATIO_MAX else "KHÔNG ĐẠT"

    result: dict[str, Any] = {
        "num_contours": num_contours,
        "total_perimeter": round(total_perimeter, 2),
        "total_area": round(total_area, 2),
        "max_contour_area": round(max_area, 2),
        "noise_contours": noise_count,
        "noise_contour_ratio": round(noise_ratio, 4),
        "contour_diff_gt": "N/A",
        "boundary_f1": np.nan,
        "hausdorff_px": np.nan,
        "boundary_f1_status": "N/A",
        "hausdorff_status": "N/A",
        "noise_ratio_status": noise_status,
        "boundary_overall_status": "N/A",
    }

    if gt_mask is not None:
        gt_cleaned = postprocess_binary(gt_mask.astype(np.uint8) * 255)
        gt_contours = extract_contours(gt_cleaned)
        n_gt = len(gt_contours)
        contour_diff = abs(num_contours - n_gt)

        bf1 = compute_boundary_f1(cleaned_mask, gt_cleaned, tolerance=BOUNDARY_TOLERANCE)
        hd = compute_hausdorff_distance(cleaned_mask, gt_cleaned)

        bf1_ok = bf1 >= BOUNDARY_F1_MIN
        hd_ok = np.isfinite(hd) and (hd <= HAUSDORFF_MAX)
        noise_ok = noise_ratio <= NOISE_CONTOUR_RATIO_MAX

        result["contour_diff_gt"] = int(contour_diff)
        result["boundary_f1"] = round(bf1, 4)
        result["hausdorff_px"] = round(hd, 2) if np.isfinite(hd) else np.inf
        result["boundary_f1_status"] = "ĐẠT" if bf1_ok else "KHÔNG ĐẠT"
        result["hausdorff_status"] = "ĐẠT" if hd_ok else "KHÔNG ĐẠT"
        result["boundary_overall_status"] = "ĐẠT" if (bf1_ok and hd_ok and noise_ok) else "KHÔNG ĐẠT"
    else:
        result["boundary_overall_status"] = "N/A"

    return result


def save_contour_overlay(
    bgr_base: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None,
    out_path: Path,
) -> None:
    """
    Vẽ chồng đường bao dự đoán (màu xanh lá) và đường bao ground truth (màu đỏ, nếu có)
    lên ảnh gốc và lưu ra file.
    """
    overlay = bgr_base.copy()
    pred_contours = extract_contours(pred_mask)
    cv2.drawContours(overlay, pred_contours, -1, (0, 220, 0), thickness=2)

    if gt_mask is not None:
        gt_u8 = (gt_mask.astype(np.uint8)) * 255
        gt_contours = extract_contours(gt_u8)
        cv2.drawContours(overlay, gt_contours, -1, (0, 0, 255), thickness=2)

    cv2.imwrite(str(out_path), overlay)


# ==============================================================================
# ĐỘ CHÍNH XÁC
# ==============================================================================

def compute_accuracy_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray | None,
) -> dict[str, Any]:
    """
    Tính các chỉ số độ chính xác mức pixel khi có ground truth:
    Accuracy, Precision, Recall, F1-score, IoU (Jaccard), Dice
    và kết luận ĐẠT / KHÔNG ĐẠT theo từng ngưỡng.
    """
    if gt_mask is None:
        return {
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1_score": np.nan,
            "iou": np.nan,
            "dice": np.nan,
            "iou_status": "N/A",
            "f1_status": "N/A",
            "accuracy_status": "N/A",
            "accuracy_overall_status": "N/A",
        }

    pred_bool = pred_mask > 0
    gt_bool = gt_mask.astype(bool)

    tp = float(np.sum(pred_bool & gt_bool))
    tn = float(np.sum((~pred_bool) & (~gt_bool)))
    fp = float(np.sum(pred_bool & (~gt_bool)))
    fn = float(np.sum((~pred_bool) & gt_bool))

    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if (tp + fp) == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    union = tp + fp + fn
    iou = (tp / union) if union > 0 else (1.0 if tp == 0 and fp == 0 and fn == 0 else 0.0)
    dice = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0

    iou_ok = iou >= IOU_MIN
    f1_ok = f1 >= F1_MIN
    acc_ok = acc >= ACCURACY_MIN

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "iou_status": "ĐẠT" if iou_ok else "KHÔNG ĐẠT",
        "f1_status": "ĐẠT" if f1_ok else "KHÔNG ĐẠT",
        "accuracy_status": "ĐẠT" if acc_ok else "KHÔNG ĐẠT",
        "accuracy_overall_status": "ĐẠT" if (iou_ok and f1_ok and acc_ok) else "KHÔNG ĐẠT",
    }


def compute_foreground_ratio(binary_mask: np.ndarray) -> float:
    """Tính tỉ lệ pixel foreground (giá trị > 0) trên tổng số pixel."""
    if binary_mask.size == 0:
        return 0.0
    return float(np.mean(binary_mask > 0))


# ==============================================================================
# XUẤT BẢNG & SO SÁNH ẢNH
# ==============================================================================

def save_comparison_strip(
    filename: str,
    gray: np.ndarray,
    otsu_mask: np.ndarray,
    mean_mask: np.ndarray,
    gauss_mask: np.ndarray,
    out_path: Path,
) -> None:
    """
    Lưu ảnh so sánh cạnh nhau cho từng ảnh:
    Ảnh gốc | Histogram | Otsu | Local Mean | Local Gaussian
    """
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f"So sánh phân đoạn: {filename}", fontsize=12, fontweight="bold")

    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Ảnh gốc (Gray)")
    axes[0].axis("off")

    axes[1].hist(gray.ravel(), bins=64, range=(0, 256), color="steelblue", alpha=0.85)
    axes[1].set_title("Histogram")
    axes[1].set_xlim(0, 256)
    axes[1].set_xlabel("Mức xám")
    axes[1].set_ylabel("Số pixel")

    axes[2].imshow(otsu_mask, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Otsu")
    axes[2].axis("off")

    axes[3].imshow(mean_mask, cmap="gray", vmin=0, vmax=255)
    axes[3].set_title("Local Mean")
    axes[3].axis("off")

    axes[4].imshow(gauss_mask, cmap="gray", vmin=0, vmax=255)
    axes[4].set_title("Local Gaussian")
    axes[4].axis("off")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary_and_ranking_tables(detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Xây dựng:
    1. metrics_tong_hop.csv: trung bình các chỉ số theo từng phương pháp trên toàn bộ ảnh.
    2. xep_hang.csv: xếp hạng phương pháp theo từng ảnh (theo F1 nếu có GT,
       nếu không có GT thì theo số contour nhiễu thấp nhất).
    """
    if detail_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    # --- 1. Bảng tổng hợp theo phương pháp ---
    numeric_cols = [
        "time_ms",
        "foreground_ratio",
        "num_contours",
        "noise_contours",
        "noise_contour_ratio",
        "boundary_f1",
        "hausdorff_px",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "iou",
        "dice",
    ]
    available_num = [c for c in numeric_cols if c in detail_df.columns]
    summary_df = (
        detail_df.groupby("method", as_index=False)[available_num]
        .mean(numeric_only=True)
        .round(4)
    )
    summary_df["method_label"] = summary_df["method"].map(lambda m: METHOD_LABELS.get(m, m))
    cols_order = ["method", "method_label"] + [c for c in summary_df.columns if c not in ("method", "method_label")]
    summary_df = summary_df[cols_order]

    # --- 2. Xếp hạng phương pháp theo từng ảnh ---
    ranking_rows: list[dict[str, Any]] = []
    for image_name, grp in detail_df.groupby("image", sort=False):
        has_gt = grp["has_gt"].any() if "has_gt" in grp.columns else False

        if has_gt and grp["f1_score"].notna().any():
            # Xếp hạng theo F1-score giảm dần, sau đó IoU giảm dần, cuối cùng thời gian tăng dần
            ranked = grp.sort_values(
                by=["f1_score", "iou", "time_ms"],
                ascending=[False, False, True],
                na_position="last",
            ).reset_index(drop=True)
            criterion = "F1-score (có Ground Truth)"
        else:
            # Không có GT: xếp hạng theo số contour nhiễu thấp nhất, sau đó tỉ lệ nhiễu thấp nhất
            ranked = grp.sort_values(
                by=["noise_contours", "noise_contour_ratio", "time_ms"],
                ascending=[True, True, True],
                na_position="last",
            ).reset_index(drop=True)
            criterion = "Số contour nhiễu thấp nhất (không có GT)"

        for rank_idx, row in ranked.iterrows():
            ranking_rows.append(
                {
                    "image": image_name,
                    "rank": int(rank_idx) + 1,
                    "method": row["method"],
                    "method_label": row["method_label"],
                    "filter": row["filter"],
                    "criterion": criterion,
                    "f1_score": row["f1_score"] if pd.notna(row["f1_score"]) else "N/A",
                    "iou": row["iou"] if pd.notna(row["iou"]) else "N/A",
                    "boundary_f1": row["boundary_f1"] if pd.notna(row["boundary_f1"]) else "N/A",
                    "noise_contours": int(row["noise_contours"]),
                    "time_ms": row["time_ms"],
                }
            )

    ranking_df = pd.DataFrame(ranking_rows)
    return summary_df, ranking_df


def export_tables_and_console(
    detail_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
) -> None:
    """Lưu CSV và Excel (metrics.xlsx) vào output/tables/ và in bảng tổng hợp ra console."""
    detail_csv = TABLES_DIR / "metrics_chi_tiet.csv"
    summary_csv = TABLES_DIR / "metrics_tong_hop.csv"
    ranking_csv = TABLES_DIR / "xep_hang.csv"
    excel_path = TABLES_DIR / "metrics.xlsx"

    detail_df.to_csv(detail_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    ranking_df.to_csv(ranking_csv, index=False, encoding="utf-8-sig")

    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            detail_df.to_excel(writer, sheet_name="metrics_chi_tiet", index=False)
            summary_df.to_excel(writer, sheet_name="metrics_tong_hop", index=False)
            ranking_df.to_excel(writer, sheet_name="xep_hang", index=False)
        print(f"[OK] Đã xuất file Excel: {excel_path}")
    except Exception as exc:
        print(f"[Cảnh báo] Không ghi được file Excel ({exc}). Các file CSV đã được lưu đầy đủ.")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("\n================ BẢNG TỔNG HỢP THEO PHƯƠNG PHÁP ================")
    if not summary_df.empty:
        print(summary_df.to_string(index=False))
    else:
        print("Không có dữ liệu tổng hợp.")

    print("\n================ TOP 1 XẾP HẠNG THEO TỪNG ẢNH ================")
    if not ranking_df.empty:
        top1_df = ranking_df[ranking_df["rank"] == 1]
        print(top1_df.to_string(index=False))
    else:
        print("Không có dữ liệu xếp hạng.")
    print("=================================================================\n")


# ==============================================================================
# VẼ BIỂU ĐỒ
# ==============================================================================

def plot_comparison_charts(detail_df: pd.DataFrame) -> None:
    """
    Vẽ 3 biểu đồ lưu vào output/charts/:
    1. Biểu đồ cột nhóm so sánh F1 và IoU của các phương pháp trên các ảnh.
    2. Heatmap (ảnh x phương pháp) cho F1 hoặc IoU (nếu không có GT thì vẽ heatmap tỉ lệ foreground / số contour nhiễu).
    3. Biểu đồ so sánh thời gian xử lý (ms).
    """
    if detail_df.empty:
        return

    # Trung bình theo (image, method) qua các kiểu lọc để so sánh trực quan
    agg_df = (
        detail_df.groupby(["image", "method_label"], as_index=False, sort=False)[
            ["f1_score", "iou", "time_ms", "noise_contours", "foreground_ratio"]
        ]
        .mean(numeric_only=True)
    )

    images = list(dict.fromkeys(agg_df["image"].tolist()))
    methods = [METHOD_LABELS[m] for m in METHODS]

    # --- 1. Biểu đồ cột nhóm F1 và IoU ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(images))
    width = 0.25

    for metric_col, ax, title_txt in [
        ("f1_score", axes[0], "So sánh F1-score trung bình theo ảnh & phương pháp"),
        ("iou", axes[1], "So sánh IoU trung bình theo ảnh & phương pháp"),
    ]:
        has_any_val = False
        for idx, m_label in enumerate(methods):
            sub = agg_df[agg_df["method_label"] == m_label].set_index("image").reindex(images)
            vals = sub[metric_col].to_numpy(dtype=float)
            if np.any(~np.isnan(vals)):
                has_any_val = True
            ax.bar(x + (idx - 1) * width, np.nan_to_num(vals, nan=0.0), width=width, label=m_label)

        ax.set_title(title_txt, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(images, rotation=20)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(metric_col.upper())
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        if not has_any_val:
            ax.text(
                0.5,
                0.5,
                "Chưa có Ground Truth (giá trị = 0 / N/A)",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color="crimson",
            )

    plt.tight_layout()
    plt.savefig(str(CHARTS_DIR / "so_sanh_f1_iou.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 2. Heatmap (ảnh x phương pháp) ---
    fig, ax = plt.subplots(figsize=(9, 6))
    if agg_df["f1_score"].notna().any():
        pivot_hm = agg_df.pivot(index="image", columns="method_label", values="f1_score").reindex(index=images, columns=methods)
        hm_title = "Heatmap F1-score trung bình (Ảnh x Phương pháp)"
        cbar_label = "F1-score"
        vmin, vmax = 0.0, 1.0
    elif agg_df["iou"].notna().any():
        pivot_hm = agg_df.pivot(index="image", columns="method_label", values="iou").reindex(index=images, columns=methods)
        hm_title = "Heatmap IoU trung bình (Ảnh x Phương pháp)"
        cbar_label = "IoU"
        vmin, vmax = 0.0, 1.0
    else:
        pivot_hm = agg_df.pivot(index="image", columns="method_label", values="noise_contours").reindex(
            index=images, columns=methods
        )
        hm_title = "Heatmap Số contour nhiễu trung bình (Ảnh x Phương pháp)"
        cbar_label = "Số contour nhiễu"
        vmin, vmax = None, None

    mat = pivot_hm.to_numpy(dtype=float)
    im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods)
    ax.set_yticks(np.arange(len(images)))
    ax.set_yticklabels(images)
    ax.set_title(hm_title, fontweight="bold")

    for r_i in range(mat.shape[0]):
        for c_j in range(mat.shape[1]):
            val = mat[r_i, c_j]
            txt = "N/A" if np.isnan(val) else (f"{val:.3f}" if vmax == 1.0 else f"{val:.1f}")
            ax.text(c_j, r_i, txt, ha="center", va="center", color="black", fontsize=9, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)
    plt.tight_layout()
    plt.savefig(str(CHARTS_DIR / "heatmap_phuong_phap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- 3. Biểu đồ so sánh thời gian xử lý (ms) ---
    fig, ax = plt.subplots(figsize=(12, 5))
    for idx, m_label in enumerate(methods):
        sub = agg_df[agg_df["method_label"] == m_label].set_index("image").reindex(images)
        vals = sub["time_ms"].to_numpy(dtype=float)
        ax.bar(x + (idx - 1) * width, np.nan_to_num(vals, nan=0.0), width=width, label=m_label)

    ax.set_title("So sánh thời gian xử lý trung bình (ms)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(images, rotation=20)
    ax.set_ylabel("Thời gian (ms)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(str(CHARTS_DIR / "so_sanh_thoi_gian.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_parameter_sweep(loaded_items: dict[str, dict[str, Any]]) -> None:
    """
    Khảo sát ảnh hưởng của block_size (11, 21, 31, 51, 101) và C (2, 5, 10)
    lên F1/IoU (nếu có GT) hoặc số contour nhiễu (nếu không có GT) trên anh1, anh4, anh5.
    Lưu bảng output/tables/khao_sat_tham_so.csv và vẽ heatmap vào output/charts/.
    """
    rows: list[dict[str, Any]] = []

    for fname in SWEEP_IMAGES:
        item = loaded_items.get(fname)
        if item is None:
            print(f"[Khảo sát tham số] Bỏ qua {fname} do chưa có ảnh hợp lệ.")
            continue

        gray: np.ndarray = item["gray"]
        gt_mask: np.ndarray | None = item["gt_mask"]
        invert: bool = bool(item["cfg"]["invert_binary"])
        filtered_gray = preprocess_image(gray, "gaussian", DEFAULT_FILTER_KERNEL)

        for b_size in SWEEP_BLOCK_SIZES:
            b_odd = validate_odd_kernel(b_size, "sweep block_size")
            for c_val in SWEEP_C_VALUES:
                raw_mask = local_gaussian_threshold(filtered_gray, block_size=b_odd, c=c_val, invert=invert)
                cleaned_mask = postprocess_binary(raw_mask, MORPH_KERNEL_SIZE)
                contour_res = evaluate_contours(cleaned_mask, gt_mask=gt_mask, min_area=MIN_CONTOUR_AREA)
                acc_res = compute_accuracy_metrics(cleaned_mask, gt_mask=gt_mask)

                rows.append(
                    {
                        "image": fname,
                        "block_size": b_odd,
                        "C": float(c_val),
                        "has_gt": gt_mask is not None,
                        "f1_score": acc_res["f1_score"],
                        "iou": acc_res["iou"],
                        "noise_contours": contour_res["noise_contours"],
                    }
                )

    sweep_df = pd.DataFrame(rows)
    sweep_csv = TABLES_DIR / "khao_sat_tham_so.csv"
    sweep_df.to_csv(sweep_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Đã lưu bảng khảo sát tham số: {sweep_csv}")

    if sweep_df.empty:
        return

    # Vẽ heatmap cho từng ảnh khảo sát (block_size x C)
    valid_imgs = [img for img in SWEEP_IMAGES if img in set(sweep_df["image"])]
    if not valid_imgs:
        return

    fig, axes = plt.subplots(1, len(valid_imgs), figsize=(5.5 * len(valid_imgs), 4.8), squeeze=False)
    for idx, fname in enumerate(valid_imgs):
        ax = axes[0, idx]
        sub = sweep_df[sweep_df["image"] == fname]

        if sub["has_gt"].any() and sub["f1_score"].notna().any():
            piv = sub.pivot(index="block_size", columns="C", values="f1_score").reindex(
                index=SWEEP_BLOCK_SIZES, columns=SWEEP_C_VALUES
            )
            metric_name = "F1-score"
            vmin, vmax = 0.0, 1.0
        else:
            piv = sub.pivot(index="block_size", columns="C", values="noise_contours").reindex(
                index=SWEEP_BLOCK_SIZES, columns=SWEEP_C_VALUES
            )
            metric_name = "Số contour nhiễu"
            vmin, vmax = None, None

        mat = piv.to_numpy(dtype=float)
        im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(SWEEP_C_VALUES)))
        ax.set_xticklabels([str(c) for c in SWEEP_C_VALUES])
        ax.set_yticks(np.arange(len(SWEEP_BLOCK_SIZES)))
        ax.set_yticklabels([str(b) for b in SWEEP_BLOCK_SIZES])
        ax.set_xlabel("Giá trị C")
        ax.set_ylabel("block_size")
        ax.set_title(f"{fname} ({metric_name})", fontweight="bold")

        for r_i in range(mat.shape[0]):
            for c_j in range(mat.shape[1]):
                val = mat[r_i, c_j]
                txt = "N/A" if np.isnan(val) else (f"{val:.3f}" if vmax == 1.0 else f"{int(round(val))}")
                ax.text(c_j, r_i, txt, ha="center", va="center", color="white", fontsize=8, fontweight="bold")

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(str(CHARTS_DIR / "khao_sat_tham_so_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    """Hàm điều phối chính toàn bộ quy trình phân đoạn, đánh giá và xuất kết quả."""
    ensure_directories()

    block_size = validate_odd_kernel(DEFAULT_BLOCK_SIZE, "DEFAULT_BLOCK_SIZE")
    filter_ksize = validate_odd_kernel(DEFAULT_FILTER_KERNEL, "DEFAULT_FILTER_KERNEL")

    loaded_items: dict[str, dict[str, Any]] = {}
    first_valid_gray: np.ndarray | None = None

    # Bước 1: Đọc tập dữ liệu ảnh và ground truth (an toàn khi thiếu file)
    for cfg in DATASET_CONFIG:
        fname = cfg["filename"]
        bgr, gray, status_msg = load_grayscale_image(fname)
        if bgr is None or gray is None:
            print(f"[Bỏ qua] {fname}: {status_msg}")
            continue

        if first_valid_gray is None:
            first_valid_gray = gray.copy()

        gt_mask = load_ground_truth(fname, gray.shape)
        loaded_items[fname] = {
            "cfg": cfg,
            "bgr": bgr,
            "gray": gray,
            "gt_mask": gt_mask,
        }

    if not loaded_items:
        print("[Thông báo] Không tìm thấy ảnh hợp lệ nào trong 7 ảnh cấu hình.")
        print("Hãy đặt anh1.jpg .. anh7.jpg cùng thư mục main.py hoặc vào thư mục images/, rồi chạy lại.")
        return

    # Bước 2: Kiểm chứng bản tự cài đặt Local Mean & Local Gaussian với cv2.adaptiveThreshold
    assert first_valid_gray is not None
    verify_custom_adaptive_threshold(first_valid_gray, block_size=block_size, c=DEFAULT_C)

    # Bước 3: Chạy toàn bộ tổ hợp (3 phương pháp x 3 kiểu lọc) trên từng ảnh hợp lệ
    detail_rows: list[dict[str, Any]] = []

    for fname, item in loaded_items.items():
        cfg = item["cfg"]
        bgr: np.ndarray = item["bgr"]
        gray: np.ndarray = item["gray"]
        gt_mask: np.ndarray | None = item["gt_mask"]
        invert: bool = bool(cfg["invert_binary"])
        stem = Path(fname).stem

        # Tiền xử lý theo 3 chế độ lọc
        filtered_map: dict[str, np.ndarray] = {
            flt: preprocess_image(gray, flt, filter_ksize) for flt in FILTERS
        }

        # Lưu kết quả phân đoạn cho từng tổ hợp (method, filter)
        seg_masks: dict[tuple[str, str], np.ndarray] = {}

        for flt in FILTERS:
            src_gray = filtered_map[flt]

            for method in METHODS:
                t0 = time.perf_counter()

                if method == "otsu":
                    raw_mask, _ = otsu_threshold(src_gray, invert=invert)
                elif method == "localmean":
                    raw_mask = local_mean_threshold(src_gray, block_size=block_size, c=DEFAULT_C, invert=invert)
                elif method == "localgauss":
                    raw_mask = local_gaussian_threshold(src_gray, block_size=block_size, c=DEFAULT_C, invert=invert)
                else:
                    continue

                cleaned_mask = postprocess_binary(raw_mask, MORPH_KERNEL_SIZE)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                seg_masks[(method, flt)] = cleaned_mask

                # Lưu ảnh nhị phân theo quy ước {tenanh}_{phuongphap}_{loc}.png
                seg_filename = f"{stem}_{method}_{flt}.png"
                cv2.imwrite(str(SEG_DIR / seg_filename), cleaned_mask)

                # Lưu ảnh vẽ chồng đường bao
                contour_filename = f"{stem}_{method}_{flt}_contours.png"
                save_contour_overlay(bgr, cleaned_mask, gt_mask, CONTOUR_DIR / contour_filename)

                # Tính các chỉ số đánh giá
                fg_ratio = compute_foreground_ratio(cleaned_mask)
                c_metrics = evaluate_contours(cleaned_mask, gt_mask=gt_mask, min_area=MIN_CONTOUR_AREA)
                a_metrics = compute_accuracy_metrics(cleaned_mask, gt_mask=gt_mask)

                row: dict[str, Any] = {
                    "image": fname,
                    "description": cfg["description"],
                    "suggested_filter": cfg["suggested_filter"],
                    "has_gt": gt_mask is not None,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "filter": flt,
                    "block_size": block_size if method != "otsu" else np.nan,
                    "C": DEFAULT_C if method != "otsu" else np.nan,
                    "filter_kernel": filter_ksize if flt != "none" else 1,
                    "time_ms": round(elapsed_ms, 3),
                    "foreground_ratio": round(fg_ratio, 4),
                }
                row.update(c_metrics)
                row.update(a_metrics)
                detail_rows.append(row)

        # Lưu ảnh so sánh cạnh nhau: Ảnh gốc | Histogram | Otsu | Local Mean | Local Gaussian
        # Ưu tiên dùng bộ lọc gợi ý của ảnh để hiển thị trực quan nhất
        vis_filter = str(cfg.get("suggested_filter", "gaussian"))
        if vis_filter not in filtered_map:
            vis_filter = "gaussian"

        comp_path = COMP_DIR / f"{stem}_comparison.png"
        save_comparison_strip(
            filename=fname,
            gray=gray,
            otsu_mask=seg_masks[("otsu", vis_filter)],
            mean_mask=seg_masks[("localmean", vis_filter)],
            gauss_mask=seg_masks[("localgauss", vis_filter)],
            out_path=comp_path,
        )

    # Bước 4: Tạo bảng tổng hợp, xếp hạng và xuất file
    detail_df = pd.DataFrame(detail_rows)
    summary_df, ranking_df = build_summary_and_ranking_tables(detail_df)
    export_tables_and_console(detail_df, summary_df, ranking_df)

    # Bước 5: Vẽ biểu đồ so sánh và chạy khảo sát tham số
    plot_comparison_charts(detail_df)
    run_parameter_sweep(loaded_items)

    print(f"[Hoàn tất] Toàn bộ kết quả đã lưu tại: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()