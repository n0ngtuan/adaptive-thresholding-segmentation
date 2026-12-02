from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
BASE_DIR: Path = Path(__file__).resolve().parent
IMAGES_DIR: Path = BASE_DIR / "images"
GT_DIR: Path = BASE_DIR / "ground_truth"
FILENAMES: list[str] = [
    "anh1.jpg",
    "anh2.jpg",
    "anh3.jpg",
    "anh4.jpg",
    "anh5.jpg",
    "anh6.jpg",
    "anh7.jpg",
]
def find_image_file(filename: str) -> Path | None:
    """Tìm file ảnh gốc trong images/ hoặc cùng thư mục với file code hiện tại."""
    for candidate in (IMAGES_DIR / filename, BASE_DIR / filename):
        if candidate.exists() and candidate.is_file():
            return candidate
    return None
def read_gray_safe(path: Path) -> np.ndarray | None:
    """Đọc ảnh xám (0..255) an toàn với đường dẫn có dấu tiếng Việt trên Windows."""
    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    if raw_bytes.size == 0:
        return None
    img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.ndim == 2:
        return img.astype(np.uint8)
    if img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
def make_binary_gt_mask(gray: np.ndarray, block_size: int = 31, c_value: float = 7.0) -> np.ndarray:
    """
    Sinh mặt nạ nhị phân (0 và 255) cho ảnh chiếu sáng không đồng đều:
    lọc median giảm nhiễu -> ngưỡng thích nghi Gaussian -> làm sạch nhiễu nhỏ.
    """
    filtered = cv2.medianBlur(gray, 5)
    b = block_size if block_size % 2 == 1 else block_size + 1

    local_bg = cv2.GaussianBlur(filtered.astype(np.float32), (b, b), sigmaX=0)
    fg_mask = filtered.astype(np.float32) < (local_bg - float(c_value))
    binary = np.where(fg_mask, 255, 0).astype(np.uint8)

    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, morph_kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, morph_kernel, iterations=1)
    return binary
def save_png_safe(path: Path, mask_u8: np.ndarray) -> bool:
    """Lưu ảnh nhị phân ra file PNG an toàn với đường dẫn Unicode trên Windows."""
    ok, encoded = cv2.imencode(".png", mask_u8)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True
def main() -> None:
    """Chạy tạo thư mục ground_truth/ và xuất các file anh1_gt.png .. anh7_gt.png."""
    GT_DIR.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    for fname in FILENAMES:
        img_path = find_image_file(fname)
        if img_path is None:
            print(f"[Bỏ qua] Không tìm thấy {fname}")
            continue
        gray = read_gray_safe(img_path)
        if gray is None:
            print(f"[Cảnh báo] Không đọc được ảnh {img_path}")
            continue
        mask = make_binary_gt_mask(gray, block_size=31, c_value=7.0)
        out_path = GT_DIR / f"{Path(fname).stem}_gt.png"
        if save_png_safe(out_path, mask):
            saved_count += 1
            print(f"[OK] Đã tạo {out_path.relative_to(BASE_DIR)}")
        else:
            print(f"[Lỗi] Không lưu được {out_path}")
    print(f"\nHoàn tất: đã tạo {saved_count} file mặt nạ trong thư mục '{GT_DIR.name}/'.")
if __name__ == "__main__":
    main()