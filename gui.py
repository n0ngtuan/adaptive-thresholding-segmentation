from __future__ import annotations

import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk


# ==============================================================================
# CẤU HÌNH GIAO DIỆN & ĐƯỜNG DẪN (DỄ CHỈNH SỬA)
# ==============================================================================

WINDOW_SIZE: str = "1280x760"
APP_TITLE: str = "Phân đoạn ảnh bằng Adaptive Thresholding"
FONT_FAMILY: str = "Segoe UI"

BASE_DIR: Path = Path(__file__).resolve().parent
MAIN_SCRIPT: Path = BASE_DIR / "main.py"
IMAGES_DIR: Path = BASE_DIR / "images"
GT_DIR: Path = BASE_DIR / "ground_truth"
OUTPUT_DIR: Path = BASE_DIR / "output"

SEG_DIR: Path = OUTPUT_DIR / "segmented"
CONTOUR_DIR: Path = OUTPUT_DIR / "contours"
COMP_DIR: Path = OUTPUT_DIR / "comparison"
TABLES_DIR: Path = OUTPUT_DIR / "tables"
CHARTS_DIR: Path = OUTPUT_DIR / "charts"

DETAIL_CSV: Path = TABLES_DIR / "metrics_chi_tiet.csv"
SUMMARY_CSV: Path = TABLES_DIR / "metrics_tong_hop.csv"
RANKING_CSV: Path = TABLES_DIR / "xep_hang.csv"

# Ngưỡng giới hạn đồng bộ với main.py
BOUNDARY_F1_MIN: float = 0.80
HAUSDORFF_MAX: float = 10.0
NOISE_CONTOUR_RATIO_MAX: float = 0.20

IOU_MIN: float = 0.75
F1_MIN: float = 0.85
ACCURACY_MIN: float = 0.90

# Danh sách 7 ảnh và mô tả điều kiện
IMAGE_ITEMS: list[tuple[str, str]] = [
    ("anh1.jpg", "Gradient chiếu sáng lệch mạnh + vật thể đa kích thước"),
    ("anh2.jpg", "Chiếu sáng lệch + nhiễu muối tiêu (Salt & Pepper)"),
    ("anh3.jpg", "Chiếu sáng lệch + nhiễu Gauss"),
    ("anh4.jpg", "Bóng đổ cục bộ / vầng sáng lệch tâm (Vignetting / Spotlight)"),
    ("anh5.jpg", "Giấy trắng có chữ đen, một nửa trang bị bóng đèn chói sáng"),
    ("anh6.jpg", "Đồng xu trên mặt bàn, ánh sáng xiên"),
    ("anh7.jpg", "Bàn vẽ kỹ thuật"),
]

VIEW_MODES: list[tuple[str, str]] = [
    ("original", "Ảnh gốc"),
    ("otsu", "Ngưỡng Otsu"),
    ("localmean", "Ngưỡng cục bộ - Mean"),
    ("localgauss", "Ngưỡng cục bộ - Gaussian"),
    ("compare_all", "So sánh tất cả"),
]

FILTER_MODES: list[tuple[str, str]] = [
    ("none", "Không lọc"),
    ("gaussian", "Gaussian"),
    ("median", "Median"),
]

METHOD_DISPLAY_NAMES: dict[str, str] = {
    "original": "Ảnh gốc",
    "otsu": "Otsu",
    "localmean": "Local Mean",
    "localgauss": "Local Gaussian",
    "compare_all": "So sánh tất cả (Gốc / Otsu / Mean / Gaussian)",
}

FILTER_DISPLAY_NAMES: dict[str, str] = {
    "none": "Không lọc",
    "gaussian": "Gaussian",
    "median": "Median",
}

# Bảng màu giao diện & trạng thái
COLOR_BG_MAIN: str = "#F4F6F9"
COLOR_BG_PANEL: str = "#FFFFFF"
COLOR_HEADER_BG: str = "#1E293B"
COLOR_HEADER_FG: str = "#FFFFFF"
COLOR_STATUS_BG: str = "#E2E8F0"
COLOR_STATUS_FG: str = "#0F172A"
COLOR_CANVAS_BG: str = "#0F172A"

TAG_STYLE_MAP: dict[str, tuple[str, str]] = {
    "ĐẠT": ("#DCFCE7", "#166534"),
    "KHÔNG ĐẠT": ("#FEE2E2", "#991B1B"),
    "N/A": ("#E5E7EB", "#4B5563"),
}


# ==============================================================================
# HÀM HỖ TRỢ ĐỌC DỮ LIỆU & XỬ LÝ ẢNH AN TOÀN UNICODE
# ==============================================================================

def read_image_bgr_unicode(path: Path) -> np.ndarray | None:
    """Đọc ảnh BGR bằng np.fromfile + cv2.imdecode để an toàn đường dẫn Unicode trên Windows."""
    if not path.exists() or not path.is_file():
        return None
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return None
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3 and img.shape[2] == 3:
            return img
        return None
    except Exception:
        return None


def read_pil_rgb_unicode(path: Path) -> Image.Image | None:
    """Đọc ảnh bằng Pillow và chuyển sang chế độ RGB."""
    if not path.exists() or not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception:
        return None


def find_original_image_path(filename: str) -> Path | None:
    """Tìm ảnh gốc trong images/ hoặc cùng thư mục với gui.py."""
    p_images = IMAGES_DIR / filename
    if p_images.exists():
        return p_images
    p_root = BASE_DIR / filename
    if p_root.exists():
        return p_root
    return None


def find_gt_image_path(filename: str) -> Path | None:
    """Tìm ảnh ground truth tương ứng trong ground_truth/{stem}_gt.png."""
    stem = Path(filename).stem
    p_gt = GT_DIR / f"{stem}_gt.png"
    return p_gt if p_gt.exists() else None


def draw_contours_on_bgr(bgr_img: np.ndarray, binary_mask: np.ndarray, color_bgr: tuple[int, int, int] = (0, 220, 0)) -> np.ndarray:
    """Vẽ contour từ mặt nạ nhị phân lên ảnh BGR."""
    out = bgr_img.copy()
    mask_u8 = np.where(binary_mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color_bgr, thickness=2)
    return out


def format_metric_value(val: Any, decimals: int = 4) -> str:
    """Định dạng giá trị chỉ số an toàn, trả về 'N/A' nếu thiếu hoặc NaN."""
    if val is None:
        return "N/A"
    if isinstance(val, str):
        stripped = val.strip()
        return stripped if stripped else "N/A"
    try:
        fval = float(val)
        if np.isnan(fval) or np.isinf(fval):
            return "N/A"
        if decimals == 0:
            return str(int(round(fval)))
        return f"{fval:.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def normalize_status(val: Any) -> str:
    """Chuẩn hóa chuỗi trạng thái về 'ĐẠT', 'KHÔNG ĐẠT', hoặc 'N/A'."""
    if val is None:
        return "N/A"
    s = str(val).strip()
    if s in ("ĐẠT", "KHÔNG ĐẠT", "N/A"):
        return s
    if s.lower() in ("nan", "none", ""):
        return "N/A"
    return s


# ==============================================================================
# LỚP ỨNG DỤNG GIAO DIỆN CHÍNH
# ==============================================================================

class App(tk.Tk):
    """Ứng dụng giao diện đồ họa xem kết quả phân đoạn ảnh và đánh giá chỉ số."""

    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry(WINDOW_SIZE)
        self.minsize(1024, 640)
        self.configure(bg=COLOR_BG_MAIN)

        # Trạng thái hiện tại
        self.current_image: str = IMAGE_ITEMS[0][0]
        self.current_view: str = "original"
        self.current_filter: str = "none"
        self.show_contours: bool = False
        self.is_running_main: bool = False

        # Dữ liệu bảng đọc từ CSV
        self.detail_df: pd.DataFrame = pd.DataFrame()
        self.summary_df: pd.DataFrame = pd.DataFrame()
        self.ranking_df: pd.DataFrame = pd.DataFrame()

        # Giữ tham chiếu PhotoImage tránh garbage collection
        self._photo_refs: list[ImageTk.PhotoImage] = []
        self._current_rendered_pil: Image.Image | None = None
        self._resize_after_id: str | None = None

        self._setup_styles()
        self._build_layout()
        self._bind_events()

        self.load_tables_data(show_missing_prompt=True)
        self.refresh_display()

    def _setup_styles(self) -> None:
        """Thiết lập ttk.Style gọn gàng, rõ ràng."""
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Panel.TFrame", background=COLOR_BG_PANEL)
        style.configure("Main.TFrame", background=COLOR_BG_MAIN)
        style.configure(
            "Section.TLabelframe",
            background=COLOR_BG_PANEL,
            foreground="#0F172A",
            font=(FONT_FAMILY, 9, "bold"),
            padding=(8, 6),
        )
        style.configure(
            "Section.TLabelframe.Label",
            background=COLOR_BG_PANEL,
            foreground="#0F172A",
            font=(FONT_FAMILY, 9, "bold"),
        )
        style.configure(
            "TButton",
            font=(FONT_FAMILY, 9),
            padding=(8, 5),
        )
        style.configure(
            "ActiveView.TButton",
            font=(FONT_FAMILY, 9, "bold"),
            background="#2563EB",
            foreground="#FFFFFF",
            padding=(8, 5),
        )
        style.map(
            "ActiveView.TButton",
            background=[("active", "#1D4ED8")],
            foreground=[("active", "#FFFFFF")],
        )
        style.configure(
            "TRadiobutton",
            background=COLOR_BG_PANEL,
            foreground="#1E293B",
            font=(FONT_FAMILY, 9),
            padding=(4, 2),
        )
        style.configure(
            "Treeview",
            font=(FONT_FAMILY, 9),
            rowheight=24,
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground="#0F172A",
        )
        style.configure(
            "Treeview.Heading",
            font=(FONT_FAMILY, 9, "bold"),
            background="#E2E8F0",
            foreground="#0F172A",
        )

    def _build_layout(self) -> None:
        """Xây dựng bố cục 4 vùng chính: tiêu đề trên cùng, trái, phải + dưới, thanh trạng thái."""
        # 1. Thanh tiêu đề trên cùng
        header_frame = tk.Frame(self, bg=COLOR_HEADER_BG, height=44)
        header_frame.pack(side=tk.TOP, fill=tk.X)
        header_frame.pack_propagate(False)

        tk.Label(
            header_frame,
            text=APP_TITLE,
            bg=COLOR_HEADER_BG,
            fg=COLOR_HEADER_FG,
            font=(FONT_FAMILY, 13, "bold"),
            padx=14,
        ).pack(side=tk.LEFT, pady=8)

        # Nhóm nút thao tác nhanh bên phải thanh tiêu đề
        top_actions = tk.Frame(header_frame, bg=COLOR_HEADER_BG)
        top_actions.pack(side=tk.RIGHT, padx=10)

        self.btn_save_img = ttk.Button(top_actions, text="Lưu ảnh đang xem", command=self.save_current_image)
        self.btn_save_img.pack(side=tk.LEFT, padx=4, pady=6)

        self.btn_run_main = ttk.Button(
            top_actions,
            text="Chạy lại phân tích (main.py)",
            command=self.run_main_script_async,
        )
        self.btn_run_main.pack(side=tk.LEFT, padx=4, pady=6)

        # 2. Thanh trạng thái dưới cùng
        status_frame = tk.Frame(self, bg=COLOR_STATUS_BG, height=28)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        status_frame.pack_propagate(False)

        self.status_var = tk.StringVar(value="Sẵn sàng.")
        tk.Label(
            status_frame,
            textvariable=self.status_var,
            bg=COLOR_STATUS_BG,
            fg=COLOR_STATUS_FG,
            font=(FONT_FAMILY, 9),
            anchor="w",
            padx=12,
        ).pack(fill=tk.BOTH, expand=True)

        # 3. Khung giữa: Trái (điều khiển) | Phải (hiển thị ảnh + bảng chỉ số)
        body_paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        body_paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=6, pady=6)

        left_container = ttk.Frame(body_paned, style="Panel.TFrame", width=330)
        right_container = ttk.Frame(body_paned, style="Main.TFrame")

        body_paned.add(left_container, weight=0)
        body_paned.add(right_container, weight=1)

        self._build_left_panel(left_container)
        self._build_right_panel(right_container)

    def _build_left_panel(self, parent: ttk.Frame) -> None:
        """Tạo panel điều khiển bên trái với các nhóm chức năng."""
        # Cho phép cuộn dọc nếu màn hình thấp
        canvas = tk.Canvas(parent, bg=COLOR_BG_PANEL, highlightthickness=0, width=320)
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        scroll_frame = ttk.Frame(canvas, style="Panel.TFrame")

        scroll_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        win_id = canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # --- Nhóm 1: CHỌN ẢNH ---
        grp_img = ttk.Labelframe(scroll_frame, text="1. CHỌN ẢNH", style="Section.TLabelframe")
        grp_img.pack(fill=tk.X, padx=6, pady=(6, 4))

        self.image_combo_var = tk.StringVar()
        combo_values = [f"{fname} — {desc}" for fname, desc in IMAGE_ITEMS]
        self.image_combo = ttk.Combobox(
            grp_img,
            textvariable=self.image_combo_var,
            values=combo_values,
            state="readonly",
            font=(FONT_FAMILY, 9),
        )
        self.image_combo.current(0)
        self.image_combo.pack(fill=tk.X, pady=(0, 6))
        self.image_combo.bind("<<ComboboxSelected>>", self._on_image_combo_selected)

        grid_btns = ttk.Frame(grp_img, style="Panel.TFrame")
        grid_btns.pack(fill=tk.X)
        self.image_buttons: dict[str, ttk.Button] = {}
        for idx, (fname, _) in enumerate(IMAGE_ITEMS):
            btn = ttk.Button(
                grid_btns,
                text=Path(fname).stem,
                width=7,
                command=lambda f=fname: self.select_image(f),
            )
            r, c = divmod(idx, 4)
            btn.grid(row=r, column=c, padx=2, pady=2, sticky="ew")
            grid_btns.columnconfigure(c, weight=1)
            self.image_buttons[fname] = btn

        self.img_desc_var = tk.StringVar(value=IMAGE_ITEMS[0][1])
        tk.Label(
            grp_img,
            textvariable=self.img_desc_var,
            bg=COLOR_BG_PANEL,
            fg="#475569",
            font=(FONT_FAMILY, 8, "italic"),
            wraplength=290,
            justify="left",
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 0))

        # --- Nhóm 2: XEM ẢNH ---
        grp_view = ttk.Labelframe(scroll_frame, text="2. XEM ẢNH", style="Section.TLabelframe")
        grp_view.pack(fill=tk.X, padx=6, pady=4)

        self.view_buttons: dict[str, ttk.Button] = {}
        for mode_key, mode_label in VIEW_MODES:
            btn = ttk.Button(
                grp_view,
                text=mode_label,
                command=lambda m=mode_key: self.select_view_mode(m),
            )
            btn.pack(fill=tk.X, pady=2)
            self.view_buttons[mode_key] = btn

        # --- Nhóm 3: CHẾ ĐỘ LỌC TIỀN XỬ LÝ ---
        grp_filter = ttk.Labelframe(
            scroll_frame, text="3. CHẾ ĐỘ LỌC TIỀN XỬ LÝ", style="Section.TLabelframe"
        )
        grp_filter.pack(fill=tk.X, padx=6, pady=4)

        self.filter_var = tk.StringVar(value=self.current_filter)
        for f_key, f_label in FILTER_MODES:
            rb = ttk.Radiobutton(
                grp_filter,
                text=f_label,
                value=f_key,
                variable=self.filter_var,
                command=self._on_filter_changed,
            )
            rb.pack(side=tk.LEFT, expand=True, anchor="w")

        # --- Nhóm 4: ĐƯỜNG BAO ---
        grp_contour = ttk.Labelframe(scroll_frame, text="4. ĐƯỜNG BAO", style="Section.TLabelframe")
        grp_contour.pack(fill=tk.X, padx=6, pady=4)

        self.contour_var = tk.BooleanVar(value=self.show_contours)
        self.btn_contour = ttk.Checkbutton(
            grp_contour,
            text="Hiện đường bao",
            variable=self.contour_var,
            command=self._on_contour_toggled,
        )
        self.btn_contour.pack(anchor="w")

        # --- Nhóm 5: ĐÁNH GIÁ ---
        grp_eval = ttk.Labelframe(scroll_frame, text="5. ĐÁNH GIÁ", style="Section.TLabelframe")
        grp_eval.pack(fill=tk.X, padx=6, pady=(4, 8))

        ttk.Button(
            grp_eval,
            text="Độ chính xác giới hạn đường bao",
            command=lambda: self.focus_metrics_tab(0),
        ).pack(fill=tk.X, pady=2)

        ttk.Button(
            grp_eval,
            text="Độ chính xác phân đoạn",
            command=lambda: self.focus_metrics_tab(1),
        ).pack(fill=tk.X, pady=2)

        ttk.Button(
            grp_eval,
            text="Bảng tổng hợp tất cả ảnh",
            command=self.open_summary_window,
        ).pack(fill=tk.X, pady=2)

        ttk.Button(
            grp_eval,
            text="Biểu đồ",
            command=self.open_charts_window,
        ).pack(fill=tk.X, pady=2)

    def _build_right_panel(self, parent: ttk.Frame) -> None:
        """Tạo khung hiển thị ảnh phía trên và bảng chỉ số đánh giá phía dưới."""
        right_paned = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        right_paned.pack(fill=tk.BOTH, expand=True)

        # Vùng ảnh
        img_box = ttk.Frame(right_paned, style="Panel.TFrame")
        metrics_box = ttk.Frame(right_paned, style="Panel.TFrame")

        right_paned.add(img_box, weight=3)
        right_paned.add(metrics_box, weight=2)

        self.image_header_var = tk.StringVar(value="anh1.jpg | Ảnh gốc | Không lọc")
        tk.Label(
            img_box,
            textvariable=self.image_header_var,
            bg="#E2E8F0",
            fg="#0F172A",
            font=(FONT_FAMILY, 10, "bold"),
            pady=5,
            padx=10,
            anchor="w",
        ).pack(side=tk.TOP, fill=tk.X)

        self.image_canvas = tk.Canvas(img_box, bg=COLOR_CANVAS_BG, highlightthickness=0)
        self.image_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Vùng bảng chỉ số phía dưới
        self.metrics_notebook = ttk.Notebook(metrics_box)
        self.metrics_notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        tab_boundary = ttk.Frame(self.metrics_notebook, style="Panel.TFrame")
        tab_accuracy = ttk.Frame(self.metrics_notebook, style="Panel.TFrame")
        self.metrics_notebook.add(tab_boundary, text="Đánh giá Đường bao")
        self.metrics_notebook.add(tab_accuracy, text="Đánh giá Độ chính xác & Bổ sung")

        self.boundary_tree = self._create_metric_treeview(tab_boundary)
        self.accuracy_tree = self._create_metric_treeview(tab_accuracy)

    def _create_metric_treeview(self, parent: ttk.Frame) -> ttk.Treeview:
        """Tạo bảng Treeview 4 cột (Chỉ số | Giá trị | Ngưỡng giới hạn | Kết luận) có tô màu trạng thái."""
        cols = ("metric", "value", "threshold", "status")
        tree = ttk.Treeview(parent, columns=cols, show="headings", height=6)

        tree.heading("metric", text="Chỉ số")
        tree.heading("value", text="Giá trị")
        tree.heading("threshold", text="Ngưỡng giới hạn")
        tree.heading("status", text="Kết luận")

        tree.column("metric", width=260, anchor="w")
        tree.column("value", width=130, anchor="center")
        tree.column("threshold", width=160, anchor="center")
        tree.column("status", width=120, anchor="center")

        for status_key, (bg_hex, fg_hex) in TAG_STYLE_MAP.items():
            tree.tag_configure(status_key, background=bg_hex, foreground=fg_hex)

        sb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)

        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        return tree

    def _bind_events(self) -> None:
        """Gắn sự kiện thay đổi kích thước cửa sổ để co giãn ảnh mượt mà."""
        self.image_canvas.bind("<Configure>", self._on_canvas_resize)

    def _on_canvas_resize(self, _event: tk.Event[Any]) -> None:
        """Debounce sự kiện resize để vẽ lại ảnh vừa khung hiện tại."""
        if self._resize_after_id is not None:
            self.after_cancel(self._resize_after_id)
        self._resize_after_id = self.after(80, self._render_pil_to_canvas)

    def _on_image_combo_selected(self, _event: tk.Event[Any]) -> None:
        """Xử lý khi người dùng chọn ảnh từ Combobox."""
        idx = self.image_combo.current()
        if 0 <= idx < len(IMAGE_ITEMS):
            self.select_image(IMAGE_ITEMS[idx][0])

    def _on_filter_changed(self) -> None:
        """Xử lý khi đổi chế độ lọc tiền xử lý."""
        self.current_filter = self.filter_var.get()
        self.refresh_display()

    def _on_contour_toggled(self) -> None:
        """Xử lý khi bật/tắt nút Hiện đường bao."""
        self.show_contours = bool(self.contour_var.get())
        self.refresh_display()

    def focus_metrics_tab(self, tab_index: int) -> None:
        """Chuyển tới tab chỉ số tương ứng trong khung đánh giá."""
        self.metrics_notebook.select(tab_index)

    def select_image(self, filename: str) -> None:
        """Chọn ảnh hiện tại và cập nhật giao diện."""
        self.current_image = filename
        for idx, (fname, desc) in enumerate(IMAGE_ITEMS):
            if fname == filename:
                self.image_combo.current(idx)
                self.img_desc_var.set(desc)
                break
        self.refresh_display()

    def select_view_mode(self, mode_key: str) -> None:
        """Chọn chế độ xem ảnh (Ảnh gốc / Otsu / Local Mean / Local Gaussian / So sánh tất cả)."""
        self.current_view = mode_key
        for k, btn in self.view_buttons.items():
            btn.configure(style="ActiveView.TButton" if k == mode_key else "TButton")
        self.refresh_display()

    # ==========================================================================
    # ĐỌC DỮ LIỆU TỪ OUTPUT/
    # ==========================================================================

    def load_tables_data(self, show_missing_prompt: bool = False) -> None:
        """Đọc các bảng metrics_chi_tiet.csv, metrics_tong_hop.csv, xep_hang.csv từ output/tables/."""
        missing_files: list[str] = []

        if DETAIL_CSV.exists():
            try:
                self.detail_df = pd.read_csv(DETAIL_CSV, encoding="utf-8-sig")
            except Exception as exc:
                self.detail_df = pd.DataFrame()
                self._set_status(f"Lỗi đọc {DETAIL_CSV.name}: {exc}")
        else:
            self.detail_df = pd.DataFrame()
            missing_files.append(str(DETAIL_CSV.relative_to(BASE_DIR)))

        if SUMMARY_CSV.exists():
            try:
                self.summary_df = pd.read_csv(SUMMARY_CSV, encoding="utf-8-sig")
            except Exception:
                self.summary_df = pd.DataFrame()
        else:
            self.summary_df = pd.DataFrame()

        if RANKING_CSV.exists():
            try:
                self.ranking_df = pd.read_csv(RANKING_CSV, encoding="utf-8-sig")
            except Exception:
                self.ranking_df = pd.DataFrame()
        else:
            self.ranking_df = pd.DataFrame()

        if missing_files and show_missing_prompt:
            messagebox.showinfo(
                "Chưa có dữ liệu bảng kết quả",
                "Không tìm thấy file trong thư mục output/tables/.\n"
                "Hãy chạy main.py trước để tạo thư mục output/ (hoặc bấm 'Chạy lại phân tích (main.py)').",
            )

    def _get_current_row(self) -> pd.Series | None:
        """Lấy dòng metric tương ứng với (current_image, current_view, current_filter)."""
        if self.detail_df.empty:
            return None
        if self.current_view not in ("otsu", "localmean", "localgauss"):
            return None

        sub = self.detail_df[
            (self.detail_df["image"] == self.current_image)
            & (self.detail_df["method"] == self.current_view)
            & (self.detail_df["filter"] == self.current_filter)
        ]
        if sub.empty:
            return None
        return sub.iloc[0]

    # ==========================================================================
    # HIỂN THỊ ẢNH & CẬP NHẬT BẢNG CHỈ SỐ
    # ==========================================================================

    def refresh_display(self) -> None:
        """Cập nhật tiêu đề ảnh, ảnh hiển thị, bảng chỉ số và thanh trạng thái."""
        for k, btn in self.view_buttons.items():
            btn.configure(style="ActiveView.TButton" if k == self.current_view else "TButton")

        view_text = METHOD_DISPLAY_NAMES.get(self.current_view, self.current_view)
        filter_text = FILTER_DISPLAY_NAMES.get(self.current_filter, self.current_filter)
        contour_tag = " + Đường bao" if self.show_contours else ""
        self.image_header_var.set(f"{self.current_image} | {view_text} | {filter_text}{contour_tag}")

        pil_img, img_msg = self._build_display_pil_image()
        self._current_rendered_pil = pil_img
        self._render_pil_to_canvas()

        self._update_metrics_trees()
        self._set_status(f"Ảnh: {self.current_image} | Chế độ: {view_text} | Lọc: {filter_text} | {img_msg}")

    def _build_display_pil_image(self) -> tuple[Image.Image | None, str]:
        """Xây dựng ảnh PIL (RGB) cho chế độ xem hiện tại (hỗ trợ overlay đường bao & lưới so sánh)."""
        stem = Path(self.current_image).stem

        if self.current_view == "original":
            orig_path = find_original_image_path(self.current_image)
            if orig_path is None:
                return None, f"Thiếu file ảnh gốc ({self.current_image})"
            bgr = read_image_bgr_unicode(orig_path)
            if bgr is None:
                return None, f"Lỗi đọc ảnh gốc ({self.current_image})"
            if self.show_contours:
                gt_path = find_gt_image_path(self.current_image)
                if gt_path is not None:
                    gt_bgr = read_image_bgr_unicode(gt_path)
                    if gt_bgr is not None:
                        gt_gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
                        bgr = draw_contours_on_bgr(bgr, gt_gray, (0, 0, 255))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb), "Hiển thị ảnh gốc"

        if self.current_view in ("otsu", "localmean", "localgauss"):
            return self._build_single_method_pil(stem, self.current_view, self.current_filter)

        if self.current_view == "compare_all":
            return self._build_compare_grid_pil(stem, self.current_filter)

        return None, "Chế độ xem không xác định"

    def _build_single_method_pil(self, stem: str, method: str, flt: str) -> tuple[Image.Image | None, str]:
        """Lấy ảnh phân đoạn (hoặc ảnh đường bao) cho 1 phương pháp + 1 kiểu lọc."""
        contour_path = CONTOUR_DIR / f"{stem}_{method}_{flt}_contours.png"
        seg_path = SEG_DIR / f"{stem}_{method}_{flt}.png"

        if self.show_contours:
            if contour_path.exists():
                pil_c = read_pil_rgb_unicode(contour_path)
                if pil_c is not None:
                    return pil_c, f"Đường bao từ {contour_path.name}"

            # Dự phòng: tự vẽ contour lên ảnh gốc hoặc ảnh nhị phân nếu thiếu file trong output/contours/
            seg_bgr = read_image_bgr_unicode(seg_path)
            orig_path = find_original_image_path(self.current_image)
            orig_bgr = read_image_bgr_unicode(orig_path) if orig_path else None
            if seg_bgr is not None and orig_bgr is not None:
                mask_gray = cv2.cvtColor(seg_bgr, cv2.COLOR_BGR2GRAY)
                if mask_gray.shape[:2] != orig_bgr.shape[:2]:
                    mask_gray = cv2.resize(mask_gray, (orig_bgr.shape[1], orig_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                overlaid = draw_contours_on_bgr(orig_bgr, mask_gray, (0, 220, 0))
                gt_path = find_gt_image_path(self.current_image)
                if gt_path is not None:
                    gt_bgr = read_image_bgr_unicode(gt_path)
                    if gt_bgr is not None:
                        gt_gray = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2GRAY)
                        if gt_gray.shape[:2] != overlaid.shape[:2]:
                            gt_gray = cv2.resize(gt_gray, (overlaid.shape[1], overlaid.shape[0]), interpolation=cv2.INTER_NEAREST)
                        overlaid = draw_contours_on_bgr(overlaid, gt_gray, (0, 0, 255))
                return Image.fromarray(cv2.cvtColor(overlaid, cv2.COLOR_BGR2RGB)), "Tự trích đường bao bằng cv2.findContours"

        pil_seg = read_pil_rgb_unicode(seg_path)
        if pil_seg is not None:
            return pil_seg, f"Ảnh nhị phân {seg_path.name}"

        return None, f"Chưa có file {seg_path.name} (hãy chạy main.py)"

    def _build_compare_grid_pil(self, stem: str, flt: str) -> tuple[Image.Image | None, str]:
        """Ghép lưới 2x2: Ảnh gốc | Otsu | Local Mean | Local Gaussian."""
        tiles: list[tuple[str, Image.Image | None]] = []

        orig_path = find_original_image_path(self.current_image)
        tiles.append(("Ảnh gốc", read_pil_rgb_unicode(orig_path) if orig_path else None))

        for m_key in ("otsu", "localmean", "localgauss"):
            m_label = METHOD_DISPLAY_NAMES[m_key]
            c_path = CONTOUR_DIR / f"{stem}_{m_key}_{flt}_contours.png"
            s_path = SEG_DIR / f"{stem}_{m_key}_{flt}.png"
            chosen_path = c_path if (self.show_contours and c_path.exists()) else s_path
            tiles.append((f"{m_label} ({flt})", read_pil_rgb_unicode(chosen_path)))

        valid_tiles = [im for _, im in tiles if im is not None]
        if not valid_tiles:
            return None, "Chưa có đủ ảnh kết quả để so sánh (hãy chạy main.py)"

        tile_w, tile_h = 480, 320
        grid_w, grid_h = tile_w * 2, tile_h * 2 + 44
        grid_img = Image.new("RGB", (grid_w, grid_h), color=(15, 23, 42))

        positions = [(0, 0), (tile_w, 0), (0, tile_h + 22), (tile_w, tile_h + 22)]
        for (title_txt, im), (px, py) in zip(tiles, positions):
            sub_canvas = Image.new("RGB", (tile_w, tile_h + 22), color=(30, 41, 59))
            if im is not None:
                fitted = self._fit_pil_keep_aspect(im, tile_w - 8, tile_h - 8)
                ox = (tile_w - fitted.width) // 2
                oy = 22 + (tile_h - fitted.height) // 2
                sub_canvas.paste(fitted, (ox, oy))
            grid_img.paste(sub_canvas, (px, py))

        return grid_img, f"Lưới so sánh 2x2 (lọc: {flt})"

    @staticmethod
    def _fit_pil_keep_aspect(pil_img: Image.Image, max_w: int, max_h: int) -> Image.Image:
        """Co giãn ảnh PIL vừa khung (max_w, max_h) nhưng luôn giữ nguyên tỉ lệ."""
        max_w = max(1, int(max_w))
        max_h = max(1, int(max_h))
        orig_w, orig_h = pil_img.size
        if orig_w <= 0 or orig_h <= 0:
            return pil_img
        scale = min(max_w / orig_w, max_h / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resample_mode = getattr(Image, "Resampling", Image).LANCZOS
        return pil_img.resize((new_w, new_h), resample=resample_mode)

    def _render_pil_to_canvas(self) -> None:
        """Vẽ ảnh PIL hiện tại lên Canvas (giữ tham chiếu PhotoImage để không bị GC)."""
        self.image_canvas.delete("all")
        self._photo_refs.clear()

        cw = self.image_canvas.winfo_width()
        ch = self.image_canvas.winfo_height()
        if cw <= 2 or ch <= 2:
            cw, ch = 900, 420

        if self._current_rendered_pil is None:
            self.image_canvas.create_text(
                cw // 2,
                ch // 2,
                text="Không có ảnh để hiển thị.\nHãy kiểm tra file ảnh hoặc chạy main.py để tạo output/.",
                fill="#E2E8F0",
                font=(FONT_FAMILY, 11),
                justify="center",
            )
            return

        fitted = self._fit_pil_keep_aspect(self._current_rendered_pil, cw - 16, ch - 16)
        photo = ImageTk.PhotoImage(fitted)
        self._photo_refs.append(photo)
        self.image_canvas.create_image(cw // 2, ch // 2, image=photo, anchor="center")

    def _update_metrics_trees(self) -> None:
        """Cập nhật 2 bảng chỉ số (Đường bao và Độ chính xác & Bổ sung) với màu trạng thái."""
        for tree in (self.boundary_tree, self.accuracy_tree):
            for item_id in tree.get_children():
                tree.delete(item_id)

        row = self._get_current_row()
        if row is None:
            msg_note = (
                "Chọn Otsu / Local Mean / Local Gaussian để xem chỉ số"
                if self.current_view in ("original", "compare_all")
                else "Chưa có dữ liệu trong metrics_chi_tiet.csv"
            )
            self.boundary_tree.insert("", tk.END, values=(msg_note, "N/A", "-", "N/A"), tags=("N/A",))
            self.accuracy_tree.insert("", tk.END, values=(msg_note, "N/A", "-", "N/A"), tags=("N/A",))
            return

        # --- Bảng 1: Nhóm tiêu chí ĐƯỜNG BAO ---
        bf1_val = format_metric_value(row.get("boundary_f1"), 4)
        bf1_st = normalize_status(row.get("boundary_f1_status"))

        hd_val = format_metric_value(row.get("hausdorff_px"), 2)
        hd_st = normalize_status(row.get("hausdorff_status"))

        noise_ratio_val = format_metric_value(row.get("noise_contour_ratio"), 4)
        noise_st = normalize_status(row.get("noise_ratio_status"))

        overall_b_st = normalize_status(row.get("boundary_overall_status"))

        boundary_rows: list[tuple[str, str, str, str]] = [
            ("Boundary F1", bf1_val, f">= {BOUNDARY_F1_MIN:.2f}", bf1_st),
            ("Khoảng cách Hausdorff (px)", hd_val, f"<= {HAUSDORFF_MAX:.1f} px", hd_st),
            ("Tỉ lệ contour nhiễu", noise_ratio_val, f"<= {NOISE_CONTOUR_RATIO_MAX:.2f} (20%)", noise_st),
            ("Kết luận tổng hợp Đường bao", "-", "Đạt cả 3 giới hạn", overall_b_st),
            ("Số lượng contour", format_metric_value(row.get("num_contours"), 0), "-", "N/A"),
            ("Số contour nhiễu", format_metric_value(row.get("noise_contours"), 0), "-", "N/A"),
            ("Sai lệch số contour so với GT", format_metric_value(row.get("contour_diff_gt"), 0), "-", "N/A"),
            ("Tổng chu vi (px)", format_metric_value(row.get("total_perimeter"), 2), "-", "N/A"),
            ("Tổng diện tích (px²)", format_metric_value(row.get("total_area"), 2), "-", "N/A"),
            ("Diện tích contour lớn nhất (px²)", format_metric_value(row.get("max_contour_area"), 2), "-", "N/A"),
        ]
        for m_name, m_val, m_thr, m_tag in boundary_rows:
            self.boundary_tree.insert("", tk.END, values=(m_name, m_val, m_thr, m_tag), tags=(m_tag,))

        # --- Bảng 2: Nhóm tiêu chí ĐỘ CHÍNH XÁC & BỔ SUNG ---
        iou_val = format_metric_value(row.get("iou"), 4)
        iou_st = normalize_status(row.get("iou_status"))

        f1_val = format_metric_value(row.get("f1_score"), 4)
        f1_st = normalize_status(row.get("f1_status"))

        acc_val = format_metric_value(row.get("accuracy"), 4)
        acc_st = normalize_status(row.get("accuracy_status"))

        overall_a_st = normalize_status(row.get("accuracy_overall_status"))

        accuracy_rows: list[tuple[str, str, str, str]] = [
            ("IoU (Jaccard)", iou_val, f">= {IOU_MIN:.2f}", iou_st),
            ("F1-score", f1_val, f">= {F1_MIN:.2f}", f1_st),
            ("Accuracy", acc_val, f">= {ACCURACY_MIN:.2f}", acc_st),
            ("Kết luận tổng hợp Độ chính xác", "-", "Đạt IoU, F1, Accuracy", overall_a_st),
            ("Precision", format_metric_value(row.get("precision"), 4), "-", "N/A"),
            ("Recall", format_metric_value(row.get("recall"), 4), "-", "N/A"),
            ("Dice", format_metric_value(row.get("dice"), 4), "-", "N/A"),
            ("Thời gian xử lý (ms)", format_metric_value(row.get("time_ms"), 3), "-", "N/A"),
            ("Tỉ lệ pixel foreground", format_metric_value(row.get("foreground_ratio"), 4), "-", "N/A"),
        ]
        for m_name, m_val, m_thr, m_tag in accuracy_rows:
            self.accuracy_tree.insert("", tk.END, values=(m_name, m_val, m_thr, m_tag), tags=(m_tag,))

    # ==========================================================================
    # CỬA SỔ TỔNG HỢP & BIỂU ĐỒ (TOPLEVEL)
    # ==========================================================================

    def open_summary_window(self) -> None:
        """Mở cửa sổ mới (Toplevel) hiển thị metrics_tong_hop.csv và xep_hang.csv."""
        self.load_tables_data(show_missing_prompt=False)
        if self.summary_df.empty and self.ranking_df.empty:
            messagebox.showwarning(
                "Thiếu bảng tổng hợp",
                "Không tìm thấy metrics_tong_hop.csv hoặc xep_hang.csv.\nHãy chạy main.py trước.",
            )
            return

        win = tk.Toplevel(self)
        win.title("Bảng tổng hợp & Xếp hạng tất cả ảnh")
        win.geometry("1040x620")

        nb = ttk.Notebook(win)
        nb.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        if not self.summary_df.empty:
            f_sum = ttk.Frame(nb)
            nb.add(f_sum, text="Tổng hợp theo phương pháp (metrics_tong_hop.csv)")
            self._populate_dataframe_treeview(f_sum, self.summary_df)

        if not self.ranking_df.empty:
            f_rnk = ttk.Frame(nb)
            nb.add(f_rnk, text="Xếp hạng theo ảnh (xep_hang.csv)")
            self._populate_dataframe_treeview(f_rnk, self.ranking_df)

    @staticmethod
    def _populate_dataframe_treeview(parent: ttk.Frame, df: pd.DataFrame) -> None:
        """Đổ dữ liệu DataFrame vào ttk.Treeview có thanh cuộn ngang & dọc."""
        columns = [str(c) for c in df.columns]
        tree = ttk.Treeview(parent, columns=columns, show="headings")

        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=max(100, min(220, len(col) * 11 + 20)), anchor="center")

        for _, r in df.iterrows():
            vals = [format_metric_value(r[c], 4) if isinstance(r[c], float) else str(r[c]) for c in df.columns]
            tree.insert("", tk.END, values=vals)

        ysb = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=tree.yview)
        xsb = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)

        tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")

        parent.rowconfigure(0, weight=1)
        parent.columnconfigure(0, weight=1)

    def open_charts_window(self) -> None:
        """Mở cửa sổ xem các biểu đồ trong output/charts/ với nút Trước / Sau."""
        preferred_order = [
            "so_sanh_f1_iou.png",
            "heatmap_phuong_phap.png",
            "so_sanh_thoi_gian.png",
            "khao_sat_tham_so_heatmap.png",
        ]
        chart_paths: list[Path] = []
        if CHARTS_DIR.exists():
            for name in preferred_order:
                p = CHARTS_DIR / name
                if p.exists():
                    chart_paths.append(p)
            for p in sorted(CHARTS_DIR.glob("*.png")):
                if p not in chart_paths:
                    chart_paths.append(p)

        if not chart_paths:
            messagebox.showwarning(
                "Chưa có biểu đồ",
                "Không tìm thấy biểu đồ nào trong output/charts/.\nHãy chạy main.py trước.",
            )
            return

        win = tk.Toplevel(self)
        win.title("Biểu đồ đánh giá phân đoạn")
        win.geometry("980x640")

        state: dict[str, int] = {"idx": 0}
        img_refs: list[ImageTk.PhotoImage] = []

        ctrl_bar = ttk.Frame(win)
        ctrl_bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        lbl_title = ttk.Label(ctrl_bar, text="", font=(FONT_FAMILY, 10, "bold"))
        lbl_title.pack(side=tk.LEFT, padx=6)

        chart_canvas = tk.Canvas(win, bg="#1E293B", highlightthickness=0)
        chart_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        def draw_chart(new_idx: int) -> None:
            state["idx"] = new_idx % len(chart_paths)
            cur_path = chart_paths[state["idx"]]
            lbl_title.configure(text=f"[{state['idx'] + 1}/{len(chart_paths)}] {cur_path.name}")

            pil_c = read_pil_rgb_unicode(cur_path)
            chart_canvas.delete("all")
            img_refs.clear()

            if pil_c is None:
                return
            cw = max(200, chart_canvas.winfo_width() - 16)
            ch = max(200, chart_canvas.winfo_height() - 16)
            fitted = self._fit_pil_keep_aspect(pil_c, cw, ch)
            tk_im = ImageTk.PhotoImage(fitted)
            img_refs.append(tk_im)
            chart_canvas.create_image(
                chart_canvas.winfo_width() // 2,
                chart_canvas.winfo_height() // 2,
                image=tk_im,
                anchor="center",
            )

        btn_next = ttk.Button(ctrl_bar, text="Sau >>", command=lambda: draw_chart(state["idx"] + 1))
        btn_next.pack(side=tk.RIGHT, padx=3)

        btn_prev = ttk.Button(ctrl_bar, text="<< Trước", command=lambda: draw_chart(state["idx"] - 1))
        btn_prev.pack(side=tk.RIGHT, padx=3)

        chart_canvas.bind("<Configure>", lambda _e: draw_chart(state["idx"]))
        win.after(60, lambda: draw_chart(0))

    # ==========================================================================
    # LƯU ẢNH & CHẠY LẠI MAIN.PY (THREADING)
    # ==========================================================================

    def save_current_image(self) -> None:
        """Lưu ảnh đang hiển thị ra file PNG bằng hộp thoại filedialog."""
        if self._current_rendered_pil is None:
            messagebox.showwarning("Không có ảnh", "Hiện không có ảnh nào để lưu.")
            return

        stem = Path(self.current_image).stem
        default_name = f"{stem}_{self.current_view}_{self.current_filter}.png"
        out_file = filedialog.asksaveasfilename(
            parent=self,
            title="Lưu ảnh đang xem",
            initialdir=str(BASE_DIR),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")],
        )
        if not out_file:
            return

        try:
            self._current_rendered_pil.save(out_file, format="PNG")
            self._set_status(f"Đã lưu ảnh thành công: {out_file}")
            messagebox.showinfo("Đã lưu", f"Ảnh đã được lưu tại:\n{out_file}")
        except Exception as exc:
            messagebox.showerror("Lỗi lưu ảnh", f"Không thể lưu ảnh:\n{exc}")

    def run_main_script_async(self) -> None:
        """Chạy main.py bằng subprocess ở luồng riêng để giao diện không bị đơ."""
        if self.is_running_main:
            return
        if not MAIN_SCRIPT.exists():
            messagebox.showerror("Không tìm thấy main.py", f"Không tìm thấy file: {MAIN_SCRIPT}")
            return

        self.is_running_main = True
        self.btn_run_main.configure(state=tk.DISABLED)
        self._set_status("Đang chạy main.py ở luồng nền, vui lòng đợi...")

        def worker() -> None:
            try:
                proc = subprocess.run(
                    [sys.executable, str(MAIN_SCRIPT)],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                success = proc.returncode == 0
                detail_msg = proc.stderr.strip() if not success else "Hoàn tất chạy main.py."
            except Exception as exc:
                success = False
                detail_msg = str(exc)

            self.after(0, lambda: self._on_main_finished(success, detail_msg))

        threading.Thread(target=worker, daemon=True).start()

    def _on_main_finished(self, success: bool, detail_msg: str) -> None:
        """Cập nhật giao diện sau khi tiến trình chạy main.py kết thúc."""
        self.is_running_main = False
        self.btn_run_main.configure(state=tk.NORMAL)

        if success:
            self.load_tables_data(show_missing_prompt=False)
            self.refresh_display()
            self._set_status("Đã chạy xong main.py và tải lại kết quả.")
            messagebox.showinfo("Hoàn tất", "Đã chạy xong main.py và cập nhật kết quả mới nhất.")
        else:
            self._set_status(f"Lỗi khi chạy main.py: {detail_msg}")
            messagebox.showerror("Lỗi chạy main.py", f"main.py kết thúc với lỗi:\n{detail_msg}")

    def _set_status(self, text: str) -> None:
        """Cập nhật dòng chữ trên thanh trạng thái dưới cùng."""
        self.status_var.set(text)


if __name__ == "__main__":
    App().mainloop()