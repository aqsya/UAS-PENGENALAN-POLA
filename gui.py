import os
import sys
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule

# ==========================================
# KONFIGURASI
# ==========================================
DATASET_CSV = "fitur_rimpang.csv"
IMG_SIZE = (256, 256)
FEATURE_COLS = [
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "GLCM_contrast", "GLCM_correlation", "GLCM_energy", "GLCM_homogeneity",
    "Metric", "Eccentricity"
]
K_VALUES = [3, 5, 7, 9]
CLASSES = ["Kunyit", "Lengkuas", "Kencur"]

# Palet Warna UI Modern
COLORS = {
    "bg": "#F0F4F8",
    "card": "#FFFFFF",
    "border": "#D9E2EC",
    "navy": "#163A5F",
    "navy_light": "#24527A",
    "text": "#1E293B",
    "muted": "#64748B",
    "primary": "#2563EB",
    "primary_hover": "#1D4ED8",
    "success": "#059669",
    "success_hover": "#047857",
    "amber": "#D97706",
    "amber_hover": "#B45309",
    "disabled_bg": "#CBD5E1",
    "disabled_fg": "#64748B",
    "zebra": "#F8FAFC",
    "topk_bg": "#ECFDF5",
    "topk_fg": "#065F46",
}

CLASS_BADGE_STYLE = {
    "Kunyit": {"fg": "#B45309", "bg": "#FEF3C7"},
    "Lengkuas": {"fg": "#0F766E", "bg": "#CCFBF1"},
    "Kencur": {"fg": "#4338CA", "bg": "#E0E7FF"},
}


# ==========================================
# FUNGSI PENGOLAHAN CITRA & EKSTRAKSI FITUR
# ==========================================
def segment_rhizome(img_bgr):
    img_resized = cv2.resize(img_bgr, IMG_SIZE)
    hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]

    blurred = cv2.GaussianBlur(s_channel, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(opened)
    largest_contour = None

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    segmented = cv2.bitwise_and(img_resized, img_resized, mask=mask)
    return img_resized, hsv, mask, segmented, largest_contour


def extract_12_features(img_bgr):
    img_resized, hsv, mask, segmented, contour = segment_rhizome(img_bgr)
    if contour is None or cv2.contourArea(contour) == 0:
        return None, img_resized, segmented

    # 1. 6 Fitur Warna (HSV)
    obj_pixels = hsv[mask == 255]
    h_mean, s_mean, v_mean = np.mean(obj_pixels, axis=0)
    h_std, s_std, v_std = np.std(obj_pixels, axis=0)

    # 2. 4 Fitur Tekstur (GLCM)
    x, y, w, h = cv2.boundingRect(contour)
    gray_seg = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
    roi_gray = gray_seg[y:y+h, x:x+w]

    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    glcm = graycomatrix(roi_gray, distances=[1], angles=angles, levels=256, symmetric=True, normed=True)

    contrast = np.mean(graycoprops(glcm, 'contrast'))
    correlation = np.mean(graycoprops(glcm, 'correlation'))
    energy = np.mean(graycoprops(glcm, 'energy'))
    homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))

    # 3. 2 Fitur Bentuk (Morfologi)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    metric = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    props = regionprops((mask > 0).astype(np.uint8))
    eccentricity = props[0].eccentricity if props else 0.0

    feats = {
        "H_mean": h_mean, "H_std": h_std,
        "S_mean": s_mean, "S_std": s_std,
        "V_mean": v_mean, "V_std": v_std,
        "GLCM_contrast": contrast,
        "GLCM_correlation": correlation,
        "GLCM_energy": energy,
        "GLCM_homogeneity": homogeneity,
        "Metric": metric,
        "Eccentricity": eccentricity
    }
    return feats, img_resized, segmented


def open_file_os(filepath):
    if sys.platform.startswith("win"):
        os.startfile(filepath)
    elif sys.platform == "darwin":
        subprocess.call(["open", filepath])
    else:
        subprocess.call(["xdg-open", filepath])


# ==========================================
# EXPORT EXCEL PERHITUNGAN MANUAL FOTO UJI
# ==========================================
def export_manual_excel_for_test(df_train, test_filename, test_feats, pred_label, output_path):
    wb = openpyxl.Workbook()

    font_title = Font(name="Calibri", size=13, bold=True, color="1F4E78")
    font_subtitle = Font(name="Calibri", size=10, bold=True, color="2F5597")
    font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    font_bold = Font(name="Calibri", size=10, bold=True, color="000000")
    font_regular = Font(name="Calibri", size=10, color="000000")

    fill_header = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    fill_subhdr = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
    fill_zebra = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
    fill_highlight = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    fill_stat = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    fill_green = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

    thin = Side(border_style="thin", color="BFBFBF")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)
    align_c = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_l = Alignment(horizontal="left", vertical="center")
    align_r = Alignment(horizontal="right", vertical="center")

    def style_range(ws, c1, r1, c2, r2, font=None, fill=None):
        for row in ws.iter_rows(min_row=r1, max_row=r2, min_col=c1, max_col=c2):
            for cell in row:
                if font:
                    cell.font = font
                if fill:
                    cell.fill = fill
                cell.border = border_all

    # --- SHEET 1: DATA LATIH & NORMALISASI MIN-MAX ---
    ws1 = wb.active
    ws1.title = "1_Data_Latih_Norm"
    ws1["A1"] = f"DATA LATIH ({len(df_train)} CITRA) & NORMALISASI MIN-MAX SCALER"
    ws1["A1"].font = font_title
    ws1["A2"] = "Rumus Aktif: X_norm = (X - MIN_Latih) / (MAX_Latih - MIN_Latih)"
    ws1["A2"].font = font_subtitle

    ws1.cell(row=3, column=3, value="Parameter").font = font_header
    ws1.cell(row=3, column=3).fill = fill_subhdr
    ws1.cell(row=3, column=3).alignment = align_c
    for f_idx, col in enumerate(FEATURE_COLS, 4):
        c = ws1.cell(row=3, column=f_idx, value=col)
        c.font = font_header
        c.fill = fill_subhdr
        c.alignment = align_c
        c.border = border_all

    start_r = 8
    end_r = start_r + len(df_train) - 1

    ws1.cell(row=4, column=3, value="MIN (Latih)").alignment = align_c
    ws1.cell(row=5, column=3, value="MAX (Latih)").alignment = align_c
    for f_idx in range(4, 16):
        let = get_column_letter(f_idx)
        cmin = ws1.cell(row=4, column=f_idx, value=f"=MIN({let}{start_r}:{let}{end_r})")
        cmax = ws1.cell(row=5, column=f_idx, value=f"=MAX({let}{start_r}:{let}{end_r})")
        cmin.number_format = "0.0000"
        cmax.number_format = "0.0000"
    style_range(ws1, 3, 4, 15, 5, font=font_bold, fill=fill_stat)

    for c_idx, h in enumerate(["No", "Filename", "Label"] + FEATURE_COLS, 1):
        c = ws1.cell(row=7, column=c_idx, value=h)
        c.font = font_header
        c.fill = fill_header
        c.alignment = align_c
        c.border = border_all
    for f_idx, col in enumerate(FEATURE_COLS, 17):
        c = ws1.cell(row=7, column=f_idx, value=f"{col}_norm")
        c.font = font_header
        c.fill = fill_subhdr
        c.alignment = align_c
        c.border = border_all

    for idx, row in df_train.iterrows():
        r = start_r + idx
        ws1.cell(row=r, column=1, value=idx + 1).alignment = align_c
        ws1.cell(row=r, column=2, value=row["filename"]).alignment = align_l
        ws1.cell(row=r, column=3, value=row["label"]).alignment = align_c
        for f_idx, col in enumerate(FEATURE_COLS, 4):
            raw_let = get_column_letter(f_idx)
            c_raw = ws1.cell(row=r, column=f_idx, value=float(row[col]))
            c_raw.number_format = "0.0000"
            c_raw.alignment = align_r
            c_norm = ws1.cell(row=r, column=f_idx + 13, value=f"=({raw_let}{r}-{raw_let}$4)/({raw_let}$5-{raw_let}$4)")
            c_norm.number_format = "0.0000"
            c_norm.alignment = align_r
        fill = fill_zebra if idx % 2 == 1 else None
        style_range(ws1, 1, r, 15, r, font=font_regular, fill=fill)
        style_range(ws1, 17, r, 28, r, font=font_regular, fill=fill)
    ws1.freeze_panes = "D8"

    # --- SHEET 2: PERHITUNGAN MANUAL KNN UNTUK FOTO UJI ---
    ws2 = wb.create_sheet("2_Perhitungan_Manual_Uji")
    ws2["A1"] = f"PERHITUNGAN MANUAL KNN PER FITUR — FOTO UJI: {test_filename}"
    ws2["A1"].font = font_title
    ws2["A2"] = "Rumus Euclidean: d = SQRT( SUM( (X_latih_i - X_uji_i)^2 ) ) untuk 12 fitur ternormalisasi"
    ws2["A2"].font = font_subtitle

    ws2["A4"] = "FITUR FOTO UJI (ASLI di D6:O6 | NORMALISASI RUMUS AKTIF di Q6:AB6):"
    ws2["A4"].font = font_bold

    for c_idx, h in enumerate(["Filename Uji", "Prediksi"] + FEATURE_COLS, 2):
        c = ws2.cell(row=5, column=c_idx, value=h)
        c.font = font_header
        c.fill = fill_header
        c.alignment = align_c
        c.border = border_all
    for f_idx, col in enumerate(FEATURE_COLS, 17):
        c = ws2.cell(row=5, column=f_idx, value=f"{col}_norm")
        c.font = font_header
        c.fill = fill_subhdr
        c.alignment = align_c
        c.border = border_all

    ws2.cell(row=6, column=2, value=test_filename).alignment = align_l
    ws2.cell(row=6, column=3, value=pred_label).alignment = align_c
    for f_idx, col in enumerate(FEATURE_COLS):
        raw_let = get_column_letter(4 + f_idx)
        c_raw = ws2.cell(row=6, column=4 + f_idx, value=float(test_feats[col]))
        c_raw.number_format = "0.0000"
        c_raw.alignment = align_r

        c_norm = ws2.cell(
            row=6, column=17 + f_idx,
            value=f"=({raw_let}6-'1_Data_Latih_Norm'!{raw_let}$4)/('1_Data_Latih_Norm'!{raw_let}$5-'1_Data_Latih_Norm'!{raw_let}$4)"
        )
        c_norm.number_format = "0.0000"
        c_norm.alignment = align_r
    style_range(ws2, 2, 6, 15, 6, font=font_bold, fill=fill_highlight)
    style_range(ws2, 17, 6, 28, 6, font=font_bold, fill=fill_highlight)

    # Ringkasan Voting K=3, 5, 7, 9
    ws2["A8"] = "RINGKASAN VOTING TETANGGA TERDEKAT (RUMUS AKTIF):"
    ws2["A8"].font = font_bold
    for c_idx, h in enumerate(["Nilai K", "Kunyit", "Lengkuas", "Kencur", "Prediksi Mayoritas"], 2):
        c = ws2.cell(row=9, column=c_idx, value=h)
        c.font = font_header
        c.fill = fill_header
        c.alignment = align_c
        c.border = border_all

    calc_start = 16
    calc_end = calc_start + len(df_train) - 1
    for idx, k in enumerate(K_VALUES):
        r = 10 + idx
        ws2.cell(row=r, column=2, value=k).alignment = align_c
        ws2.cell(row=r, column=3, value=f'=COUNTIFS($C${calc_start}:$C${calc_end},"Kunyit",$R${calc_start}:$R${calc_end},"<="&B{r})').alignment = align_c
        ws2.cell(row=r, column=4, value=f'=COUNTIFS($C${calc_start}:$C${calc_end},"Lengkuas",$R${calc_start}:$R${calc_end},"<="&B{r})').alignment = align_c
        ws2.cell(row=r, column=5, value=f'=COUNTIFS($C${calc_start}:$C${calc_end},"Kencur",$R${calc_start}:$R${calc_end},"<="&B{r})').alignment = align_c
        ws2.cell(row=r, column=6, value=f'=IF(AND(C{r}>=D{r},C{r}>=E{r}),"Kunyit",IF(AND(D{r}>=C{r},D{r}>=E{r}),"Lengkuas","Kencur"))').alignment = align_c
        style_range(ws2, 2, r, 6, r, font=font_bold, fill=fill_green)

    # Tabel Selisih Kuadrat Per Fitur
    ws2["A14"] = "TABEL PERHITUNGAN SELISIH KUADRAT PER FITUR: (X_latih_norm - X_uji_norm)^2"
    ws2["A14"].font = font_subtitle
    hdrs = (
        ["No", "Filename Latih", "Label"]
        + [f"({c})²" for c in FEATURE_COLS]
        + ["SUM Kuadrat", "Jarak Euclidean", "Rank"]
    )
    for c_idx, h in enumerate(hdrs, 1):
        c = ws2.cell(row=15, column=c_idx, value=h)
        c.font = font_header
        c.fill = fill_header
        c.alignment = align_c
        c.border = border_all

    for idx in range(len(df_train)):
        r = calc_start + idx
        s1_r = start_r + idx
        ws2.cell(row=r, column=1, value=idx + 1).alignment = align_c
        ws2.cell(row=r, column=2, value=df_train.loc[idx, "filename"]).alignment = align_l
        ws2.cell(row=r, column=3, value=f"='1_Data_Latih_Norm'!C{s1_r}").alignment = align_c

        for f_idx in range(12):
            norm_let = get_column_letter(17 + f_idx)
            c_sq = ws2.cell(row=r, column=4 + f_idx, value=f"=('1_Data_Latih_Norm'!{norm_let}{s1_r}-{norm_let}$6)^2")
            c_sq.number_format = "0.0000"
            c_sq.alignment = align_r

        c_sum = ws2.cell(row=r, column=16, value=f"=SUM(D{r}:O{r})")
        c_sum.number_format = "0.0000"
        c_sum.alignment = align_r

        c_dist = ws2.cell(row=r, column=17, value=f"=SQRT(P{r})")
        c_dist.number_format = "0.0000"
        c_dist.alignment = align_r

        c_rank = ws2.cell(row=r, column=18, value=f"=RANK(Q{r},$Q${calc_start}:$Q${calc_end},1)")
        c_rank.number_format = "0"
        c_rank.alignment = align_c

        style_range(ws2, 1, r, 18, r, font=font_regular, fill=(fill_zebra if idx % 2 == 1 else None))

    ws2.conditional_formatting.add(
        f"Q{calc_start}:Q{calc_end}",
        ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B")
    )
    ws2.freeze_panes = "D16"

    for ws in wb.worksheets:
        for col in ws.columns:
            max_len = 0
            col_let = get_column_letter(col[0].column)
            for cell in col:
                val = str(cell.value) if cell.value is not None else ""
                max_len = max(max_len, 12 if val.startswith("=") else len(val))
            ws.column_dimensions[col_let].width = min(max(max_len + 3, 11), 30)

    wb.save(output_path)


# ==========================================
# APLIKASI GUI TKINTER (MODERN DASHBOARD)
# ==========================================
class RimpangKNNApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Klasifikasi Rimpang KNN — HSV, GLCM & Morfologi")
        self.root.geometry("1280x760")
        self.root.minsize(1120, 680)
        self.root.configure(bg=COLORS["bg"])

        if not os.path.exists(DATASET_CSV):
            messagebox.showerror(
                "Dataset Tidak Ditemukan",
                f"File '{DATASET_CSV}' tidak ditemukan!\nJalankan ekstraksi_fitur.py terlebih dahulu."
            )
            self.root.destroy()
            return

        # Load dataset & fit MinMaxScaler
        self.df = pd.read_csv(DATASET_CSV)
        self.scaler = MinMaxScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.df[FEATURE_COLS])
        self.y_train = self.df["label"].values

        self.current_img_path = None
        self.current_feats = None
        self.current_pred = None

        self._setup_styles()
        self._build_ui()

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Notebook & Tab Styling
        style.configure("TNotebook", background=COLORS["card"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            font=("Segoe UI", 10, "bold"),
            padding=[16, 9],
            background="#E2E8F0",
            foreground=COLORS["muted"],
            borderwidth=0
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLORS["card"])],
            foreground=[("selected", COLORS["navy"])]
        )

        # Treeview Table Styling
        style.configure(
            "Custom.Treeview",
            font=("Segoe UI", 10),
            rowheight=28,
            background="#FFFFFF",
            fieldbackground="#FFFFFF",
            foreground=COLORS["text"],
            borderwidth=0
        )
        style.configure(
            "Custom.Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
            background=COLORS["navy"],
            foreground="#FFFFFF",
            relief="flat",
            padding=[6, 7]
        )
        style.map(
            "Custom.Treeview.Heading",
            background=[("active", COLORS["navy_light"])]
        )
        style.map(
            "Custom.Treeview",
            background=[("selected", "#DBEAFE")],
            foreground=[("selected", COLORS["navy"])]
        )

        # Combobox & Progressbar Styling
        style.configure("TCombobox", padding=5, font=("Segoe UI", 10))
        style.configure(
            "Prob.Horizontal.TProgressbar",
            troughcolor="#E2E8F0",
            background=COLORS["primary"],
            thickness=12,
            borderwidth=0
        )

    def _bind_button_hover(self, btn, normal_bg, hover_bg):
        def on_enter(_):
            if str(btn["state"]) != "disabled":
                btn.config(bg=hover_bg)

        def on_leave(_):
            if str(btn["state"]) != "disabled":
                btn.config(bg=normal_bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

    def _build_ui(self):
        # === TOP HEADER BANNER ===
        header = tk.Frame(self.root, bg=COLORS["navy"], height=68)
        header.pack(fill="x")
        header.pack_propagate(False)

        hdr_inner = tk.Frame(header, bg=COLORS["navy"])
        hdr_inner.pack(fill="both", expand=True, padx=18, pady=10)

        title_box = tk.Frame(hdr_inner, bg=COLORS["navy"])
        title_box.pack(side="left")
        tk.Label(
            title_box,
            text="KLASIFIKASI JENIS RIMPANG (KUNYIT, LENGKUAS & KENCUR)",
            font=("Segoe UI", 14, "bold"),
            bg=COLORS["navy"],
            fg="white"
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Ekstraksi Fitur Warna HSV, Tekstur GLCM & Bentuk Morfologi  •  Algoritma K-Nearest Neighbors (KNN)",
            font=("Segoe UI", 9),
            bg=COLORS["navy"],
            fg="#CBD5E1"
        ).pack(anchor="w")

        badge_ds = tk.Label(
            hdr_inner,
            text=f"Dataset Aktif: {len(self.df)} Citra (12 Fitur)",
            font=("Segoe UI", 9, "bold"),
            bg="#24527A",
            fg="#E0F2FE",
            padx=12,
            pady=6
        )
        badge_ds.pack(side="right", pady=4)

        # === MAIN CONTAINER ===
        main_frame = tk.Frame(self.root, bg=COLORS["bg"])
        main_frame.pack(fill="both", expand=True, padx=14, pady=12)

        # ==========================================================
        # PANEL KIRI: KONTROL, PREVIEW CITRA & HASIL KLASIFIKASI
        # ==========================================================
        left_panel = tk.Frame(
            main_frame, bg=COLORS["card"],
            highlightbackground=COLORS["border"], highlightthickness=1,
            width=455
        )
        left_panel.pack(side="left", fill="y", padx=(0, 12))
        left_panel.pack_propagate(False)

        # Section 1: Kontrol Pengujian
        sec_ctrl = tk.Frame(left_panel, bg=COLORS["card"])
        sec_ctrl.pack(fill="x", padx=16, pady=(14, 8))

        tk.Label(
            sec_ctrl, text="PANEL KONTROL PENGUJIAN",
            font=("Segoe UI", 9, "bold"), bg=COLORS["card"], fg=COLORS["muted"]
        ).pack(anchor="w", pady=(0, 8))

        btn_load = tk.Button(
            sec_ctrl,
            text="1. Pilih Foto Rimpang Uji",
            command=self.load_image,
            bg=COLORS["primary"], fg="white",
            activebackground=COLORS["primary_hover"], activeforeground="white",
            font=("Segoe UI", 10, "bold"), relief="flat", bd=0, pady=8, cursor="hand2"
        )
        btn_load.pack(fill="x", pady=(0, 6))
        self._bind_button_hover(btn_load, COLORS["primary"], COLORS["primary_hover"])

        self.lbl_filename = tk.Label(
            sec_ctrl,
            text="File aktif: Belum ada foto dipilih",
            font=("Segoe UI", 9, "italic"),
            bg="#F8FAFC", fg=COLORS["muted"],
            anchor="w", padx=8, pady=4,
            highlightbackground="#E2E8F0", highlightthickness=1
        )
        self.lbl_filename.pack(fill="x", pady=(0, 10))

        # Pilihan Parameter K (Default K = 3)
        k_row = tk.Frame(sec_ctrl, bg=COLORS["card"])
        k_row.pack(fill="x", pady=(0, 10))
        tk.Label(
            k_row, text="Parameter Tetangga (K):",
            font=("Segoe UI", 10, "bold"), bg=COLORS["card"], fg=COLORS["text"]
        ).pack(side="left")

        self.k_var = tk.IntVar(value=3)
        cb_k = ttk.Combobox(k_row, textvariable=self.k_var, values=K_VALUES, state="readonly", width=6)
        cb_k.pack(side="left", padx=8)

        tk.Label(
            k_row, text="(Rekomendasi: K = 3)",
            font=("Segoe UI", 9), bg=COLORS["card"], fg=COLORS["success"]
        ).pack(side="left")

        btn_run = tk.Button(
            sec_ctrl,
            text="2. Proses Segmentasi & Hitung KNN",
            command=self.run_prediction,
            bg=COLORS["success"], fg="white",
            activebackground=COLORS["success_hover"], activeforeground="white",
            font=("Segoe UI", 10, "bold"), relief="flat", bd=0, pady=8, cursor="hand2"
        )
        btn_run.pack(fill="x", pady=(0, 7))
        self._bind_button_hover(btn_run, COLORS["success"], COLORS["success_hover"])

        self.btn_excel = tk.Button(
            sec_ctrl,
            text="3. Export & Buka Excel Perhitungan Manual",
            command=self.export_and_open_excel,
            bg=COLORS["disabled_bg"], fg=COLORS["disabled_fg"],
            activebackground=COLORS["amber_hover"], activeforeground="white",
            font=("Segoe UI", 10, "bold"), relief="flat", bd=0, pady=7,
            state="disabled", cursor="hand2"
        )
        self.btn_excel.pack(fill="x")
        self._bind_button_hover(self.btn_excel, COLORS["amber"], COLORS["amber_hover"])

        tk.Frame(left_panel, bg=COLORS["border"], height=1).pack(fill="x", padx=16, pady=8)

        # Section 2: Preview Citra Asli & Segmentasi
        sec_img = tk.Frame(left_panel, bg=COLORS["card"])
        sec_img.pack(fill="x", padx=16, pady=2)

        tk.Label(
            sec_img, text="VISUALISASI PRA-PEMROSESAN CITRA",
            font=("Segoe UI", 9, "bold"), bg=COLORS["card"], fg=COLORS["muted"]
        ).pack(anchor="w", pady=(0, 6))

        img_grid = tk.Frame(sec_img, bg=COLORS["card"])
        img_grid.pack(fill="x")

        # Card Citra Asli
        f_orig = tk.Frame(img_grid, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1, padx=6, pady=6)
        f_orig.pack(side="left", expand=True, fill="both", padx=(0, 5))
        tk.Label(f_orig, text="Citra Asli (256×256)", font=("Segoe UI", 9, "bold"), bg="#F8FAFC", fg=COLORS["text"]).pack(pady=(0, 4))
        self.lbl_orig = tk.Label(
            f_orig, text="Belum ada\nfoto dipilih",
            font=("Segoe UI", 9), bg="#E2E8F0", fg=COLORS["muted"], width=24, height=10
        )
        self.lbl_orig.pack()

        # Card Hasil Segmentasi
        f_seg = tk.Frame(img_grid, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1, padx=6, pady=6)
        f_seg.pack(side="right", expand=True, fill="both", padx=(5, 0))
        tk.Label(f_seg, text="Segmentasi (Otsu)", font=("Segoe UI", 9, "bold"), bg="#F8FAFC", fg=COLORS["text"]).pack(pady=(0, 4))
        self.lbl_seg = tk.Label(
            f_seg, text="Menunggu\nproses KNN",
            font=("Segoe UI", 9), bg="#E2E8F0", fg=COLORS["muted"], width=24, height=10
        )
        self.lbl_seg.pack()

        tk.Frame(left_panel, bg=COLORS["border"], height=1).pack(fill="x", padx=16, pady=10)

        # Section 3: Hasil Klasifikasi & Voting Bar
        sec_res = tk.Frame(left_panel, bg=COLORS["card"])
        sec_res.pack(fill="both", expand=True, padx=16, pady=(0, 14))

        tk.Label(
            sec_res, text="HASIL KLASIFIKASI & VOTING TETANGGA",
            font=("Segoe UI", 9, "bold"), bg=COLORS["card"], fg=COLORS["muted"]
        ).pack(anchor="w", pady=(0, 6))

        self.pred_banner = tk.Frame(sec_res, bg="#F1F5F9", highlightbackground="#CBD5E1", highlightthickness=1, pady=8)
        self.pred_banner.pack(fill="x", pady=(0, 10))

        self.lbl_pred = tk.Label(
            self.pred_banner,
            text="PREDIKSI: MENUNGGU UJI",
            font=("Segoe UI", 14, "bold"),
            fg=COLORS["navy"],
            bg="#F1F5F9"
        )
        self.lbl_pred.pack()

        # Progress bar voting tiap kelas
        self.prob_bars = {}
        self.prob_labels = {}
        for cls in CLASSES:
            row_p = tk.Frame(sec_res, bg=COLORS["card"])
            row_p.pack(fill="x", pady=3)
            tk.Label(row_p, text=f"{cls:<9}", font=("Segoe UI", 10, "bold"), bg=COLORS["card"], fg=COLORS["text"], width=9, anchor="w").pack(side="left")
            pb = ttk.Progressbar(row_p, style="Prob.Horizontal.TProgressbar", orient="horizontal", mode="determinate", maximum=100)
            pb.pack(side="left", fill="x", expand=True, padx=(4, 8))
            lbl_val = tk.Label(row_p, text="0.0% (0/3)", font=("Segoe UI", 9), bg=COLORS["card"], fg=COLORS["muted"], width=12, anchor="e")
            lbl_val.pack(side="right")
            self.prob_bars[cls] = pb
            self.prob_labels[cls] = lbl_val

        # ==========================================================
        # PANEL KANAN: TABEL PERHITUNGAN MANUAL (3 TAB)
        # ==========================================================
        right_panel = tk.Frame(
            main_frame, bg=COLORS["card"],
            highlightbackground=COLORS["border"], highlightthickness=1
        )
        right_panel.pack(side="right", fill="both", expand=True)

        self.notebook = ttk.Notebook(right_panel)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        # Tab 1: 12 Fitur Asli & Normalisasi
        tab1 = tk.Frame(self.notebook, bg=COLORS["card"])
        self.notebook.add(tab1, text="  1. Ekstraksi 12 Fitur & Normalisasi  ")
        self._add_tab_banner(
            tab1,
            "Normalisasi Min-Max Scaler: X_norm = (X_uji − MIN_latih) / (MAX_latih − MIN_latih) pada rentang [0, 1]."
        )
        self.tree_feat = self._create_table(
            tab1,
            ["No", "Nama Fitur", "Domain", "Nilai Asli", "MIN Latih", "MAX Latih", "Hasil Normalisasi"],
            col_width=115
        )

        # Tab 2: Top-K Tetangga Terdekat
        tab2 = tk.Frame(self.notebook, bg=COLORS["card"])
        self.notebook.add(tab2, text="  2. Top-K Tetangga Terdekat  ")
        self._add_tab_banner(
            tab2,
            "Daftar K tetangga terdekat berdasarkan metrik Jarak Euclidean terkecil untuk menentukan voting mayoritas."
        )
        self.tree_topk = self._create_table(
            tab2,
            ["Peringkat (Rank)", "Filename Data Latih", "Kelas Aktual", "SUM Selisih Kuadrat", "Jarak Euclidean"],
            col_width=145
        )

        # Tab 3: Tabel Perhitungan Manual Per Fitur (Seperti di Excel)
        tab3 = tk.Frame(self.notebook, bg=COLORS["card"])
        self.notebook.add(tab3, text="  3. Perhitungan Manual Per Fitur (Excel View)  ")
        self._add_tab_banner(
            tab3,
            "Rincian selisih kuadrat (X_latih_norm − X_uji_norm)² untuk 12 fitur • Baris hijau menandai Top-K tetangga terdekat."
        )
        manual_cols = ["Rank", "Filename Latih", "Label"] + [f"({c})²" for c in FEATURE_COLS] + ["SUM", "Euclidean"]
        self.tree_manual = self._create_table(tab3, manual_cols, col_width=95)

    def _add_tab_banner(self, parent, info_text):
        banner = tk.Frame(parent, bg="#F8FAFC", highlightbackground="#E2E8F0", highlightthickness=1)
        banner.pack(fill="x", padx=2, pady=(8, 6))
        tk.Label(
            banner, text=info_text,
            font=("Segoe UI", 9), bg="#F8FAFC", fg=COLORS["muted"],
            anchor="w", padx=10, pady=6
        ).pack(fill="x")

    def _create_table(self, parent, columns, col_width=130):
        frame = tk.Frame(parent, bg=COLORS["card"])
        frame.pack(fill="both", expand=True, padx=2, pady=(0, 2))

        vsb = ttk.Scrollbar(frame, orient="vertical")
        hsb = ttk.Scrollbar(frame, orient="horizontal")
        tree = ttk.Treeview(
            frame, columns=columns, show="headings",
            style="Custom.Treeview",
            yscrollcommand=vsb.set, xscrollcommand=hsb.set
        )

        vsb.config(command=tree.yview)
        hsb.config(command=tree.xview)
        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")
        tree.pack(fill="both", expand=True)

        # Tag warna baris
        tree.tag_configure("evenrow", background="#FFFFFF")
        tree.tag_configure("oddrow", background=COLORS["zebra"])
        tree.tag_configure("topkrow", background=COLORS["topk_bg"], foreground=COLORS["topk_fg"], font=("Segoe UI", 10, "bold"))

        for col in columns:
            tree.heading(col, text=col)
            if "Filename" in col:
                w = 210
            elif col in ("No", "Rank"):
                w = 60
            elif col == "Nama Fitur":
                w = 145
            else:
                w = col_width
            anchor = "w" if "Filename" in col or col == "Nama Fitur" else "center"
            tree.column(col, width=w, anchor=anchor)
        return tree

    def _show_cv_image(self, img_bgr, label_widget):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb).resize((182, 182), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_pil)
        label_widget.config(image=img_tk, text="", width=182, height=182)
        label_widget.image = img_tk

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Citra Rimpang",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return
        self.current_img_path = path
        fname = os.path.basename(path)
        self.lbl_filename.config(text=f"File aktif: {fname}", fg=COLORS["navy"], font=("Segoe UI", 9, "bold"))

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Gagal membaca gambar.")
            return

        self._show_cv_image(cv2.resize(img_bgr, IMG_SIZE), self.lbl_orig)
        self.lbl_seg.config(image="", text="Klik tombol hijau\n'Proses & Hitung KNN'", width=24, height=10)
        self.btn_excel.config(state="disabled", bg=COLORS["disabled_bg"], fg=COLORS["disabled_fg"])

    def run_prediction(self):
        if not self.current_img_path:
            messagebox.showwarning("Peringatan", "Pilih foto rimpang terlebih dahulu!")
            return

        img_bgr = cv2.imread(self.current_img_path)
        feats, img_resized, segmented = extract_12_features(img_bgr)
        if feats is None:
            messagebox.showerror("Segmentasi Gagal", "Objek rimpang gagal disegmentasi. Pastikan latar belakang cukup kontras.")
            return

        self._show_cv_image(img_resized, self.lbl_orig)
        self._show_cv_image(segmented, self.lbl_seg)

        # Normalisasi fitur uji
        X_new_df = pd.DataFrame([feats])[FEATURE_COLS]
        X_new_scaled = self.scaler.transform(X_new_df)[0]

        # Prediksi KNN
        k = self.k_var.get()
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        knn.fit(self.X_train_scaled, self.y_train)
        pred_label = knn.predict([X_new_scaled])[0]
        probs = knn.predict_proba([X_new_scaled])[0]

        self.current_feats = feats
        self.current_pred = pred_label
        self.btn_excel.config(state="normal", bg=COLORS["amber"], fg="white")

        # Update Banner Hasil Prediksi dengan Warna Kelas
        badge_cfg = CLASS_BADGE_STYLE.get(pred_label, {"fg": COLORS["navy"], "bg": "#E0F2FE"})
        self.pred_banner.config(bg=badge_cfg["bg"], highlightbackground=badge_cfg["fg"])
        self.lbl_pred.config(
            text=f"PREDIKSI: {pred_label.upper()}  (K = {k})",
            fg=badge_cfg["fg"],
            bg=badge_cfg["bg"]
        )

        # Update Progress Bar Voting tiap Kelas
        prob_map = dict(zip(knn.classes_, probs))
        for cls in CLASSES:
            p = prob_map.get(cls, 0.0)
            votes = int(round(p * k))
            self.prob_bars[cls]["value"] = p * 100
            self.prob_labels[cls].config(
                text=f"{p*100:5.1f}% ({votes}/{k})",
                fg=COLORS["text"] if votes > 0 else COLORS["muted"],
                font=("Segoe UI", 9, "bold" if votes > 0 else "normal")
            )

        # --- HITUNG SELISIH KUADRAT PER FITUR & JARAK EUCLIDEAN ---
        sq_diffs = (self.X_train_scaled - X_new_scaled) ** 2
        sum_sq = np.sum(sq_diffs, axis=1)
        dists = np.sqrt(sum_sq)
        order = np.argsort(dists)

        # --- ISI TAB 1: 12 FITUR ASLI & NORMALISASI ---
        domains = ["Warna (HSV)"] * 6 + ["Tekstur (GLCM)"] * 4 + ["Bentuk (Morfologi)"] * 2
        self.tree_feat.delete(*self.tree_feat.get_children())
        for i, col in enumerate(FEATURE_COLS):
            tag = "oddrow" if i % 2 == 1 else "evenrow"
            self.tree_feat.insert("", "end", tags=(tag,), values=(
                i + 1,
                col,
                domains[i],
                f"{feats[col]:.4f}",
                f"{self.scaler.data_min_[i]:.4f}",
                f"{self.scaler.data_max_[i]:.4f}",
                f"{X_new_scaled[i]:.4f}"
            ))

        # --- ISI TAB 2: TOP-K TETANGGA TERDEKAT ---
        self.tree_topk.delete(*self.tree_topk.get_children())
        for rank, idx in enumerate(order[:k], 1):
            self.tree_topk.insert("", "end", tags=("topkrow",), values=(
                f"#{rank}",
                self.df.loc[idx, "filename"],
                self.df.loc[idx, "label"],
                f"{sum_sq[idx]:.4f}",
                f"{dists[idx]:.4f}"
            ))

        # --- ISI TAB 3: PERHITUNGAN MANUAL PER FITUR (URUT DARI TERDEKAT) ---
        self.tree_manual.delete(*self.tree_manual.get_children())
        for rank, idx in enumerate(order, 1):
            if rank <= k:
                tag = "topkrow"
            else:
                tag = "oddrow" if rank % 2 == 0 else "evenrow"
            row_vals = (
                [rank, self.df.loc[idx, "filename"], self.df.loc[idx, "label"]]
                + [f"{sq_diffs[idx, f]:.4f}" for f in range(12)]
                + [f"{sum_sq[idx]:.4f}", f"{dists[idx]:.4f}"]
            )
            self.tree_manual.insert("", "end", tags=(tag,), values=row_vals)

    def export_and_open_excel(self):
        if self.current_feats is None:
            return
        fname = os.path.basename(self.current_img_path)
        out_xlsx = os.path.abspath("Perhitungan_Manual_Uji_GUI.xlsx")
        try:
            export_manual_excel_for_test(self.df, fname, self.current_feats, self.current_pred, out_xlsx)
            messagebox.showinfo("Export Berhasil", f"File Excel perhitungan manual berhasil dibuat:\n{out_xlsx}\n\nExcel akan dibuka otomatis.")
            open_file_os(out_xlsx)
        except Exception as e:
            messagebox.showerror("Error Export Excel", str(e))


if __name__ == "__main__":
    root = tk.Tk()
    app = RimpangKNNApp(root)
    root.mainloop()