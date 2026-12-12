import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference
from openpyxl.formatting.rule import ColorScaleRule

# --- KONFIGURASI ---
INPUT_CSV = "fitur_rimpang.csv"
OUTPUT_XLSX = "Perhitungan_Manual_KNN_Rimpang.xlsx"
FEATURE_COLS = [
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "GLCM_contrast", "GLCM_correlation", "GLCM_energy", "GLCM_homogeneity",
    "Metric", "Eccentricity"
]
K_VALUES = [3, 5, 7, 9]

# --- 1. LOAD DATA & HITUNG EVALUASI UNTUK SHEET 4 ---
df = pd.read_csv(INPUT_CSV)
X = df[FEATURE_COLS]
y = df["label"]
filenames = df["filename"]

eval_results = []
best_acc = -1.0
best_info = {}

for split_name, test_size in {"80:20": 0.2, "70:30": 0.3}.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    scaler = MinMaxScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    for k in K_VALUES:
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        knn.fit(X_tr_s, y_tr)
        y_pred = knn.predict(X_te_s)
        acc = accuracy_score(y_te, y_pred)
        eval_results.append({"Split": split_name, "K": k, "Accuracy": acc})
        if acc > best_acc:
            best_acc = acc
            best_info = {
                "split": split_name, "k": k, "acc": acc,
                "cm": confusion_matrix(y_te, y_pred, labels=knn.classes_),
                "classes": list(knn.classes_)
            }

eval_df = pd.DataFrame(eval_results)

# Split 80:20 untuk simulasi perhitungan manual di Sheet 2 & 3
X_train, X_test, y_train, y_test, fn_train, fn_test = train_test_split(
    X, y, filenames, test_size=0.2, stratify=y, random_state=42
)
train_df = pd.concat([fn_train, y_train, X_train], axis=1).reset_index(drop=True)
test_df = pd.concat([fn_test, y_test, X_test], axis=1).reset_index(drop=True)

# --- 2. INISIALISASI WORKBOOK & STYLING ---
wb = openpyxl.Workbook()

font_title = Font(name="Calibri", size=14, bold=True, color="1F4E78")
font_subtitle = Font(name="Calibri", size=11, bold=True, color="2F5597")
font_header = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
font_bold = Font(name="Calibri", size=10, bold=True, color="000000")
font_regular = Font(name="Calibri", size=10, color="000000")

fill_header = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
fill_subhdr = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
fill_zebra = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")
fill_highlight = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
fill_stat = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
fill_green = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")

thin_side = Side(border_style="thin", color="BFBFBF")
border_all = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
align_left = Alignment(horizontal="left", vertical="center")
align_right = Alignment(horizontal="right", vertical="center")

def style_range(ws, min_col, min_row, max_col, max_row, font=None, fill=None, border=border_all):
    for row in ws.iter_rows(min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col):
        for cell in row:
            if font: cell.font = font
            if fill: cell.fill = fill
            if border: cell.border = border

# --- SHEET 1: 1_Dataset_Asli ---
ws1 = wb.active
ws1.title = "1_Dataset_Asli"
ws1["A1"] = f"DATASET EKSTRAKSI 12 FITUR CITRA RIMPANG ({len(df)} DATA)"
ws1["A1"].font = font_title

for c_idx, h in enumerate(["No", "Filename", "Label"] + FEATURE_COLS, 1):
    c = ws1.cell(row=3, column=c_idx, value=h)
    c.font = font_header; c.fill = fill_header; c.alignment = align_center; c.border = border_all

for r_idx, row in df.iterrows():
    er = r_idx + 4
    ws1.cell(row=er, column=1, value=r_idx + 1).alignment = align_center
    ws1.cell(row=er, column=2, value=row["filename"]).alignment = align_left
    ws1.cell(row=er, column=3, value=row["label"]).alignment = align_center
    for f_idx, col in enumerate(FEATURE_COLS, 4):
        c = ws1.cell(row=er, column=f_idx, value=float(row[col]))
        c.number_format = "0.0000"; c.alignment = align_right
    style_range(ws1, 1, er, 15, er, font=font_regular, fill=(fill_zebra if r_idx % 2 == 1 else None))

stat_start = len(df) + 5
for idx, (label_s, func) in enumerate([("MIN", "MIN"), ("MAX", "MAX"), ("AVERAGE", "AVERAGE"), ("STDEV", "STDEV.S")]):
    r = stat_start + idx
    ws1.cell(row=r, column=3, value=label_s).alignment = align_center
    for c_idx in range(4, 16):
        col_let = get_column_letter(c_idx)
        c = ws1.cell(row=r, column=c_idx, value=f"={func}({col_let}4:{col_let}{len(df)+3})")
        c.number_format = "0.0000"; c.alignment = align_right
    style_range(ws1, 3, r, 15, r, font=font_bold, fill=fill_stat)

ws1.freeze_panes = "D4"
ws1.auto_filter.ref = f"A3:O{len(df)+3}"

# --- SHEET 2: 2_Normalisasi_MinMax ---
ws2 = wb.create_sheet("2_Normalisasi_MinMax")
ws2["A1"] = "NORMALISASI MIN-MAX SCALER (SPLIT 80:20 — FIT PADA DATA LATIH)"
ws2["A1"].font = font_title
ws2["A2"] = "Rumus Aktif: X_norm = (X - MIN_Latih) / (MAX_Latih - MIN_Latih)"
ws2["A2"].font = font_subtitle

ws2.cell(row=3, column=3, value="Parameter Scaler").font = font_header
ws2.cell(row=3, column=3).fill = fill_subhdr
ws2.cell(row=3, column=3).alignment = align_center
for f_idx, col in enumerate(FEATURE_COLS, 4):
    c = ws2.cell(row=3, column=f_idx, value=col)
    c.font = font_header; c.fill = fill_subhdr; c.alignment = align_center; c.border = border_all

train_start_row = 8
train_end_row = train_start_row + len(train_df) - 1
test_start_row = train_end_row + 1

ws2.cell(row=4, column=3, value="MIN (Data Latih)")
ws2.cell(row=5, column=3, value="MAX (Data Latih)")
for f_idx in range(4, 16):
    col_let = get_column_letter(f_idx)
    c_min = ws2.cell(row=4, column=f_idx, value=f"=MIN({col_let}{train_start_row}:{col_let}{train_end_row})")
    c_max = ws2.cell(row=5, column=f_idx, value=f"=MAX({col_let}{train_start_row}:{col_let}{train_end_row})")
    c_min.number_format = "0.0000"; c_max.number_format = "0.0000"
style_range(ws2, 3, 4, 15, 5, font=font_bold, fill=fill_stat)

ws2["A6"] = f"DATA ASLI ({len(train_df)} LATIH + {len(test_df)} UJI)"
ws2["A6"].font = font_subtitle
ws2["Q6"] = "HASIL NORMALISASI MIN-MAX (RUMUS AKTIF PER FITUR)"
ws2["Q6"].font = font_subtitle

for c_idx, h in enumerate(["No", "Split", "Label"] + FEATURE_COLS, 1):
    c = ws2.cell(row=7, column=c_idx, value=h)
    c.font = font_header; c.fill = fill_header; c.alignment = align_center; c.border = border_all
for f_idx, col in enumerate(FEATURE_COLS, 17):
    c = ws2.cell(row=7, column=f_idx, value=f"{col}_norm")
    c.font = font_header; c.fill = fill_subhdr; c.alignment = align_center; c.border = border_all

combined_df = pd.concat([train_df.assign(Split="Latih"), test_df.assign(Split="Uji")], ignore_index=True)
for idx, row in combined_df.iterrows():
    r = train_start_row + idx
    ws2.cell(row=r, column=1, value=idx + 1).alignment = align_center
    ws2.cell(row=r, column=2, value=row["Split"]).alignment = align_center
    ws2.cell(row=r, column=3, value=row["label"]).alignment = align_center
    for f_idx, col in enumerate(FEATURE_COLS, 4):
        c_raw = ws2.cell(row=r, column=f_idx, value=float(row[col]))
        c_raw.number_format = "0.0000"; c_raw.alignment = align_right
        raw_let = get_column_letter(f_idx)
        c_norm = ws2.cell(row=r, column=f_idx + 13, value=f"=({raw_let}{r}-{raw_let}$4)/({raw_let}$5-{raw_let}$4)")
        c_norm.number_format = "0.0000"; c_norm.alignment = align_right
    fill = fill_highlight if row["Split"] == "Uji" else (fill_zebra if idx % 2 == 1 else None)
    style_range(ws2, 1, r, 15, r, font=font_regular, fill=fill)
    style_range(ws2, 17, r, 28, r, font=font_regular, fill=fill)

ws2.freeze_panes = "D8"

# --- SHEET 3: 3_Perhitungan_Manual_KNN ---
ws3 = wb.create_sheet("3_Perhitungan_Manual_KNN")
ws3["A1"] = f"PERHITUNGAN MANUAL JARAK EUCLIDEAN KNN PER SETIAP FITUR (1 SAMPEL UJI vs {len(train_df)} DATA LATIH)"
ws3["A1"].font = font_title
ws3["A2"] = "Rumus Euclidean: d = SQRT( SUM( (X_latih_i - X_uji_i)^2 ) ) untuk 12 fitur ternormalisasi"
ws3["A2"].font = font_subtitle

ws3["A4"] = f"DATA UJI YANG DIKLASIFIKASIKAN (Sampel Uji #1 — Baris {test_start_row} pada Sheet 2_Normalisasi_MinMax):"
ws3["A4"].font = font_bold

for c_idx, h in enumerate(["Filename Uji", "Label Aktual"] + [f"{c}_norm" for c in FEATURE_COLS], 2):
    c = ws3.cell(row=5, column=c_idx, value=h)
    c.font = font_header; c.fill = fill_subhdr; c.alignment = align_center; c.border = border_all

ws3.cell(row=6, column=2, value=test_df.loc[0, "filename"]).alignment = align_left
ws3.cell(row=6, column=3, value=f"='2_Normalisasi_MinMax'!C{test_start_row}").alignment = align_center
for f_idx in range(12):
    norm_col_let = get_column_letter(17 + f_idx)
    c = ws3.cell(row=6, column=4 + f_idx, value=f"='2_Normalisasi_MinMax'!{norm_col_let}{test_start_row}")
    c.number_format = "0.0000"; c.alignment = align_right
style_range(ws3, 2, 6, 15, 6, font=font_bold, fill=fill_highlight)

ws3["A8"] = "RINGKASAN HASIL VOTING TETANGGA TERDEKAT (RUMUS AKTIF):"
ws3["A8"].font = font_bold
for c_idx, h in enumerate(["Nilai K", "Jumlah Kunyit", "Jumlah Lengkuas", "Jumlah Kencur", "Prediksi KNN (Mayoritas)"], 2):
    c = ws3.cell(row=9, column=c_idx, value=h)
    c.font = font_header; c.fill = fill_header; c.alignment = align_center; c.border = border_all

calc_start_row = 16
calc_end_row = calc_start_row + len(train_df) - 1

for idx, k in enumerate(K_VALUES):
    r = 10 + idx
    ws3.cell(row=r, column=2, value=k).alignment = align_center
    ws3.cell(row=r, column=3, value=f'=COUNTIFS($C${calc_start_row}:$C${calc_end_row},"Kunyit",$R${calc_start_row}:$R${calc_end_row},"<="&B{r})').alignment = align_center
    ws3.cell(row=r, column=4, value=f'=COUNTIFS($C${calc_start_row}:$C${calc_end_row},"Lengkuas",$R${calc_start_row}:$R${calc_end_row},"<="&B{r})').alignment = align_center
    ws3.cell(row=r, column=5, value=f'=COUNTIFS($C${calc_start_row}:$C${calc_end_row},"Kencur",$R${calc_start_row}:$R${calc_end_row},"<="&B{r})').alignment = align_center
    ws3.cell(row=r, column=6, value=f'=IF(AND(C{r}>=D{r},C{r}>=E{r}),"Kunyit",IF(AND(D{r}>=C{r},D{r}>=E{r}),"Lengkuas","Kencur"))').alignment = align_center
    style_range(ws3, 2, r, 6, r, font=font_bold, fill=fill_green)

ws3["A14"] = "TABEL PERHITUNGAN SELISIH KUADRAT PER FITUR: (X_latih - X_uji)^2"
ws3["A14"].font = font_subtitle
calc_hdrs = (
    ["No", "Filename Latih", "Label Latih"]
    + [f"({c})²" for c in FEATURE_COLS]
    + ["Jumlah Kuadrat (SUM)", "Jarak Euclidean (SQRT)", "Peringkat (RANK)"]
)
for c_idx, h in enumerate(calc_hdrs, 1):
    c = ws3.cell(row=15, column=c_idx, value=h)
    c.font = font_header; c.fill = fill_header; c.alignment = align_center; c.border = border_all

for idx in range(len(train_df)):
    r = calc_start_row + idx
    s2_row = train_start_row + idx
    ws3.cell(row=r, column=1, value=idx + 1).alignment = align_center
    ws3.cell(row=r, column=2, value=train_df.loc[idx, "filename"]).alignment = align_left
    ws3.cell(row=r, column=3, value=f"='2_Normalisasi_MinMax'!C{s2_row}").alignment = align_center

    for f_idx in range(12):
        s2_norm_col = get_column_letter(17 + f_idx)
        test_ref_col = get_column_letter(4 + f_idx)
        c_sq = ws3.cell(row=r, column=4 + f_idx, value=f"=('2_Normalisasi_MinMax'!{s2_norm_col}{s2_row}-{test_ref_col}$6)^2")
        c_sq.number_format = "0.0000"; c_sq.alignment = align_right

    c_sum = ws3.cell(row=r, column=16, value=f"=SUM(D{r}:O{r})")
    c_sum.number_format = "0.0000"; c_sum.alignment = align_right

    c_dist = ws3.cell(row=r, column=17, value=f"=SQRT(P{r})")
    c_dist.number_format = "0.0000"; c_dist.alignment = align_right

    c_rank = ws3.cell(row=r, column=18, value=f"=RANK(Q{r},$Q${calc_start_row}:$Q${calc_end_row},1)")
    c_rank.number_format = "0"; c_rank.alignment = align_center

    style_range(ws3, 1, r, 18, r, font=font_regular, fill=(fill_zebra if idx % 2 == 1 else None))

ws3.conditional_formatting.add(
    f"Q{calc_start_row}:Q{calc_end_row}",
    ColorScaleRule(start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50, mid_color="FFEB84", end_type="max", end_color="F8696B")
)
ws3.freeze_panes = "D16"

# --- SHEET 4: 4_Evaluasi_Model ---
ws4 = wb.create_sheet("4_Evaluasi_Model")
ws4["A1"] = "RINGKASAN EVALUASI MODEL KNN (EUCLIDEAN)"
ws4["A1"].font = font_title
ws4["A3"] = "1. Perbandingan Akurasi Berdasarkan Rasio Split & Nilai K"
ws4["A3"].font = font_subtitle

piv = eval_df.pivot(index="K", columns="Split", values="Accuracy") * 100
for c_idx, h in enumerate(["Nilai K", "Split 70:30 (%)", "Split 80:20 (%)"], 1):
    c = ws4.cell(row=4, column=c_idx, value=h)
    c.font = font_header; c.fill = fill_header; c.alignment = align_center; c.border = border_all

for idx, k in enumerate(K_VALUES):
    r = 5 + idx
    ws4.cell(row=r, column=1, value=f"K = {k}").alignment = align_center
    c1 = ws4.cell(row=r, column=2, value=round(float(piv.loc[k, "70:30"]), 2))
    c2 = ws4.cell(row=r, column=3, value=round(float(piv.loc[k, "80:20"]), 2))
    c1.number_format = "0.00"; c2.number_format = "0.00"
    style_range(ws4, 1, r, 3, r, font=font_regular, fill=(fill_zebra if idx % 2 == 1 else None))

ws4["A11"] = f"2. Confusion Matrix Model Terbaik (Split {best_info['split']}, K = {best_info['k']}, Akurasi = {best_info['acc']*100:.2f}%)"
ws4["A11"].font = font_subtitle
classes = best_info["classes"]
ws4.cell(row=12, column=1, value="Aktual \\ Prediksi").font = font_header
ws4.cell(row=12, column=1).fill = fill_subhdr
ws4.cell(row=12, column=1).alignment = align_center
for idx, cls in enumerate(classes, 2):
    c = ws4.cell(row=12, column=idx, value=cls)
    c.font = font_header; c.fill = fill_subhdr; c.alignment = align_center

cm = best_info["cm"]
for r_idx, cls in enumerate(classes):
    r = 13 + r_idx
    ws4.cell(row=r, column=1, value=cls).font = font_bold
    ws4.cell(row=r, column=1).alignment = align_center
    ws4.cell(row=r, column=1).border = border_all
    for c_idx in range(len(classes)):
        c = ws4.cell(row=r, column=2 + c_idx, value=int(cm[r_idx, c_idx]))
        c.alignment = align_center
        c.font = font_bold if r_idx == c_idx else font_regular
        c.fill = fill_green if r_idx == c_idx else PatternFill(fill_type=None)
        c.border = border_all

chart = BarChart()
chart.type = "col"; chart.style = 10
chart.title = "Perbandingan Akurasi KNN (%)"
chart.y_axis.title = "Akurasi (%)"; chart.x_axis.title = "Nilai K"
chart.y_axis.scaling.min = 80; chart.y_axis.scaling.max = 100
data_ref = Reference(ws4, min_col=2, min_row=4, max_col=3, max_row=8)
cats_ref = Reference(ws4, min_col=1, min_row=5, max_row=8)
chart.add_data(data_ref, titles_from_data=True)
chart.set_categories(cats_ref)
chart.width = 14; chart.height = 9
ws4.add_chart(chart, "E3")

for ws in wb.worksheets:
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val = str(cell.value) if cell.value is not None else ""
            max_len = max(max_len, 12 if val.startswith("=") else len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 34)

wb.save(OUTPUT_XLSX)
print(f"File Excel perhitungan manual tersimpan -> {OUTPUT_XLSX}")