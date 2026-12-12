import cv2
import numpy as np
import pandas as pd
import os
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops

# --- KONFIGURASI ---
DATASET_DIR = "foto_dataset"
CLASSES = ["Kunyit", "Lengkuas", "Kencur"]
IMG_SIZE = (256, 256)
OUTPUT_CSV = "fitur_rimpang.csv"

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
    _, hsv, mask, segmented, contour = segment_rhizome(img_bgr)
    
    if contour is None or cv2.contourArea(contour) == 0:
        return None

    # 1. 6 Fitur Warna (HSV pada area mask saja)
    obj_pixels = hsv[mask == 255]
    h_mean, s_mean, v_mean = np.mean(obj_pixels, axis=0)
    h_std, s_std, v_std = np.std(obj_pixels, axis=0)

    # 2. 4 Fitur Tekstur (GLCM pada bounding box objek)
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

    return {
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

# --- PROSES SELURUH DATASET ---
data_rows = []

for cls in CLASSES:
    cls_path = os.path.join(DATASET_DIR, cls)
    files = sorted([f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    for f in files:
        img_path = os.path.join(cls_path, f)
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[WARNING] Gagal membaca: {img_path}")
            continue
            
        feats = extract_12_features(img_bgr)
        if feats is not None:
            row = {"filename": f, "label": cls}
            row.update(feats)
            data_rows.append(row)
        else:
            print(f"[WARNING] Kontur tidak ditemukan: {img_path}")

df = pd.DataFrame(data_rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\nEkstraksi selesai! Total data tersimpan: {len(df)} baris -> {OUTPUT_CSV}")
print("\nJumlah data per kelas:")
print(df['label'].value_counts())
print("\nCek nilai kosong (NaN):", df.isnull().sum().sum())