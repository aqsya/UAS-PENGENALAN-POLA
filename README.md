# Klasifikasi Jenis Rimpang (Kunyit, Lengkuas, Kencur) Menggunakan KNN

Sistem klasifikasi citra rimpang berbasis ekstraksi 12 fitur (6 fitur warna HSV, 4 fitur tekstur GLCM, dan 2 fitur bentuk morfologi) dengan algoritma *K-Nearest Neighbors* (KNN).

## Struktur Proyek
- `foto_dataset/` : Dataset 300 citra rimpang (100 Kunyit, 100 Lengkuas, 100 Kencur)
- `ekstraksi_fitur.py` : Segmentasi citra (HSV + Otsu + Morfologi) dan ekstraksi 12 fitur ke `fitur_rimpang.csv`
- `train_knn.py` : Evaluasi model KNN (Train-Test Split 70:30, 80:20, dan Stratified 5-Fold Cross Validation)
- `export_excel.py` : Ekspor perhitungan manual jarak Euclidean dan *voting* ke `Perhitungan_Manual_KNN_Rimpang.xlsx`
- `gui.py` : Aplikasi GUI untuk pengujian klasifikasi citra baru secara interaktif

## Cara Menjalankan
1. Instal dependensi: `pip install -r requirements.txt`
2. Ekstraksi fitur: `python ekstraksi_fitur.py`
3. Pelatihan & evaluasi model: `python train_knn.py`
4. Jalankan aplikasi GUI: `python gui.py`