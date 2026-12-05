# Analisis Kerapian Sepatu Lab (14 Fitur RGB & GLCM — `Raw XGBoost`)

Aplikasi web berbasis **FastAPI + Uvicorn** dan **`Raw XGBoost` (`5 × XGBClassifier`, tanpa proyeksi `PCA`)** untuk mendeteksi kondisi sepatu (**`berantakan`** dan **`rapi`** saja) secara *real-time* melalui unggahan gambar atau kamera laptop, dengan peringatan suara `pengingat.mp3`.

## Fitur & Label yang Digunakan (Tetap 14 Fitur & 2 Label)

- **Label**: `berantakan`, `rapi`
- **14 Fitur Citra** (`256×256`, *Gray-World White Balance*, CLAHE `(2.0, 8×8)`):
  1. Statistik warna RGB (9 fitur): `mean_R`, `mean_G`, `mean_B`, `std_R`, `std_G`, `std_B`, `skew_R`, `skew_G`, `skew_B`
  2. Tekstur GLCM jarak `1` dirata-ratakan pada 4 sudut (`0°, 45°, 90°, 135°`) agar invarian orientasi *portrait/landscape* (5 fitur): `energi`, `entropy`, `contras`, `korelasi`, `homogenitas`

## Arsitektur `Raw XGBoost` & Performa Terverifikasi

- **Dataset Murni `berantakan` & `rapi`**: `171` citra (`93` `berantakan`, `78` `rapi`, `34` `group_id`) setelah deduplikasi MD5 dan pengecualian foto lantai tanpa sepatu (`fitur_dataset_rapi_berantakan.csv` & `output/fitur_citra.csv` berdimensi `(171, 17)`). Duplikat lintas-grup dan *burst* berulang disaring pada pelatihan, lalu kelas diseimbangkan **1:1** (`1.116` sampel latih dengan augmentasi `Aug6`: `orig`, `res640`, `flip`, `blur`, `wide`, dan *close-up* `zoom` `72%`).
- **Model (`Raw XGBoost`)**: `VotingClassifier(voting="soft")` berisi 5× **`XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=6.0, reg_alpha=0.4, min_child_weight=3)`** dengan *threshold* **`0.50`** (menghapus `PCA(14)` agar nilai `skew` foto jarak dekat tidak mendistorsi fitur tekstur GLCM).
- **Evaluasi 5-Fold `StratifiedGroupKFold` (`threshold = 0.50`, bebas *group leakage*)**:
  - **Citra Normal**: Akurasi **70.18%** | *Recall* `berantakan`: **64.52%** | *Recall* `rapi`: **76.92%** (`Balanced Accuracy` **70.72%**, `Standard 5-Fold CV` **68.42%**)
  - **Resolusi Kamera `640×480`**: Akurasi **65.50%** | *Recall* `rapi`: **62.82%**
  - **Webcam `640×480` + Blur**: Akurasi **66.08%** | *Recall* `berantakan`: **77.42%** | *Recall* `rapi`: **52.56%**
  - **Sudut Lebar (*Wide FOV*)**: Akurasi **61.40%** | *Recall* `berantakan`: **69.89%** | *Recall* `rapi`: **51.28%**
  - **Close-Up (`Zoom 72%`)**: Akurasi **69.01%** | *Recall* `rapi`: **66.67%**
  - **Holdout Group-Split (`80/20`, `43` uji)**: **62.79%**
- **Artefak Produksi**: `output/artifacts/model_14_fitur.pkl`

## Menjalankan Aplikasi

### 1. Docker Compose (Port `8082`)
```bash
docker compose up -d --build
```
Akses di `http://localhost:8082`.

### 2. Lokal Python (Port `8000`)
```bash
pip install -r requirements.txt
python app.py
```
Akses di `http://127.0.0.1:8000`.
