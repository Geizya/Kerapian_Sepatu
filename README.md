# Analisis Kerapian Sepatu Lab (14 Fitur RGB & GLCM — Hybrid `XGBoost` + `QT-SVC`)

Aplikasi web berbasis **FastAPI + Uvicorn + HTML/JS** menggunakan model hibrida **`XGBClassifier` + `QuantileTransformer(uniform)-SVC`** untuk mendeteksi kondisi sepatu (**`berantakan`** dan **`rapi`** saja) melalui unggahan gambar, kamera laptop *real-time*, maupun kamera **ESP32-CAM OV3660 (`ShoeSense-CAM`)**, lengkap dengan peringatan suara `pengingat.mp3` dan kontrol LED indikator ESP32.

## Fitur & Label yang Digunakan (Tetap 14 Fitur & 2 Label)

- **Label**: `berantakan`, `rapi`
- **14 Fitur Citra** (`256×256`, *Gray-World White Balance*, *denoising* ringan `GaussianBlur(3×3, 0.6)`, `CLAHE(2.0, 8×8)`, kuantisasi GLCM `64` level):
  1. Statistik warna RGB (9 fitur): `mean_R`, `mean_G`, `mean_B`, `std_R`, `std_G`, `std_B`, `skew_R`, `skew_G`, `skew_B`
  2. Tekstur GLCM jarak `1` dirata-ratakan pada 4 sudut (`0°, 45°, 90°, 135°`) agar invarian orientasi *portrait/landscape* (5 fitur): `energi`, `entropy`, `contras`, `korelasi`, `homogenitas`

## Arsitektur Model & Performa Terverifikasi

- **Dataset Murni `berantakan` & `rapi`**: `171` citra unik (`93` `berantakan`, `78` `rapi`, `34` `group_id`) setelah deduplikasi MD5 (`fitur_dataset_rapi_berantakan.csv` & `output/fitur_citra.csv` berdimensi `(171, 17)`). Kelas diseimbangkan **1:1** (`1.116` sampel latih penuh / `900` pada holdout) dengan augmentasi `Aug6` (`orig`, `esp_jpg` `640×480` JPEG Q=72, `flip`, `blur`, `wide`, `zoom` `72%`).
- **Model Hibrida (`VotingClassifier(voting="soft", weights=[1, 4])`)**:
  - `XGBClassifier(n_estimators=220, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_lambda=8.0, reg_alpha=0.5, min_child_weight=4)`
  - `Pipeline(QuantileTransformer(n_quantiles=150, output_distribution="uniform"), SVC(C=1.2, kernel="rbf", probability=True))`
  - *Threshold* default: **`0.58`**
- **Holdout Group-Split (`80/20`, `128 asli / 900 latih seimbang -> 43 uji`)**: Akurasi **86.05%** (`Recall berantakan: 94%`, `Recall rapi: 80%`, `Precision rapi: 95%`, `Macro F1: 86%`)
- **Evaluasi 5-Fold `StratifiedGroupKFold` (`threshold = 0.58`, bebas *group leakage*)**:
  - **Citra Normal**: Akurasi **70.76%** | *Recall* `berantakan`: **64.52%** | *Recall* `rapi`: **78.21%** (`Balanced Accuracy` **71.36%**, `Macro F1` **70.76%**, `Standard 5-Fold CV` **73.10%**)
  - **Resolusi `640×480`**: Akurasi **71.93%** | *Recall* `rapi`: **74.36%**
  - **Webcam `640` + Blur**: Akurasi **73.10%** | *Recall* `berantakan`: **78.49%** | *Recall* `rapi`: **66.67%**
  - **Close-Up (`Zoom 72%`)**: Akurasi **67.25%** | *Recall* `rapi`: **71.79%**
  - **Sudut Lebar (*Wide FOV*)**: Akurasi **53.80%** | *Recall* `rapi`: **62.82%**
- **Artefak Produksi**: `output/artifacts/model_14_fitur.pkl`

## Struktur Program Utama

- `app.py` — Backend FastAPI (`/`, `/api/health`, `/api/predict`, `/api/esp32/discover`, `/api/esp32/status`, `/api/esp32/capture-predict`, `/api/esp32/led`, `/audio/pengingat.mp3`)
- `static/index.html` — Web UI 3 tab (**Upload Gambar**, **Kamera Real-Time**, dan **ESP32-CAM (ShoeSense)**)
- `progres_foto_psd (1).ipynb` — Notebook eksplorasi, ekstraksi 14 fitur, evaluasi CV/Holdout, dan pelatihan model
- `capture_esp32.py` — Script CLI ambil 20–30 foto sampel per kelas dari ESP32-CAM ke `foto-psd/`
- `retrain_esp32.py` — Script CLI *retrain* cepat model hibrida setelah menambah sampel foto ESP32-CAM

## Menjalankan Aplikasi Web

### 1. Lokal Python (Port `8000`) — *Disarankan untuk Wi-Fi + UDP Auto-Discover ESP32*
```powershell
pip install -r requirements.txt
python app.py
```
Akses di `http://127.0.0.1:8000`.

### 2. Docker Compose (Port `8082`)
```powershell
docker compose up -d --build
```
Akses di `http://localhost:8082`.

## Integrasi & Adaptasi ESP32-CAM (`ShoeSense-CAM`)

1. **Pakai Langsung di Web UI**: Sambungkan laptop ke Wi-Fi Hotspot `ShoeSense-CAM` (atau Wi-Fi kelas yang sama), buka tab **ESP32-CAM (ShoeSense)**, klik **Cari Otomatis** (UDP port `4210` + `http://192.168.4.1` + `http://shoesense-cam.local`), lalu klik **Ambil Foto & Prediksi dari ESP32**. LED belakang ESP32 otomatis menyala (`on`) jika hasil **`berantakan`** dan mati (`off`) jika **`rapi`**.
2. **Ambil Sampel & Retrain Cepat untuk Kamera OV3660**:
   ```powershell
   python capture_esp32.py --kelas rapi --jumlah 25
   python capture_esp32.py --kelas berantakan --jumlah 25 --manual
   python retrain_esp32.py
   ```
   *(Jika memakai Docker, jalankan ulang `docker compose up -d --build` setelah `retrain_esp32.py` selesai.)*
