"""Mengambil 20-30 foto sampel per kelas dari kamera ESP32-CAM OV3660."""

import argparse
from datetime import datetime
from pathlib import Path
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

DEFAULT_URL = "http://192.168.4.1/capture"
DATASET_DIR = Path(__file__).resolve().parent / "foto-psd"
VALID_CLASSES = ("rapi", "berantakan")


def fetch_frame(url: str, timeout: float = 8.0) -> tuple[bytes, int, int]:
    req = urllib.request.Request(url, headers={"User-Agent": "ESP32-Capture/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError("Respons dari ESP32-CAM bukan gambar JPEG yang valid.")
    return data, img.shape[1], img.shape[0]


def capture_samples(
    label: str,
    count: int = 25,
    url: str = DEFAULT_URL,
    delay_sec: float = 0.8,
    manual: bool = False,
) -> list[Path]:
    target_dir = DATASET_DIR / label
    target_dir.mkdir(parents=True, exist_ok=True)

    session_tag = datetime.now().strftime("%Y%m%d-%H%M%S")
    saved_paths: list[Path] = []

    print(f"\n=== Mulai Pengambilan Sampel ESP32-CAM ===")
    print(f"URL Kamera   : {url}")
    print(f"Kelas Target : {label}")
    print(f"Folder Simpan: {target_dir}")
    print(f"Jumlah Foto  : {count} foto\n")

    for idx in range(1, count + 1):
        if manual:
            input(f"[{idx}/{count}] Atur posisi sepatu '{label}', lalu tekan Enter...")

        try:
            raw_bytes, w, h = fetch_frame(url)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            print(f"[{idx}/{count}] GAGAL mengambil foto: {exc}")
            print("Pastikan laptop terhubung ke WiFi ESP32-CAM dan URL dapat diakses.")
            break

        filename = f"esp32-{session_tag}_{label}_{idx:03d}.jpg"
        out_path = target_dir / filename
        out_path.write_bytes(raw_bytes)
        saved_paths.append(out_path)
        print(f"[{idx}/{count}] Tersimpan: {filename} ({w}x{h}, {len(raw_bytes)/1024:.1f} KB)")

        if not manual and idx < count and delay_sec > 0:
            time.sleep(delay_sec)

    print(f"\nSelesai: {len(saved_paths)}/{count} foto '{label}' tersimpan di {target_dir}.")
    return saved_paths


def main():
    parser = argparse.ArgumentParser(
        description="Ambil foto sampel rapi / berantakan langsung dari ESP32-CAM OV3660."
    )
    parser.add_argument("--kelas", choices=VALID_CLASSES, help="Kelas target: 'rapi' atau 'berantakan'")
    parser.add_argument("--jumlah", type=int, default=25, help="Jumlah foto per kelas (default: 25)")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"Endpoint capture ESP32-CAM (default: {DEFAULT_URL})")
    parser.add_argument("--jeda", type=float, default=0.8, help="Jeda antar foto dalam detik (default: 0.8)")
    parser.add_argument("--manual", action="store_true", help="Tunggu tombol Enter sebelum setiap jepretan")
    args = parser.parse_args()

    label = args.kelas
    if not label:
        pilih = input("Pilih kelas yang akan difoto [rapi / berantakan]: ").strip().lower()
        if pilih not in VALID_CLASSES:
            raise SystemExit(f"Kelas tidak valid: '{pilih}'. Gunakan 'rapi' atau 'berantakan'.")
        label = pilih

    count = max(1, min(200, args.jumlah))
    capture_samples(label=label, count=count, url=args.url, delay_sec=args.jeda, manual=args.manual)


if __name__ == "__main__":
    main()
