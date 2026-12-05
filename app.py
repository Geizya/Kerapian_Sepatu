import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os

os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")

from pathlib import Path
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "output" / "artifacts" / "model_14_fitur.pkl"
AUDIO_PATH = BASE_DIR / "pengingat.mp3"
HTML_PATH = BASE_DIR / "static" / "index.html"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
DEFAULT_ESP32_URL = "http://192.168.4.1"
ESP32_UDP_PORT = 4210
ESP32_DISCOVER_MSG = b"SHOESENSE_DISCOVER"

DEFAULT_FEATURE_NAMES = [
    "mean_R", "mean_G", "mean_B",
    "std_R", "std_G", "std_B",
    "skew_R", "skew_G", "skew_B",
    "energi", "entropy", "contras", "korelasi", "homogenitas",
]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

if not ARTIFACT_PATH.exists():
    raise FileNotFoundError(f"Artefak model tidak ditemukan: {ARTIFACT_PATH}")

artifact = joblib.load(ARTIFACT_PATH)
FEATURE_NAMES = list(artifact.get("feature_names", DEFAULT_FEATURE_NAMES))
IMG_SIZE = tuple(artifact.get("img_size", (256, 256)))
GLCM_LEVELS = int(artifact.get("glcm_levels", 64))
DEFAULT_THRESHOLD = float(artifact.get("alert_threshold", 0.58))
PIPELINE = artifact["pipeline"]

app = FastAPI(title="Analisis Kerapian Sepatu Lab (14 Fitur RGB & GLCM)")


def parse_roi(roi_str: str | None, w: int, h: int):
    if not roi_str or not roi_str.strip():
        return None
    raw_parts = [x.strip() for x in roi_str.split(",") if x.strip()]
    if len(raw_parts) != 4:
        raise HTTPException(status_code=400, detail="Format ROI harus 'x1,y1,x2,y2'")
    try:
        parts = [float(x) for x in raw_parts]
    except ValueError:
        raise HTTPException(status_code=400, detail="Nilai ROI harus berupa angka")

    x1, y1, x2, y2 = parts
    if min(parts) >= 0.0 and max(parts) <= 1.0 and (x2 - x1) <= 1.0 and (y2 - y1) <= 1.0:
        x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h

    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        raise HTTPException(status_code=400, detail="Koordinat ROI tidak valid (x2 <= x1 atau y2 <= y1)")
    return (x1, y1, x2, y2)


def apply_gray_world_wb(img_bgr: np.ndarray) -> np.ndarray:
    """Menyeimbangkan pencahayaan ruangan dengan Gray-World White Balance."""
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    mb, mg, mr = b.mean() + 1e-6, g.mean() + 1e-6, r.mean() + 1e-6
    k = (mb + mg + mr) / 3.0
    balanced = cv2.merge([b * k / mb, g * k / mg, r * k / mr])
    return np.clip(balanced, 0, 255).astype(np.uint8)


def extract_14_features(img_bgr: np.ndarray) -> list[float]:
    """Mengekstrak tepat 14 fitur (9 statistik RGB + 5 tekstur GLCM)."""
    img_resized = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img_wb = apply_gray_world_wb(img_resized)
    img_rgb = cv2.cvtColor(img_wb, cv2.COLOR_BGR2RGB)

    r_ch, g_ch, b_ch = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
    mean_r, mean_g, mean_b = float(np.mean(r_ch)), float(np.mean(g_ch)), float(np.mean(b_ch))
    std_r, std_g, std_b = float(np.std(r_ch)), float(np.std(g_ch)), float(np.std(b_ch))
    skew_r = float(skew(r_ch.flatten()))
    skew_g = float(skew(g_ch.flatten()))
    skew_b = float(skew(b_ch.flatten()))

    gray = cv2.cvtColor(img_wb, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)
    if GLCM_LEVELS < 256:
        gray_q = np.clip((gray_eq.astype(np.float32) * (GLCM_LEVELS / 256.0)).astype(np.uint8), 0, GLCM_LEVELS - 1)
    else:
        gray_q = gray_eq
    glcm = graycomatrix(
        gray_q, distances=[1], angles=GLCM_ANGLES, levels=GLCM_LEVELS, symmetric=True, normed=True
    )

    energi = float(np.mean(graycoprops(glcm, "energy")))
    contras = float(np.mean(graycoprops(glcm, "contrast")))
    korelasi = float(np.mean(graycoprops(glcm, "correlation")))
    homogenitas = float(np.mean(graycoprops(glcm, "homogeneity")))
    ents = [
        float(-np.sum(glcm[:, :, 0, ai] * np.log2(glcm[:, :, 0, ai] + 1e-10)))
        for ai in range(len(GLCM_ANGLES))
    ]
    entropy = float(np.mean(ents))

    return [
        mean_r, mean_g, mean_b,
        std_r, std_g, std_b,
        skew_r, skew_g, skew_b,
        energi, entropy, contras, korelasi, homogenitas,
    ]


def predict_frame(img_bgr: np.ndarray, roi_str: str | None = None, threshold: float = DEFAULT_THRESHOLD) -> dict:
    t0 = time.perf_counter()
    threshold = max(0.05, min(0.99, float(threshold)))
    h, w = img_bgr.shape[:2]
    roi = parse_roi(roi_str, w, h)
    if roi is not None:
        x1, y1, x2, y2 = roi
        img_bgr = img_bgr[y1:y2, x1:x2]

    feats = extract_14_features(img_bgr)
    proba = PIPELINE.predict_proba(np.array([feats], dtype=np.float64))[0]
    raw_classes = list(PIPELINE.classes_)
    if raw_classes == [0, 1]:
        classes = [str(c) for c in artifact.get("categories", ["berantakan", "rapi"])]
    else:
        classes = [str(c) for c in raw_classes]
    prob_map = {c: float(p) for c, p in zip(classes, proba)}
    prob_messy = prob_map.get("berantakan", 0.0)
    prob_neat = prob_map.get("rapi", 0.0)

    is_messy = prob_messy >= threshold
    label = "berantakan" if is_messy else "rapi"
    confidence = prob_messy if is_messy else prob_neat

    return {
        "label": label,
        "confidence_pct": round(confidence * 100.0, 2),
        "prob_berantakan": round(prob_messy, 4),
        "prob_rapi": round(prob_neat, 4),
        "should_alert": bool(is_messy),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "num_features": len(feats),
    }


@app.get("/")
def index():
    if not HTML_PATH.exists():
        raise HTTPException(status_code=404, detail="Halaman static/index.html tidak ditemukan")
    return FileResponse(HTML_PATH)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": "Hybrid XGBoost + QT(uniform)-SVC Ensemble [14 Fitur RGB & GLCM]",
        "num_features": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "categories": list(artifact.get("categories", ["berantakan", "rapi"])),
        "cv_group_accuracy": round(float(artifact.get("cv_group_accuracy", 0.0)) * 100, 2),
        "default_threshold": DEFAULT_THRESHOLD,
        "audio_ready": AUDIO_PATH.exists(),
    }


@app.get("/audio/pengingat.mp3")
def audio():
    if not AUDIO_PATH.exists():
        raise HTTPException(status_code=404, detail="pengingat.mp3 tidak ditemukan")
    return FileResponse(AUDIO_PATH, media_type="audio/mpeg")


@app.post("/api/predict")
def predict(
    file: UploadFile = File(...),
    threshold: float = Form(DEFAULT_THRESHOLD),
    roi: str | None = Form(None),
):
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar melebihi batas 15 MB")
    if not data:
        raise HTTPException(status_code=400, detail="File gambar kosong")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid")
    return predict_frame(img, roi_str=roi, threshold=threshold)


def normalize_esp32_url(raw_url: str | None) -> str:
    """Validasi dan normalkan URL dasar ESP32-CAM menjadi scheme://host[:port]."""
    text = (raw_url or DEFAULT_ESP32_URL).strip()
    if not text:
        text = DEFAULT_ESP32_URL
    if "://" not in text:
        text = f"http://{text}"
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="URL ESP32-CAM tidak valid (contoh: http://192.168.4.1)")
    return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")


def http_get_esp32(full_url: str, timeout: float = 5.0) -> bytes:
    """Ambil respons HTTP GET dari ESP32-CAM lewat backend Python."""
    req = urllib.request.Request(full_url, headers={"User-Agent": "ShoeSense-WebApp/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(MAX_UPLOAD_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gagal menghubungi ESP32-CAM di {full_url}: {exc}",
        ) from exc


def probe_esp32_status(base_url: str, source: str, timeout: float = 1.5) -> dict | None:
    """Cek endpoint /status milik ESP32-CAM dan kembalikan ringkasan info."""
    try:
        raw = http_get_esp32(f"{base_url}/status", timeout=timeout)
        info = json.loads(raw.decode("utf-8", errors="replace"))
        if not isinstance(info, dict):
            return None
        return {
            "url": base_url,
            "source": source,
            "device_id": info.get("device_id"),
            "camera_ready": bool(info.get("camera_ready", True)),
            "ip": info.get("ip"),
            "rssi": info.get("rssi"),
        }
    except Exception:
        return None


def udp_discover_esp32(timeout_sec: float = 1.2) -> list[dict]:
    """Kirim broadcast UDP port 4210 berisi SHOESENSE_DISCOVER untuk mencari ESP32-CAM di Wi-Fi."""
    found: dict[str, dict] = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.35)
        try:
            sock.bind(("", 0))
            sock.sendto(ESP32_DISCOVER_MSG, ("255.255.255.255", ESP32_UDP_PORT))
        except OSError:
            return []

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                info = json.loads(data.decode("utf-8", errors="replace"))
                if not isinstance(info, dict):
                    info = {}
            except ValueError:
                info = {}
            ip = str(info.get("ip") or addr[0]).strip()
            if not ip:
                continue
            url = f"http://{ip}"
            found[url] = {
                "url": url,
                "source": "udp_4210",
                "device_id": info.get("device_id"),
                "camera_ready": info.get("camera_ready"),
                "ip": ip,
                "rssi": info.get("rssi"),
            }
    return list(found.values())


def send_esp32_led(base_url: str, state: str, timeout: float = 2.5) -> dict:
    """Kirim perintah menyalakan/mematikan LED indikator ke ESP32-CAM."""
    if state not in ("on", "off"):
        raise HTTPException(status_code=400, detail="Parameter state LED harus 'on' atau 'off'")
    raw = http_get_esp32(f"{base_url}/led?state={state}", timeout=timeout)
    text = raw.decode("utf-8", errors="replace").strip()
    return {"url": base_url, "led_state": state, "response": text or "ok"}


@app.get("/api/esp32/discover")
def esp32_discover():
    """Cari ESP32-CAM otomatis lewat UDP broadcast 4210 serta cek 192.168.4.1 & shoesense-cam.local."""
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_udp = pool.submit(udp_discover_esp32, 1.2)
        fut_ap = pool.submit(probe_esp32_status, "http://192.168.4.1", "hotspot_ap", 1.4)
        fut_mdns = pool.submit(probe_esp32_status, "http://shoesense-cam.local", "mdns", 1.4)

        udp_list = fut_udp.result()
        ap_res = fut_ap.result()
        mdns_res = fut_mdns.result()

    candidates: list[dict] = []
    seen_urls: set[str] = set()
    for item in [*udp_list, ap_res, mdns_res]:
        if item and item["url"] not in seen_urls:
            seen_urls.add(item["url"])
            candidates.append(item)

    return {
        "found": len(candidates) > 0,
        "best_url": candidates[0]["url"] if candidates else None,
        "candidates": candidates,
    }


@app.get("/api/esp32/status")
def esp32_status(url: str = DEFAULT_ESP32_URL):
    base_url = normalize_esp32_url(url)
    raw = http_get_esp32(f"{base_url}/status", timeout=3.0)
    try:
        info = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Respons /status ESP32-CAM bukan JSON valid") from exc
    return {"url": base_url, "status": info}


@app.post("/api/esp32/led")
def esp32_led(
    url: str = Form(DEFAULT_ESP32_URL),
    state: str = Form(...),
):
    base_url = normalize_esp32_url(url)
    return send_esp32_led(base_url, state.strip().lower())


@app.post("/api/esp32/capture-predict")
def esp32_capture_predict(
    url: str = Form(DEFAULT_ESP32_URL),
    threshold: float = Form(DEFAULT_THRESHOLD),
    roi: str | None = Form(None),
    auto_led: bool = Form(True),
):
    """Tarik JPEG dari {ESP32_URL}/capture di backend, jalankan prediksi, lalu kontrol LED ESP32."""
    base_url = normalize_esp32_url(url)
    jpg_bytes = http_get_esp32(f"{base_url}/capture", timeout=6.0)
    if not jpg_bytes or len(jpg_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=502, detail="Respons gambar dari ESP32-CAM kosong atau terlalu besar")

    img = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise HTTPException(status_code=502, detail="Data dari ESP32-CAM bukan JPEG yang valid")

    result = predict_frame(img, roi_str=roi, threshold=threshold)
    target_led = "on" if result["should_alert"] else "off"

    led_synced = False
    led_error = None
    if auto_led:
        try:
            send_esp32_led(base_url, target_led, timeout=2.5)
            led_synced = True
        except HTTPException as exc:
            led_error = exc.detail

    b64_img = base64.b64encode(jpg_bytes).decode("ascii")
    h, w = img.shape[:2]
    return {
        **result,
        "esp32_url": base_url,
        "image_width": int(w),
        "image_height": int(h),
        "image_base64": f"data:image/jpeg;base64,{b64_img}",
        "led_state": target_led if auto_led else None,
        "led_synced": led_synced,
        "led_error": led_error,
    }


def wait_and_open_browser(host: str, port: int, stop_event: threading.Event):
    deadline = time.monotonic() + 10.0
    while not stop_event.is_set() and time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, port)) == 0:
                webbrowser.open(f"http://{host}:{port}")
                return
        stop_event.wait(0.25)


if __name__ == "__main__":
    import uvicorn

    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", "8000"))
    print(f"\nServer Analisis Sepatu (14 Fitur) -> http://{HOST}:{PORT}", flush=True)

    stop_browser = threading.Event()
    if "--no-browser" not in sys.argv:
        threading.Thread(
            target=wait_and_open_browser,
            args=(HOST, PORT, stop_browser),
            daemon=True,
        ).start()

    try:
        uvicorn.run(app, host=HOST, port=PORT, log_level="info")
    except KeyboardInterrupt:
        pass
    except SystemExit as exc:
        if exc.code not in (None, 0):
            print(f"ERROR: Server gagal berjalan (kemungkinan port {PORT} sudah dipakai).", flush=True)
            sys.exit(exc.code)
    finally:
        stop_browser.set()
        print("Server dihentikan.", flush=True)