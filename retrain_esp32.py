"""Retrain cepat model XGBoost (14 fitur RGB & GLCM) dengan adaptasi foto ESP32-CAM."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import time
import warnings

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "foto-psd"
OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_ARTIFACT = OUTPUT_DIR / "artifacts" / "model_14_fitur.pkl"

CATEGORIES = ["berantakan", "rapi"]  # 0 = berantakan, 1 = rapi
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
FEATURE_NAMES = [
    "mean_R", "mean_G", "mean_B",
    "std_R", "std_G", "std_B",
    "skew_R", "skew_G", "skew_B",
    "energi", "entropy", "contras", "korelasi", "homogenitas",
]
IMG_SIZE = (256, 256)
GLCM_LEVELS = 64
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

XGB_PARAMS = {
    "n_estimators": 220,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 8.0,
    "reg_alpha": 0.5,
    "min_child_weight": 4,
    "eval_metric": "logloss",
    "n_jobs": 1,
}
SVC_PARAMS = {"C": 1.2, "kernel": "rbf", "probability": True, "random_state": 41}
QT_PARAMS = {"n_quantiles": 150, "output_distribution": "uniform", "random_state": 41}


def extract_group_id(filename: str) -> str:
    match = re.match(r"^(\d+-\d+)", filename)
    if match:
        return match.group(1)
    return filename.split("_")[0]


def apply_gray_world_wb(img_bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    mb, mg, mr = b.mean() + 1e-6, g.mean() + 1e-6, r.mean() + 1e-6
    k = (mb + mg + mr) / 3.0
    balanced = cv2.merge([b * k / mb, g * k / mg, r * k / mr])
    return np.clip(balanced, 0, 255).astype(np.uint8)


def extract_14_features(img_bgr: np.ndarray) -> list[float] | None:
    if img_bgr is None or img_bgr.size == 0:
        return None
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
    gray_eq = CLAHE.apply(gray)
    gray_q = np.clip((gray_eq.astype(np.float32) * (GLCM_LEVELS / 256.0)).astype(np.uint8), 0, GLCM_LEVELS - 1)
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


def sim_esp32_jpeg(im: np.ndarray) -> np.ndarray:
    """Simulasi kompresi JPEG 640x480 khas sensor OV3660 agar foto HP membantu adaptasi."""
    sm = cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", sm, [cv2.IMWRITE_JPEG_QUALITY, 72])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def sim_blur(im: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA), (3, 3), 0.7)


def sim_wide(im: np.ndarray, div: int = 4) -> np.ndarray:
    h, w = im.shape[:2]
    pad = cv2.copyMakeBorder(im, h // div, h // div, w // div, w // div, cv2.BORDER_REPLICATE)
    return cv2.resize(pad, (640, 480), interpolation=cv2.INTER_AREA)


def sim_zoom(im: np.ndarray, frac: float = 0.72) -> np.ndarray:
    h, w = im.shape[:2]
    nh, nw = int(h * frac), int(w * frac)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    return cv2.resize(im[y0:y0 + nh, x0:x0 + nw], (640, 480), interpolation=cv2.INTER_AREA)


def build_hybrid_ensemble() -> VotingClassifier:
    xgb = XGBClassifier(**XGB_PARAMS, random_state=41)
    qt_svc = Pipeline([
        ("qt", QuantileTransformer(**QT_PARAMS)),
        ("svc", SVC(**SVC_PARAMS)),
    ])
    return VotingClassifier(
        estimators=[("xgb", xgb), ("qt_svc", qt_svc)],
        voting="soft",
        weights=[1, 4],
    )


def load_dataset(esp32_weight: float):
    records = []
    seen_hashes = {}

    for label in CATEGORIES:
        folder = DATA_DIR / label
        if not folder.exists():
            continue
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS)
        for p in files:
            if p.name.lower().startswith("kosong") or p.name == "24-179 rapi 1.jpeg":
                continue
            file_md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if file_md5 in seen_hashes:
                continue
            seen_hashes[file_md5] = str(p)
            records.append({
                "file_name": p.name,
                "file_path": str(p),
                "label": label,
                "group_id": extract_group_id(p.name),
                "md5": file_md5,
                "is_esp32": p.name.lower().startswith("esp32"),
            })

    df_inv = pd.DataFrame(records)
    fnames = df_inv["file_name"].values
    burst_idx = [i for i, fn in enumerate(fnames) if "BURST0020" in fn]
    drop_names = {"24-145 Rapi 2.jpg", "24-087 rapi 1.jpeg"} | {fnames[i] for i in burst_idx[2:]}
    df_inv["use_in_train"] = ~df_inv["file_name"].isin(drop_names)

    aug_names = ["esp_jpg", "flip", "blur", "wide", "zoom"]
    rows = []
    aug_buckets = {k: [] for k in aug_names}
    weights_base = []

    for _, item in df_inv.iterrows():
        im = cv2.imread(item["file_path"])
        feats = extract_14_features(im)
        if feats is None:
            continue
        rows.append(feats + [item["label"], item["group_id"], item["file_name"]])
        weights_base.append(esp32_weight if item["is_esp32"] else 1.0)
        augs = {
            "esp_jpg": sim_esp32_jpeg(im),
            "flip": cv2.flip(im, 1),
            "blur": sim_blur(im),
            "wide": sim_wide(im, 4),
            "zoom": sim_zoom(im, 0.72),
        }
        for k, vim in augs.items():
            aug_buckets[k].append(extract_14_features(vim))

    df_feat = pd.DataFrame(rows, columns=FEATURE_NAMES + ["label", "group_id", "file_name"])
    aug_arrays = {k: np.array(v, dtype=np.float64) for k, v in aug_buckets.items()}
    return df_inv, df_feat, aug_arrays, np.array(weights_base, dtype=np.float64), aug_names


def assemble_train(tr_idx, X_orig, y_bin, aug_arrays, aug_names, use_in_train, weights_base):
    tr_use = [i for i in tr_idx if use_in_train[i]]
    expanded_use = []
    for i in tr_use:
        rep = max(1, int(round(float(weights_base[i]))))
        expanded_use.extend([i] * rep)

    X_list = [X_orig[expanded_use]] + [aug_arrays[k][expanded_use] for k in aug_names]
    y_list = [y_bin[expanded_use]] * (1 + len(aug_names))

    # Penyeimbangan 1:1 kelas rapi dan berantakan
    n_m = sum(1 for i in expanded_use if y_bin[i] == 0)
    n_r = sum(1 for i in expanded_use if y_bin[i] == 1)
    if n_m > n_r and n_r > 0:
        r_pool = [i for i in expanded_use if y_bin[i] == 1]
        extra = np.random.RandomState(41).choice(r_pool, size=n_m - n_r, replace=True)
        X_list.append(X_orig[extra]); y_list.append(y_bin[extra])
        for k in aug_names:
            X_list.append(aug_arrays[k][extra]); y_list.append(y_bin[extra])
    elif n_r > n_m and n_m > 0:
        m_pool = [i for i in expanded_use if y_bin[i] == 0]
        extra = np.random.RandomState(41).choice(m_pool, size=n_r - n_m, replace=True)
        X_list.append(X_orig[extra]); y_list.append(y_bin[extra])
        for k in aug_names:
            X_list.append(aug_arrays[k][extra]); y_list.append(y_bin[extra])

    return np.vstack(X_list), np.concatenate(y_list)


def main():
    parser = argparse.ArgumentParser(
        description="Retrain cepat model XGBoost 14 fitur setelah menambah sampel ESP32-CAM."
    )
    parser.add_argument("--bobot-esp32", type=float, default=3.0, help="Bobot latih untuk foto ESP32-CAM (default: 3.0)")
    parser.add_argument("--threshold", type=float, default=0.58, help="Ambang deteksi berantakan (default: 0.58)")
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT, help="Path output artefak .pkl")
    parser.add_argument("--skip-csv", action="store_true", help="Jangan menimpa file CSV dataset")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== Memuat Dataset & Ekstraksi 14 Fitur (Termasuk Sampel ESP32-CAM) ===")
    df_inv, df_feat, aug_arrays, weights_base, aug_names = load_dataset(args.bobot_esp32)

    n_esp = int(df_inv["is_esp32"].sum())
    print(f"Total citra unik : {len(df_feat)} ({df_feat['label'].value_counts().to_dict()})")
    print(f"Sampel ESP32-CAM : {n_esp} citra (bobot latih = {args.bobot_esp32}x)")

    if not args.skip_csv:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df_inv.to_csv(OUTPUT_DIR / "inventaris_dataset.csv", index=False)
        df_feat.to_csv(BASE_DIR / "fitur_dataset_rapi_berantakan.csv", index=False)
        df_feat.to_csv(OUTPUT_DIR / "fitur_citra.csv", index=False)

    X_orig = df_feat[FEATURE_NAMES].values.astype(np.float64)
    y_bin = (df_feat["label"].values == "rapi").astype(int)
    groups = df_feat["group_id"].values
    use_in_train = df_inv["use_in_train"].values
    y_messy = (y_bin == 0)

    # Evaluasi StratifiedGroupKFold (anti-leakage)
    n_splits = min(5, df_inv["group_id"].nunique())
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y_bin))
    for tr_idx, te_idx in sgkf.split(X_orig, y_bin, groups=groups):
        X_tr, y_tr = assemble_train(tr_idx, X_orig, y_bin, aug_arrays, aug_names, use_in_train, weights_base)
        m = build_hybrid_ensemble()
        m.fit(X_tr, y_tr)
        oof[te_idx] = m.predict_proba(X_orig[te_idx])[:, 0]

    th = args.threshold
    cv_grp_acc = float(accuracy_score(y_messy, oof >= th))
    cv_grp_bal = float(balanced_accuracy_score(y_messy, oof >= th))
    cv_grp_f1 = float(f1_score(y_messy, oof >= th, average="macro"))
    rec_m = float(recall_score(y_messy, oof >= th))
    rec_r = float(recall_score(~y_messy, oof < th))

    print(f"\n5-Fold Group-CV Total : Akurasi={cv_grp_acc*100:.2f}% | Recall Berantakan={rec_m*100:.2f}% | Recall Rapi={rec_r*100:.2f}%")
    if n_esp > 0:
        esp_mask = df_inv["is_esp32"].values
        # Evaluasi tambahan StratifiedKFold khusus sampel ESP32-CAM
        skf_oof = oof.copy()
        if df_inv[esp_mask]["group_id"].nunique() == 1:
            n_skf = min(5, int(np.bincount(y_bin).min()))
            skf = StratifiedKFold(n_splits=n_skf, shuffle=True, random_state=41)
            for tr_s, te_s in skf.split(X_orig, y_bin):
                Xs, ys = assemble_train(tr_s, X_orig, y_bin, aug_arrays, aug_names, use_in_train, weights_base)
                ms = build_hybrid_ensemble(); ms.fit(Xs, ys)
                skf_oof[te_s] = ms.predict_proba(X_orig[te_s])[:, 0]
        esp_acc = float(accuracy_score(y_messy[esp_mask], skf_oof[esp_mask] >= th))
        print(f"Akurasi Uji ESP32-CAM : {esp_acc*100:.2f}% ({int(np.sum(esp_mask))} foto)")

    # Latih model produksi final pada seluruh dataset
    X_all, y_all = assemble_train(
        np.arange(len(X_orig)), X_orig, y_bin, aug_arrays, aug_names, use_in_train, weights_base
    )
    final_model = build_hybrid_ensemble()
    final_model.fit(X_all, y_all)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        backup_path = args.output.with_suffix(".backup.pkl")
        shutil.copy2(args.output, backup_path)

    artifact = {
        "pipeline": final_model,
        "feature_names": FEATURE_NAMES,
        "categories": CATEGORIES,
        "img_size": IMG_SIZE,
        "glcm_levels": GLCM_LEVELS,
        "glcm_angles": [float(a) for a in GLCM_ANGLES],
        "alert_threshold": float(th),
        "cv_group_accuracy": cv_grp_acc,
        "cv_group_balanced_accuracy": cv_grp_bal,
        "cv_group_f1_macro": cv_grp_f1,
        "recall_berantakan_orig": rec_m,
        "recall_rapi_orig": rec_r,
        "model_params": {"ensemble": "Hybrid XGBoost (d3) + QT(uniform)-SVC(C1.2) [1:4]", "xgb": XGB_PARAMS, "svc": SVC_PARAMS, "qt": QT_PARAMS},
        "n_train_samples": int(len(X_all)),
        "n_unique_images": int(len(X_orig)),
        "n_esp32_images": n_esp,
    }
    joblib.dump(artifact, args.output)
    elapsed = time.perf_counter() - t0
    print(f"\nModel berhasil diperbarui ({len(X_all)} sampel latih) dalam {elapsed:.1f} detik.")
    print(f"Artefak tersimpan di: {args.output}")
    print("Catatan: Jalankan 'docker compose up -d --build' jika memakai Docker agar model baru aktif di port 8082.")


if __name__ == "__main__":
    main()
