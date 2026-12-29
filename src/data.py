"""Pemuatan dataset dan preprocessing untuk Tugas Besar JST.

Dua dataset kelompok:
1. Fitness Classification Dataset (Synthetic) - klasifikasi biner ``is_fit``.
2. Body Performance Data - klasifikasi multikelas ``class`` A/B/C/D.

Preprocessing sengaja dibuat eksplisit dan dapat disimpan sebagai JSON
(median imputasi, batas clipping outlier, mean/std scaling) supaya
pipeline yang sama persis dipakai saat training dan saat inferensi
di GUI Streamlit. Semua statistik preprocessing hanya dihitung dari
data training (fit), tidak pernah dari data test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FITNESS_NUMERIC = [
    "age",
    "height_cm",
    "weight_kg",
    "heart_rate",
    "blood_pressure",
    "sleep_hours",
    "nutrition_quality",
    "activity_index",
    "bmi",
]
FITNESS_BINARY = ["smokes", "gender_m"]
FITNESS_FEATURES = FITNESS_NUMERIC + FITNESS_BINARY

BODY_NUMERIC = [
    "age",
    "height_cm",
    "weight_kg",
    "body_fat_pct",
    "diastolic",
    "systolic",
    "grip_force",
    "sit_and_bend_forward_cm",
    "sit_ups_counts",
    "broad_jump_cm",
    "bmi",
]
BODY_BINARY = ["gender_m"]
BODY_FEATURES = BODY_NUMERIC + BODY_BINARY
BODY_CLASSES = ["A", "B", "C", "D"]


def _bmi(height_cm: pd.Series, weight_kg: pd.Series) -> pd.Series:
    """Indeks massa tubuh dari tinggi (cm) dan berat (kg)."""
    height_m = height_cm.astype(float) / 100.0
    return weight_kg.astype(float) / (height_m**2)


def fitness_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah fitness menjadi matriks fitur 11 kolom.

    - ``smokes`` yang tipenya campur (0, 1, "yes", "no") diseragamkan
      menjadi biner 1 = merokok, 0 = tidak merokok.
    - ``gender`` menjadi ``gender_m`` (1 = M, 0 = F).
    - ``bmi`` ditambahkan sebagai feature engineering.
    - Nilai kosong pada ``sleep_hours`` dibiarkan NaN; imputasi median
      dilakukan pada tahap fit_preprocessor agar tidak ada kebocoran
      informasi dari data test.
    """
    out = pd.DataFrame(index=df.index)
    for col in FITNESS_NUMERIC:
        if col == "bmi":
            out[col] = _bmi(df["height_cm"], df["weight_kg"])
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    smokes = df["smokes"].astype(str).str.strip().str.lower()
    out["smokes"] = smokes.map({"yes": 1.0, "1": 1.0, "1.0": 1.0,
                                 "no": 0.0, "0": 0.0, "0.0": 0.0})
    out["gender_m"] = (df["gender"].astype(str).str.strip().str.upper() == "M").astype(float)
    return out[FITNESS_FEATURES]


def load_fitness(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    X = fitness_frame(df)
    y = df["is_fit"].astype(int).to_numpy()
    return X, y


def body_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah body performance menjadi matriks fitur 12 kolom.

    Nilai 0 pada tekanan darah, gripForce, dan broad jump tidak masuk
    akal secara fisiologis, sehingga diperlakukan sebagai missing value
    dan diimputasi median data training. Nilai 0 pada sit-ups tetap
    dipertahankan karena memang mungkin terjadi.
    """
    rename = {
        "body fat_%": "body_fat_pct",
        "gripForce": "grip_force",
        "sit and bend forward_cm": "sit_and_bend_forward_cm",
        "sit-ups counts": "sit_ups_counts",
        "broad jump_cm": "broad_jump_cm",
    }
    df = df.rename(columns=rename)
    out = pd.DataFrame(index=df.index)
    for col in BODY_NUMERIC:
        if col == "bmi":
            out[col] = _bmi(df["height_cm"], df["weight_kg"])
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["diastolic", "systolic", "grip_force", "broad_jump_cm"]:
        out.loc[out[col] == 0, col] = np.nan
    out["gender_m"] = (df["gender"].astype(str).str.strip().str.upper() == "M").astype(float)
    return out[BODY_FEATURES]


def load_body(path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(path)
    X = body_frame(df)
    mapping = {label: i for i, label in enumerate(BODY_CLASSES)}
    y = df["class"].astype(str).str.strip().str.upper().map(mapping).astype(int).to_numpy()
    return X, y


def fit_preprocessor(X: pd.DataFrame, numeric_cols: list[str]) -> dict:
    """Hitung statistik preprocessing dari data training saja.

    Untuk setiap kolom numerik: median (imputasi), persentil 1 dan 99
    (clipping outlier), serta mean dan std setelah imputasi+clipping
    (standardisasi). Kolom biner dibiarkan bernilai 0/1.
    """
    stats = {}
    for col in numeric_cols:
        series = X[col].astype(float)
        median = float(series.median())
        filled = series.fillna(median)
        lo = float(filled.quantile(0.01))
        hi = float(filled.quantile(0.99))
        clipped = filled.clip(lo, hi)
        mean = float(clipped.mean())
        std = float(clipped.std(ddof=0))
        if std == 0.0:
            std = 1.0
        stats[col] = {"median": median, "clip_lo": lo, "clip_hi": hi,
                      "mean": mean, "std": std}
    return {"features": list(X.columns), "numeric": list(numeric_cols),
            "stats": stats}


def transform(X: pd.DataFrame, preprocessor: dict) -> np.ndarray:
    """Terapkan preprocessing yang sudah di-fit ke data apa pun."""
    out = np.zeros((len(X), len(preprocessor["features"])), dtype=np.float64)
    for j, col in enumerate(preprocessor["features"]):
        values = pd.to_numeric(X[col], errors="coerce").astype(float)
        if col in preprocessor["stats"]:
            s = preprocessor["stats"][col]
            values = values.fillna(s["median"]).clip(s["clip_lo"], s["clip_hi"])
            values = (values - s["mean"]) / s["std"]
        else:
            values = values.fillna(0.0)
        out[:, j] = values.to_numpy(dtype=np.float64)
    return out


def save_preprocessor(preprocessor: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(preprocessor, indent=2), encoding="utf-8")


def load_preprocessor(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
