"""Integración del modelo de clasificación binaria (TDAH vs Control) de MLS_project."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cpt_ii.scoring import PERSEVERATION_THRESHOLD_MS, TrialResult

FEATURE_COLS: tuple[str, ...] = (
    "SEX",
    "AGE",
    "omission_rate",
    "commission_rate",
    "hit_rt_mean",
    "hit_rt_std",
    "hit_rt_cv",
    "fatigue_rt_diff",
)

AGE_GROUP_LABELS: dict[int, str] = {
    1: "Grupo 1 (17–29 años)",
    2: "Grupo 2 (30–39 años)",
    3: "Grupo 3 (40–49 años)",
    4: "Grupo 4 (50+ años)",
}

SEX_LABELS: dict[int, str] = {
    0: "Femenino (0)",
    1: "Masculino (1)",
}

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "best_model.joblib"
)


@dataclass(frozen=True)
class ClassificationResult:
    """Resultado de la evaluación mediante el clasificador de MLS_project."""

    predicted_class: int
    predicted_label: str
    probability_adhd: float
    probability_control: float
    risk_level: str
    features: dict[str, float]
    feature_importances: dict[str, float]
    model_name: str = "RandomForestClassifier (MLS_project)"


@lru_cache(maxsize=2)
def load_mls_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Carga y cachea el pipeline serializado de MLS_project."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {path}. "
            "Asegúrate de incluir models/best_model.joblib."
        )
    return joblib.load(path)


def extract_mls_features(
    trials: list[TrialResult],
    sex: int,
    age_group: int,
) -> dict[str, float]:
    """Extrae los 8 biomarcadores exactos esperados por MLS_project."""
    if not trials:
        raise ValueError("La lista de ensayos no puede estar vacía.")

    go_trials = [t for t in trials if not t.is_nogo]
    nogo_trials = [t for t in trials if t.is_nogo]

    omissions_count = sum(1 for t in go_trials if not t.responded)
    omission_rate = omissions_count / len(go_trials) if go_trials else 0.0

    commissions_count = sum(1 for t in nogo_trials if t.responded)
    commission_rate = commissions_count / len(nogo_trials) if nogo_trials else 0.0

    hit_rts = np.array(
        [
            float(t.rt_ms)
            for t in go_trials
            if t.responded
            and t.rt_ms is not None
            and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
        ],
        dtype=float,
    )
    hit_rt_mean = float(np.mean(hit_rts)) if len(hit_rts) > 0 else 0.0
    hit_rt_std = float(np.std(hit_rts)) if len(hit_rts) > 0 else 0.0
    hit_rt_cv = hit_rt_std / (hit_rt_mean + 1e-6)

    # Fatiga cognitiva: último bloque vs primer bloque (Bloque 6 vs 1 en modo estándar)
    blocks = sorted({t.block for t in trials})
    first_block = blocks[0]
    last_block = blocks[-1]

    b_first_rts = [
        float(t.rt_ms)
        for t in go_trials
        if t.block == first_block
        and t.responded
        and t.rt_ms is not None
        and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
    ]
    b_last_rts = [
        float(t.rt_ms)
        for t in go_trials
        if t.block == last_block
        and t.responded
        and t.rt_ms is not None
        and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
    ]
    b_first_mean = float(np.mean(b_first_rts)) if b_first_rts else 0.0
    b_last_mean = float(np.mean(b_last_rts)) if b_last_rts else 0.0
    fatigue_rt_diff = b_last_mean - b_first_mean

    return {
        "SEX": float(sex),
        "AGE": float(age_group),
        "omission_rate": float(omission_rate),
        "commission_rate": float(commission_rate),
        "hit_rt_mean": hit_rt_mean,
        "hit_rt_std": hit_rt_std,
        "hit_rt_cv": float(hit_rt_cv),
        "fatigue_rt_diff": float(fatigue_rt_diff),
    }


def predict_adhd_profile(
    trials: list[TrialResult],
    sex: int,
    age_group: int,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> ClassificationResult:
    """Evalúa una sesión de CPT-II usando el modelo entrenado de MLS_project."""
    features = extract_mls_features(trials, sex=sex, age_group=age_group)
    x_df = pd.DataFrame([features], columns=list(FEATURE_COLS))

    model = load_mls_model(str(model_path))
    proba = model.predict_proba(x_df)[0]
    prob_control = float(proba[0])
    prob_adhd = float(proba[1])
    pred_class = int(model.predict(x_df)[0])

    if prob_adhd >= 0.65:
        risk_level = "Elevado"
    elif prob_adhd >= 0.35:
        risk_level = "Moderado / Limítrofe"
    else:
        risk_level = "Bajo"

    predicted_label = (
        "Perfil compatible con TDAH (Clase 1)"
        if pred_class == 1
        else "Perfil Control (Clase 0)"
    )

    importances: dict[str, float] = {}
    clf = getattr(model, "named_steps", {}).get("clf")
    if clf is not None and hasattr(clf, "feature_importances_"):
        importances = {
            col: float(imp)
            for col, imp in zip(FEATURE_COLS, clf.feature_importances_, strict=True)
        }

    return ClassificationResult(
        predicted_class=pred_class,
        predicted_label=predicted_label,
        probability_adhd=prob_adhd,
        probability_control=prob_control,
        risk_level=risk_level,
        features=features,
        feature_importances=importances,
    )
