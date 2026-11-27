"""Motor de cálculo de métricas neuropsicológicas CPT-II y exportación CSV."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

PERSEVERATION_THRESHOLD_MS = 100.0
INVALID_OMISSION_RATIO = 300 / 360  # Regla equivalente a Raw Score Omissions >= 300


@dataclass(frozen=True)
class TrialResult:
    """Resultado registrado en un ensayo individual."""

    trial_index: int
    block: int
    subblock: int
    isi_ms: int
    stimulus_duration_ms: int
    letter: str
    stimulus_code: int
    is_nogo: bool
    rt_ms: float | None  # None o < 0 indica ausencia de respuesta

    @property
    def responded(self) -> bool:
        return self.rt_ms is not None and self.rt_ms >= 0


@dataclass(frozen=True)
class CPTMetrics:
    """Métricas crudas estándar del Conners' CPT-II."""

    participant_id: str
    total_trials: int
    assessment_duration_ms: int
    assessment_status: int
    is_valid_session: bool
    n_go_trials: int
    n_nogo_trials: int
    n_hits: int
    raw_omissions: int
    percent_omissions: float
    raw_commissions: int
    percent_commissions: float
    raw_hit_rt: float
    raw_hit_se: float
    raw_var_se: float
    raw_dprime: float
    raw_beta: float
    raw_perseverations: int
    percent_perseverations: float
    raw_hit_rt_block: float
    raw_hit_se_block: float
    raw_hit_rt_isi: float
    raw_hit_se_isi: float


def _linear_slope(x: list[float], y: list[float]) -> float:
    """Pendiente de regresión lineal simple cuando hay >= 2 puntos válidos."""
    pairs = [(xi, yi) for xi, yi in zip(x, y, strict=True) if not math.isnan(yi)]
    if len(pairs) < 2:
        return 0.0
    xs = np.array([p[0] for p in pairs], dtype=float)
    ys = np.array([p[1] for p in pairs], dtype=float)
    if np.allclose(xs, xs[0]):
        return 0.0
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)


def trials_to_dataframe(trials: list[TrialResult]) -> pd.DataFrame:
    """Convierte la lista de resultados ensayo por ensayo a un DataFrame."""
    rows = []
    for t in trials:
        outcome = _classify_trial(t)
        rows.append(
            {
                "trial_index": t.trial_index,
                "block": t.block,
                "subblock": t.subblock,
                "isi_ms": t.isi_ms,
                "letter": t.letter,
                "stimulus_code": t.stimulus_code,
                "is_nogo": t.is_nogo,
                "responded": t.responded,
                "rt_ms": t.rt_ms if t.responded else np.nan,
                "outcome": outcome,
            }
        )
    return pd.DataFrame(rows)


def _classify_trial(trial: TrialResult) -> str:
    if (
        trial.responded
        and trial.rt_ms is not None
        and trial.rt_ms < PERSEVERATION_THRESHOLD_MS
    ):
        return "Perseveration"
    if trial.is_nogo:
        return "Commission" if trial.responded else "Correct Inhibition"
    return "Hit" if trial.responded else "Omission"


def compute_cpt_metrics(
    trials: list[TrialResult],
    participant_id: str = "1",
    assessment_duration_ms: int = 0,
) -> CPTMetrics:
    """Calcula todas las métricas crudas del CPT-II a partir de los ensayos."""
    if not trials:
        raise ValueError("La lista de ensayos no puede estar vacía.")

    go_trials = [t for t in trials if not t.is_nogo]
    nogo_trials = [t for t in trials if t.is_nogo]

    # Omisiones: ensayos Go sin respuesta
    raw_omissions = sum(1 for t in go_trials if not t.responded)
    percent_omissions = (raw_omissions / len(go_trials) * 100.0) if go_trials else 0.0

    # Comisiones: ensayos No-Go ('X') con respuesta
    raw_commissions = sum(1 for t in nogo_trials if t.responded)
    percent_commissions = (
        (raw_commissions / len(nogo_trials) * 100.0) if nogo_trials else 0.0
    )

    # Perseveraciones: respuestas anticipatorias (< 100 ms)
    raw_perseverations = sum(
        1
        for t in trials
        if t.responded and t.rt_ms is not None and t.rt_ms < PERSEVERATION_THRESHOLD_MS
    )
    percent_perseverations = raw_perseverations / len(trials) * 100.0

    # Hits válidos: ensayos Go respondidos con RT >= 100 ms
    valid_hit_rts = [
        float(t.rt_ms)
        for t in go_trials
        if t.responded and t.rt_ms is not None and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
    ]
    n_hits = len(valid_hit_rts)
    if n_hits > 0:
        raw_hit_rt = float(np.mean(valid_hit_rts))
        raw_hit_se = (
            float(np.std(valid_hit_rts, ddof=1) / math.sqrt(n_hits))
            if n_hits > 1
            else 0.0
        )
    else:
        raw_hit_rt = 0.0
        raw_hit_se = 0.0

    # Variabilidad de SE entre sub-bloques
    subblocks = sorted({t.subblock for t in trials})
    subblock_ses: list[float] = []
    for sb in subblocks:
        sb_rts = [
            float(t.rt_ms)
            for t in go_trials
            if t.subblock == sb
            and t.responded
            and t.rt_ms is not None
            and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
        ]
        if len(sb_rts) > 1:
            subblock_ses.append(float(np.std(sb_rts, ddof=1) / math.sqrt(len(sb_rts))))
    raw_var_se = float(np.std(subblock_ses, ddof=1)) if len(subblock_ses) > 1 else 0.0

    # Teoría de Detección de Señales: d' y Beta (corrección log-lineal de Hautus)
    n_go = len(go_trials)
    n_nogo = len(nogo_trials)
    go_hits_for_sdt = n_go - raw_omissions
    hit_rate = (go_hits_for_sdt + 0.5) / (n_go + 1.0)
    fa_rate = (raw_commissions + 0.5) / (n_nogo + 1.0)
    z_hit = float(norm.ppf(hit_rate))
    z_fa = float(norm.ppf(fa_rate))
    raw_dprime = z_hit - z_fa
    raw_beta = float(math.exp((z_fa**2 - z_hit**2) / 2.0))

    # Cambios por Bloque (HitRTBlock, HitSEBlock)
    blocks = sorted({t.block for t in trials})
    block_rts: list[float] = []
    block_ses: list[float] = []
    for blk in blocks:
        blk_rts = [
            float(t.rt_ms)
            for t in go_trials
            if t.block == blk
            and t.responded
            and t.rt_ms is not None
            and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
        ]
        if blk_rts:
            block_rts.append(float(np.mean(blk_rts)))
            block_ses.append(
                float(np.std(blk_rts, ddof=1) / math.sqrt(len(blk_rts)))
                if len(blk_rts) > 1
                else 0.0
            )
        else:
            block_rts.append(math.nan)
            block_ses.append(math.nan)

    raw_hit_rt_block = _linear_slope([float(b) for b in blocks], block_rts)
    raw_hit_se_block = _linear_slope([float(b) for b in blocks], block_ses)

    # Cambios por ISI (HitRTIsi, HitSEIsi) sobre niveles 1, 2, 3 (1s, 2s, 4s)
    isi_levels = sorted({t.isi_ms for t in trials})
    isi_rts: list[float] = []
    isi_ses: list[float] = []
    for isi in isi_levels:
        i_rts = [
            float(t.rt_ms)
            for t in go_trials
            if t.isi_ms == isi
            and t.responded
            and t.rt_ms is not None
            and t.rt_ms >= PERSEVERATION_THRESHOLD_MS
        ]
        if i_rts:
            isi_rts.append(float(np.mean(i_rts)))
            isi_ses.append(
                float(np.std(i_rts, ddof=1) / math.sqrt(len(i_rts)))
                if len(i_rts) > 1
                else 0.0
            )
        else:
            isi_rts.append(math.nan)
            isi_ses.append(math.nan)

    raw_hit_rt_isi = _linear_slope(
        [float(i + 1) for i in range(len(isi_levels))], isi_rts
    )
    raw_hit_se_isi = _linear_slope(
        [float(i + 1) for i in range(len(isi_levels))], isi_ses
    )

    # Validez de sesión (equivalente a Raw Score Omissions < 300 en 360 ensayos)
    omission_ratio = (raw_omissions / len(trials)) if trials else 1.0
    is_valid_session = omission_ratio < INVALID_OMISSION_RATIO
    assessment_status = 3 if is_valid_session else 0

    return CPTMetrics(
        participant_id=str(participant_id),
        total_trials=len(trials),
        assessment_duration_ms=int(assessment_duration_ms),
        assessment_status=assessment_status,
        is_valid_session=is_valid_session,
        n_go_trials=n_go,
        n_nogo_trials=n_nogo,
        n_hits=n_hits,
        raw_omissions=raw_omissions,
        percent_omissions=percent_omissions,
        raw_commissions=raw_commissions,
        percent_commissions=percent_commissions,
        raw_hit_rt=raw_hit_rt,
        raw_hit_se=raw_hit_se,
        raw_var_se=raw_var_se,
        raw_dprime=raw_dprime,
        raw_beta=raw_beta,
        raw_perseverations=raw_perseverations,
        percent_perseverations=percent_perseverations,
        raw_hit_rt_block=raw_hit_rt_block,
        raw_hit_se_block=raw_hit_se_block,
        raw_hit_rt_isi=raw_hit_rt_isi,
        raw_hit_se_isi=raw_hit_se_isi,
    )


def export_arc_compatible_csv(
    trials: list[TrialResult],
    metrics: CPTMetrics,
) -> bytes:
    """Genera un CSV (';', utf-8-sig) compatible con ARC_project."""
    headers: list[str] = [
        "ID",
        "Assessment Status",
        "Assessment Duration",
        "Type",
        "LastTrial",
    ]
    row: dict[str, Any] = {
        "ID": metrics.participant_id,
        "Assessment Status": metrics.assessment_status,
        "Assessment Duration": metrics.assessment_duration_ms,
        "Type": 6 if metrics.total_trials == 360 else 2,
        "LastTrial": metrics.total_trials,
    }

    trial_map = {t.trial_index: t for t in trials}
    max_trials = max(360, metrics.total_trials)
    for idx in range(1, max_trials + 1):
        t_col = f"Trial{idx}"
        r_col = f"Response{idx}"
        headers.extend([t_col, r_col])
        t = trial_map.get(idx)
        if t is None:
            row[t_col] = ""
            row[r_col] = ""
        else:
            row[t_col] = t.stimulus_code
            row[r_col] = (
                int(round(t.rt_ms)) if (t.responded and t.rt_ms is not None) else -1
            )

    summary_fields = {
        "Raw Score Omissions": metrics.raw_omissions,
        "Percent Omissions": round(metrics.percent_omissions, 6),
        "Raw Score Commissions": metrics.raw_commissions,
        "Percent Commissions": round(metrics.percent_commissions, 6),
        "Raw Score HitRT": round(metrics.raw_hit_rt, 6),
        "Raw Score HitSE": round(metrics.raw_hit_se, 6),
        "Raw Score VarSE": round(metrics.raw_var_se, 6),
        "Raw Score DPrime": round(metrics.raw_dprime, 6),
        "Raw Score Beta": round(metrics.raw_beta, 6),
        "Raw Score Perseverations": metrics.raw_perseverations,
        "Percent Perseverations": round(metrics.percent_perseverations, 6),
        "Raw Score HitRTBlock": round(metrics.raw_hit_rt_block, 6),
        "Raw Score HitSEBlock": round(metrics.raw_hit_se_block, 6),
        "Raw Score HitRTIsi": round(metrics.raw_hit_rt_isi, 6),
        "Raw Score HitSEIsi": round(metrics.raw_hit_se_isi, 6),
    }
    headers.extend(summary_fields.keys())
    row.update(summary_fields)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=headers, delimiter=";")
    writer.writeheader()
    writer.writerow(row)
    return buf.getvalue().encode("utf-8-sig")
