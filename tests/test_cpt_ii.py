"""Pruebas unitarias para el protocolo CPT-II, motor de métricas y exportación CSV."""

import csv
import io
from pathlib import Path

import plotly.graph_objects as go

from cpt_ii.classifier import FEATURE_COLS, extract_mls_features, predict_adhd_profile
from cpt_ii.protocol import CPTMode, generate_cpt_session
from cpt_ii.report import (
    build_classification_guide,
    build_html_report,
    build_reading_interpretations,
    build_variables_glossary,
    detect_share_base_url,
    generate_qr_png,
    load_session_snapshot,
    save_session_snapshot,
)
from cpt_ii.scoring import (
    TrialResult,
    compute_cpt_metrics,
    export_arc_compatible_csv,
)
from cpt_ii.storage import (
    SessionRepository,
    age_years_to_group,
    generate_unique_participant_id,
    sessions_to_summary_dataframe,
)


def test_full_protocol_structure() -> None:
    trials = generate_cpt_session(mode=CPTMode.FULL, seed=123)
    assert len(trials) == 360
    assert sum(1 for t in trials if t.is_nogo) == 36
    assert sum(1 for t in trials if not t.is_nogo) == 324

    for blk in range(1, 7):
        blk_trials = [t for t in trials if t.block == blk]
        assert len(blk_trials) == 60
        assert {t.isi_ms for t in blk_trials} == {1000, 2000, 4000}


def test_demo_protocol_structure() -> None:
    trials = generate_cpt_session(mode=CPTMode.DEMO, seed=7)
    assert len(trials) == 60
    assert sum(1 for t in trials if t.is_nogo) == 6
    assert sum(1 for t in trials if not t.is_nogo) == 54


def test_scoring_metrics_and_validity() -> None:
    specs = generate_cpt_session(mode=CPTMode.DEMO, seed=42)
    results: list[TrialResult] = []
    for i, s in enumerate(specs):
        if s.is_nogo:
            # 1 comisión en el primer No-Go
            rt = (
                320.0
                if i == next(j for j, x in enumerate(specs) if x.is_nogo)
                else None
            )
        elif i == 0:
            # 1 perseveración (< 100 ms)
            rt = 75.0
        elif i == 1:
            # 1 omisión
            rt = None
        else:
            rt = 350.0 + (s.block - 1) * 20.0
        results.append(
            TrialResult(
                trial_index=s.trial_index,
                block=s.block,
                subblock=s.subblock,
                isi_ms=s.isi_ms,
                stimulus_duration_ms=s.stimulus_duration_ms,
                letter=s.letter,
                stimulus_code=s.stimulus_code,
                is_nogo=s.is_nogo,
                rt_ms=rt,
            )
        )

    metrics = compute_cpt_metrics(
        results, participant_id="99", assessment_duration_ms=140000
    )
    assert metrics.is_valid_session is True
    assert metrics.assessment_status == 3
    assert metrics.raw_commissions == 1
    assert metrics.raw_perseverations == 1
    assert metrics.raw_omissions == 1
    assert metrics.raw_hit_rt > 350.0
    assert metrics.raw_hit_rt_block > 0.0
    assert metrics.raw_dprime > 0.0


def test_invalid_session_high_omissions() -> None:
    specs = generate_cpt_session(mode=CPTMode.FULL, seed=1)
    results = [
        TrialResult(
            trial_index=s.trial_index,
            block=s.block,
            subblock=s.subblock,
            isi_ms=s.isi_ms,
            stimulus_duration_ms=s.stimulus_duration_ms,
            letter=s.letter,
            stimulus_code=s.stimulus_code,
            is_nogo=s.is_nogo,
            rt_ms=None,
        )
        for s in specs
    ]
    metrics = compute_cpt_metrics(results, participant_id="invalid")
    assert metrics.raw_omissions == 324
    assert metrics.is_valid_session is False
    assert metrics.assessment_status == 0


def test_arc_compatible_csv_export() -> None:
    specs = generate_cpt_session(mode=CPTMode.DEMO, seed=5)
    results = [
        TrialResult(
            trial_index=s.trial_index,
            block=s.block,
            subblock=s.subblock,
            isi_ms=s.isi_ms,
            stimulus_duration_ms=s.stimulus_duration_ms,
            letter=s.letter,
            stimulus_code=s.stimulus_code,
            is_nogo=s.is_nogo,
            rt_ms=None if s.is_nogo else 380.0,
        )
        for s in specs
    ]
    metrics = compute_cpt_metrics(
        results, participant_id="42", assessment_duration_ms=120000
    )
    raw_bytes = export_arc_compatible_csv(results, metrics)
    text = raw_bytes.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter=";")
    row = next(reader)

    assert row["ID"] == "42"
    assert row["Assessment Status"] == "3"
    assert row["LastTrial"] == "60"
    assert "Trial1" in row and "Response1" in row
    assert "Trial360" in row and "Response360" in row
    assert row["Raw Score Omissions"] == "0"
    assert row["Raw Score Commissions"] == "0"
    assert float(row["Raw Score HitRT"]) == 380.0


def test_mls_classification_integration() -> None:
    specs = generate_cpt_session(mode=CPTMode.DEMO, seed=11)
    results = [
        TrialResult(
            trial_index=s.trial_index,
            block=s.block,
            subblock=s.subblock,
            isi_ms=s.isi_ms,
            stimulus_duration_ms=s.stimulus_duration_ms,
            letter=s.letter,
            stimulus_code=s.stimulus_code,
            is_nogo=s.is_nogo,
            rt_ms=None if s.is_nogo else 370.0 + (s.block - 1) * 15.0,
        )
        for s in specs
    ]

    feats = extract_mls_features(results, sex=1, age_group=2)
    assert tuple(feats.keys()) == FEATURE_COLS
    assert feats["SEX"] == 1.0
    assert feats["AGE"] == 2.0
    assert feats["fatigue_rt_diff"] == 15.0

    pred = predict_adhd_profile(results, sex=1, age_group=2)
    assert pred.predicted_class in (0, 1)
    assert abs((pred.probability_adhd + pred.probability_control) - 1.0) < 1e-6
    assert pred.risk_level in ("Bajo", "Moderado / Limítrofe", "Elevado")
    assert len(pred.feature_importances) == len(FEATURE_COLS)


def test_qr_snapshot_and_html_report(tmp_path: Path) -> None:
    specs = generate_cpt_session(mode=CPTMode.DEMO, seed=3)
    results = [
        TrialResult(
            trial_index=s.trial_index,
            block=s.block,
            subblock=s.subblock,
            isi_ms=s.isi_ms,
            stimulus_duration_ms=s.stimulus_duration_ms,
            letter=s.letter,
            stimulus_code=s.stimulus_code,
            is_nogo=s.is_nogo,
            rt_ms=None if s.is_nogo else 390.0,
        )
        for s in specs
    ]

    save_session_snapshot(
        tmp_path,
        session_key="cpt2_test_1",
        trials=results,
        participant_id="test_1",
        duration_ms=90000,
        sex=0,
        age_group=2,
    )
    loaded = load_session_snapshot(tmp_path, "cpt2_test_1")
    assert loaded is not None
    assert loaded["participant_id"] == "test_1"
    assert len(loaded["trials"]) == len(results)

    qr_bytes = generate_qr_png("http://192.168.1.50:8501/?session=cpt2_test_1")
    assert qr_bytes.startswith(b"\x89PNG")

    metrics = compute_cpt_metrics(
        results, participant_id="test_1", assessment_duration_ms=90000
    )
    pred = predict_adhd_profile(results, sex=0, age_group=2)
    fig = go.Figure(data=[go.Scatter(x=[1, 2], y=[390, 400])])
    html_bytes = build_html_report(metrics, pred, [("Prueba", fig)])
    html_text = html_bytes.decode("utf-8")
    assert "Reporte CPT-II" in html_text
    assert "Evaluación del Modelo (MLS_project)" in html_text
    assert "Interpretación de tus Lecturas y Gráficas" in html_text
    assert (
        "¿Qué significa cada clasificación, probabilidad y nivel orientativo?"
        in html_text
    )
    assert len(build_classification_guide()) >= 5
    assert len(build_reading_interpretations(metrics, pred)) >= 5
    assert "Glosario de Variables y Biomarcadores" in html_text
    assert "hit_rt_cv" in html_text
    assert 'src="https://cdn.plot.ly' not in html_text
    assert len(html_bytes) > 500_000
    assert any(g["variable"] == "hit_rt_cv" for g in build_variables_glossary())


def test_unique_ids_and_repository_fallback(tmp_path: Path) -> None:
    ids = {generate_unique_participant_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(pid.startswith("CPT-") for pid in ids)
    assert age_years_to_group(22) == 1
    assert age_years_to_group(35) == 2
    assert age_years_to_group(45) == 3
    assert age_years_to_group(55) == 4

    specs = generate_cpt_session(mode=CPTMode.DEMO, seed=9)
    results = [
        TrialResult(
            trial_index=s.trial_index,
            block=s.block,
            subblock=s.subblock,
            isi_ms=s.isi_ms,
            stimulus_duration_ms=s.stimulus_duration_ms,
            letter=s.letter,
            stimulus_code=s.stimulus_code,
            is_nogo=s.is_nogo,
            rt_ms=None if s.is_nogo else 385.0,
        )
        for s in specs
    ]
    pid = generate_unique_participant_id()
    metrics = compute_cpt_metrics(
        results, participant_id=pid, assessment_duration_ms=80000
    )
    pred = predict_adhd_profile(results, sex=1, age_group=1)

    repo = SessionRepository(
        sessions_dir=tmp_path,
        mongo_uri="mongodb://127.0.0.1:29999",
        timeout_ms=100,
    )
    assert repo.is_mongo_available() is False
    session_key, csv_path, mongo_saved = repo.save_session(
        trials=results,
        metrics=metrics,
        classification=pred,
        sex=1,
        age_group=1,
        mode="demo",
        consent_accepted=True,
        consent_timestamp="2026-11-26T20:00:00+00:00",
        age_years=24,
        diagnosed_adhd="Sí",
        on_medication="Sí",
        contact_info="ana@ejemplo.com",
    )
    assert mongo_saved is False
    assert csv_path.exists()

    loaded = repo.load_session(session_key)
    assert loaded is not None
    assert loaded["participant_id"] == pid
    assert loaded["age_years"] == 24
    assert loaded["diagnosed_adhd"] == "Sí"
    assert loaded["on_medication"] == "Sí"
    assert loaded["contact_info"] == "ana@ejemplo.com"
    assert len(loaded["trials"]) == len(results)

    sessions, source = repo.list_sessions()
    assert source == "local"
    assert len(sessions) == 1
    summary_df = sessions_to_summary_dataframe(sessions)
    assert len(summary_df) == 1
    assert summary_df.iloc[0]["participant_id"] == pid
    assert summary_df.iloc[0]["diagnosed_adhd"] == "Sí"
    assert summary_df.iloc[0]["on_medication"] == "Sí"
    assert summary_df.iloc[0]["contact_info"] == "ana@ejemplo.com"

    assert repo.delete_session(session_key) is True
    assert repo.delete_session(session_key) is False
    sessions_after, _ = repo.list_sessions()
    assert sessions_after == []


def test_simulated_session_is_not_persisted(tmp_path: Path) -> None:
    import pytest

    specs = generate_cpt_session(mode=CPTMode.DEMO, seed=9)
    results = [
        TrialResult(
            trial_index=s.trial_index,
            block=s.block,
            subblock=s.subblock,
            isi_ms=s.isi_ms,
            stimulus_duration_ms=s.stimulus_duration_ms,
            letter=s.letter,
            stimulus_code=s.stimulus_code,
            is_nogo=s.is_nogo,
            rt_ms=None if s.is_nogo else 385.0,
        )
        for s in specs
    ]
    metrics = compute_cpt_metrics(results, participant_id="sim_1")
    repo = SessionRepository(
        sessions_dir=tmp_path, mongo_uri="mongodb://127.0.0.1:29999"
    )

    with pytest.raises(ValueError, match="simuladas"):
        repo.save_session(
            trials=results,
            metrics=metrics,
            classification=None,
            sex=0,
            age_group=1,
            mode="demo",
            consent_accepted=True,
            consent_timestamp="2026-11-26T20:00:00+00:00",
            is_simulated=True,
        )

    assert list(tmp_path.iterdir()) == []


def test_local_only_repository_and_container_qr_url(
    tmp_path: Path, monkeypatch: object
) -> None:
    import pytest

    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    # Sin MONGO_URI explícita: modo local directo sin intentar conexión
    monkeypatch.delenv("MONGO_URI", raising=False)
    repo = SessionRepository(sessions_dir=tmp_path, mongo_uri="")
    assert repo.has_mongo_configured() is False
    assert repo.is_mongo_available() is False

    # CPT_PUBLIC_URL tiene prioridad máxima
    monkeypatch.setenv("CPT_PUBLIC_URL", "http://192.168.1.44:8501/")
    assert detect_share_base_url("localhost:8501") == "http://192.168.1.44:8501"
    monkeypatch.delenv("CPT_PUBLIC_URL", raising=False)

    # Dentro de un contenedor, localhost no debe sustituirse por IP bridge 172.x
    monkeypatch.setattr("cpt_ii.report.is_running_in_container", lambda: True)
    assert detect_share_base_url("localhost:8501") == "http://localhost:8501"
    assert detect_share_base_url(None) == "http://localhost:8501"
