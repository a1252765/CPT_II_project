"""Aplicación principal de Streamlit para la prueba CPT-II."""

from __future__ import annotations

import random
from datetime import UTC, datetime
from pathlib import Path

import streamlit as st

from cpt_ii.classifier import SEX_LABELS, predict_adhd_profile
from cpt_ii.component import cpt_ii_runner
from cpt_ii.dashboard import render_dashboard
from cpt_ii.protocol import CPTMode, TrialSpec, generate_cpt_session
from cpt_ii.scoring import TrialResult, compute_cpt_metrics
from cpt_ii.storage import (
    SessionRepository,
    age_years_to_group,
    generate_unique_participant_id,
)

SESSIONS_DIR = Path(__file__).parent / "data" / "sessions"


def _simulate_results(
    specs: list[TrialSpec], seed: int = 42
) -> tuple[list[TrialResult], int]:
    """Genera una sesión simulada realista para explorar el dashboard sin esperar."""
    rng = random.Random(seed)
    results: list[TrialResult] = []
    total_ms = 0
    for spec in specs:
        total_ms += spec.stimulus_duration_ms + spec.isi_ms
        if spec.is_nogo:
            rt = round(rng.gauss(330, 55), 2) if rng.random() < 0.20 else -1.0
        else:
            if rng.random() < 0.03:
                rt = -1.0
            else:
                base_rt = 375 + (spec.block - 1) * 6 + (spec.isi_ms - 2000) * 0.01
                rt = max(110.0, round(rng.gauss(base_rt, 65), 2))
        results.append(
            TrialResult(
                trial_index=spec.trial_index,
                block=spec.block,
                subblock=spec.subblock,
                isi_ms=spec.isi_ms,
                stimulus_duration_ms=spec.stimulus_duration_ms,
                letter=spec.letter,
                stimulus_code=spec.stimulus_code,
                is_nogo=spec.is_nogo,
                rt_ms=None if rt < 0 else rt,
            )
        )
    return results, total_ms


def _merge_runner_payload(
    specs: list[TrialSpec], payload: dict
) -> tuple[list[TrialResult], int]:
    raw_results = {
        int(item["trial_index"]): item["rt_ms"] for item in payload.get("results", [])
    }
    merged: list[TrialResult] = []
    for spec in specs:
        if spec.trial_index not in raw_results:
            continue
        rt_val = raw_results[spec.trial_index]
        rt_ms = float(rt_val) if (rt_val is not None and float(rt_val) >= 0) else None
        merged.append(
            TrialResult(
                trial_index=spec.trial_index,
                block=spec.block,
                subblock=spec.subblock,
                isi_ms=spec.isi_ms,
                stimulus_duration_ms=spec.stimulus_duration_ms,
                letter=spec.letter,
                stimulus_code=spec.stimulus_code,
                is_nogo=spec.is_nogo,
                rt_ms=rt_ms,
            )
        )
    duration_ms = int(payload.get("assessment_duration_ms", 0))
    return merged, duration_ms


def _persist_session(
    repo: SessionRepository,
    trials: list[TrialResult],
    participant_id: str,
    duration_ms: int,
    sex: int,
    age_group: int,
    age_years: int | None,
    diagnosed_adhd: str,
    on_medication: str,
    contact_info: str,
    mode: str,
    consent_accepted: bool,
    consent_timestamp: str,
) -> tuple[str, Path, bool]:
    metrics = compute_cpt_metrics(
        trials,
        participant_id=participant_id,
        assessment_duration_ms=duration_ms,
    )
    try:
        classification = predict_adhd_profile(trials, sex=sex, age_group=age_group)
    except FileNotFoundError:
        classification = None

    return repo.save_session(
        trials=trials,
        metrics=metrics,
        classification=classification,
        sex=sex,
        age_group=age_group,
        mode=mode,
        consent_accepted=consent_accepted,
        consent_timestamp=consent_timestamp,
        age_years=age_years,
        diagnosed_adhd=diagnosed_adhd,
        on_medication=on_medication,
        contact_info=contact_info,
    )


def _render_privacy_notice(participant_id: str) -> None:
    """Muestra el aviso de privacidad y consentimiento antes de iniciar la prueba."""
    st.subheader("Aviso de Privacidad y Consentimiento Informado")
    st.markdown(
        f"""
Antes de iniciar la prueba **CPT-II**, por favor lee y acepta los siguientes términos:

1. **Identificador seudonimizado:** Tu sesión se registrará automáticamente bajo el
   identificador único **`{participant_id}`** (generado para evitar colisiones con
   otros participantes en la misma red local). En la encuesta siguiente podrás
   ingresar de forma **opcional** un nombre identificador o correo electrónico; si
   lo dejas en blanco, tu sesión permanecerá anónima/seudonimizada.
2. **Datos recopilados:** Se almacenarán la edad, el sexo codificado (`SEX`), si
   cuentas con diagnóstico de TDAH y uso de medicación (junto con tu nombre o correo
   solo si decides proporcionarlo), además de los tiempos de reacción por ensayo y
   las métricas derivadas.
3. **Finalidad no diagnóstica:** Esta aplicación tiene fines **estrictamente académicos
   y experimentales**. Los resultados no constituyen un diagnóstico médico o
   psicológico profesional.
4. **Persistencia y portabilidad:** Los datos se guardan de forma persistente en la
   base de datos del sistema (**MongoDB** con respaldo local) para análisis posterior y
   para que puedas consultar o descargar tus resultados mediante código **QR**, **HTML**
   o **CSV**.
5. **Participación voluntaria:** Puedes detener o finalizar la prueba en cualquier
   momento.
"""
    )
    accepted = st.checkbox(
        "He leído el Aviso de Privacidad y acepto participar voluntariamente.",
        key="privacy_checkbox",
    )
    if st.button(
        "Aceptar y continuar a la prueba",
        type="primary",
        disabled=not accepted,
    ):
        st.session_state["consent_accepted"] = True
        st.session_state["consent_timestamp"] = datetime.now(UTC).isoformat()
        st.rerun()


def _render_pretest_survey() -> None:
    """Muestra la encuesta demográfica y clínica previa antes de iniciar la prueba."""
    st.subheader("Encuesta Previa a la Prueba")
    st.caption(
        "Completa estos breves datos para contextualizar tu sesión y alimentar "
        "las variables demográficas del modelo."
    )

    contact_info = st.text_input(
        "Nombre identificador o correo electrónico (opcional)",
        value=str(st.session_state.get("contact_info", "")),
        placeholder="Ej. María López o correo@ejemplo.com",
    )

    col1, col2 = st.columns(2)
    with col1:
        age_years = st.number_input(
            "Edad (años)",
            min_value=12,
            max_value=99,
            value=int(st.session_state.get("age_years", 22)),
            step=1,
        )
    with col2:
        sex = st.selectbox(
            "Sexo",
            options=list(SEX_LABELS.keys()),
            index=int(st.session_state.get("sex", 0)),
            format_func=lambda k: SEX_LABELS[k],
        )

    diagnosed_adhd = st.radio(
        "¿Cuentas con un diagnóstico clínico previo de TDAH?",
        options=["No", "Sí"],
        horizontal=True,
    )

    on_medication = "N/A"
    if diagnosed_adhd == "Sí":
        on_medication = st.radio(
            "Al realizar esta prueba, ¿te encuentras bajo el efecto de medicamento "
            "para el TDAH?",
            options=["No", "Sí"],
            horizontal=True,
        )

    if st.button("Guardar encuesta y comenzar prueba", type="primary"):
        st.session_state["age_years"] = int(age_years)
        st.session_state["age_group"] = age_years_to_group(int(age_years))
        st.session_state["sex"] = int(sex)
        st.session_state["diagnosed_adhd"] = diagnosed_adhd
        st.session_state["on_medication"] = on_medication
        st.session_state["contact_info"] = contact_info.strip()
        st.session_state["survey_completed"] = True
        st.rerun()


def _init_session_state() -> None:
    if "participant_id" not in st.session_state:
        st.session_state["participant_id"] = generate_unique_participant_id()
    if "specs" not in st.session_state:
        st.session_state["specs"] = generate_cpt_session(mode=CPTMode.DEMO)
        st.session_state["mode_label"] = "Demo (60)"
        st.session_state["mode_code"] = CPTMode.DEMO.value
        st.session_state["completed_trials"] = None
        st.session_state["duration_ms"] = 0
        st.session_state["session_key"] = None
        st.session_state["consent_accepted"] = False
        st.session_state["consent_timestamp"] = ""
        st.session_state["survey_completed"] = False
        st.session_state["sex"] = 0
        st.session_state["age_group"] = 1
        st.session_state["age_years"] = 22
        st.session_state["diagnosed_adhd"] = "No"
        st.session_state["on_medication"] = "N/A"
        st.session_state["contact_info"] = ""
        st.session_state["runner_nonce"] = 1


def main() -> None:
    st.set_page_config(
        page_title="CPT-II · Implementación Propia",
        page_icon="🧠",
        layout="wide",
    )
    _init_session_state()
    repo = SessionRepository(sessions_dir=SESSIONS_DIR)

    st.title(
        "🧠 CPT-II · Implementación Propia (Conners' Continuous Performance Test II)"
    )
    st.caption(
        "Proyecto alterno a ARC_project · Paradigma Go/No-Go (90% Go / 10% No-Go 'X') "
        "con medición de RT en milisegundos, clasificación MLS_project y persistencia."
    )

    with st.sidebar:
        st.header("Configuración de Sesión")
        st.text_input(
            "ID de Participante (autogenerado)",
            value=st.session_state["participant_id"],
            disabled=True,
        )
        if st.button("Regenerar ID único", use_container_width=True):
            st.session_state["participant_id"] = generate_unique_participant_id()
            st.rerun()

        mode_option = st.radio(
            "Protocolo",
            options=[CPTMode.DEMO, CPTMode.FULL],
            index=0 if st.session_state.get("mode_code") == CPTMode.DEMO.value else 1,
            format_func=lambda m: (
                "Demo rápida (60 ensayos · ~2.3 min)"
                if m == CPTMode.DEMO
                else "Estándar CPT-II (360 ensayos · ~14 min)"
            ),
        )
        use_seed = st.checkbox("Usar semilla fija (reproducible)", value=False)
        seed = (
            st.number_input("Semilla", min_value=0, value=42, step=1)
            if use_seed
            else None
        )

        # Sincronizar el protocolo elegido si la prueba aún no ha concluido
        if (
            st.session_state.get("completed_trials") is None
            and st.session_state.get("mode_code") != mode_option.value
        ):
            st.session_state["specs"] = generate_cpt_session(
                mode=mode_option, seed=seed
            )
            st.session_state["mode_label"] = (
                "Demo (60)" if mode_option == CPTMode.DEMO else "CPT-II Estándar (360)"
            )
            st.session_state["mode_code"] = mode_option.value
            st.session_state["runner_nonce"] = (
                st.session_state.get("runner_nonce", 0) + 1
            )

        col_btn1, col_btn2 = st.columns(2)
        if col_btn1.button("Nueva prueba", type="primary", use_container_width=True):
            specs = generate_cpt_session(mode=mode_option, seed=seed)
            st.query_params.clear()
            st.session_state["participant_id"] = generate_unique_participant_id()
            st.session_state["specs"] = specs
            st.session_state["mode_label"] = (
                "Demo (60)" if mode_option == CPTMode.DEMO else "CPT-II Estándar (360)"
            )
            st.session_state["mode_code"] = mode_option.value
            st.session_state["completed_trials"] = None
            st.session_state["duration_ms"] = 0
            st.session_state["session_key"] = None
            st.session_state["last_saved_path"] = None
            st.session_state["saved_toast_shown"] = False
            st.session_state["is_simulated"] = False
            st.session_state["consent_accepted"] = False
            st.session_state["survey_completed"] = False
            st.session_state["consent_timestamp"] = ""
            st.session_state["runner_nonce"] = (
                st.session_state.get("runner_nonce", 0) + 1
            )
            st.rerun()

        if col_btn2.button("Simular sesión", use_container_width=True):
            specs = generate_cpt_session(
                mode=mode_option, seed=seed if seed is not None else 42
            )
            sim_trials, sim_duration = _simulate_results(
                specs, seed=seed if seed is not None else 42
            )
            st.session_state["specs"] = specs
            st.session_state["completed_trials"] = sim_trials
            st.session_state["duration_ms"] = sim_duration
            st.session_state["session_key"] = None
            st.session_state["last_saved_path"] = None
            st.session_state["saved_toast_shown"] = False
            st.session_state["mongo_saved"] = False
            st.session_state["is_simulated"] = True
            st.rerun()

        st.divider()
        if not repo.has_mongo_configured():
            st.info("Almacenamiento: Local (`data/sessions`)")
        elif repo.is_mongo_available():
            st.success("Persistencia: MongoDB conectado")
        else:
            st.warning("MongoDB no responde (usando respaldo local `data/sessions`)")

        st.markdown(
            "**Especificación técnica:**\n"
            "- Estímulo: `250 ms`\n"
            "- ISIs: `1 s`, `2 s`, `4 s`\n"
            "- No-Go: letra `X` (`10%`)\n"
            "- Perseveración: `RT < 100 ms`"
        )

    query_session = st.query_params.get("session")
    if (
        isinstance(query_session, str)
        and query_session
        and st.session_state.get("loaded_query_session") != query_session
    ):
        snap = repo.load_session(query_session)
        if snap is not None:
            st.session_state["completed_trials"] = snap["trials"]
            st.session_state["participant_id"] = snap["participant_id"]
            st.session_state["duration_ms"] = snap["duration_ms"]
            st.session_state["sex"] = snap["sex"]
            st.session_state["age_group"] = snap["age_group"]
            st.session_state["session_key"] = snap["session_key"]
            st.session_state["consent_accepted"] = True
            st.session_state["survey_completed"] = True
            st.session_state["loaded_query_session"] = query_session

    completed_trials: list[TrialResult] | None = st.session_state.get(
        "completed_trials"
    )

    if completed_trials is None:
        if not st.session_state.get("consent_accepted", False):
            _render_privacy_notice(st.session_state["participant_id"])
            return
        if not st.session_state.get("survey_completed", False):
            _render_pretest_survey()
            return

        specs: list[TrialSpec] = st.session_state["specs"]
        payload = cpt_ii_runner(
            trials=[s.to_dict() for s in specs],
            participant_id=st.session_state["participant_id"],
            mode_label=st.session_state["mode_label"],
            key=f"cpt_runner_{st.session_state.get('runner_nonce', 1)}",
        )
        if payload and isinstance(payload, dict) and payload.get("results"):
            merged_trials, duration_ms = _merge_runner_payload(specs, payload)
            if merged_trials:
                session_key, saved_path, mongo_ok = _persist_session(
                    repo=repo,
                    trials=merged_trials,
                    participant_id=st.session_state["participant_id"],
                    duration_ms=duration_ms,
                    sex=int(st.session_state.get("sex", 0)),
                    age_group=int(st.session_state.get("age_group", 1)),
                    age_years=st.session_state.get("age_years"),
                    diagnosed_adhd=st.session_state.get(
                        "diagnosed_adhd", "No especificado"
                    ),
                    on_medication=st.session_state.get("on_medication", "N/A"),
                    contact_info=st.session_state.get("contact_info", ""),
                    mode=st.session_state.get("mode_code", CPTMode.DEMO.value),
                    consent_accepted=True,
                    consent_timestamp=st.session_state.get(
                        "consent_timestamp", datetime.now(UTC).isoformat()
                    ),
                )
                st.session_state["completed_trials"] = merged_trials
                st.session_state["duration_ms"] = duration_ms
                st.session_state["session_key"] = session_key
                st.session_state["last_saved_path"] = str(saved_path)
                st.session_state["saved_toast_shown"] = False
                st.session_state["mongo_saved"] = mongo_ok
                st.session_state["is_simulated"] = False
                st.rerun()
    else:
        if st.session_state.get("is_simulated"):
            st.info(
                "Modo simulación: estos datos son ficticios y **no se almacenaron** "
                "en MongoDB ni en disco."
            )
        elif st.session_state.get("last_saved_path") and not st.session_state.get(
            "saved_toast_shown", False
        ):
            destino = (
                "MongoDB + respaldo local"
                if st.session_state.get("mongo_saved")
                else "almacenamiento local (data/sessions)"
            )
            st.toast(f"Sesión guardada en {destino}")
            st.session_state["saved_toast_shown"] = True
        metrics = compute_cpt_metrics(
            completed_trials,
            participant_id=st.session_state["participant_id"],
            assessment_duration_ms=st.session_state.get("duration_ms", 0),
        )
        render_dashboard(
            completed_trials,
            metrics,
            sex=int(st.session_state.get("sex", 0)),
            age_group=int(st.session_state.get("age_group", 1)),
            session_key=st.session_state.get("session_key"),
        )


if __name__ == "__main__":
    main()
